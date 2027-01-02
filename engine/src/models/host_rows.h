// Rows of an embedding table kept in the model file (host, mapped), to fp32: any plain element type.
#pragma once
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include "core/gguf.h"
#include "core/safetensors.h"

namespace korat {

inline bool host_row_ok(DT d) { return d == DT::BF16 || d == DT::F16 || d == DT::F32 || d == DT::F8E4M3; }

// row `r` of K elements; fp8 e4m3fn codes come out unscaled
inline void host_row(DT d, const uint8_t* data, int64_t r, int K, float* o) {
  const uint8_t* p = data + (size_t)r * K * dt_size(d);
  switch (d) {
    case DT::BF16:
      for (int k = 0; k < K; k++) o[k] = bf2f(((const uint16_t*)p)[k]);
      return;
    case DT::F16:
      for (int k = 0; k < K; k++) o[k] = half2f(((const uint16_t*)p)[k]);
      return;
    case DT::F32: memcpy(o, p, (size_t)K * 4); return;
    case DT::F8E4M3:
      for (int k = 0; k < K; k++) {
        const int s = p[k] >> 7, e = p[k] >> 3 & 15, m = p[k] & 7;
        const float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp((float)(m | 8), e - 10);
        o[k] = s ? -v : v;
      }
      return;
    default: FAIL("unsupported embedding type");
  }
}

// in-place regular Hadamard (H4 kron ...) over groups of G, normalised: y = x H (H symmetric, H H = I)
inline void hadamard_inplace(float* v, int K, int G) {
  for (int g0 = 0; g0 < K; g0 += G) {
    float* x = v + g0;
    for (int stride = 1; stride < G; stride *= 4)
      for (int base = 0; base < G; base++) {
        if ((base / stride) % 4) continue;
        const float x0 = x[base], x1 = x[base + stride], x2 = x[base + 2 * stride], x3 = x[base + 3 * stride];
        const float s = x0 + x1 + x2 + x3;
        x[base] = s - 2 * x3; x[base + stride] = s - 2 * x2; x[base + 2 * stride] = s - 2 * x1; x[base + 3 * stride] = s - 2 * x0;
      }
    const float n = 1.f / sqrtf((float)G);
    for (int i = 0; i < G; i++) x[i] *= n;
  }
}

// A 2-D table in the model file, read by rows: plain, fp8 with a scale (weight_scale / scale_weight), or ComfyUI's int8 (a scale
// a row, its columns rotated in groups when comfy_quant says convrot) and its codes of 3 to 6 bits in groups (the int8 they stand for:

class HostTable {
 public:
  int64_t rows = 0;
  int cols = 0;
  void open(const SafeTensors& st, const std::string& name) {  // name: "....weight"
    const TInfo& t = st.info(name);
    const std::string base = name.substr(0, name.size() - 7);
    dt_ = t.dt;
    blocks_ = dt_ == DT::OTHER && t.gg >= 0 && !t.gg_row && gguf::info(t.gg).name ? t.gg : -1;  // (a GGUF file's: a row at a time)
    if (t.shape.size() != 2 || !(host_row_ok(dt_) || dt_ == DT::I8 || blocks_ >= 0)) FAIL("%s: unsupported table type", name.c_str());
    rows = t.shape[0];
    cols = (int)t.shape[1];
    data_ = (const uint8_t*)st.data(name);
    scale_.clear();
    group_ = bits_ = 0;
    if (dt_ != DT::F8E4M3 && dt_ != DT::I8) return;
    if (const TInfo* sr = dt_ == DT::I8 ? st.find(base + ".weight_s_rel") : nullptr) {
      const auto j = nlohmann::json::parse(st.has(base + ".comfy_quant") ? st.str_u8(base + ".comfy_quant") : "{}");
      gs_ = j.value("group_size", 16);
      group_ = j.value("convrot_groupsize", 256);
      row_bytes_ = cols;
      cols = (int)sr->shape.at(1) * gs_;
      bits_ = (int)(row_bytes_ * 8 / cols);
      if (bits_ < 3 || bits_ > 6 || (int64_t)cols * bits_ != (int64_t)row_bytes_ * 8) FAIL("%s: codes of %d bytes for %d columns", name.c_str(), row_bytes_, cols);
      rel_ = st.fp8_f32(sr->name);
      book_ = st.has(base + ".weight_codebook") ? st.to_f32(base + ".weight_codebook") : std::vector<float>();
      scale_ = st.to_f32(base + ".weight_s_channel");
      if ((int64_t)scale_.size() != rows || (int64_t)rel_.size() != rows * (cols / gs_)) FAIL("%s: scales of another size", name.c_str());
      return;
    }
    for (const char* k : {".weight_scale", ".scale_weight"})
      if (st.has(base + k)) scale_ = st.to_f32(base + k);
    if (scale_.size() == 1) scale_.assign(rows, scale_[0]);
    if (scale_.empty() ? dt_ == DT::I8 : (int64_t)scale_.size() != rows) FAIL("%s: %zu scales for %lld rows", name.c_str(), scale_.size(), (long long)rows);
    if (const TInfo* cq = st.find(base + ".comfy_quant")) {
      const auto j = nlohmann::json::parse(st.str_u8(cq->name));
      if (j.value("convrot", false)) group_ = j.value("convrot_groupsize", 256);
    }
  }
  bool open() const { return data_ != nullptr; }
  void row(int64_t r, float* o) const {
    if (blocks_ >= 0) {
      gguf::dequant_row(blocks_, data_ + (size_t)r * gguf::row_bytes(blocks_, cols), o, cols);
    } else if (bits_) {
      const uint8_t* p = data_ + (size_t)r * row_bytes_;
      const float* rel = rel_.data() + (size_t)r * (cols / gs_);
      for (int k = 0; k < cols; k++) {
        int c = bits_ == 3 ? (p[k >> 2] >> (2 * (k & 3)) & 3) | (p[cols / 4 + (k >> 3)] >> (k & 7) & 1) << 2 : p[k >> 1] >> ((k & 1) * 4) & 15;
        if (bits_ == 5) c |= (p[cols / 2 + (k >> 3)] >> (k & 7) & 1) << 4;
        if (bits_ == 6) c |= (p[cols / 2 + (k >> 2)] >> (2 * (k & 3)) & 3) << 4;
        o[k] = fmaxf(-127.f, fminf(127.f, rintf((book_.empty() ? (float)(c - (1 << (bits_ - 1))) : book_[c]) * rel[k / gs_])));
      }
    } else if (dt_ == DT::I8) {
      const int8_t* p = (const int8_t*)data_ + (size_t)r * cols;
      for (int k = 0; k < cols; k++) o[k] = p[k];
    } else {
      host_row(dt_, data_, r, cols, o);
    }
    if (!scale_.empty())
      for (int k = 0; k < cols; k++) o[k] *= scale_[r];
    if (group_) hadamard_inplace(o, cols, group_);
  }

 private:
  DT dt_ = DT::BF16;
  const uint8_t* data_ = nullptr;
  std::vector<float> scale_;
  int group_ = 0;
  int blocks_ = -1;  // gguf::Type
  int bits_ = 0, gs_ = 0, row_bytes_ = 0;  // codes in groups (0: none)
  std::vector<float> rel_, book_;
};

// a whole matrix as fp32, however a file holds it: the projections and heads a model computes in fp32 (fine-tuners' files have them in 8 bits and fewer too)
inline std::vector<float> matrix_f32(const SafeTensors& st, const std::string& name) {
  const TInfo& t = st.info(name);
  if (t.shape.size() != 2 || (t.dt != DT::I8 && t.dt != DT::F8E4M3)) return st.to_f32(name);
  HostTable h;
  h.open(st, name);
  std::vector<float> v((size_t)h.rows * h.cols);
  for (int64_t r = 0; r < h.rows; r++) h.row(r, v.data() + (size_t)r * h.cols);
  return v;
}

}  // namespace korat
