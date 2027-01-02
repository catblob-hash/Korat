// Experts as checkpoints store them otherwise than fused: a matrix a projection and expert (layers.<l>.mlp.experts.<e>.{gate,up,down}_proj: Qwen3-Next);
// bf16, fp32, fp16, or fp8 with a scale per 128 x 128 (`weight_scale_inv`). And the
// router's bias.
#include <cmath>
#include <cstring>
#include "arch/wide.h"
#include "core/common.h"
#include "llm/model.h"
#include "llm/moe.h"
#include "models/stored_forms.h"
#include "runtime/datapath/shape.h"
#include "runtime/datapath/uploader.h"
#include "runtime/seg.h"

namespace korat::llm {

// how many experts each layer of a GGUF file has (Drama 3 cut down: 256 in some layers, 100 in others): the first of its stacks' dimensions
void Moe::count_experts(const Source& s, const std::string& ex) {
  there_.clear();
  if (!s.gguf() || c_.routed() || c_.gemma()) return;  // (those have routers of their own: Moe::route, gemma.cpp)
  bool less = false;
  for (int l = first_; l < first_ + c_.layers; l++) {
    const std::string n = strf("layers.%d.%s.down_proj", l, ex.c_str());
    if (!s.has(n) || s.info(n).shape.size() != 3) return there_.clear();
    const int e = (int)s.info(n).shape[0];
    if (e < k_ || e > E_) FAIL("%s: %d experts of %d", n.c_str(), e, E_);
    there_.push_back(e);
    less |= e < E_ || e % 16;
  }
  if (!less) there_.clear();
}

void Moe::load_bias(const Source& s) {
  for (int l = 0; l < c_.layers; l++) {
    const std::string n = strf("layers.%d.%s", file_layer(l), "mlp.gate.e_score_correction_bias");
    std::vector<float> b(c_.experts, 0.f);
    if (s.has(n)) b = host_f32(s, n);
    if ((int)b.size() != c_.experts) FAIL("%s: %zu values", n.c_str(), b.size());
    bias_.push_back(upload(b, false));
  }
}

bool Moe::combine_any(const float* y, const float* yc, const uint8_t* sel, const float* w, int M, float* out, bool zero) const {
  if (rt::seg_combine_any(y, yc, sel, w, M, k_, H_, out, zero)) return true;
  if (yc || !(H_ & (H_ - 1))) return kern::moe_combine_any(y, yc, sel, w, M, k_, H_, out, zero, st_main());
  if (!(c_.chonk.on && rt::seg_mx_sum(y, w, M, k_, H_, out, zero)) && !rt::seg_sum_experts(y, w, M, k_, H_, out, zero)) kern::sum_experts(y, w, M, k_, H_, out, zero, st_main());  // (rows of no power of two)
  return true;
}

// fp8 E4M3 without infinities
static const float* fp8_table() {
  static const std::vector<float> t = [] {
    std::vector<float> v(256);
    for (int i = 0; i < 256; i++) {
      const int e = (i >> 3) & 15, m = i & 7;
      const float a = (i & 127) == 127 ? NAN : e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
      v[i] = i & 128 ? -a : a;
    }
    return v;
  }();
  return t.data();
}

std::function<void(int, int, uint8_t*)> Moe::split_reader(const Source& s) const {
  auto name = [](int l, int e, int k) {
    static const char* const part[3] = {"gate_proj", "up_proj", "down_proj"};
    return strf("layers.%d.mlp.experts.%d.%s.weight", l, e, part[k]);
  };
  const int k0 = relu2_;  // (up and down alone)
  std::vector<int> at;    // the layers' numbers in the file
  for (int l = 0; l < c_.layers; l++) at.push_back(file_layer(l));
  auto by_scale = [](const Source& s, const std::string& n) {  // fp8 with one scale, or one a row (ModelOpt, compressed-tensors)
    return s.has(n + "_scale") && (s.info(n + "_scale").numel() == 1 || s.info(n + "_scale").numel() == s.info(n).shape[0]);
  };
  for (int l = 0; l < c_.layers; l++)
    for (int e = 0; e < E_; e++)
      for (int k = k0; k < 3; k++) {
        if (!forms_.empty() && forms_[((size_t)l * E_ + e) * 3 + k]) continue;
        const std::string n = name(at[l], e, k);
        const TInfo& t = s.info(n);
        const std::vector<int64_t> want = {k < 2 ? I_ : H_, k < 2 ? H_ : I_};
        if (t.shape != want) FAIL("%s: shape", n.c_str());
        if (t.dt != korat::DT::BF16 && t.dt != korat::DT::F32 && t.dt != korat::DT::F16 && !(t.dt == korat::DT::F8E4M3 && (s.has(n + "_scale_inv") || by_scale(s, n))))
          FAIL("%s: experts of a type that is not read (bf16, fp16, fp32, fp8 with scales of 128 x 128, of rows, of the matrix, and the forms of four bits)", n.c_str());
      }
  const Source* sp = &s;
  // gate and up rows land interleaved, the down rows behind them, in the slots' layout where nothing converts them (as Moe::load's reader)
  return [sp, forms = forms_.empty() ? nullptr : forms_.data(), E = E_, name, at, k0, I = I_, H = H_, GU = GU_, map = swiglu_map(I_), wl = wt_ == kern::DT::BF16 ? wl_ : kern::Layout::Rows](int l, int e, uint8_t* dst) {
    for (int k = k0; k < 3; k++) {
      const std::string nm = name(at[l], e, k);
      const auto put = [&](int r, const uint16_t* v, int cols, uint8_t* base) {  // a row in bf16 to its place
        uint8_t* d = base + kern::lay_row(wl, k < 2 && !k0 ? (*map)[k * I + r] : r, (int64_t)cols * 2);
        for (int c = 0; c < cols / 8; c++) memcpy(d + kern::lay_col(wl, c), (const uint8_t*)v + c * 16, 16);
      };
      if (const StoredForm* const q = forms ? forms[((size_t)l * E + e) * 3 + k].get() : nullptr) {
        std::vector<uint16_t> v((size_t)(q->N * q->K));
        q->rows16(0, q->N, v.data());
        for (int r = 0; r < q->N; r++) put(r, &v[(size_t)r * q->K], (int)q->K, k < 2 ? dst : dst + (size_t)GU * H * 2);
        continue;
      }
      const SafeTensors& f = sp->file(nm);
      const TInfo& t = f.info(sp->full(nm));
      const int rows = k < 2 ? I : H, cols = k < 2 ? H : I;
      const size_t row = (size_t)cols * 2, bytes = t.nbytes, off = f.file_offset(t);
      uint8_t* base = k < 2 ? dst : dst + (size_t)GU * H * 2;
      if (t.dt == korat::DT::BF16) {
        RowDst d;
        d.base = base;
        d.device = false;
        d.pitch = row;
        if (k < 2 && !k0) d.map = map, d.map_base = k * (int64_t)I;
        d.layout = wl;
        Uploader::get().read_rows(f.file(t), off, rows, row, d);
        continue;
      }
      // another type: to bf16 here, value by value, then to its place
      std::vector<uint8_t> raw(bytes);
      Uploader::get().read_file(raw.data(), f.file(t), off, bytes);
      std::vector<float> sc;
      const bool own = t.dt == korat::DT::F8E4M3 && !sp->has(nm + "_scale_inv");  // (a scale a row, or one)
      if (t.dt == korat::DT::F8E4M3) sc = host_f32(*sp, nm + (own ? "_scale" : "_scale_inv"));
      const float* const f8 = fp8_table();
      const int sb = (cols + 127) / 128;
      std::vector<uint16_t> v((size_t)cols);
      for (int r = 0; r < rows; r++) {
        const size_t at = (size_t)r * cols;
        if (t.dt == korat::DT::F32) {  // (f2bf without its branch, so that it is vectorised)
          const uint32_t* const x = (const uint32_t*)raw.data() + at;
          uint16_t* const y = v.data();
          for (int c = 0; c < cols; c++) {
            const uint32_t u = x[c], n = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
            y[c] = (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? u >> 16 | 0x40u : n);
          }
        }
        else if (t.dt == korat::DT::F16) for (int c = 0; c < cols; c++) v[c] = f2bf((float)((const _Float16*)raw.data())[at + c]);
        else for (int c = 0; c < cols; c++) v[c] = f2bf(f8[raw[at + c]] * (own ? sc.size() == 1 ? sc[0] : sc[(size_t)r] : sc.at((size_t)(r / 128) * sb + c / 128)));
        put(r, v.data(), cols, base);
      }
    }
  };
}

// GGUF files stack the experts of a layer into one tensor a projection, [experts][rows][inputs], or gate and up together. An expert's values as bf16 rows
std::function<void(int, int, uint8_t*)> Moe::gguf_reader(const Source& s, const std::string& ex) const {
  auto name = [ex](int l, const char* k) { return strf("layers.%d.%s.%s", l, ex.c_str(), k); };
  const bool fused = s.has(name(file_layer(0), "gate_up_proj"));
  for (int i = 0; i < c_.layers; i++) {
    const int l = file_layer(i);
    auto fits = [&, l](const char* k, int64_t N, int64_t K) {
      const TInfo& t = s.info(name(l, k));
      if (t.shape != std::vector<int64_t>{there_.empty() ? E_ : there_[l - first_], N, K}) FAIL("%s: shape", name(l, k).c_str());
    };
    if (fused) fits("gate_up_proj", 2 * I_, H_);
    else if (!relu2_) fits("gate_proj", I_, H_), fits("up_proj", I_, H_);
    else fits("up_proj", I_, H_);
    fits("down_proj", H_, I_);
  }
  const Source* sp = &s;
  std::vector<int> at;
  for (int i = 0; i < c_.layers; i++) at.push_back(file_layer(i));
  return [sp, name, fused, at, I = I_, H = H_, GU = GU_, map = swiglu_map(I_), wl = wt_ == kern::DT::BF16 ? wl_ : kern::Layout::Rows](int l, int e, uint8_t* dst) {
    std::vector<uint16_t> f((size_t)2 * I * H), r(f.size());
    const int F = at[l];
    if (GU == I) {  // (no gate)
      gguf_rows16(*sp, name(F, "up_proj"), 0, I, false, r.data(), e, true);
    } else {
      if (fused) {
        gguf_rows16(*sp, name(F, "gate_up_proj"), 0, 2 * I, false, f.data(), e, true);
      } else {
        gguf_rows16(*sp, name(F, "gate_proj"), 0, I, false, f.data(), e, true);
        gguf_rows16(*sp, name(F, "up_proj"), 0, I, false, f.data() + (size_t)I * H, e, true);
      }
      for (int i = 0; i < 2 * I; i++) memcpy(&r[(size_t)(*map)[i] * H], &f[(size_t)i * H], (size_t)H * 2);
    }
    // (into the slots' layout where nothing converts them, as the readers do it)
    auto put = [&](uint8_t* d, const uint16_t* v, int64_t N, size_t rb) {
      if (wl == kern::Layout::Rows) return (void)memcpy(d, v, (size_t)N * rb);
      for (int64_t g = 0; g < N / 16; g++) datapath::shape_piece(wl, d + datapath::piece_at(wl, g, rb), datapath::piece_step(wl, N), (const uint8_t*)v + (size_t)g * 16 * rb, rb);
      datapath::frag_fence();
    };
    put(dst, r.data(), GU, (size_t)H * 2);
    gguf_rows16(*sp, name(F, "down_proj"), 0, H, false, f.data(), e, true);
    put(dst + (size_t)GU * H * 2, f.data(), H, (size_t)I * 2);
  };
}

}  // namespace korat::llm
