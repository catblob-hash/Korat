#include "models/stored_forms.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "arch/blockq.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "models/layers.h"

namespace korat {

namespace {
bool ends(const std::string& n, const char* e) { const size_t k = strlen(e); return n.size() > k && n.compare(n.size() - k, k, e) == 0; }
uint16_t u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
void put16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }
const float* fp8_table() {  // e4m3fn, a byte each
  static const std::vector<float> t = [] {
    std::vector<float> v(256);
    for (int i = 0; i < 256; i++) {
      const int e = i >> 3 & 15, m = i & 7;
      const float a = (i & 127) == 127 ? NAN : e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
      v[i] = i & 128 ? -a : a;
    }
    return v;
  }();
  return t.data();
}
constexpr float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// 2 H codes, two neighbours a byte (the first in the low half) -> bytes of the codes l and H + l, as ggml's blocks have them
template <int H>
void weave(const uint8_t* in, uint8_t* out) {
  for (int i = 0; i < H / 2; i++) {
    const uint8_t a = in[i], b = in[H / 2 + i];
    out[2 * i] = (uint8_t)((a & 15) | (b & 15) << 4);
    out[2 * i + 1] = (uint8_t)(a >> 4 | (b & 0xF0));
  }
}

// one group of 256 (stored_forms.h Frac4) -> the head of a block of Q4_K: d, dmin, eight sc and mn of six bits
void frac4_head(uint16_t scale, uint16_t offset, uint8_t* h) {
  static const struct Inv { float v[64]; Inv() { for (int m = 1; m < 64; m++) v[m] = 1.f / (float)m; } } inv;
  const float low = half2f(scale) * half2f(offset), a = std::fabs(low);  // (exact: 11 bits by 11)
  float q[64], err[64];
  for (int m = 1; m < 64; m++) {  // a / m to fp16's 11 bits, or to its smallest step
    const float x = a * inv.v[m];
    const float t = x * 8193.f;
    const float y = t - x;
    const float hi = t - y, lo = (x + 0.75f) - 0.75f;
    q[m] = x < 0x1p-14f ? lo : hi;
    err[m] = std::fabs(q[m] * (float)m - a);  // (exact: 11 bits by 6)
  }
  int mn = 1;
  for (int m = 2; m < 64; m++) if (err[m] < err[mn]) mn = m;
  put16(h, scale);
  put16(h + 2, f2half(low < 0.f ? q[mn] : -q[mn]));
  for (int i = 0; i < 4; i++) {
    h[4 + i] = 1;
    h[8 + i] = (uint8_t)((mn & 63) | (mn >> 4) << 6);
    h[12 + i] = (uint8_t)(1 | (mn & 15) << 4);
  }
}
}  // namespace

std::vector<std::string> StoredForm::parts() const {
  switch (kind) {
    case Frac4: return {"_packed", "_scale", "_offset"};
    case Affine4: return {"_packed", "_scale", "_min"};
    case Int8: return {"_scale"};
    case NvFp4: return over_ ? std::vector<std::string>{"_packed", "_scale", "_global_scale"} : std::vector<std::string>{"_scale", "_scale_2"};
    case MxFp8: return {"_scale_inv"};
    case MxFp4: return {"_scale"};
    case Words4: return {"_packed", "_scale", "_zero_point", "_shape"};
    case Gptq4: case Awq4: return {};
  }
  return {};
}

int StoredForm::blocks() const {
  switch (kind) {
    case Frac4: return gguf::Q4_K;
    case Affine4: return gguf::Q4_1;
    case Int8: return gguf::Q8_0;
    case NvFp4: return gguf::NVFP4;
    case MxFp8: return -1;
    case MxFp4: return gguf::MXFP4;
    case Words4: case Gptq4: case Awq4: return off_.st && !(turned() && told_.sym) ? gguf::Q4_1 : gguf::Q4_0;
  }
  return -1;
}

std::shared_ptr<const StoredForm> StoredForm::of(const std::string& name, const Find& f, const Told& told) {
  auto r = std::make_shared<StoredForm>();
  r->told_ = told;
  auto named = [&](const std::string& n, Part& p) {
    const TInfo* const t = f(n, &p.st);
    if (t) p.t = *t;
    else p.st = nullptr;
    return t != nullptr;
  };
  auto part = [&](const char* end, Part& p) { return named(name + end, p); };
  auto number = [](DT d) { return d == DT::BF16 || d == DT::F16 || d == DT::F32; };
  const std::string own = name.substr(0, name.size() - std::min<size_t>(name.size(), 6));  // ("x.")
  if (ends(name, ".weight") && named(own + "qweight", r->code_)) {  // GPTQ's and AWQ's
    const TInfo& q = r->code_.t;
    if (q.dt != DT::I32 || q.shape.size() != 2 || !named(own + "scales", r->scale_) || r->scale_.t.shape.size() != 2 || !number(r->scale_.t.dt)) FAIL("%sqweight: codes without scales", own.c_str());
    const int64_t gs = r->scale_.t.shape[0], n = r->scale_.t.shape[1];
    r->kind = q.shape[1] == n ? Gptq4 : Awq4;
    r->N = n, r->K = r->kind == Gptq4 ? q.shape[0] * 8 : q.shape[0];
    if (gs < 1 || r->K % gs || (r->kind == Awq4 && q.shape[1] * 8 != n)) FAIL("%sqweight: %lld x %lld words with %lld x %lld scales: not codes of 4 bits", own.c_str(), (long long)q.shape[0], (long long)q.shape[1], (long long)gs, (long long)n);
    r->G_ = r->K / gs;
    if (r->G_ % 32 || r->N % 8) FAIL("%sqweight: a scale to %lld of %lld columns, %lld rows", own.c_str(), (long long)r->G_, (long long)r->K, (long long)r->N);
    if (named(own + "qzeros", r->off_) && (r->off_.t.dt != DT::I32 || r->off_.t.shape != std::vector<int64_t>{gs, r->N / 8})) FAIL("%sqzeros: not four bits a scale", own.c_str());
    if (r->kind == Awq4) r->told_ = {!r->off_.st, false};
    Part idx;
    if (named(own + "g_idx", idx)) {  // (columns shuffled among the groups have no blocks, and no two of its writers say the same of them)
      const TInfo& t = idx.t;
      if (t.dt != DT::I32 || t.numel() != r->K) FAIL("%sg_idx: not a number a column", own.c_str());
      const int32_t* const v = (const int32_t*)idx.st->data(t);
      for (int64_t k = 0; k < r->K; k++) if (v[k] != k / r->G_) FAIL("%sg_idx: columns in another order (desc_act) are not read", own.c_str());
    }
    r->self_ = r;
    return r;
  }
  auto shape = [](const Part& p, DT dt, int64_t n, int64_t k) { return p.t.dt == dt && p.t.shape == std::vector<int64_t>{n, k}; };
  if (part("_packed", r->code_)) {  // (compressed-tensors' have the same name: words, no offsets a group: llm/weights.cpp)
    if (Part all; r->code_.t.dt == DT::U8 && part("_global_scale", all)) {
      r->kind = NvFp4;
      if (r->code_.t.shape.size() != 2 || !part("_scale", r->scale_)) FAIL("%s_packed: weights without scales", name.c_str());
      r->N = r->code_.t.shape[0], r->K = r->code_.t.shape[1] * 2;
      if (r->K % 16 || !shape(r->scale_, DT::F8E4M3, r->N, r->K / 16) || all.t.numel() != 1) FAIL("%s_scale: %lld x %lld weights in NVFP4 whose scales are not one to 16 columns", name.c_str(), (long long)r->N, (long long)r->K);
      const float g = all.st->straight_f32(all.t).at(0);
      if (!(g > 0.f) || !std::isfinite(1.f / g)) FAIL("%s_global_scale: %g", name.c_str(), g);
      r->gain = 1.f / g, r->over_ = g;
    } else if (r->code_.t.dt == DT::I32 && r->code_.t.shape.size() == 2 && part("_scale", r->scale_) && r->scale_.t.shape.size() == 2 && number(r->scale_.t.dt)) {
      const int64_t n = r->code_.t.shape[0], k = r->code_.t.shape[1] * 8, gs = r->scale_.t.shape[1];
      if (Part s; !part("_shape", s) || s.t.dt != DT::I64 || s.t.numel() != 2 || ((const int64_t*)s.st->data(s.t))[0] != n || ((const int64_t*)s.st->data(s.t))[1] != k) return nullptr;  // (8 bits, or none of their files: weights.cpp)
      if (r->scale_.t.shape[0] != n || gs < 1 || k % gs || k / gs % 32) FAIL("%s_scale: %lld scales to a row of %lld weights in 4 bits", name.c_str(), (long long)gs, (long long)k);
      r->kind = Words4, r->N = n, r->K = k, r->G_ = k / gs;
      if (part("_zero_point", r->off_)) {
        const TInfo& z = r->off_.t;
        if (z.dt == DT::I32 ? z.shape != std::vector<int64_t>{(n + 7) / 8, gs} : z.dt != DT::I8 || z.shape != std::vector<int64_t>{n, gs}) FAIL("%s_zero_point: not one a scale", name.c_str());
      }
      r->self_ = r;
      return r;
    } else {
    const bool frac = part("_offset", r->off_);
    if (r->code_.t.dt != DT::U8 || (!frac && !part("_min", r->off_))) return nullptr;
    if (r->code_.t.shape.size() != 2 || !part("_scale", r->scale_)) FAIL("%s_packed: weights without scales", name.c_str());
    r->kind = frac ? Frac4 : Affine4;
    r->N = r->code_.t.shape[0], r->K = r->code_.t.shape[1] * 2;
    const int64_t G = frac ? 256 : 32;
    if (r->K % G || !shape(r->scale_, DT::F16, r->N, r->K / G) || !shape(r->off_, DT::F16, r->N, r->K / G))
      FAIL("%s_packed: %lld x %lld weights whose scales and %s are not one to %lld columns", name.c_str(), (long long)r->N, (long long)r->K, frac ? "offsets" : "minima", (long long)G);
    }
  } else {
    if (!part("", r->code_) || r->code_.t.shape.size() != 2 || r->code_.t.made >= 0) return nullptr;
    const TInfo& t = r->code_.t;
    r->N = t.shape[0], r->K = t.shape[1];
    if (t.dt == DT::I8 && part("_scale", r->scale_) && r->K > 32 && shape(r->scale_, DT::F16, r->N, r->K / 32) && r->K % 32 == 0) r->kind = Int8;
    else if (t.dt == DT::F8E4M3 && part("_scale_inv", r->scale_) && r->scale_.t.dt == DT::U8) {
      r->kind = MxFp8;
      if (r->K % 32 || !shape(r->scale_, DT::U8, r->N, r->K / 32)) FAIL("%s_scale_inv: not one power of two to 32 columns", name.c_str());
    } else if (Part top; t.dt == DT::U8 && part("_scale", r->scale_) && r->scale_.t.dt == DT::F8E4M3 && part("_scale_2", top)) {
      r->kind = NvFp4;
      r->K *= 2;
      if (r->K % 16 || !shape(r->scale_, DT::F8E4M3, r->N, r->K / 16) || top.t.numel() != 1) FAIL("%s_scale: %lld x %lld weights in NVFP4 whose scales are not one to 16 columns", name.c_str(), (long long)r->N, (long long)r->K);
      r->gain = top.st->straight_f32(top.t).at(0);
    } else if (t.dt == DT::U8 && part("_scale", r->scale_) && r->K % 16 == 0 && shape(r->scale_, DT::U8, r->N, r->K / 16)) {
      r->kind = MxFp4;
      r->K *= 2;
    } else return nullptr;
  }
  for (Part* p : {&r->code_, &r->scale_, &r->off_}) if (p->st) p->rb = p->t.nbytes / (size_t)r->N;
  r->self_ = r;
  return r;
}

std::vector<uint8_t> StoredForm::read(const Part& p, int64_t r0, int64_t n) const {
  std::vector<uint8_t> v((size_t)n * p.rb);
  if (n) Uploader::get().read_file(v.data(), p.st->file(p.t), p.st->file_offset(p.t) + (size_t)r0 * p.rb, v.size());
  return v;
}

StoredForm::Bytes StoredForm::bytes(bool read) const {
  Bytes b{nullptr, nullptr, nullptr, {}};
  const Part* const ps[3] = {&code_, &scale_, &off_};
  const uint8_t** const to[3] = {&b.c, &b.s, &b.z};
  for (int i = 0; i < 3; i++) {
    const Part& p = *ps[i];
    if (!p.st) continue;
    if (read) b.own[i].resize(p.t.nbytes), Uploader::get().read_file(b.own[i].data(), p.st->file(p.t), p.st->file_offset(p.t), p.t.nbytes);
    *to[i] = read ? b.own[i].data() : p.st->data(p.t);
  }
  return b;
}

void StoredForm::four_row(int64_t r, Four& f, const Bytes& at_) const {
  const int64_t gs = K / G_;
  f.c.resize((size_t)K / 2), f.s.resize((size_t)gs), f.z.assign((size_t)gs, 8);
  const uint8_t *const c = at_.c, *const z = at_.z;
  auto scale = [&](int64_t at) {
    const uint8_t* const s = at_.s;
    if (scale_.t.dt == DT::F32) { float v; memcpy(&v, s + at * 4, 4); return v; }
    return scale_.t.dt == DT::BF16 ? bf2f(u16(s + at * 2)) : half2f(u16(s + at * 2));
  };
  auto word = [](const uint8_t* p, int64_t i) { uint32_t v; memcpy(&v, p + i * 4, 4); return v; };
  if (kind == Words4) {
    memcpy(f.c.data(), c + (size_t)r * (K / 2), (size_t)K / 2);
    for (int64_t g = 0; g < gs; g++) {
      f.s[g] = scale(r * gs + g);
      if (z) f.z[g] = off_.t.dt == DT::I32 ? (int)(word(z, r / 8 * gs + g) >> (r % 8 * 4) & 15) : (int)(int8_t)z[r * gs + g] + 8;
    }
    return;
  }
  static constexpr int kAt[8] = {0, 4, 1, 5, 2, 6, 3, 7};  // which four bits of a word an output of AWQ's is in
  const int sh = 4 * (kind == Awq4 ? kAt[r % 8] : (int)(r % 8));
  if (kind == Gptq4) for (int64_t w = 0; w < K / 8; w++) memcpy(&f.c[(size_t)w * 4], c + (size_t)(w * N + r) * 4, 4);
  else for (int64_t k = 0; k < K; k += 2) f.c[(size_t)k / 2] = (uint8_t)((word(c, k * (N / 8) + r / 8) >> sh & 15) | (word(c, (k + 1) * (N / 8) + r / 8) >> sh & 15) << 4);
  for (int64_t g = 0; g < gs; g++) {
    f.s[g] = scale(g * N + r);
    if (z && !told_.sym) f.z[g] = (int)((word(z, g * (N / 8) + r / 8) >> sh & 15) + told_.less) & 15;
  }
}

void StoredForm::row16(const uint8_t* c, const uint8_t* s, const uint8_t* o, uint16_t* out) const {
  auto four = [&](int64_t k) { return c[k / 2] >> (k % 2 * 4) & 15; };
  switch (kind) {
    case Frac4:
      for (int64_t g = 0; g < K / 256; g++) {
        const float sc = half2f(u16(s + 2 * g)), of = half2f(u16(o + 2 * g));
        uint16_t v[16];
        for (int i = 0; i < 16; i++) v[i] = f2bf(((float)i + of) * sc);
        for (int64_t k = g * 256; k < g * 256 + 256; k++) out[k] = v[four(k)];
      }
      return;
    case Affine4:
      for (int64_t g = 0; g < K / 32; g++) {
        const float sc = half2f(u16(s + 2 * g)), mn = half2f(u16(o + 2 * g));
        for (int64_t k = g * 32; k < g * 32 + 32; k++) {
          const float x = (float)four(k) * sc;
          out[k] = f2bf(x + mn);
        }
      }
      return;
    case Int8:
      for (int64_t k = 0; k < K; k++) out[k] = f2bf((float)(int8_t)c[k] * half2f(u16(s + k / 32 * 2)));
      return;
    case NvFp4:  // (the scales multiplied first, as k_decode_weight does)
      for (int64_t g = 0; g < K / 16; g++) {
        const float sc = over_ ? fp8_table()[s[g]] / over_ : gain * fp8_table()[s[g]];
        for (int64_t k = g * 16; k < g * 16 + 16; k++) out[k] = f2bf(kFp4[four(k)] * sc);
      }
      return;
    case MxFp4:
      for (int64_t g = 0; g < K / 32; g++) {
        const float sc = std::ldexp(1.f, (int)s[g] - 127);
        for (int64_t k = g * 32; k < g * 32 + 32; k++) out[k] = f2bf(kFp4[four(k)] * sc);
      }
      return;
    case Words4: case Gptq4: case Awq4: FAIL("internal: a row by itself");
    case MxFp8:
      for (int64_t g = 0; g < K / 32; g++) {
        const float sc = std::ldexp(1.f, (int)s[g] - 127);
        for (int64_t k = g * 32; k < g * 32 + 32; k++) out[k] = f2bf(fp8_table()[c[k]] * sc);
      }
      return;
  }
}

void StoredForm::row_blocks(const uint8_t* c, const uint8_t* s, const uint8_t* o, uint8_t* out) const {
  switch (kind) {
    case Frac4:
      for (int64_t g = 0; g < K / 256; g++, out += 144) {
        frac4_head(u16(s + 2 * g), u16(o + 2 * g), out);
        for (int q = 0; q < 4; q++) weave<32>(c + g * 128 + q * 32, out + 16 + q * 32);
      }
      return;
    case Affine4:
      for (int64_t g = 0; g < K / 32; g++, out += 20) memcpy(out, s + 2 * g, 2), memcpy(out + 2, o + 2 * g, 2), weave<16>(c + g * 16, out + 4);
      return;
    case Int8:
      for (int64_t g = 0; g < K / 32; g++, out += 34) memcpy(out, s + 2 * g, 2), memcpy(out + 2, c + g * 32, 32);
      return;
    case NvFp4:
      for (int64_t g = 0; g < K / 64; g++, out += 36) {
        memcpy(out, s + g * 4, 4);
        for (int q = 0; q < 4; q++) weave<8>(c + g * 32 + q * 8, out + 4 + q * 8);
      }
      return;
    case MxFp4:  // (a block: the exponent, then the codes)
      for (int64_t g = 0; g < K / 32; g++, out += 17) out[0] = s[g], weave<16>(c + g * 16, out + 1);
      return;
    case MxFp8: case Words4: case Gptq4: case Awq4: FAIL("internal: no blocks of these rows");
  }
}

void StoredForm::rows16(int64_t r0, int64_t n, uint16_t* out) const {
  const Bytes at = G_ ? bytes(n == N && n > 1) : Bytes{};
  if (G_) return parallel_ranges(n, 8, [&](int64_t a, int64_t b) {
    Four f;
    for (int64_t i = a; i < b; i++) {
      four_row(r0 + i, f, at);
      uint16_t* const o = out + i * K;
      for (int64_t g = 0; g < K / G_; g++) {
        uint16_t v[16];
        for (int q = 0; q < 16; q++) v[q] = f2bf((float)(q - f.z[g]) * f.s[g]);
        for (int64_t k = g * G_; k < (g + 1) * G_; k++) o[k] = v[f.c[(size_t)k / 2] >> (k % 2 * 4) & 15];
      }
    }
  });
  const std::vector<uint8_t> c = read(code_, r0, n), s = read(scale_, r0, n), o = off_.st ? read(off_, r0, n) : std::vector<uint8_t>();
  parallel_ranges(n, 8, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) row16(&c[i * code_.rb], &s[i * scale_.rb], off_.st ? &o[i * off_.rb] : nullptr, out + i * K);
  });
}

void StoredForm::rows_blocks(int64_t r0, int64_t n, uint8_t* out) const {
  const size_t rb = gguf::row_bytes(blocks(), K);
  const Bytes at = G_ ? bytes(n == N && n > 1) : Bytes{};
  if (G_) return parallel_ranges(n, 8, [&](int64_t a, int64_t b) {
    Four f;
    const bool min = blocks() == gguf::Q4_1;
    for (int64_t i = a; i < b; i++) {
      four_row(r0 + i, f, at);
      uint8_t* o = out + (size_t)i * rb;
      for (int64_t k = 0; k < K; k += 32) {
        const float d = half2f(f2half(f.s[(size_t)(k / G_)]));
        korat::put16(o, f2half(d)), o += 2;
        if (min) korat::put16(o, f2half(-(float)f.z[(size_t)(k / G_)] * d)), o += 2;
        weave<16>(&f.c[(size_t)k / 2], o), o += 16;
      }
    }
  });
  const std::vector<uint8_t> c = read(code_, r0, n), s = read(scale_, r0, n), o = off_.st ? read(off_, r0, n) : std::vector<uint8_t>();
  parallel_ranges(n, 8, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) row_blocks(&c[i * code_.rb], &s[i * scale_.rb], off_.st ? &o[i * off_.rb] : nullptr, out + (size_t)i * rb);
  });
}

void StoredForm::row(int64_t r, uint16_t* out) const {
  if (r < 0 || r >= N) FAIL("%s: row %lld of %lld", code_.t.name.c_str(), (long long)r, (long long)N);
  if (G_) return rows16(r, 1, out);
  auto at = [&](const Part& p) { return p.st ? p.st->data(p.t) + (size_t)r * p.rb : nullptr; };
  row16(at(code_), at(scale_), at(off_), out);
}

// bytes [off, off + n) of rows of rb bytes, by whole rows
template <class F>
static void by_rows(size_t rb, size_t off, size_t n, uint8_t* dst, F&& rows) {
  const int64_t a = (int64_t)(off / rb), b = (int64_t)((off + n + rb - 1) / rb);
  if (off % rb == 0 && n % rb == 0) return rows(a, b - a, dst);
  std::vector<uint8_t> t((size_t)(b - a) * rb);
  rows(a, b - a, t.data());
  memcpy(dst, t.data() + (off - (size_t)a * rb), n);
}

TInfo StoredForm::put16(SafeTensors& to, const std::string& name) const {
  TInfo t;
  t.name = name;
  t.gg = gguf::BF16;  // (dt OTHER: none of the readers that take a tensor's bytes from its file)
  t.shape = {N, K};
  t.nbytes = (size_t)(N * K) * 2;
  to.make(t, [f = self_.lock(), rb = (size_t)K * 2](size_t off, size_t n, uint8_t* dst) {
    by_rows(rb, off, n, dst, [&](int64_t r0, int64_t m, uint8_t* d) { f->rows16(r0, m, (uint16_t*)d); });
  });
  return to.info(name);
}

TInfo StoredForm::put_blocks(SafeTensors& to, const std::string& name) const {
  TInfo t;
  t.name = name;
  t.gg = blocks();
  if (t.gg < 0 || K % gguf::info(t.gg).blck) FAIL("%s: no blocks for rows of %lld", name.c_str(), (long long)K);
  const size_t rb = gguf::row_bytes(t.gg, K);
  t.shape = {N, K};
  t.nbytes = (size_t)N * rb;
  to.make(t, [f = self_.lock(), rb](size_t off, size_t n, uint8_t* dst) {
    by_rows(rb, off, n, dst, [&](int64_t r0, int64_t m, uint8_t* d) { f->rows_blocks(r0, m, d); });
  });
  return to.info(name);
}

void stored_forms(SafeTensors& st, bool blocks) {
  if (st.is_gguf()) return;
  std::vector<std::string> names;
  for (auto& [n, t] : st.all())
    if (ends(n, ".weight_packed")) names.push_back(n.substr(0, n.size() - 7));
    else if (ends(n, ".weight") && t.shape.size() == 2 && (t.dt == DT::I8 || t.dt == DT::U8 || t.dt == DT::F8E4M3)) names.push_back(n);
  bool any = false;
  for (const std::string& n : names) {
    const auto f = StoredForm::of(n, [&](const std::string& x, const SafeTensors** in) { *in = &st; return st.find(x); });
    if (!f) continue;
    if (!blocks || f->blocks() < 0 || f->K % gguf::info(f->blocks()).blck) {
      f->put16(st, n);
      if (blocks) any = true;
      continue;
    }
    // (what it is made of is no tensor of the file any more: the bytes of a block are counted by the names there are; the matrix's own scale goes by ggml's name for it)
    const std::string x = n.substr(0, n.size() - 7);
    for (const std::string& p : f->parts()) st.drop(n + p);
    if (f->kind == StoredForm::NvFp4) st.make(x + ".scale", {1}, [g = f->gain] { return std::vector<float>{g}; });
    f->put_blocks(st, n);
    any = true;
  }
  if (any) st.as_gguf();
}

void nf4_forms(SafeTensors& st) {
  if (st.is_gguf()) return;
  static const std::string end = ".weight.quant_state.bitsandbytes__nf4";
  std::vector<std::string> names;
  for (auto& [n, t] : st.all())
    if (ends(n, end.c_str())) names.push_back(n.substr(0, n.size() - end.size()));
  for (const std::string& x : names) {
    const auto [N, K] = linear_nk(st, x);
    const TInfo scales = st.info(x + ".weight.absmax");
    if (K % 64 || K > kern::bq::kMaxK || scales.numel() != (int64_t)N * (K / 64)) continue;  // (blocks of another size; rows longer than the kernels take: Ideogram's text projection)
    std::shared_ptr<const std::vector<float>> nested;
    if (st.has(x + ".weight.nested_absmax")) nested = std::make_shared<const std::vector<float>>(nf4_absmax(st, x));
    TInfo t;
    t.name = x + ".weight";
    t.gg = gguf::NF4;
    t.shape = {N, K};
    const size_t rb = (size_t)K / 64 * 36;
    t.nbytes = (size_t)N * rb;
    st.make_form(t, [&st, codes = st.info(t.name), scales, nested, rb, B = (int64_t)K / 64](size_t off, size_t n, uint8_t* dst) {
      by_rows(rb, off, n, dst, [&](int64_t r0, int64_t m, uint8_t* d) {
        std::vector<uint8_t> c((size_t)(m * B) * 32);
        std::vector<float> a((size_t)(m * B));
        auto read = [&](const TInfo& t, size_t at, void* to, size_t n) { if (n) Uploader::get().read_file(to, st.file(t), st.file_offset(t) + at, n); };
        read(codes, (size_t)(r0 * B) * 32, c.data(), c.size());
        if (nested) std::copy_n(nested->begin() + r0 * B, a.size(), a.begin());
        else read(scales, (size_t)(r0 * B) * 4, a.data(), a.size() * 4);
        parallel_for(m, 0, [&](int64_t r) {
          for (int64_t b = r * B; b < (r + 1) * B; b++) memcpy(d + b * 36, &a[b], 4), memcpy(d + b * 36 + 4, &c[b * 32], 32);
        });
      });
    });
  }
}

}  // namespace korat
