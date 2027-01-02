// NemoChonk's routed experts as Mistral stores them: MXFP4, w1 and w2 of an expert each as codes (two a byte, the first in the low half) and as exponents (a byte per 32 of a row), the
// four tensors one behind the other: one read of 3.3 MB an expert. They stay so, in the order the products read (arch/blockq.h Fmt::M4), in VRAM and RAM as large as in the file; any other
// format of --experts is made from their values.
#include <cmath>
#include <cstring>
#include "arch/chonk.h"
#include "core/common.h"
#include "llm/model.h"
#include "llm/moe.h"
#include "runtime/datapath/shape.h"
#include "runtime/datapath/uploader.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::llm {
namespace bq = kern::bq;

namespace {
struct MxTensors { const SafeTensors* f; const TInfo* t[4]; };  // codes and exponents of up, of down
std::string mx_name(int l, int e, int i) { return strf("layers.%d.mlp.experts.%d.%s_proj.weight%s", l, e, i < 2 ? "up" : "down", i & 1 ? "_scale" : ""); }
MxTensors mx_tensors(const Source& s, int l, int e, int I, int H) {
  MxTensors m{};
  const int64_t rows[4] = {I, I, H, H}, cols[4] = {H / 2, H / 32, I / 2, I / 32};
  for (int i = 0; i < 4; i++) {
    const std::string n = mx_name(l, e, i);
    if (!s.has(n)) FAIL("%s missing: experts of another form than packed MXFP4 are not read", n.c_str());
    const SafeTensors& f = s.file(n);
    const TInfo& t = f.info(s.full(n));
    if (t.dt != DT::U8 || t.shape != std::vector<int64_t>{rows[i], cols[i]}) FAIL("%s: not packed MXFP4 of %lld x %lld", n.c_str(), (long long)rows[i], (long long)cols[i] * (i & 1 ? 32 : 2));
    if (i && &f != m.f) FAIL("%s: an expert in two files", n.c_str());
    m.f = &f;
    m.t[i] = &t;
  }
  return m;
}
// an expert's bytes, the four tensors one behind the other
void mx_read(const MxTensors& m, uint8_t* dst) {
  size_t off[4], all = 0;
  bool one = true;
  for (int i = 0; i < 4; i++) {
    off[i] = m.f->file_offset(*m.t[i]);
    one &= !i || off[i] == off[i - 1] + m.t[i - 1]->nbytes;
    all += m.t[i]->nbytes;
  }
  auto get = [&](size_t at, size_t n) {
    RowDst d;
    d.base = dst;
    d.device = false;
    d.pitch = n;
    Uploader::get().read_rows(m.f->file(*m.t[0]), at, 1, n, d);
    dst += n;
  };
  if (one) return get(off[0], all);
  for (int i = 0; i < 4; i++) get(off[i], m.t[i]->nbytes);
}
}  // namespace

void Moe::square_rows(const float* x, int64_t ldx, int M, bf16_t* out, int pass) const {
  if (cap_ > 0.f) {
    kern::Cap2A c;
    c.x = x; c.ldx = ldx; c.M = M; c.N = I_; c.cap = cap_; c.out = out; c.ldo = I_;
    if (!pass || !rt::seg_cap2_rows(c, pass)) kern::cap2_rows(c, st_main());
    return;
  }
  kern::Relu2A r;
  r.x = x; r.ldx = ldx; r.M = M; r.N = I_; r.out = out; r.ldo = I_;
  if (!pass || !rt::seg_relu2_rows(r, pass)) kern::relu2_rows(r, st_main());
}

bool Moe::mx_plan(const Source& s, const LoadOpts& o) {
  for (int l = 0; l < c_.layers; l++)
    for (int e = 0; e < E_; e++) mx_tensors(s, file_layer(l), e, I_, H_);  // (all there, of that shape)
  if (!o.experts.file) return false;
  if (H_ % 64 || I_ % 64) FAIL("experts of %d x %d in MXFP4 unsupported", I_, H_);
  bfmt_.assign(c_.layers, {bq::Fmt::M4, bq::Fmt::M4, bq::Fmt::M4});
  const size_t dn = blocks_parts(0).back().at, size = align_up(dn + (size_t)bq::bytes(bq::Fmt::M4, H_, I_), 4096);
  bdn_.assign(c_.layers, dn);
  bblob_ = {size};
  bcls_.assign(c_.layers, 0);
  blob_ = size;
  bbits_ = o.experts.a && kern::dt_bits(*o.experts.a) == 8 ? 8 : 16;
  bmap_ = upload(row_map(), false);
  at_ = kern::DT::BF16;
  gs_ = rot_gu_ = rot_dn_ = 0;
  blk_ = mx_ = true;
  if (bbits_ == 16 && pass_plan(kern::DT::MXF4)) {  // (moe_pass.cpp)
    blob_ = align_up((size_t)pk_.bytes, 4096);
    bdn_.assign(c_.layers, (size_t)pk_.dn);
    bblob_ = {blob_};
  }
  return true;
}

void Moe::mx_source(const Source& s, datapath::ExpertCache::Opts& co) const {
  co.layers = c_.layers;
  co.slot = blob_;
  co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
  co.convert = [](const uint16_t*, uint8_t*, hipStream_t) { FAIL("moe: experts in MXFP4 have no bf16 rows"); };
  co.src_size = std::max(blob_, (size_t)2 * I_ * H_ * 17 / 32);  // (never less than a slot: RAM then keeps the tiles, and no hit packs them again)
  const Source* sp = &s;
  std::vector<int> at;
  for (int l = 0; l < c_.layers; l++) at.push_back(file_layer(l));
  co.ckpt = [sp, at, I = I_, H = H_](int l, int e, uint8_t* dst) { mx_read(mx_tensors(*sp, at[l], e, I, H), dst); };
  co.pieces = [sp, at, I = I_, H = H_](int l, int e, std::vector<datapath::ExpertCache::Opts::Piece>& v) {
    const MxTensors m = mx_tensors(*sp, at[l], e, I, H);
    size_t to = 0;
    for (int i = 0; i < 4; i++) {
      const size_t off = m.f->file_offset(*m.t[i]), n = m.t[i]->nbytes;
      if (!v.empty() && v.back().off + v.back().n == off) v.back().n += n;  // (as published: one piece)
      else v.push_back({m.f->file(*m.t[i]), off, n, to});
      to += n;
    }
    return true;
  };
  co.convert_src = [this](int, const uint8_t* src, uint8_t* slot, hipStream_t st) {
    const size_t half = (size_t)I_ * H_ / 2, each = half + (size_t)I_ * H_ / 32;
    if (pass_) return pass_expert((const bf16_t*)src, slot, st);
    for (int p = 0; p < 2; p++) {
      bq::PackA a;
      a.f = bq::Fmt::M4; a.N = p ? H_ : I_; a.K = p ? I_ : H_; a.src = src + p * each; a.rb = a.K / 2; a.exps = a.src + half; a.out = slot + (p ? bdn_[0] : 0);
      bq::pack(a, st);
    }
    static const bool check = getenv("KORAT_BQ_CHECK") != nullptr;  // (as blocks_source: the tiles' values against the file's)
    if (!check) return;
    HIP_CHECK(hipStreamSynchronize(st));
    std::vector<uint8_t> h(blob_), raw(2 * each);
    HIP_CHECK(hipMemcpy(h.data(), slot, h.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(raw.data(), src, raw.size(), hipMemcpyDeviceToHost));
    static const float T[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    long bad = 0;
    std::vector<float> v(std::max(I_, H_));
    for (int p = 0; p < 2; p++) {
      const int N = p ? H_ : I_, K = p ? I_ : H_;
      const uint8_t *c = raw.data() + p * each, *x = c + half;
      for (int n = 0; n < N; n++) {
        bq::row_values(h.data() + (p ? bdn_[0] : 0), bq::Fmt::M4, K, n, v.data());
        for (int k = 0; k < K; k++) bad += v[k] != std::ldexp(T[c[((size_t)n * K + k) / 2] >> (4 * (k & 1)) & 15], (int)x[(size_t)n * (K / 32) + k / 32] - 127);
      }
    }
    LOGI("an expert: %ld values differ from the file's", bad);
  };
}

std::function<void(int, int, uint8_t*)> Moe::mx_reader(const Source& s) const {
  const Source* sp = &s;
  std::vector<int> at;
  for (int l = 0; l < c_.layers; l++) at.push_back(file_layer(l));
  return [sp, at, I = I_, H = H_, wl = wt_ == kern::DT::BF16 ? wl_ : kern::Layout::Rows](int l, int e, uint8_t* dst) {
    static const float T[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    const size_t half = (size_t)I * H / 2, each = half + (size_t)I * H / 32;
    std::vector<uint8_t> raw(2 * each);
    mx_read(mx_tensors(*sp, at[l], e, I, H), raw.data());
    std::vector<uint16_t> v(std::max(I, H));
    for (int p = 0; p < 2; p++) {
      const int N = p ? H : I, K = p ? I : H;
      const uint8_t *c = raw.data() + p * each, *x = c + half;
      uint8_t* const base = dst + (p ? (size_t)I * H * 2 : 0);
      for (int n = 0; n < N; n++) {
        for (int g = 0; g < K / 32; g++) {
          uint16_t w[16];
          const int ex = x[(size_t)n * (K / 32) + g] - 127;
          for (int i = 0; i < 16; i++) w[i] = f2bf(std::ldexp(T[i], ex));
          const uint8_t* q = c + ((size_t)n * K + g * 32) / 2;
          for (int k = 0; k < 32; k++) v[g * 32 + k] = w[q[k >> 1] >> (4 * (k & 1)) & 15];
        }
        uint8_t* d = base + kern::lay_row(wl, n, (int64_t)K * 2);
        for (int i = 0; i < K / 8; i++) memcpy(d + kern::lay_col(wl, i), v.data() + i * 8, 16);
      }
    }
  };
}

}  // namespace korat::llm
