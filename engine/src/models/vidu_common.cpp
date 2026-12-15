// Vidu S3 RoPE tables, see vidu_common.h.
#include "models/vidu_common.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace korat::vidu {

// the official FP32 operation order (rope.py: 1 / width is a double constant rounded to fp32)
float rope_freq(RopeMode m, int i, int width) {
  const float inv = (float)(1.0 / width);
  if (m == RopeMode::Exp2) return std::exp2((-16.0f * (float)i) * inv);
  if (m == RopeMode::Pow) return 1.0f / std::pow(256.0f, (2.0f * (float)i) * inv);
  return std::exp(((-2.0f * (float)i) * inv) * (float)std::log(256.0));
}

Rope video_rope(RopeMode m, const std::vector<std::array<int, 3>>& grids, int start, bool pinned, int hd) {
  const int half = hd / 2, w0 = hd / 4, w1 = 3 * hd / 8;
  int rows = 0;
  for (auto& g : grids) rows += g[0] * g[1] * g[2];
  std::vector<float> cs((size_t)std::max(rows, 1) * half), sn(cs.size());
  std::vector<float> fr(half);
  std::vector<int> ax(half);
  for (int p = 0; p < half; p++) {
    if (p < w0 / 2) { ax[p] = 0; fr[p] = rope_freq(m, p, w0); }
    else if (p < (w0 + w1) / 2) { ax[p] = 1; fr[p] = rope_freq(m, p - w0 / 2, w1); }
    else { ax[p] = 2; fr[p] = rope_freq(m, p - (w0 + w1) / 2, w1); }
  }
  int r = 0, fs = start;
  for (auto& g : grids) {
    for (int f = 0; f < g[0]; f++)
      for (int y = 0; y < g[1]; y++)
        for (int x = 0; x < g[2]; x++, r++) {
          const int pos[3] = {pinned ? 0 : fs + f, y, x};
          for (int p = 0; p < half; p++) {
            const float a = (float)pos[ax[p]] * fr[p];
            cs[(size_t)r * half + p] = (float)std::cos((double)a);
            sn[(size_t)r * half + p] = (float)std::sin((double)a);
          }
        }
    fs += g[0];
  }
  Rope R;
  R.rows = rows;
  R.half = half;
  R.cos = upload(cs);
  R.sin = upload(sn);
  return R;
}

Rope temporal_rope(RopeMode m, int start, int len, int width, double interp) {
  const int half = width / 2;
  const float inv_t = (float)(1.0 / interp);
  std::vector<float> cs((size_t)std::max(len, 1) * half), sn(cs.size());
  for (int r = 0; r < len; r++) {
    const float pos = (float)(r + start) * inv_t;
    for (int p = 0; p < half; p++) {
      const float a = pos * rope_freq(m, p, width);
      cs[(size_t)r * half + p] = (float)std::cos((double)a);
      sn[(size_t)r * half + p] = (float)std::sin((double)a);
    }
  }
  Rope R;
  R.rows = len;
  R.half = half;
  R.cos = upload(cs);
  R.sin = upload(sn);
  return R;
}

DBuf seg_rope(RopeMode m, int p, int hd) {
  std::vector<bf16_t> t(hd);
  for (int i = 0; i < hd / 2; i++) {
    const float a = (float)p * rope_freq(m, i, hd);
    t[i] = f2bf((float)std::cos((double)a));
    t[hd / 2 + i] = f2bf((float)std::sin((double)a));
  }
  return upload(t);
}

I8Lin load_i8lin(const SafeTensors& st, const std::string& name, const WConv& conv) {
  I8Lin L;
  const TInfo& w = st.info(name + ".weight");
  if (w.shape.size() != 2) FAIL("%s.weight is not 2D", name.c_str());
  L.N = (int)w.shape[0];
  L.K = (int)w.shape[1];
  if (w.dt == DT::I8) {
    const TInfo& s = st.info(name + ".weight_scale");
    if (s.dt != DT::F32 || s.shape.size() != 2 || s.shape[0] != L.N || L.K % s.shape[1])
      FAIL("%s: unexpected int8 weight_scale", name.c_str());
    L.G = L.K / (int)s.shape[1];
    L.w = st.upload_raw(name + ".weight");
    DBuf sc = st.upload_raw(name + ".weight_scale");
    L.swt = DBuf((size_t)L.N * (L.K / L.G) * 4, false);
    kern::vidu::transpose_f32(sc.as<float>(), L.N, L.K / L.G, L.swt.as<float>(), st_main());
    sync();
    return L;
  }
  L.lin = load_linear(st, name, conv, false);
  return L;
}

void i8lin(const I8Lin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo, WT act, LinScratch& sc) {
  if (M <= 0) return;
  if (!L.G) {
    kern::GemmOut o;
    o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
    linear_any(L.lin, x, ldx, M, o, act);
    return;
  }
  if (act == WT::I8) {
    const size_t qb = (size_t)M * L.K, sb = (size_t)M * (L.K / L.G) * 4;
    if (sc.q.size() < qb) sc.q = DBuf(qb);
    if (sc.s.size() < sb) sc.s = DBuf(sb);
    kern::vidu::quant_g(x, ldx, M, L.K, L.G, sc.q.as<int8_t>(), L.K, sc.s.as<float>(), st_main());
    kern::vidu::gemm_i8g(sc.q.as<int8_t>(), L.K, sc.s.as<float>(), L.wq(), L.K, L.swt.as<float>(), M, L.N, L.K, L.G, out,
                         ldo, st_main());
    return;
  }
  // A bf16: the int8 rows dequantised to bf16 (q * scale) for a bf16 GEMM
  const size_t wb = (size_t)L.N * L.K * 2;
  if (sc.w.size() < wb) sc.w = DBuf(wb);
  kern::vidu::dequant_i8g(L.wq(), L.K, L.swt.as<float>(), L.N, L.K, L.G, sc.w.as<bf16_t>(), L.K, st_main());
  kern::GemmA g{x, ldx, kern::DT::BF16, nullptr, sc.w.get(), L.K, kern::DT::BF16, nullptr, M, L.N, L.K};
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
  rt::gemm(g, o, st_main());
}

size_t make_room(datapath::Offload& out, const std::vector<std::vector<KvRows>*>& chunks, size_t need) {
  static const int mode = [] {
    const char* e = getenv("KORAT_VIDU_KV");
    return !e ? 0 : !strcmp(e, "host") ? 1 : !strcmp(e, "gpu") ? 2 : 0;
  }();
  if (mode == 2) return 0;
  std::vector<std::vector<datapath::HostBacked>> groups;  // a chunk moves whole
  for (auto* c : chunks) {
    groups.emplace_back();
    for (auto& r : *c) {
      groups.back().push_back({&r.k, &r.hk});
      groups.back().push_back({&r.v, &r.hv});
    }
  }
  const size_t moved = out.offload(groups, need, mode == 1);
  if (moved) LOGI("Vidu: %.2f GiB of cached K / V moved out of VRAM", moved / 1073741824.0);
  return moved;
}

}  // namespace korat::vidu
