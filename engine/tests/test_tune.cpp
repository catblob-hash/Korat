// GPU branches of the launch plans (runtime/sched/gemm.cpp, common.cpp) vs the launch choices the engine made before:
// the pre-split logic of arch/gemm.hip / arch/llm.hip for the RX 9070 XT, and the former table-driven derivation
// (device/spec.cpp card table + derive()) for every other RDNA4 card. Both are copied here verbatim; every decision
// must be identical.
// No GPU needed.
//   test_tune            check + table of the derived choices
#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "device/gpu.h"
#include "runtime/sched/gemm.h"

namespace {

// ---- the former card table (published figures; test input only) ----
constexpr size_t MiB = (size_t)1 << 20, GiB = (size_t)1 << 30;
struct Card {
  const char* name;
  const char* gfx;
  int wgps;
  size_t l2, vram;
  bool measured;  // the former table's flag
  size_t mall;    // Infinity Cache (AMD's ROCm GPU specification table)
};
const Card kCards[] = {
    {"Radeon RX 9070 XT", "gfx1201", 32, 8 * MiB, 16 * GiB, true, 64 * MiB},
    {"Radeon RX 9070", "gfx1201", 28, 8 * MiB, 16 * GiB, false, 64 * MiB},
    {"Radeon RX 9070 GRE", "gfx1201", 24, 6 * MiB, 12 * GiB, false, 48 * MiB},
    {"Radeon AI PRO R9700", "gfx1201", 32, 8 * MiB, 32 * GiB, false, 64 * MiB},
    {"Radeon AI PRO R9600D", "gfx1201", 24, 8 * MiB, 32 * GiB, false, 48 * MiB},
    {"Radeon RX 9060 XT 16GB", "gfx1200", 16, 4 * MiB, 16 * GiB, false, 32 * MiB},
    {"Radeon RX 9060 XT 8GB", "gfx1200", 16, 4 * MiB, 8 * GiB, false, 32 * MiB},
    {"Radeon RX 9060", "gfx1200", 14, 4 * MiB, 8 * GiB, false, 32 * MiB},
};

// ---- the former Tune + derive() (device/tune.cpp before the branches) ----
struct OldTune {
  int gemm_group = 8, gemm_big_m = 1024, gemm_big_n = 2048;
  bool gemm_sb = true;
  int64_t gemm_sb_row16 = 6144, gemm_sb_row8 = 8448;
  int fill_wg = 4096, fill_wg_big = 8192;
};
OldTune old_derive(const Card& s) {
  OldTune t;
  if (s.measured || s.wgps <= 0) return t;
  // gemm_big_m: the former table scaled it with the WGP count (896 / 768 / 512); 1024 on every RDNA4 part since
  // 2026-12-12 (measured under WGP emulation, runtime/sched/gemm.cpp gemm_big)
  t.gemm_sb = 1536 >= 6 * 240 && 131072 >= 131072;  // the table's RDNA4 VGPR file and LDS
  if (s.l2 > 0) {
    const double l2_ratio = std::min(1.0, (double)s.l2 / s.wgps / (256.0 * 1024));
    t.gemm_sb_row16 = (int64_t)(t.gemm_sb_row16 * l2_ratio) / 256 * 256;
    t.gemm_sb_row8 = (int64_t)(t.gemm_sb_row8 * l2_ratio) / 256 * 256;
  }
  t.fill_wg = 128 * s.wgps;
  t.fill_wg_big = 256 * s.wgps;
  return t;
}

// ---- pre-split logic (arch/gemm.hip launch(), use_sb(), launch_post(), conv_gemm()), parameterised by OldTune
// (with the 9070 XT's values it is the literal pre-split code) ----
bool old_use_sb(const OldTune& t, int K, int xbits) {
  if (!t.gemm_sb) return false;
  const int64_t kxb = (int64_t)K * xbits / 8;
  return kxb <= t.gemm_sb_row16 || (xbits <= 8 && kxb <= t.gemm_sb_row8);
}
bool old_big(const OldTune& t, int M, int N) { return M >= t.gemm_big_m && N >= t.gemm_big_n; }
int old_cfg(const OldTune& t, int M, int N, int K, int xbits, bool bf16_i8, bool epi1, bool act1) {
  const bool wide = !(epi1 && xbits == 4);
  const bool tall = bf16_i8 && !(epi1 && act1);
  int cfg;
  if (M <= 16) cfg = 4;
  else if (M <= 128 || N <= 128) cfg = 3;
  else if (K <= 256) cfg = 0;
  else if (old_big(t, M, N)) cfg = tall ? 2 : (wide ? 1 : 0);
  else cfg = 0;
  return cfg;
}
int old_conv(const OldTune& t, int Cout, bool resid, int taps, int stride) {
  if (Cout <= 16 && !resid) return 6;
  if (Cout <= 32 && !resid) return 5;
  if (Cout <= 128 && (taps == 1 || stride == 2)) return 7;
  const bool wide = (Cout + 255) / 256 * 256 <= (Cout + 127) / 128 * 128;
  return wide ? (t.gemm_sb ? 2 : 1) : (t.gemm_sb ? 4 : 3);
}

}  // namespace

int main() {
  using namespace korat::device;
  using namespace korat::sched;
  if (getenv("KORAT_GEMM_SB")) { fprintf(stderr, "unset KORAT_GEMM_SB\n"); return 2; }
  std::vector<int> dims;
  for (int v = 1; v <= 70000; v = v < 64 ? v + 1 : v + (v / 16 > 0 ? v / 16 : 1)) dims.push_back(v);
  for (int v : {16, 17, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 6144, 6145, 8448,
                8449, 12288, 16384, 16896, 16897, 24576, 33792})
    dims.push_back(v);
  int64_t total = 0, bad_total = 0;
  printf("%-24s %-8s %5s %6s %3s %6s %6s %6s %6s %-9s %s\n", "card", "gfx", "WGPs", "big_m", "sb", "row16", "row8",
         "fill", "fill2", "branch", "decisions (mismatches)");
  for (const Card& c : kCards) {
    Gpu g;
    g.gfx = c.gfx;
    g.wgps = c.wgps;
    g.l2 = c.l2;
    g.vram = c.vram;
    select(g);
    const OldTune t = old_derive(c);
    int64_t n = 0, bad = 0;
    auto fail = [&](const char* what, int a, int b, int cc, int d) {
      if (bad++ < 20) fprintf(stderr, "MISMATCH %s %s %d %d %d %d\n", c.name, what, a, b, cc, d);
    };
    n++;
    if (korat::device::mall() != c.mall) fail("mall", (int)(korat::device::mall() >> 20), (int)(c.mall >> 20), 0, 0);
    n++;
    if (gemm_group() != t.gemm_group) fail("group", gemm_group(), 0, 0, 0);
    n += 2;
    if (fill_workgroups(false) != t.fill_wg || fill_workgroups(true) != t.fill_wg_big)
      fail("fill", fill_workgroups(false), fill_workgroups(true), 0, 0);
    // the full M x N x K sweep for the measured card, every fourth M / N for the others
    const int stride = c.measured ? 1 : 4;
    for (size_t mi = 0; mi < dims.size(); mi += stride)
      for (size_t ni = 0; ni < dims.size(); ni += stride) {
        const int M = dims[mi], N = dims[ni];
        n++;
        if (gemm_big(M, N) != old_big(t, M, N)) fail("big", M, N, 0, 0);
        for (int K : {16, 64, 128, 256, 257, 512, 1024, 2048, 3072, 3584, 4096, 5120, 6144, 6145, 8192, 8448, 8449,
                      12288, 16384, 16896, 16897, 18432, 24576})
          for (int xb : {16, 8, 4})
            for (int f = 0; f < 8; f++) {
              const bool bf16_i8 = (f & 1) && xb == 16, epi1 = f & 2, act1 = (f & 4) && epi1;
              GemmShape s;
              s.M = M; s.N = N; s.K = K; s.x_bits = xb; s.bf16_x_i8_w = bf16_i8; s.glu = epi1; s.glu_situ = act1;
              const GemmPlan p = gemm_plan(s);
              n++;
              if (p.cfg != old_cfg(t, M, N, K, xb, bf16_i8, epi1, act1)) fail("cfg", M, N, K, xb * 10 + f);
              if (p.sb != old_use_sb(t, K, xb)) fail("sb", M, N, K, xb);
            }
      }
    for (int K = 1; K <= 70000; K++)
      for (int xb : {16, 8, 4}) {
        n++;
        if (gemm_use_sb((int64_t)K * xb / 8, xb) != old_use_sb(t, K, xb)) fail("use_sb", K, xb, 0, 0);
      }
    for (int Cout = 16; Cout <= 4096; Cout += 16)
      for (int r = 0; r < 2; r++)
        for (int taps : {1, 9})
          for (int st : {1, 2}) {
            n++;
            if (conv_plan(Cout, r, taps, st) != old_conv(t, Cout, r, taps, st)) fail("conv", Cout, r, taps, st);
          }
    // the choices as the branches make them (big_m: first M with a big tile at N = 2048; rows: largest sb row)
    int big_m = 0;
    for (int M = 1; M <= 1 << 16 && !big_m; M++)
      if (gemm_big(M, 2048)) big_m = M;
    int64_t row16 = 0, row8 = 0;
    for (int64_t k = 1; k <= 1 << 16; k++) {
      if (gemm_use_sb(k, 16)) row16 = k;
      if (gemm_use_sb(k, 8)) row8 = k;
    }
    printf("%-24s %-8s %5d %6d %3d %6" PRId64 " %6" PRId64 " %6d %6d %-9s %" PRId64 " (%" PRId64 ")\n", c.name, c.gfx, c.wgps, big_m, (int)rdna4(),
           row16, row8, fill_workgroups(false), fill_workgroups(true), tuned_here() ? "measured" : "derived", n, bad);
    total += n;
    bad_total += bad;
  }
  printf("%" PRId64 " decisions checked against the former launch logic, %" PRId64 " mismatches\n", total, bad_total);
  return bad_total ? 1 : 0;
}
