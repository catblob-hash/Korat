// moe_lab: the grouped (MoE expert) GEMM of the prefill, k_gemm GR with the hand-scheduled K loop (AS 1..4 =
// gen_gemm_kloop.py OPTS) against the compiled loop (AS 0): byte-exactness and timing on the routing of the kforge
// graph harness (mt19937(1234) top-k shuffles; experts above kSkinnyMaxM rows take the grouped GEMM, as the engine).
//   moe_lab check [T]          gate / up (SwiGLU, gathered X rows) and down (fp32, scattered rows), every AS
//   moe_lab time [T] [rounds]  cold weights (NWS copies cycled), best of rounds
// build: hipcc -O3 -std=gnu++20 --offload-arch=gfx1201 -ffast-math -fno-finite-math-only -munsafe-fp-atomics -Isrc
//        tests/moe_lab.hip -o moe_lab
#define GEMM_KERNELS_ONLY
#include "arch/gemm.hip"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using kern::DT;
constexpr int NA = 8;
static const char* AN[NA] = {"compiled", "base", "deep", "prio", "wprog", "deep5", "deep6", "deep8"};
constexpr int H = 2048, I = 512, E = 256, TOPK = 8, MAXSK = 64;

template <DT W, int EPI, int AS>
void launch(const kern::GemmProb* dp, int np, int tiles, int N, int K, int64_t ldx, const kern::EpiArgs& e, hipStream_t st) {
  if constexpr (AS == 3 || AS == 4 || AS == 5) return;  // prio / wprog / deep5: not generated for the grouped tile
  else
    hipLaunchKernelGGL((kern::k_gemm<DT::BF16, W, 64, 128, 2, 4, EPI, false, false, true, false, false, AS>), dim3(tiles),
                       dim3(256), 0, st, (const uint8_t*)nullptr, ldx * 2, (const uint8_t*)nullptr, (int64_t)K * kern::dt_bits(W) / 8,
                       (const uint8_t*)nullptr, int64_t(0), 0, N, K, e, 8, kern::QKVEpi{}, dp, np, kern::ConvGeo{});
}
typedef void (*Fn)(const kern::GemmProb*, int, int, int, int, int64_t, const kern::EpiArgs&, hipStream_t);
#define FNS(W, EPI) {launch<W, EPI, 0>, launch<W, EPI, 1>, launch<W, EPI, 2>, launch<W, EPI, 3>, launch<W, EPI, 4>, launch<W, EPI, 5>, launch<W, EPI, 6>, launch<W, EPI, 7>}
static const DT WTS[3] = {DT::BF16, DT::I8, DT::FP8};
static const char* WTN[3] = {"bf16", "i8", "fp8"};
static const Fn FG[3][NA] = {FNS(DT::BF16, 1), FNS(DT::I8, 1), FNS(DT::FP8, 1)};
static const Fn FD[3][NA] = {FNS(DT::BF16, 0), FNS(DT::I8, 0), FNS(DT::FP8, 0)};

static std::mt19937 rng(7);
static uint16_t* dbf(size_t n, float sc) {
  std::vector<uint16_t> h(n);
  for (auto& v : h) {
    const float f = (int)(rng() % 2001 - 1000) / 1000.f * sc;
    uint32_t u; memcpy(&u, &f, 4);
    v = (uint16_t)(u >> 16);
  }
  uint16_t* d; CK(hipMalloc(&d, n * 2)); CK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
  return d;
}
static void* dw(DT t, size_t n) {  // weights of type t (fp8: no NaN bytes)
  if (t == DT::BF16) return dbf(n, 0.02f);
  std::vector<uint8_t> h(n);
  for (auto& b : h) { b = rng() & 0xff; if (t == DT::FP8 && (b & 0x7f) == 0x7f) b = 0x40; }
  void* d; CK(hipMalloc(&d, n)); CK(hipMemcpy(d, h.data(), n, hipMemcpyHostToDevice));
  return d;
}
static float* dsc(size_t n) {
  std::vector<float> h(n);
  for (auto& v : h) v = 0.0005f + 0.0001f * (rng() % 100);
  float* d; CK(hipMalloc(&d, n * 4)); CK(hipMemcpy(d, h.data(), n * 4, hipMemcpyHostToDevice));
  return d;
}
template <class T> T* dup(const std::vector<T>& v) { T* p; CK(hipMalloc(&p, v.size() * sizeof(T))); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }

struct Setup {
  int wi, T, nws, ng = 0, tg = 0, td = 0, np = 0;
  uint16_t *X, *hg; float* y;
  std::vector<kern::GemmProb*> dpg, dpd;  // per weight set
  Setup(int wi_, int T_, int nws_) : wi(wi_), T(T_), nws(nws_) {
    std::mt19937 r(1234);
    std::vector<std::vector<int>> pairs(E);
    for (int t = 0; t < T; t++) {
      std::vector<int> ex(E);
      for (int e = 0; e < E; e++) ex[e] = e;
      std::shuffle(ex.begin(), ex.end(), r);
      for (int j = 0; j < TOPK; j++) pairs[ex[j]].push_back(t * TOPK + j);
    }
    std::vector<int> gexp, rows, prs;
    for (int e = 0; e < E; e++)
      if ((int)pairs[e].size() > MAXSK) {
        gexp.push_back(e);
        for (int p : pairs[e]) { rows.push_back(p / TOPK); prs.push_back(p); }
      }
    ng = (int)rows.size(); np = (int)gexp.size();
    X = dbf((size_t)T * H, 1.f);
    CK(hipMalloc(&hg, (size_t)ng * I * 2));
    CK(hipMalloc(&y, (size_t)T * TOPK * H * 4));
    int* drows = dup(rows); int* dprs = dup(prs);
    for (int s = 0; s < nws; s++) {
      std::vector<kern::GemmProb> pg, pd;
      int64_t off = 0; int t1 = 0, t2 = 0;
      for (int e : gexp) {
        const int n = (int)pairs[e].size();
        const DT wt = WTS[wi];
        void* wgu = dw(wt, (size_t)2 * I * H);
        void* wdn = dw(wt, (size_t)H * I);
        const float* sgu = wt == DT::BF16 ? nullptr : dsc(2 * I);
        const float* sdn = wt == DT::BF16 ? nullptr : dsc(H);
        kern::GemmProb a{X, wgu, sgu, hg + off * I, n, t1};
        a.xrow = drows + off;
        kern::GemmProb b{hg + off * I, wdn, sdn, y, n, t2};
        b.orow = dprs + off;
        pg.push_back(a); pd.push_back(b);
        t1 += ((n + 63) / 64) * (2 * I / 128);
        t2 += ((n + 63) / 64) * (H / 128);
        off += n;
      }
      tg = t1; td = t2;
      dpg.push_back(dup(pg)); dpd.push_back(dup(pd));
    }
  }
  // gate / up then down of weight set s with K loop `as`
  void run(int s, int as, hipStream_t st, int which = 3) const {  // which: 1 gate / up, 2 down
    kern::EpiArgs eg{nullptr, I, 0, (int)kern::Glu::Silu, nullptr, nullptr, nullptr, nullptr, 0, 2 * I, nullptr, nullptr, 0, nullptr, nullptr};
    if (which & 1) FG[wi][as](dpg[s], np, tg, 2 * I, H, H, eg, st);
    kern::EpiArgs ed{nullptr, H, (int)kern::OutMode::StoreF32, 0, nullptr, nullptr, nullptr, nullptr, 0, H, nullptr, nullptr, 0, nullptr, nullptr};
    if (which & 2) FD[wi][as](dpd[s], np, td, H, I, I, ed, st);
  }
};

static uint64_t fnv(const void* d, size_t bytes) {
  std::vector<uint8_t> h(bytes);
  CK(hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost));
  uint64_t v = 1469598103934665603ull;
  for (uint8_t u : h) { v ^= u; v *= 1099511628211ull; }
  return v;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  const int T = argc > 2 ? atoi(argv[2]) : 2048;
  const char* only = argc > 4 ? argv[4] : nullptr;
  if (mode == "check") {
   int fails = 0;
   for (int wi = 0; wi < 3; wi++) {
    if (only && !strstr(only, WTN[wi])) continue;
    Setup S(wi, T, 1);
    printf("%s T %d: %d grouped experts, %d rows, tiles %d / %d\n", WTN[wi], T, S.np, S.ng, S.tg, S.td);
    uint64_t rh = 0, ry = 0;
    for (int as = 0; as < NA; as++) {
      if (as >= 3 && as <= 5) continue;
      CK(hipMemset(S.hg, 0x5A, (size_t)S.ng * I * 2));
      CK(hipMemset(S.y, 0x5A, (size_t)T * TOPK * H * 4));
      S.run(0, as, 0);
      CK(hipDeviceSynchronize());
      const uint64_t hh = fnv(S.hg, (size_t)S.ng * I * 2), hy = fnv(S.y, (size_t)T * TOPK * H * 4);
      if (as == 0) { rh = hh; ry = hy; }
      const bool ok = hh == rh && hy == ry;
      fails += !ok;
      printf("  %-8s h %016llx y %016llx %s\n", AN[as], (unsigned long long)hh, (unsigned long long)hy, ok ? "ok" : "DIFFERENT");
    }
   }
    printf("moe check: %d failing\n", fails);
    return fails != 0;
  }
  if (mode == "time") {
    const int rounds = argc > 3 ? atoi(argv[3]) : 10, nws = 6;
   for (int wi = 0; wi < 3; wi++) {
    if (only && !strstr(only, WTN[wi])) continue;
    Setup S(wi, T, nws);
    const double wsz = kern::dt_bits(WTS[wi]) / 8.0;
    printf("%s T %d: %d grouped experts, %d rows, weights %.0f MB per set\n", WTN[wi], T, S.np, S.ng, S.np * 3.0 * I * H * wsz / 1e6);
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int which : {3, 1, 2}) {
      float best[NA];
      for (auto& x : best) x = 1e9f;
      int s = 0;
      for (int r = 0; r < rounds; r++)
        for (int as = 0; as < NA; as++) {
          if (as >= 3 && as <= 5) continue;
          S.run(s++ % nws, as, 0, which);
          CK(hipEventRecord(e0, 0));
          for (int w = 0; w < 4; w++) S.run(s++ % nws, as, 0, which);
          CK(hipEventRecord(e1, 0));
          CK(hipEventSynchronize(e1));
          float ms;
          CK(hipEventElapsedTime(&ms, e0, e1));
          best[as] = std::min(best[as], ms / 4);
        }
      // DRAM bytes: weights, plus h written (gate / up) or read (down), plus y written (down); X rows mostly from L2 / MALL
      const double wb = S.np * (which == 3 ? 3.0 : which == 1 ? 2.0 : 1.0) * I * H * wsz;
      const double ob = (which & 1 ? (double)S.ng * I * 2 : 0) + (which & 2 ? (double)S.ng * I * 2 + (double)S.ng * H * 4 : 0);
      printf("%-8s compiled %.3f ms (weights %.0f GB/s, +h/y %.0f GB/s)", which == 3 ? "both" : which == 1 ? "gate_up" : "down",
             best[0], wb / best[0] / 1e6, (wb + ob) / best[0] / 1e6);
      for (int as = 1; as < NA; as++)
        if (as < 3 || as > 5) printf("  %s %.3fx", AN[as], best[as] / best[0]);
      printf("\n");
    }
   }
    return 0;
  }
  fprintf(stderr, "usage: moe_lab check [T] [-] [types] | time [T] [rounds] [types]\n");
  return 2;
}
