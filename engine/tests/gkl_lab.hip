// gkl_lab: k_gemm with the hand-scheduled K loop (AS 1 = bunched memory ops, 2 = spread between WMMAs) against the
// compiled loop (AS 0): byte-exactness of the outputs and timing. Builds the kernel template alone (GEMM_KERNELS_ONLY).
//   gkl_lab check            every type / tile / buffer mode on ragged shapes and K tile counts 2..9
//   gkl_lab time [rounds]    DiT shapes (Krea 2, ImageSR), best of rounds, @obs windows per kernel
// build: hipcc -O3 -std=gnu++20 --offload-arch=gfx1201 -ffast-math -fno-finite-math-only -munsafe-fp-atomics -Isrc
//        tests/gkl_lab.hip -o gkl_lab
#define GEMM_KERNELS_ONLY
#include "arch/gemm.hip"
#include <hip/hip_runtime.h>
#include <cstring>
#include <random>
#include <string>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using kern::DT;

struct Prob {
  const void* x; int64_t ldxb; const void* w; int64_t ldwb; int M, N, K;
  const float *sx, *sw;
  void* out; int mode;  // OutMode StoreF32 (1) / StoreBF16 (0)
};
typedef void (*Fn)(const Prob&, hipStream_t);

template <DT C, int CFG, bool SB, int AS>
void launch(const Prob& p, hipStream_t st) {
  constexpr int BM = CFG == 2 ? 256 : 128, BN = CFG == 1 ? 256 : 128, WM = CFG == 2 ? 4 : 2, WN = CFG == 2 ? 2 : 4;
  const int ntm = (p.M + BM - 1) / BM, ntn = (p.N + BN - 1) / BN;
  kern::EpiArgs e{};
  e.out = p.out; e.ldo = p.N; e.mode = p.mode; e.sx = p.sx; e.sw = p.sw; e.M = p.M; e.N = p.N;
  hipLaunchKernelGGL((kern::k_gemm<C, C, BM, BN, WM, WN, 0, false, SB, false, false, false, AS>), dim3(ntm * ntn), dim3(256), 0, st,
                     (const uint8_t*)p.x, p.ldxb, (const uint8_t*)p.w, p.ldwb, (const uint8_t*)nullptr, int64_t(0), p.M, p.N, p.K, e, 8,
                     kern::QKVEpi{}, (const kern::GemmProb*)nullptr, 0, kern::ConvGeo{});
}

constexpr int NA = 5;  // AS 0 (compiled), 1..4 = gen_gemm_kloop.py OPTS base / deep / prio / wprog
static const char* AN[NA] = {"compiled", "base", "deep", "prio", "wprog"};
struct Var { DT t; int cfg; bool sb; Fn f[NA]; };
#define V3(T, CFG, SB) {DT::T, CFG, SB, {launch<DT::T, CFG, SB, 0>, launch<DT::T, CFG, SB, 1>, launch<DT::T, CFG, SB, 2>, launch<DT::T, CFG, SB, 3>, launch<DT::T, CFG, SB, 4>}}
#define VT(T) V3(T, 0, false), V3(T, 0, true), V3(T, 1, false), V3(T, 1, true), V3(T, 2, false)
static const Var VARS[] = {VT(I8), VT(BF16)
#ifdef GKL_ALL
                           , VT(FP8), VT(F16), VT(I4)
#endif
};
static const char* TN[] = {"bf16", "f16", "i8", "fp8", "i4"};

static std::mt19937 rng(7);
static void fill(std::vector<uint8_t>& v, DT t) {
  if (t == DT::BF16 || t == DT::F16) {
    for (size_t i = 0; i + 1 < v.size(); i += 2) {
      const float f = (int)(rng() % 2001 - 1000) / 1000.f;
      uint32_t u; memcpy(&u, &f, 4);
      uint16_t h;
      if (t == DT::BF16) h = (uint16_t)(u >> 16);
      else { _Float16 x = (_Float16)f; memcpy(&h, &x, 2); }
      memcpy(&v[i], &h, 2);
    }
  } else if (t == DT::FP8) {
    for (auto& b : v) { b = rng() & 0xff; if ((b & 0x7f) == 0x7f) b = 0x40; }
  } else {
    for (auto& b : v) b = rng() & 0xff;
  }
}
template <class T> T* dup(const std::vector<T>& v) { T* p; CK(hipMalloc(&p, v.size() * sizeof(T))); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }

struct Buf {
  void *x, *w, *out; float *sx, *sw;
  int M, N, K; int64_t ldxb;
  Buf(DT t, int M_, int N_, int K_) : M(M_), N(N_), K(K_) {
    ldxb = (int64_t)K * kern::dt_bits(t) / 8;
    std::vector<uint8_t> hx((size_t)M * ldxb), hw((size_t)N * ldxb);
    fill(hx, t); fill(hw, t);
    std::vector<float> a(M), b(N);
    for (auto& v : a) v = 0.01f + 0.001f * (rng() % 100);
    for (auto& v : b) v = 0.01f + 0.001f * (rng() % 100);
    x = dup(hx); w = dup(hw); sx = dup(a); sw = dup(b);
    CK(hipMalloc(&out, (size_t)M * N * 4));
  }
  ~Buf() { hipFree(x); hipFree(w); hipFree(sx); hipFree(sw); hipFree(out); }
  Prob prob(int mode) const { return Prob{x, ldxb, w, ldxb, M, N, K, sx, sw, out, mode}; }
};

static std::vector<uint8_t> result(const Buf& b, const Var& v, int as, int mode) {
  CK(hipMemset(b.out, 0xAB, (size_t)b.M * b.N * 4));
  v.f[as](b.prob(mode), 0);
  CK(hipDeviceSynchronize());
  std::vector<uint8_t> h((size_t)b.M * b.N * (mode == 1 ? 4 : 2));
  CK(hipMemcpy(h.data(), b.out, h.size(), hipMemcpyDeviceToHost));
  return h;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  if (mode == "check") {
    int fails = 0, n = 0;
    for (const auto& v : VARS) {
      const int bits = kern::dt_bits(v.t), epr = 64 * 8 / bits;  // K elements per 64-byte tile row
      struct S { int M, N, kt; } shapes[] = {{300, 520, 3}, {129, 264, 4}, {1, 8, 5}, {700, 1000, 6}, {256, 512, 7}, {517, 776, 2}, {128, 256, 9}, {1000, 2056, 16}};
      for (const auto& s : shapes) {
        if (s.kt < (v.sb ? 2 : 3)) continue;
        Buf b(v.t, s.M, s.N, s.kt * epr);
        for (int om : {1, 0}) {
          const auto ref = result(b, v, 0, om);
          for (int as = 1; as < NA; as++) {
            if (as == 2 && !v.sb && s.kt < 4) continue;  // deep: four K tiles in flight
            const auto got = result(b, v, as, om);
            n++;
            if (got != ref) {
              size_t i = 0;
              while (got[i] == ref[i]) i++;
              printf("FAIL %s cfg%d %s AS%d M=%d N=%d K=%d mode=%d: first diff byte %zu\n", TN[(int)v.t], v.cfg, v.sb ? "SB" : "DB", as,
                     s.M, s.N, s.kt * epr, om, i);
              fails++;
            }
          }
        }
      }
    }
    printf("gkl check: %d / %d failing\n", fails, n);
    return fails != 0;
  }
  if (mode == "time") {
    const int rounds = argc > 2 ? atoi(argv[2]) : 20;
    struct S { const char* name; int M, N, K; } shapes[] = {
        {"krea.qkvg", 4142, 15360, 6144}, {"krea.out", 4142, 6144, 6144}, {"krea.down", 4142, 6144, 16384},
        {"ksr.qkv", 4096, 7680, 2560},    {"ksr.ffin", 4096, 10240, 2560}, {"ksr.ffout", 4096, 2560, 10240}};
    const char* only = argc > 3 ? argv[3] : nullptr;
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (const auto& v : VARS) {
      if (only && strstr(only, TN[(int)v.t]) == nullptr) continue;
      for (const auto& s : shapes) {
        Buf b(v.t, s.M, s.N, s.K);
        const Prob p = b.prob(0);
        float best[NA];
        for (auto& x : best) x = 1e9f;
        for (int r = 0; r < rounds; r++)
          for (int as = 0; as < NA; as++) {
            for (int w = 0; w < 2; w++) v.f[as](p, 0);
            CK(hipEventRecord(e0, 0));
            for (int w = 0; w < 5; w++) v.f[as](p, 0);
            CK(hipEventRecord(e1, 0));
            CK(hipEventSynchronize(e1));
            float ms;
            CK(hipEventElapsedTime(&ms, e0, e1));
            best[as] = std::min(best[as], ms / 5);
          }
        const double tops = 2.0 * s.M * s.N * s.K / 1e12;
        printf("%-4s cfg%d %s %-10s  compiled %.3f ms %4.0f T/s", TN[(int)v.t], v.cfg, v.sb ? "SB" : "DB", s.name, best[0],
               tops / best[0] * 1e3);
        for (int as = 1; as < NA; as++) printf("  %s %.3fx", AN[as], best[as] / best[0]);
        printf("\n");
        fflush(stdout);
      }
    }
    return 0;
  }
  fprintf(stderr, "usage: gkl_lab check | time [rounds] [types]\n");
  return 2;
}
