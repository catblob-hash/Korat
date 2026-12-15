// cvl_lab: the implicit-GEMM convolution (k_gemm CV) with the hand-scheduled K loop (AS 1, gen_gemm_kloop.py cv
// variants) against the compiled loop (AS 0): byte-exactness of the outputs and timing. Builds the kernel template
// alone (GEMM_KERNELS_ONLY).
//   cvl_lab check            every asm tile (128 x 256, 256 x 128, 192 x 96 single buffer) on ragged pixel counts,
//                            3x3 / 1x1 / stride 2 / fused 2x upsampling, Cin 32 (a tap per K tile) .. 512, bias +
//                            residual
//   cvl_lab time [rounds]    VAE decoder convs at a 1024 x 1024 output (FLUX.1, Qwen-Image), best of rounds
// build: hipcc -O3 -std=gnu++20 --offload-arch=gfx1201 -ffast-math -fno-finite-math-only -munsafe-fp-atomics -Isrc
//        tests/cvl_lab.hip -o cvl_lab
#define GEMM_KERNELS_ONLY
#include "arch/gemm.hip"
#include <hip/hip_runtime.h>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using kern::DT;

struct Conv {
  int H, W, Cin, Cout, k, stride, pad, ups;
  bool resid, bias;
  int Ho() const { return ((ups ? 2 * H : H) + 2 * pad - k) / stride + 1; }
  int Wo() const { return ((ups ? 2 * W : W) + 2 * pad - k) / stride + 1; }
};

static std::mt19937 rng(7);
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
template <class T> T* dup(const std::vector<T>& v) { T* p; CK(hipMalloc(&p, v.size() * sizeof(T))); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }

struct Buf {
  Conv c;
  uint16_t *x, *w, *r, *out;
  float* b;
  size_t nout;
  explicit Buf(const Conv& c_) : c(c_) {
    std::vector<uint16_t> hx((size_t)c.H * c.W * c.Cin), hw((size_t)c.Cout * c.k * c.k * c.Cin);
    nout = (size_t)c.Ho() * c.Wo() * c.Cout;
    std::vector<uint16_t> hr(nout);
    std::vector<float> hb(c.Cout);
    for (auto& v : hx) v = bf((int)(rng() % 2001 - 1000) / 1000.f);
    for (auto& v : hw) v = bf((int)(rng() % 2001 - 1000) / 8000.f);
    for (auto& v : hr) v = bf((int)(rng() % 2001 - 1000) / 1000.f);
    for (auto& v : hb) v = (int)(rng() % 2001 - 1000) / 1000.f;
    x = dup(hx); w = dup(hw); r = dup(hr); b = dup(hb);
    CK(hipMalloc(&out, nout * 2));
  }
  ~Buf() { hipFree(x); hipFree(w); hipFree(r); hipFree(b); hipFree(out); }
};

// as conv_gemm (arch/gemm.hip)
template <int BM, int BN, int WM, int WN, int AS>
void run(const Buf& B, hipStream_t st) {
  const Conv& c = B.c;
  const int M = c.Ho() * c.Wo(), K = c.k * c.k * c.Cin;
  const int64_t nrec = (int64_t)c.H * c.W * c.Cin * 2;
  kern::EpiArgs e{B.out, c.Cout, (int)(c.resid ? kern::OutMode::ResidBF16 : kern::OutMode::StoreBF16), 0,
                  c.bias ? B.b : nullptr, nullptr, nullptr, nullptr, M, c.Cout, nullptr, nullptr, 0,
                  c.resid ? (const bf16_t*)B.r : nullptr};
  kern::ConvGeo g{c.W, c.ups ? 2 * c.H : c.H, c.ups ? 2 * c.W : c.W, c.Wo(), c.stride, c.pad, c.pad, c.ups, c.k,
                  c.Cin / 32, (uint32_t)(c.Cin * 2), (uint32_t)nrec};
  const int ntm = (M + BM - 1) / BM, ntn = (c.Cout + BN - 1) / BN;
  hipLaunchKernelGGL((kern::k_gemm<DT::BF16, DT::BF16, BM, BN, WM, WN, 0, false, true, false, true, false, AS>),
                     dim3(ntm * ntn), dim3(WM * WN * 32), 0, st, (const uint8_t*)B.x, int64_t(0), (const uint8_t*)B.w, (int64_t)K * 2,
                     (const uint8_t*)nullptr, int64_t(0), M, c.Cout, K, e, 8, kern::QKVEpi{}, (const kern::GemmProb*)nullptr, 0, g);
}
typedef void (*Fn)(const Buf&, hipStream_t);
struct Tile { const char* name; int bn; Fn f[2]; };
static const Tile TILES[] = {{"128x256", 256, {run<128, 256, 2, 4, 0>, run<128, 256, 2, 4, 1>}},
                             {"256x128", 128, {run<256, 128, 4, 2, 0>, run<256, 128, 4, 2, 1>}},
                             {"192x96", 96, {run<192, 96, 4, 3, 0>, run<192, 96, 4, 3, 1>}}};

static std::vector<uint8_t> result(const Buf& B, Fn f) {
  CK(hipMemset(B.out, 0xAB, B.nout * 2));
  f(B, 0);
  CK(hipDeviceSynchronize());
  std::vector<uint8_t> h(B.nout * 2);
  CK(hipMemcpy(h.data(), B.out, h.size(), hipMemcpyDeviceToHost));
  return h;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  if (mode == "check") {
    int fails = 0, n = 0;
    for (const auto& t : TILES) {
      const int co = t.bn == 96 ? 192 : t.bn == 128 ? 384 : 512;  // two / three column tiles
      const int co1 = t.bn;                                       // one column tile
      const Conv cs[] = {
          {37, 53, 96, co1, 3, 1, 1, 0, false, true},  {19, 23, 192, co, 3, 1, 1, 1, true, true},
          {64, 64, 32, co1, 3, 1, 1, 0, true, false},  {31, 17, 64, co, 3, 1, 1, 1, false, false},
          {45, 29, 128, co, 3, 2, 1, 0, true, true},   {33, 41, 256, co1, 1, 1, 0, 0, false, true},
          {12, 300, 96, co1, 3, 1, 1, 1, true, true},  {16, 16, 512, co, 3, 1, 1, 0, false, true},
          {1, 7, 96, co1, 3, 1, 1, 0, false, true},    {50, 50, 160, co, 3, 2, 0, 0, true, false},
          {23, 11, 384, co, 3, 1, 1, 1, true, true},   {40, 40, 32, co, 1, 1, 0, 1, false, false},
      };
      for (const auto& c : cs) {
        if ((int64_t)c.k * c.k * c.Cin * 2 / 64 < 2) continue;  // the asm loop needs two K tiles
        Buf B(c);
        const auto ref = result(B, t.f[0]);
        const auto got = result(B, t.f[1]);
        if (getenv("CVL_DUMP")) {  // compiled-loop outputs, for byte compares across builds (cmp -s)
          const std::string fn = std::string(getenv("CVL_DUMP")) + "/" + t.name + "." + std::to_string(n) + ".bin";
          FILE* f = fopen(fn.c_str(), "wb"); fwrite(ref.data(), 1, ref.size(), f); fclose(f);
        }
        n++;
        if (got != ref) {
          size_t i = 0;
          while (got[i] == ref[i]) i++;
          printf("FAIL %s %dx%d Cin %d Cout %d k%d s%d p%d ups%d resid%d: first diff byte %zu of %zu\n", t.name, c.H, c.W,
                 c.Cin, c.Cout, c.k, c.stride, c.pad, c.ups, c.resid, i, ref.size());
          fails++;
        }
      }
    }
    printf("cvl check: %d / %d failing\n", fails, n);
    return fails != 0;
  }
  if (mode == "time") {
    const int rounds = argc > 2 ? atoi(argv[2]) : 20;
    // (name, tile, input H, W, Cin, Cout, ups): conv plan tiles (runtime/sched/gemm.cpp conv_plan)
    struct S { const char* name; int tile; Conv c; } shapes[] = {
        {"qwen.1024.c96.up1", 2, {512, 512, 96, 96, 3, 1, 1, 1, false, true}},
        {"qwen.1024.c96", 2, {1024, 1024, 96, 96, 3, 1, 1, 0, true, true}},
        {"qwen.1024.c192-96", 2, {1024, 1024, 192, 96, 3, 1, 1, 0, false, true}},
        {"qwen.512.c192.up1", 2, {256, 256, 192, 192, 3, 1, 1, 1, false, true}},
        {"qwen.512.c192", 2, {512, 512, 192, 192, 3, 1, 1, 0, true, true}},
        {"qwen.256.c384", 1, {256, 256, 384, 384, 3, 1, 1, 0, true, true}},
        {"qwen.128.c384", 1, {128, 128, 384, 384, 3, 1, 1, 0, true, true}},
        {"flux.1024.c128", 1, {1024, 1024, 128, 128, 3, 1, 1, 0, true, true}},
        {"flux.1024.c256-128", 1, {1024, 1024, 256, 128, 3, 1, 1, 0, false, true}},
        {"flux.1024.c256.up1", 0, {512, 512, 256, 256, 3, 1, 1, 1, false, true}},
        {"flux.512.c256", 0, {512, 512, 256, 256, 3, 1, 1, 0, true, true}},
        {"flux.512.c512.up1", 0, {256, 256, 512, 512, 3, 1, 1, 1, false, true}},
        {"flux.256.c512", 0, {256, 256, 512, 512, 3, 1, 1, 0, true, true}},
        {"flux.128.c512", 0, {128, 128, 512, 512, 3, 1, 1, 0, true, true}},
        // Cin 128 (a tap every 4 K tiles) on each tile; no residual
        {"x.1024.c128.nores", 1, {1024, 1024, 128, 128, 3, 1, 1, 0, false, true}},
        {"x.512.c128-256", 0, {512, 512, 128, 256, 3, 1, 1, 0, false, true}},
        {"x.512.c128-192", 2, {512, 512, 128, 192, 3, 1, 1, 0, false, true}},
        {"x.1024.c128-384", 1, {512, 512, 128, 384, 3, 1, 1, 0, false, true}},
    };
    const char* only = argc > 3 ? argv[3] : nullptr;
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (const auto& s : shapes) {
      if (only && !strstr(s.name, only)) continue;
      const Tile& t = TILES[s.tile];
      Buf B(s.c);
      float best[2] = {1e9f, 1e9f};
      for (int r = 0; r < rounds; r++)
        for (int as = 0; as < 2; as++) {
          for (int w = 0; w < 2; w++) t.f[as](B, 0);
          CK(hipEventRecord(e0, 0));
          for (int w = 0; w < 5; w++) t.f[as](B, 0);
          CK(hipEventRecord(e1, 0));
          CK(hipEventSynchronize(e1));
          float ms;
          CK(hipEventElapsedTime(&ms, e0, e1));
          best[as] = std::min(best[as], ms / 5);
        }
      const Conv& c = s.c;
      const double tf = 2.0 * c.Ho() * c.Wo() * c.Cout * c.k * c.k * c.Cin / 1e12;
      printf("%-20s %-7s compiled %.3f ms %4.0f T/s  asm %.3f ms %4.0f T/s  %.3fx\n", s.name, t.name, best[0],
             tf / best[0] * 1e3, best[1], tf / best[1] * 1e3, best[1] / best[0]);
      fflush(stdout);
    }
    return 0;
  }
  fprintf(stderr, "usage: cvl_lab check | time [rounds] [name]\n");
  return 2;
}
