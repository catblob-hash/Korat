// vfa_lab [D] [P] [label] [sq] [nqb]: timing of k_vae_flash alone with that plan (default sq 1, nqb 8; compile with
// -DVF_EXP_* to try variants of arch/vae_flash.hip). Best of 10, then VFA_SECS=N s back to back; both "@obs win" marked
#ifdef VF_PROF
__device__ uint64_t vf_prof[1 << 20];
#endif
#include <cinttypes>
#include <hip/hip_runtime.h>
#ifdef VF_PAD   // never launched: shifts the kernels below by VF_PAD x 4 bytes (64 KB boundary placement A/B)
__global__ void vf_pad() { asm volatile(".rept " VF_PADS "\n s_nop 0\n.endr"); }
#endif
#include "arch/vae_flash.hip"
#include <hip/hip_runtime.h>
#include <vector>
#include <random>
#include <chrono>
#include <cstdlib>
#include <cstring>
int main(int argc, char** argv) {
  const int D = argc > 1 ? atoi(argv[1]) : 384, P = argc > 2 ? atoi(argv[2]) : 16384, Pv = (P + 63) / 64 * 64;
  std::vector<uint16_t> h((size_t)P * 3 * D);
  std::mt19937 rng(1);
  if (getenv("VFA_NORMAL")) {   // N(0, 1.3) values (sums round, unlike the default's exact 8-bit products)
    std::normal_distribution<float> nd(0.f, 1.3f);
    for (auto& v : h) { const float f = nd(rng); uint32_t u; memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
  } else
    for (auto& v : h) v = 0x3f80 ^ (rng() & 0x80ff);
  bf16_t *q, *vt, *o;
  (void)hipMalloc(&q, h.size() * 2); (void)hipMalloc(&vt, (size_t)D * Pv * 2); (void)hipMalloc(&o, (size_t)P * D * 2);
  (void)hipMemcpy(q, h.data(), h.size() * 2, hipMemcpyHostToDevice);
  {   // V^T random as well (zero V made every output 0): keys past P zero
    std::vector<uint16_t> hv((size_t)D * Pv, 0);
    for (int d = 0; d < D; d++)
      for (int j = 0; j < P; j++) hv[(size_t)d * Pv + j] = h[(size_t)j * 3 * D + 2 * D + d];
    (void)hipMemcpy(vt, hv.data(), hv.size() * 2, hipMemcpyHostToDevice);
  }
  hipEvent_t a, b;
  (void)hipEventCreate(&a); (void)hipEventCreate(&b);
  const char* lab = argc > 3 ? argv[3] : "vfa";
  kern::VaeFlashPlan pl;
  pl.sq = argc > 4 ? atoi(argv[4]) != 0 : true;
  pl.nqb = argc > 5 ? atoi(argv[5]) : 8;
  auto now = [] { return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch()).count(); };
  auto call = [&] { kern::vae_flash_attn(q, q + D, 3 * D, vt, Pv, P, D, 1.f / sqrtf((float)D), o, D, pl, 0); };
  float best = 1e9;
  const long long w0 = now();
  for (int r = 0; r < 12; r++) {
    (void)hipEventRecord(a, 0);
    kern::vae_flash_attn(q, q + D, 3 * D, vt, Pv, P, D, 1.f / sqrtf((float)D), o, D, pl, 0);
    (void)hipEventRecord(b, 0);
    (void)hipEventSynchronize(b);
    float ms;
    (void)hipEventElapsedTime(&ms, a, b);
    if (r >= 2) best = std::min(best, ms);
  }
  printf("@obs win %s_best %lld %lld\n", lab, w0, now());
  if (const char* f = getenv("VFA_OUT")) {   // the output, for byte compares between plans
    std::vector<uint16_t> ho((size_t)P * D);
    (void)hipMemcpy(ho.data(), o, ho.size() * 2, hipMemcpyDeviceToHost);
    FILE* fp = fopen(f, "wb");
    fwrite(ho.data(), 2, ho.size(), fp);
    fclose(fp);
  }
  printf("vfa_lab D=%d P=%d: %.3f ms (%.0f TFLOPS)\n", D, P, best, 4.0 * P * (double)P * D / best / 1e9);
  if (const char* e = getenv("VFA_SECS")) {
    const double secs = atof(e);
    const long long t0 = now();
    int64_t n = 0;
    while ((now() - t0) * 1e-9 < secs) {
      for (int i = 0; i < 8; i++) call();
      (void)hipDeviceSynchronize();
      n += 8;
    }
    const long long t1 = now();
    printf("@obs win %s %lld %lld\n", lab, t0, t1);
    printf("vfa_lab D=%d P=%d sustained: %.3f ms per call (%" PRId64 " calls)\n", D, P, (t1 - t0) * 1e-6 / n, n);
  }
#ifdef VF_PROF
  // per item: [0] start, [1] after prefetch issue, [2] after compute, [3] after LDS store; next item's [0] = after barrier
  std::vector<uint64_t> pr(1 << 20);
  (void)hipMemcpyFromSymbol(pr.data(), HIP_SYMBOL(vf_prof), pr.size() * 8);
  double acc[8][4] = {}; int n = 0;
  const int nwg = (P / (16 * pl.nqb) + 36) / 37;  // 384 only
  for (int g = 0; g < nwg; g++)
    for (int w = 0; w < 16; w++)
      for (int t = 0; t < 7; t++) {
        const uint64_t* a = &pr[((g * 16 + w) * 8 + t) * 32];
        if (!a[0] || !a[32]) continue;
        for (int it = 0; it < 8; it++) {
          const uint64_t nx = it < 7 ? a[(it + 1) * 4] : a[32];
          acc[it][0] += (uint32_t)(a[it * 4 + 1] - a[it * 4]);
          acc[it][1] += (uint32_t)(a[it * 4 + 2] - a[it * 4 + 1]);
          acc[it][2] += (uint32_t)(a[it * 4 + 3] - a[it * 4 + 2]);
          acc[it][3] += (uint32_t)(nx - a[it * 4 + 3]);
        }
        n++;
      }
  printf("per item, shader clocks, %d samples: prefetch / compute / store / barrier\n", n);
  for (int it = 0; it < 8; it++)
    printf("  item %d: %6.0f %6.0f %6.0f %6.0f\n", it, acc[it][0] / n, acc[it][1] / n, acc[it][2] / n, acc[it][3] / n);
#endif
}
