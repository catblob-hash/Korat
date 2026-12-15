// Peak WMMA throughput per data type on this GPU (registers only, many independent accumulators).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

typedef short v8s __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

template <int T>
__global__ void __launch_bounds__(256) k_peak(float* out, int iters, int seed) {
  const int l = threadIdx.x;
  v8f f[8];
  v8i ii[8];
  for (int j = 0; j < 8; j++)
    for (int e = 0; e < 8; e++) { f[j][e] = 0; ii[j][e] = 0; }
  v8s a16, b16;
  v8h ah, bh;
  for (int e = 0; e < 8; e++) { a16[e] = (short)(l + e + seed); b16[e] = (short)(l * 3 + e); ah[e] = (_Float16)(e * 0.01f); bh[e] = (_Float16)(l * 0.001f); }
  v2i a8 = {l + seed, l * 7}, b8 = {l * 5, l + 1};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if constexpr (T == 0) f[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a16, b16, f[j]);
      if constexpr (T == 1) f[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, f[j]);
      if constexpr (T == 2) ii[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a8, true, b8, ii[j], false);
      if constexpr (T == 3) f[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a8, b8, f[j]);
      if constexpr (T == 4) ii[j] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a8, true, b8, ii[j], false);
    }
  }
  float s = 0;
  for (int j = 0; j < 8; j++)
    for (int e = 0; e < 8; e++) s += f[j][e] + (float)ii[j][e];
  out[blockIdx.x * 256 + l] = s;
}

int main() {
  int n = 0;
  hipGetDeviceCount(&n);
  for (int d = 0; d < n; d++) {
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, d);
    if (strncmp(p.gcnArchName, "gfx1201", 7) == 0) { hipSetDevice(d); printf("clock rate %d kHz, CUs %d\n", p.clockRate, p.multiProcessorCount); break; }
  }
  float* out;
  hipMalloc(&out, 4096 * 256 * 4);
  const char* names[] = {"bf16 16x16x16", "f16 16x16x16", "iu8 16x16x16", "fp8 16x16x16", "iu4 16x16x32"};
  const double macs[] = {4096, 4096, 4096, 4096, 8192};
  const int blocks = 1024, iters = 2000;
  for (int t = 0; t < 5; t++) {
    auto run = [&] {
      switch (t) {
        case 0: hipLaunchKernelGGL(k_peak<0>, blocks, 256, 0, 0, out, iters, 1); break;
        case 1: hipLaunchKernelGGL(k_peak<1>, blocks, 256, 0, 0, out, iters, 1); break;
        case 2: hipLaunchKernelGGL(k_peak<2>, blocks, 256, 0, 0, out, iters, 1); break;
        case 3: hipLaunchKernelGGL(k_peak<3>, blocks, 256, 0, 0, out, iters, 1); break;
        case 4: hipLaunchKernelGGL(k_peak<4>, blocks, 256, 0, 0, out, iters, 1); break;
      }
    };
    run();
    hipDeviceSynchronize();
    hipEvent_t a, b;
    hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a, 0);
    run();
    hipEventRecord(b, 0);
    hipEventSynchronize(b);
    float ms;
    hipEventElapsedTime(&ms, a, b);
    const double ops = 2.0 * macs[t] * 8 * iters * (blocks * 8.0);
    printf("%-16s %8.1f T(FL)OPS\n", names[t], ops / ms / 1e9);
  }
  return 0;
}
