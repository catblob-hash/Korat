// Ideogram 4.6 helpers (models/ideogram_dit.cpp): the sandwich-norm gated residual and the text-encoder tap layout.
#include <hip/hip_runtime.h>
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace {

// one block per row: x[m] += g * y[m] * rsqrt(mean(y[m]^2) + eps)
__global__ void __launch_bounds__(256) k_resid_rms_gate(float* __restrict__ x, int64_t ldx, const float* __restrict__ y, int64_t ldy,
                                                        int K, const float* __restrict__ g, float eps) {
  const float* yr = y + (int64_t)blockIdx.x * ldy;
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) ss += yr[k] * yr[k];
  __shared__ float red[8];
  ss = wave_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
    v = wave_sum(v);
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  const float rs = rsqrtf(red[0] / K + eps);
  float* xr = x + (int64_t)blockIdx.x * ldx;
  for (int k = threadIdx.x; k < K; k += 256) xr[k] += g[k] * (yr[k] * rs);
}

// dst[r][h * T + t] = src[r][t][h] (fp32), rounded to bf16 when asked
__global__ void __launch_bounds__(256) k_taps_interleave(const float* __restrict__ src, int T, int H, float* __restrict__ dst,
                                                         int64_t total, int round16) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  const int64_t per = (int64_t)T * H;
  const int64_t r = i / per;
  const int f = (int)(i - r * per), h = f / T, t = f - h * T;
  float v = src[r * per + (int64_t)t * H + h];
  if (round16) v = bf2f(f2bf(v));
  dst[i] = v;
}

}  // namespace

void resid_rms_gate(float* x, int64_t ldx, const float* y, int64_t ldy, int M, int K, const float* g, float eps, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_resid_rms_gate, dim3(M), dim3(256), 0, st, x, ldx, y, ldy, K, g, eps);
}

void taps_interleave(const float* src, int rows, int T, int H, float* dst, bool round_bf16, hipStream_t st) {
  const int64_t total = (int64_t)rows * T * H;
  if (total <= 0) return;
  hipLaunchKernelGGL(k_taps_interleave, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, st, src, T, H, dst, total,
                     round_bf16 ? 1 : 0);
}

}  // namespace kern
