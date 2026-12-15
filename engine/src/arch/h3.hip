// Small fp32 kernels for MiniMax H3: the fp32 input projections / output heads and the modulated final norm.
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace {

// out[m, n] = (accumulate ? out : 0) + sum_k x[m, k] w[n, k] + bias[n]; 64x64 tile, 256 threads of 4x4 outputs
constexpr int BM = 64, BN = 64, BK = 16;
__global__ void __launch_bounds__(256) k_gemm_f32(const float* __restrict__ x, int64_t ldx, const float* __restrict__ w, int64_t ldw,
                                                  const float* __restrict__ bias, float* __restrict__ out, int64_t ldo, int M,
                                                  int N, int K, int acc) {
  __shared__ float xs[BK][BM + 4];
  __shared__ float ws[BK][BN + 4];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float c[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = threadIdx.x; i < BM * BK; i += 256) {
      const int r = i / BK, kk = i % BK;
      const int m = m0 + r, k = k0 + kk;
      xs[kk][r] = (m < M && k < K) ? x[(int64_t)m * ldx + k] : 0.f;
      const int n = n0 + r;
      ws[kk][r] = (n < N && k < K) ? w[(int64_t)n * ldw + k] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) { a[i] = xs[kk][ty * 4 + i]; b[i] = ws[kk][tx * 4 + i]; }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = fmaf(a[i], b[j], c[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int m = m0 + ty * 4 + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + tx * 4 + j;
      if (n >= N) continue;
      float v = c[i][j] + (bias ? bias[n] : 0.f);
      float* o = out + (int64_t)m * ldo + n;
      *o = acc ? *o + v : v;
    }
  }
}

// y = RMSNorm(x) * a + b (fp32 rows), one block per row
__global__ void __launch_bounds__(256) k_rmsnorm_ab(const float* __restrict__ x, int64_t ldx, int K, const float* __restrict__ a,
                                                    const float* __restrict__ b, float eps, float* __restrict__ y, int64_t ldy) {
  const float* xr = x + (int64_t)blockIdx.x * ldx;
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) ss += xr[k] * xr[k];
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
  float* yr = y + (int64_t)blockIdx.x * ldy;
  for (int k = threadIdx.x; k < K; k += 256) yr[k] = xr[k] * rs * a[k] + (b ? b[k] : 0.f);
}

}  // namespace

void gemm_f32(const float* x, int64_t ldx, const float* w, int64_t ldw, const float* bias, float* out, int64_t ldo, int M, int N, int K,
              bool accumulate, hipStream_t st) {
  if (M <= 0 || N <= 0) return;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  hipLaunchKernelGGL(k_gemm_f32, grid, dim3(256), 0, st, x, ldx, w, ldw, bias, out, ldo, M, N, K, accumulate ? 1 : 0);
}

void rmsnorm_ab_f32(const float* x, int64_t ldx, int M, int K, const float* a, const float* b, float eps, float* y, int64_t ldy,
                    hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_rmsnorm_ab, dim3(M), dim3(256), 0, st, x, ldx, K, a, b, eps, y, ldy);
}

}  // namespace kern
