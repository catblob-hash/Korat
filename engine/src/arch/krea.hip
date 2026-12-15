// Small kernels for Krea 2 (text-fusion layer mix) and shared fp32 helpers.
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace {

// y[r, d] = sum_j w[j] x[(r * J + j) * D + d]; one thread per output element, fp32 accumulation in j order
__global__ void k_layer_mix(const float* __restrict__ x, int R, int J, int D, const float* __restrict__ w,
                            float* __restrict__ y) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)R * D) return;
  const int64_t r = i / D, d = i % D;
  const float* xr = x + r * J * D + d;
  float s = 0.f;
  for (int j = 0; j < J; j++) s = fmaf(w[j], xr[(int64_t)j * D], s);
  y[i] = s;
}

__global__ void k_round_bf16_f32(float* x, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t u = __float_as_uint(x[i]);
  u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;  // round to nearest even (finite inputs)
  x[i] = __uint_as_float(u);
}

__global__ void k_add_row_vec(float* x, int64_t ldx, int M, int N, const float* __restrict__ v) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * N) return;
  const int64_t m = i / N, n = i % N;
  x[m * ldx + n] += v[n];
}

}  // namespace

void add_row_vec(float* x, int64_t ldx, int M, int N, const float* v, hipStream_t st) {
  const int64_t n = (int64_t)M * N;
  if (n == 0) return;
  hipLaunchKernelGGL(k_add_row_vec, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, ldx, M, N, v);
}

void layer_mix(const float* x, int R, int J, int D, const float* w, float* y, hipStream_t st) {
  const int64_t n = (int64_t)R * D;
  if (n == 0) return;
  hipLaunchKernelGGL(k_layer_mix, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, R, J, D, w, y);
}

void round_bf16_f32(float* x, int64_t n, hipStream_t st) {
  if (n == 0) return;
  hipLaunchKernelGGL(k_round_bf16_f32, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, n);
}

}  // namespace kern
