// Vidu Refiner window update kernels (formerly in models/vidu_refiner.cpp; compiled with the flags they had there, see
// CMakeLists.txt, so the bits are unchanged).
#include <hip/hip_runtime.h>
#include "kernels.h"

namespace kern {
namespace vidu {

namespace {
// new = 0.5 * new + 0.5 * noise; then (after the forward) new -= 0.5 * v
__global__ void k_mix(float* x, const float* nz, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) x[i] = 0.5f * x[i] + 0.5f * nz[i];
}
__global__ void k_step(float* x, const float* v, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) x[i] = x[i] - 0.5f * v[i];
}
}  // namespace

void ref_mix(float* x, const float* nz, int64_t n, hipStream_t st) {
  k_mix<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, nz, n);
}
void ref_step(float* x, const float* v, int64_t n, hipStream_t st) {
  k_step<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, v, n);
}

}  // namespace vidu
}  // namespace kern
