// Device-side helpers shared by all kernels (gfx12 / RDNA4, wave32).
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cinttypes>

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

typedef uint16_t bf16_t;  // raw bfloat16 storage

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)((u >> 16) | 0x40);  // NaN stays NaN
  u += 0x7fffu + ((u >> 16) & 1u);                                          // round to nearest even
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) { return (uint32_t)f2bf(a) | ((uint32_t)f2bf(b) << 16); }

// Lane exchange inside a row of 16 lanes: result = value of lane (lane ^ M).
template <int M>
__device__ __forceinline__ float xor16(float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, false));
}
// Exchange between the two 16-lane halves of a wave32.
__device__ __forceinline__ float xor_half(float v) { return __shfl_xor(v, 16, 32); }

__device__ __forceinline__ float wave_sum(float v) {
  v += xor16<1>(v); v += xor16<2>(v); v += xor16<4>(v); v += xor16<8>(v);
  v += xor_half(v);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
  v = fmaxf(v, xor16<1>(v)); v = fmaxf(v, xor16<2>(v)); v = fmaxf(v, xor16<4>(v)); v = fmaxf(v, xor16<8>(v));
  v = fmaxf(v, xor_half(v));
  return v;
}

// Block-wide reductions over NW waves; red must hold NW floats. All threads get the result.
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = wave_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NW; i++) s += red[i];
  return s;
}
template <int NW>
__device__ __forceinline__ float block_max(float v, float* red) {
  v = wave_max(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = red[0];
#pragma unroll
  for (int i = 1; i < NW; i++) s = fmaxf(s, red[i]);
  return s;
}

__device__ __forceinline__ float gelu_tanh(float x) {
  const float k0 = 0.7978845608028654f, k1 = 0.044715f;
  return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
// GELU(erf) = 0.5 x erfc(-x / sqrt 2) with the Numerical Recipes Chebyshev fit of erfc (fractional error below 1.2e-7
// everywhere, about one fp32 ulp like the library erff): ~19 VALU ops, one exp and one rcp, no branches, where erff
// takes two divergent polynomial paths plus an exp (~40 ops). In a GEMM epilogue every VALU op competes with the WMMAs
// of the co-resident tiles for issue, so this halves the activation's cost (Kandinsky ImageSR ff_in). The
// GGUF GEMM epilogue uses it too, so both paths give the same bits.
__device__ __forceinline__ float gelu_erf_nr(float x) {
  const float z = fabsf(x) * 0.7071067811865476f;
  const float t = 1.f / fmaf(0.5f, z, 1.f);
  float r = fmaf(t, 0.17087277f, -0.82215223f);
  r = fmaf(t, r, 1.48851587f);
  r = fmaf(t, r, -1.13520398f);
  r = fmaf(t, r, 0.27886807f);
  r = fmaf(t, r, -0.18628806f);
  r = fmaf(t, r, 0.09678418f);
  r = fmaf(t, r, 0.37409196f);
  r = fmaf(t, r, 1.00002368f);
  r = fmaf(t, r, -1.26551223f);
  const float h = 0.5f * x * (t * __expf(fmaf(-z, z, r)));  // 0.5 x erfc(|x| / sqrt 2)
  return x >= 0.f ? x - h : h;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
// output gate of gated attention on 8 outputs about to be stored as bf16: v = bf16(v) * sigmoid(g) (the store rounds
// again), i.e. the bits of storing v and running k_sigmoid_gate over it
__device__ __forceinline__ void gate8_bf(float* v, const bf16_t* g) {
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = bf2f(f2bf(v[i])) * sigmoidf_(bf2f(g[i]));
}

// 1 - exp(-z) for z >= 0 given e = exp(-z); a 4-term series below 1/16 keeps it accurate near 0
// (relative error < 2e-7 there, abs error ~1e-7 above).
__device__ __forceinline__ float one_minus_expneg(float z, float e) {
  const float s = z * (1.f - z * (0.5f - z * (0.16666667f - z * 0.041666668f)));
  return z < 0.0625f ? s : 1.f - e;
}
// MOSS-Image situ = (4 tanh(g/4) sigmoid(g)) * (25 tanh(h/25)) with two exponentials and one reciprocal:
// v = exp(-|g|/2): tanh(|g|/4) = (1-v)/(1+v), sigmoid(|g|) = 1/(1+v^2), sigmoid(-|g|) = v^2/(1+v^2);
// w = exp(-2|h|/25): tanh(|h|/25) = (1-w)/(1+w).
__device__ __forceinline__ float situ(float g, float h) {
  const float a = 0.5f * fabsf(g), b = 0.08f * fabsf(h);
  const float v = __expf(-a), w = __expf(-b);
  const float v2 = v * v;
  const float n = one_minus_expneg(a, v), m = one_minus_expneg(b, w);
  const float r = (100.f * n * m * (g < 0.f ? v2 : 1.f)) / ((1.f + v) * (1.f + v2) * (1.f + w));
  return (g < 0.f) != (h < 0.f) ? -r : r;
}

__device__ __forceinline__ void load8_bf(const bf16_t* p, float* o) {
  uint4 v = *(const uint4*)p;
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    o[2 * i] = __uint_as_float(w[i] << 16);
    o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ void load8_h(const bf16_t* p, float* o) {  // 8 fp16 values
  uint4 v = *(const uint4*)p;
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    _Float16 a, b;
    const uint16_t ua = (uint16_t)(w[i] & 0xffff), ub = (uint16_t)(w[i] >> 16);
    __builtin_memcpy(&a, &ua, 2);
    __builtin_memcpy(&b, &ub, 2);
    o[2 * i] = (float)a;
    o[2 * i + 1] = (float)b;
  }
}
__device__ __forceinline__ void store8_h(bf16_t* p, const float* v) {  // 8 floats as fp16
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const _Float16 a = (_Float16)fminf(65504.f, fmaxf(-65504.f, v[2 * i]));
    const _Float16 b = (_Float16)fminf(65504.f, fmaxf(-65504.f, v[2 * i + 1]));
    uint16_t ua, ub;
    __builtin_memcpy(&ua, &a, 2);
    __builtin_memcpy(&ub, &b, 2);
    o[i] = (uint32_t)ua | ((uint32_t)ub << 16);
  }
  *(uint4*)p = uint4{o[0], o[1], o[2], o[3]};
}
__device__ __forceinline__ void store8_bf(bf16_t* p, const float* v) {
  uint4 o;
  o.x = pack_bf2(v[0], v[1]); o.y = pack_bf2(v[2], v[3]); o.z = pack_bf2(v[4], v[5]); o.w = pack_bf2(v[6], v[7]);
  *(uint4*)p = o;
}
