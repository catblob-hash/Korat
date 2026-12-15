// Device-side helpers of the DeepSeek-V4.1 kernels (ds4.hip, ds4_dec.hip). Both files are compiled without fast-math
// (IEEE division and exact ties in the fake quantisation).
#pragma once
#include <cstdio>
#include <cstdlib>
#include "kcommon.h"
#include "ds4_kernels.h"

namespace kern::ds4 {

#define DS4_LAUNCH_CHECK()                                                                     \
  do {                                                                                         \
    hipError_t e_ = hipGetLastError();                                                         \
    if (e_ != hipSuccess) {                                                                    \
      fprintf(stderr, "ds4 kernel launch %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
      abort();                                                                                 \
    }                                                                                          \
  } while (0)

typedef float f2 __attribute__((ext_vector_type(2)));
static inline unsigned cdiv(int64_t a, int64_t b) { return (unsigned)((a + b - 1) / b); }

__device__ __forceinline__ float e8m0f(uint32_t b) { return __uint_as_float(b << 23); }  // b in 1..254
// 2^ceil(log2(v)) for normal v > 0 (kernel.py fast_round_scale) and its exact inverse
__device__ __forceinline__ int log2_ceil(float v) {
  const uint32_t u = __float_as_uint(v);
  return (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) != 0);
}
__device__ __forceinline__ float pow2i(int e) { return __uint_as_float((uint32_t)(e + 127) << 23); }
// round |v| <= 448 to the nearest e4m3fn value, ties to even (software: independent of conversion modes)
__device__ __forceinline__ float rne_e4m3(float v) {
  const float a = fabsf(v);
  float r;
  if (a < 0.015625f) {
    r = __builtin_rintf(a * 512.f) * (1.f / 512.f);
  } else {
    const int e = (int)((__float_as_uint(a) >> 23) & 0xff) - 127;
    r = __builtin_rintf(a * pow2i(3 - e)) * pow2i(e - 3);
  }
  return copysignf(r, v);
}
// round |v| <= 6 to the nearest e2m1 value, ties to even
__device__ __forceinline__ float rne_e2m1(float v) {
  const float a = fabsf(v);
  float r = a > 0.25f ? 0.5f : 0.f;
  r = a >= 0.75f ? 1.f : r;
  r = a > 1.25f ? 1.5f : r;
  r = a >= 1.75f ? 2.f : r;
  r = a > 2.5f ? 3.f : r;
  r = a >= 3.5f ? 4.f : r;
  r = a > 5.f ? 6.f : r;
  return copysignf(r, v);
}
__device__ __forceinline__ float bfround(float x) { return bf2f(f2bf(x)); }
__device__ __forceinline__ float silu_acc(float x) { return __fdiv_rn(x, 1.f + expf(-x)); }
// act_quant of one value given its block's amax (block 32, ue8m0, e4m3 range): bf16(e4m3(clamp(x / s)) * s)
__device__ __forceinline__ void aq_scale(float amax, float& s, float& inv) {
  amax = fmaxf(amax, 1e-4f);
  const int e = log2_ceil(amax * (1.f / 448.f));
  s = pow2i(e);
  inv = pow2i(-e);
}
__device__ __forceinline__ float aq_val(float x, float s, float inv) {
  return rne_e4m3(fminf(fmaxf(x * inv, -448.f), 448.f)) * s;
}

constexpr uint32_t T0 = 0x3E3C3800u, T1 = 0x46444240u;  // e2m1 magnitudes 0..7 as e5m2 bytes
// 8 fp4 codes (one u32, element 2j = low nibble of byte j) -> 8 floats in element order
__device__ __forceinline__ void fp4x8(uint32_t w, float* o) {
  const uint32_t lo = __builtin_amdgcn_perm(T1, T0, w & 0x07070707u) | ((w << 4) & 0x80808080u);
  const uint32_t hi = __builtin_amdgcn_perm(T1, T0, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
  const f2 a = __builtin_amdgcn_cvt_pk_f32_bf8((int)lo, false), c = __builtin_amdgcn_cvt_pk_f32_bf8((int)lo, true);
  const f2 b = __builtin_amdgcn_cvt_pk_f32_bf8((int)hi, false), d = __builtin_amdgcn_cvt_pk_f32_bf8((int)hi, true);
  o[0] = a.x; o[1] = b.x; o[2] = a.y; o[3] = b.y; o[4] = c.x; o[5] = d.x; o[6] = c.y; o[7] = d.y;
}
__device__ __forceinline__ void fp8x4(uint32_t w, float* o) {
  const f2 a = __builtin_amdgcn_cvt_pk_f32_fp8((int)w, false), b = __builtin_amdgcn_cvt_pk_f32_fp8((int)w, true);
  o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
__device__ __forceinline__ void bf8x(uint32_t w, float* o) {  // 2 bf16 -> 2 floats
  o[0] = __uint_as_float(w << 16);
  o[1] = __uint_as_float(w & 0xffff0000u);
}
// ordered key of a float (larger float -> larger key)
__device__ __forceinline__ uint32_t fkey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// RoPE of one adjacent pair (a, b) at position p, frequency f (angle in fp32, sin / cos in fp64 like torch's polar on
// a float angle); inverse = conjugate rotation
__device__ __forceinline__ void rope_pair(float a, float b, int p, float f, bool inverse, bf16_t* e0, bf16_t* e1) {
  const float ang = (float)p * f;
  double sd, cd;
  sincos((double)ang, &sd, &cd);
  const float c = (float)cd, s = inverse ? -(float)sd : (float)sd;
  // the contraction k_rope always compiled to, spelled out: HIP contracts a * c - b * s per inlining site, and a
  // fused kernel could pair the products the other way (one bf16 in ~10^5 differs)
  *e0 = f2bf(fmaf(a, c, -__fmul_rn(b, s)));
  *e1 = f2bf(fmaf(b, c, __fmul_rn(a, s)));
}

}  // namespace kern::ds4
