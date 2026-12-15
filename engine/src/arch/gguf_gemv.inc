// GGUF fused dequantising GEMV for M <= kGemvMax activation rows (decode / small batches), included by
// gguf_gemv_a/b/c.hip, which instantiate it for groups of types so the type-specialised kernels compile in parallel.
// See arch/gguf.h.
//
// One wave computes R weight rows of one part; each lane takes every 32nd 32-column granule (gguf_dec.h) of those
// rows and loads its slice of the activation rows once for all R of them; the wave sums at the end. One kernel per
// type: its registers are what that type's decoder needs.
//  A16 (bf16 / fp16 rows): the integer codes (exact in the 16-bit type) times the activations by v_dot2_f32_bf16 /
//    v_dot2_f32_f16 into fp32 per 16-column half h, then d_h * sum + m_h * sum(x): ggml's weight values
//    (d * code + m) against the 16-bit activations, accumulated in fp32. (The GEMM rounds the weights to the 16-bit
//    type for WMMA.) Codes convert as code + 128 (one v_cvt_f32_ubyte each, the bias folded into the sum(x) term)
//    where sum(x) is needed anyway or one activation row shares it over R weight rows, else as signed bytes.
//  A8 / A4 (int8 codes, one scale per 32 columns): sudot4 per half, rescaled in fp32 as in the GEMM.
#include <cstdlib>
#include "arch/gguf.h"
#include "arch/gguf_dec.h"
#include "arch/gguf_kern.h"

namespace kern::gg {
namespace {

typedef __bf16 v2bf_ __attribute__((ext_vector_type(2)));
typedef _Float16 v2h_ __attribute__((ext_vector_type(2)));

// the four codes of w + 128 as two pairs of the 16-bit type (exact: 0..255)
template <int XT>
__device__ __forceinline__ void code_pairs(uint32_t w, uint32_t& p0, uint32_t& p1) {
  const uint32_t u = w ^ 0x80808080u;
  const float f0 = (float)(u & 255u), f1 = (float)((u >> 8) & 255u), f2 = (float)((u >> 16) & 255u), f3 = (float)(u >> 24);
  if constexpr (XT == 0) {
    p0 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    p1 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  } else {
    const v2h_ h0 = {(_Float16)f0, (_Float16)f1}, h1 = {(_Float16)f2, (_Float16)f3};
    p0 = __builtin_bit_cast(uint32_t, h0);
    p1 = __builtin_bit_cast(uint32_t, h1);
  }
}

// the four codes of w (signed) as two pairs
template <int XT>
__device__ __forceinline__ void code_pairs_s(uint32_t w, uint32_t& p0, uint32_t& p1) {
  const float f0 = sbyte(w, 0), f1 = sbyte(w, 1), f2 = sbyte(w, 2), f3 = sbyte(w, 3);
  if constexpr (XT == 0) {
    p0 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    p1 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  } else {
    const v2h_ h0 = {(_Float16)f0, (_Float16)f1}, h1 = {(_Float16)f2, (_Float16)f3};
    p0 = __builtin_bit_cast(uint32_t, h0);
    p1 = __builtin_bit_cast(uint32_t, h1);
  }
}

template <int XT>
__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
  if constexpr (XT == 0)
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf_, a), __builtin_bit_cast(v2bf_, b), c, false);
  else
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h_, a), __builtin_bit_cast(v2h_, b), c, false);
}

__device__ __forceinline__ int sdot4(uint32_t a, uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}

template <int T, int XT, int MM, int R>
__global__ void __launch_bounds__(256) k_gv(GmArgs a) {
  constexpr bool BIAS = MM == 1 || Tr<T>::affine;  // codes + 128 (see the top)
  const int lane = threadIdx.x & 31;
  const int r0 = __builtin_amdgcn_readfirstlane((blockIdx.x * 8 + (threadIdx.x >> 5)) * R);  // wave-uniform
  if (r0 >= a.N) return;
  const uint8_t* wr[R];
#pragma unroll
  for (int r = 0; r < R; r++) wr[r] = a.w + (int64_t)min(r0 + r, a.N - 1) * a.rb;  // rows past N: computed, not stored
  float acc[R][MM];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mm = 0; mm < MM; mm++) acc[r][mm] = 0.f;
  const int ng = a.K >> 5;
  for (int gi = lane; gi < ng; gi += 32) {
    const uint32_t boff = (uint32_t)(gi / Tr<T>::gpb) * Tr<T>::bytes;
    const int g = gi % Tr<T>::gpb;
    uint32_t c[R][8];
    float d[R][2], m[R][2];
#pragma unroll
    for (int r = 0; r < R; r++) dec<T>(wr[r] + boff, g, c[r], d[r], m[r]);
    if constexpr (XT == 2) {
#pragma unroll
      for (int mm = 0; mm < MM; mm++) {
        if (mm >= a.M) break;
        const int8_t* xp = (const int8_t*)a.x + (int64_t)mm * a.ldx + gi * 32;
        const uint4 q0 = *(const uint4*)xp, q1 = *(const uint4*)(xp + 16);
        const float dx = a.xs[(int64_t)mm * (a.ldx >> 5) + gi];
        float h0 = 0.f, h1 = 0.f;
        if constexpr (Tr<T>::affine) {
          const float2 h = *(const float2*)(a.xh + (int64_t)mm * (a.ldx >> 4) + 2 * gi);
          h0 = h.x;
          h1 = h.y;
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
          int s0 = sdot4(c[r][0], q0.x, 0), s1 = sdot4(c[r][4], q1.x, 0);
          s0 = sdot4(c[r][1], q0.y, s0); s1 = sdot4(c[r][5], q1.y, s1);
          s0 = sdot4(c[r][2], q0.z, s0); s1 = sdot4(c[r][6], q1.z, s1);
          s0 = sdot4(c[r][3], q0.w, s0); s1 = sdot4(c[r][7], q1.w, s1);
          float v = dx * fmaf(d[r][0], (float)s0, d[r][1] * (float)s1);
          if constexpr (Tr<T>::affine) v = fmaf(m[r][0], h0, fmaf(m[r][1], h1, v));
          acc[r][mm] += v;
        }
      }
    } else {
      uint32_t p[R][16];
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if constexpr (BIAS) code_pairs<XT>(c[r][j], p[r][2 * j], p[r][2 * j + 1]);
          else code_pairs_s<XT>(c[r][j], p[r][2 * j], p[r][2 * j + 1]);
        }
#pragma unroll
      for (int mm = 0; mm < MM; mm++) {
        if (mm >= a.M) break;
        const uint4* xp = (const uint4*)((const uint16_t*)a.x + (int64_t)mm * a.ldx + gi * 32);
        const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const uint32_t xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                 x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        float sx0 = 0.f, sx1 = 0.f;  // sum of the activations per half (code bias, offsets m)
        if constexpr (BIAS) {
          constexpr uint32_t one = XT == 0 ? 0x3f803f80u : 0x3c003c00u;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sx0 = dot2<XT>(xv[j], one, sx0);
            sx1 = dot2<XT>(xv[8 + j], one, sx1);
          }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
          float h0 = 0.f, h1 = 0.f;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            h0 = dot2<XT>(p[r][j], xv[j], h0);
            h1 = dot2<XT>(p[r][8 + j], xv[8 + j], h1);
          }
          const float v = fmaf(d[r][0], h0, d[r][1] * h1);
          if constexpr (BIAS)
            acc[r][mm] += fmaf(fmaf(-128.f, d[r][0], m[r][0]), sx0, fmaf(fmaf(-128.f, d[r][1], m[r][1]), sx1, v));
          else
            acc[r][mm] += v;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mm = 0; mm < MM; mm++) acc[r][mm] = wave_sum(acc[r][mm]);
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (r0 + r >= a.N) break;
#pragma unroll
    for (int mm = 0; mm < MM; mm++) {
      if (mm >= a.M) break;
      if (lane == ((r * MM + mm) & 31)) epi1(a, mm, r0 + r, acc[r][mm]);
    }
  }
}

// rows per wave: one activation row: 4 on parts with enough rows to keep every CU busy (KORAT_GG_R4 = the row
// threshold), else 2; 2..8 activation rows: 2
inline int gv_r4_rows() {
  static const int v = getenv("KORAT_GG_R4") ? atoi(getenv("KORAT_GG_R4")) : 8192;
  return v;
}

template <int T, int XT, int MM, int R>
void launch_gv_k(const GmArgs& a, hipStream_t st) {
  const dim3 grid((a.N + 8 * R - 1) / (8 * R));
  hipLaunchKernelGGL((k_gv<T, XT, MM, R>), grid, dim3(256), 0, st, a);
}

template <int T, int XT>
void launch_gv_x(const GmArgs& a, hipStream_t st) {
  if (a.M <= 1) {
    if (a.N >= gv_r4_rows()) launch_gv_k<T, XT, 1, 4>(a, st);
    else launch_gv_k<T, XT, 1, 2>(a, st);
  } else if (a.M <= 4) {
    launch_gv_k<T, XT, 4, 2>(a, st);
  } else {
    launch_gv_k<T, XT, 8, 2>(a, st);
  }
}

template <int T>
void launch_gv(const GmArgs& a, hipStream_t st) {
  if (a.xt == 0) launch_gv_x<T, 0>(a, st);
  else if (a.xt == 1) launch_gv_x<T, 1>(a, st);
  else launch_gv_x<T, 2>(a, st);
}

}  // namespace
}  // namespace kern::gg
