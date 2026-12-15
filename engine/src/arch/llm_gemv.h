// Decode GEMV unit (k_gemv without split K, llm.hip): weight chunk unpacking and the per-wave body. Shared by k_gemv
// and the persistent decode segments (llm_seg.hip), so both compute the same bits.
#pragma once
#include "kcommon.h"
#include "llm_kernels.h"

namespace kern {
namespace gv {

typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));

// two exact bf16 values (integers / fp8 values fit bf16's 8-bit significand) packed into a word
__device__ __forceinline__ uint32_t pk_bf(float lo, float hi) {
  return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

template <DT W>
struct WC;  // elements per 16-byte weight chunk
template <> struct WC<DT::BF16> { static constexpr int E = 8; };
template <> struct WC<DT::F16> { static constexpr int E = 8; };
template <> struct WC<DT::I8> { static constexpr int E = 16; };
template <> struct WC<DT::FP8> { static constexpr int E = 16; };
template <> struct WC<DT::I4> { static constexpr int E = 32; };

// weight chunk -> E/2 words of 16-bit pairs (bf16, or fp16 for F16 weights)
template <DT W>
__device__ __forceinline__ void unpack16(const uint4& v, uint32_t* p) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  if constexpr (W == DT::BF16 || W == DT::F16) {
#pragma unroll
    for (int i = 0; i < 4; i++) p[i] = w[i];
  } else if constexpr (W == DT::I8) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int u = (int)w[i];
      p[2 * i] = pk_bf((float)((u << 24) >> 24), (float)((u << 16) >> 24));
      p[2 * i + 1] = pk_bf((float)((u << 8) >> 24), (float)(u >> 24));
    }
  } else if constexpr (W == DT::FP8) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], false);
      const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], true);
      p[2 * i] = pk_bf(lo[0], lo[1]);
      p[2 * i + 1] = pk_bf(hi[0], hi[1]);
    }
  } else {  // I4: byte j = elements 2j (low nibble), 2j + 1
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int u = (int)w[i];
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int lo = (u << (28 - 8 * b)) >> 28, hi = (u << (24 - 8 * b)) >> 28;
        p[4 * i + b] = pk_bf((float)lo, (float)hi);
      }
    }
  }
}

// int4 weights against quantised activations (MoE GEMV / skinny entries): one 16-byte chunk of 32 nibbles (byte j =
// elements 2j low, 2j + 1 high) -> 8 words of 4 elements in element order, in the activation's format:
//   I8:  16 x the value (the nibble moved to the high half of its byte, no sign extension; exact, and integer sums
//        scaled back by 1 / 16 are exact too: gemm.hip widen<I4, I8> / I4_KS)
//   FP8: e4m3 codes of -8..7 (two byte permutes and one xor per 4 nibbles: gemm.hip nib4_fp8, tables explained there)
__device__ __forceinline__ uint32_t nib4_e4m3(uint32_t n) {
  return __builtin_amdgcn_perm(0xB1B3B548u, 0x444038FFu, n) ^ __builtin_amdgcn_perm(0x473F3BC8u, 0x3533CED0u, n ^ 0x08080808u);
}
template <DT X>
__device__ __forceinline__ void widen_i4(const uint4& in, uint32_t* o) {
  const uint32_t w[4] = {in.x, in.y, in.z, in.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if constexpr (X == DT::I8) {
      const uint32_t lo = (w[i] << 4) & 0xF0F0F0F0u, hi = w[i] & 0xF0F0F0F0u;  // 16 x nibbles 0,2,4,6 / 1,3,5,7
      o[i * 2] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);                   // nibbles 0,1,2,3
      o[i * 2 + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);               // nibbles 4,5,6,7
    } else {
      static_assert(X == DT::FP8, "int4 weights widen to int8 or fp8");
      const uint32_t lo = w[i] & 0x0F0F0F0Fu, hi = (w[i] >> 4) & 0x0F0F0F0Fu;
      o[i * 2] = nib4_e4m3(__builtin_amdgcn_perm(hi, lo, 0x05010400u));
      o[i * 2 + 1] = nib4_e4m3(__builtin_amdgcn_perm(hi, lo, 0x07030602u));
    }
  }
}
// accumulator scale of the int8 widening (16 n)
template <DT X, DT W>
constexpr float WI4_KS = X == DT::I8 && W == DT::I4 ? 0.0625f : 1.f;

// One wave computes one unit (2 output rows; SwiGLU: gate row + up row of one output) of k_gemv without split K.
// x: the activation rows (a.x, or a copy in LDS with the same row stride a.ldx).
template <int MT, DT W, DT X, int MODE>
__device__ __forceinline__ void gemv_unit(const GemvA& a, int unit, int lane, const void* x) {
  constexpr int ROWS = 2;
  constexpr int E = WC<W>::E;
  const int c0 = lane, cstep = 32;
  int rows[ROWS];
  if constexpr (MODE == 3) {
    if (unit >= a.N / 2) return;
    rows[0] = (unit >> 4) * 32 + (unit & 15);
    rows[1] = rows[0] + 16;
  } else {
    if (unit * ROWS >= a.N) return;
    rows[0] = unit * ROWS;
    rows[1] = min(unit * ROWS + 1, a.N - 1);
  }
  const int nch = a.K / E;
  const uint8_t* wb = (const uint8_t*)a.w;
  const int64_t wrb = a.ldw * dt_bits(W) / 8;  // weight row bytes
  if constexpr (X == DT::FP8) {
    // W8A8 fp8: exact fp8 products, fp32 sums (v_dot4_f32_fp8_fp8); per-row x scale and per-row w scale
    static_assert(W == DT::FP8, "fp8 GEMV takes fp8 weights");
    float acc[MT][ROWS] = {};
    const uint8_t* xb = (const uint8_t*)x;
    for (int c = c0; c < nch; c += cstep) {
      uint4 wv[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; r++) wv[r] = *(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16);
#pragma unroll
      for (int m = 0; m < MT; m++) {
        if (m >= a.M) break;
        const uint4 xv = *(const uint4*)(xb + m * a.ldx + (int64_t)c * 16);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          float s = acc[m][r];
          s = __builtin_amdgcn_dot4_f32_fp8_fp8((int)wv[r].x, (int)xv.x, s);
          s = __builtin_amdgcn_dot4_f32_fp8_fp8((int)wv[r].y, (int)xv.y, s);
          s = __builtin_amdgcn_dot4_f32_fp8_fp8((int)wv[r].z, (int)xv.z, s);
          s = __builtin_amdgcn_dot4_f32_fp8_fp8((int)wv[r].w, (int)xv.w, s);
          acc[m][r] = s;
        }
      }
    }
    float res[MT][ROWS];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        const float v = wave_sum(acc[m][r]);
        res[m][r] = m < a.M ? v * a.sx[m] * a.sw[rows[r]] : 0.f;
      }
    if (lane < MT * ROWS) {
      const int m = lane / ROWS, r = lane % ROWS;
      if (m < a.M) {
        if constexpr (MODE == 3) {
          if (r == 0) ((bf16_t*)a.out)[(int64_t)m * a.ldo + unit] = f2bf(silu(res[m][0]) * res[m][1]);
        } else if (unit * ROWS + r < a.N) {
          const int64_t o = (int64_t)m * a.ldo + rows[r];
          if constexpr (MODE == 0) ((bf16_t*)a.out)[o] = f2bf(res[m][r]);
          else if constexpr (MODE == 1) ((float*)a.out)[o] = res[m][r];
          else ((float*)a.out)[o] += res[m][r];
        }
      }
    }
  } else if constexpr (X == DT::I8) {
    static_assert(W == DT::I8, "A8 GEMV takes int8 weights");
    int acc[MT][ROWS] = {};
    const int8_t* xb = (const int8_t*)x;
    for (int c = c0; c < nch; c += cstep) {
      uint4 wv[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; r++) wv[r] = *(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16);
#pragma unroll
      for (int m = 0; m < MT; m++) {
        if (m >= a.M) break;
        const uint4 xv = *(const uint4*)(xb + m * a.ldx + (int64_t)c * 16);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          int s = acc[m][r];
          s = __builtin_amdgcn_sudot4(true, (int)wv[r].x, true, (int)xv.x, s, false);
          s = __builtin_amdgcn_sudot4(true, (int)wv[r].y, true, (int)xv.y, s, false);
          s = __builtin_amdgcn_sudot4(true, (int)wv[r].z, true, (int)xv.z, s, false);
          s = __builtin_amdgcn_sudot4(true, (int)wv[r].w, true, (int)xv.w, s, false);
          acc[m][r] = s;
        }
      }
    }
    float res[MT][ROWS];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        int v = acc[m][r];
        v += __shfl_xor(v, 1, 32); v += __shfl_xor(v, 2, 32); v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 8, 32); v += __shfl_xor(v, 16, 32);
        res[m][r] = m < a.M ? (float)v * a.sx[m] * a.sw[rows[r]] : 0.f;
      }
    // epilogue below shares code through a lambda-free copy
    if (lane < MT * ROWS) {
      const int m = lane / ROWS, r = lane % ROWS;
      if (m < a.M) {
        if constexpr (MODE == 3) {
          if (r == 0) ((bf16_t*)a.out)[(int64_t)m * a.ldo + unit] = f2bf(silu(res[m][0]) * res[m][1]);
        } else if (unit * ROWS + r < a.N) {
          const int64_t o = (int64_t)m * a.ldo + rows[r];
          if constexpr (MODE == 0) ((bf16_t*)a.out)[o] = f2bf(res[m][r]);
          else if constexpr (MODE == 1) ((float*)a.out)[o] = res[m][r];
          else ((float*)a.out)[o] += res[m][r];
        }
      }
    }
  } else {
    float acc[MT][ROWS] = {};
    const uint16_t* xb = (const uint16_t*)x;
    for (int c = c0; c < nch; c += cstep) {
      uint32_t wp[ROWS][E / 2];
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        const uint4 v = *(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16);
        unpack16<W>(v, wp[r]);
      }
#pragma unroll
      for (int m = 0; m < MT; m++) {
        if (m >= a.M) break;
        uint32_t xp[E / 2];
        const uint4* xs = (const uint4*)(xb + m * a.ldx + (int64_t)c * E);
#pragma unroll
        for (int q = 0; q < E / 8; q++) {
          const uint4 v = xs[q];
          xp[4 * q] = v.x; xp[4 * q + 1] = v.y; xp[4 * q + 2] = v.z; xp[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          float s = acc[m][r];
#pragma unroll
          for (int i = 0; i < E / 2; i++) {
            if constexpr (X == DT::F16)
              s = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, wp[r][i]), __builtin_bit_cast(v2h, xp[i]), s, false);
            else
              s = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, wp[r][i]), __builtin_bit_cast(v2bf, xp[i]), s, false);
          }
          acc[m][r] = s;
        }
      }
    }
    float res[MT][ROWS];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        float v = wave_sum(acc[m][r]);
        if constexpr (W == DT::I8 || W == DT::FP8 || W == DT::I4) v *= a.sw[rows[r]];
        res[m][r] = v;
      }
    if (lane < MT * ROWS) {
      const int m = lane / ROWS, r = lane % ROWS;
      if (m < a.M) {
        if constexpr (MODE == 3) {
          if (r == 0) ((bf16_t*)a.out)[(int64_t)m * a.ldo + unit] = f2bf(silu(res[m][0]) * res[m][1]);
        } else if (unit * ROWS + r < a.N) {
          const int64_t o = (int64_t)m * a.ldo + rows[r];
          if constexpr (MODE == 0) ((bf16_t*)a.out)[o] = f2bf(res[m][r]);
          else if constexpr (MODE == 1) ((float*)a.out)[o] = res[m][r];
          else ((float*)a.out)[o] += res[m][r];
        }
      }
    }
  }
}

}  // namespace gv
}  // namespace kern
