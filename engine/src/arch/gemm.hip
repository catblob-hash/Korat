// Generic WMMA GEMM for gfx12 (RDNA4): out[m, n] = sum_k X[m, k] * W[n, k], both operands K-contiguous.
//
// Compute type (= activation storage type) and weight storage type are template parameters:
//   compute  BF16 / F16 : X bf16|fp16, W same | int8 | fp8(e4m3fn) | int4   (W8A16 / W4A16 weight-only)
//   compute  I8         : X int8,      W int8 | int4                        (W8A8 / W4A8)
//   compute  FP8        : X fp8,       W fp8  | int4                        (W8A8 / W4A8)
//   compute  I4         : X int4,      W int4                               (W4A4)
// Weights in a narrower format are widened to the compute type while being written to LDS, so the
// inner loop is identical for every combination. Scales: sx[m] per activation row (quantised compute
// types), sw[n] per output channel (quantised weights).
//
// We compute C^T = W * X^T so that the WMMA "A" operand is a weight row (feature) and the "B" operand
// an activation row (token); with the gfx12 C layout every lane owns one token and 8 consecutive
// features. The epilogue regroups them through LDS so that global stores (and the read-modify-write
// of the accumulating output modes) cover whole 128-256 byte row segments.
//
// Pipeline per workgroup (8 waves, 64x64 accumulators each): K tiles of 64 bytes per row go
// global -> registers -> LDS (two buffers, one LDS-only barrier per K tile); global loads run three
// K tiles ahead of the WMMAs, LDS fragment loads half a K tile ahead. Rows of up to ~8 KB use one LDS buffer
// instead (two barriers per K tile) so that 6 instead of 4 waves per SIMD are resident (see k_gemm SB).
#include "kcommon.h"
#include "kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace kern {
namespace {

typedef _Float16 v8h __attribute__((ext_vector_type(8)));

// ---------------- compute-type traits ----------------
template <DT C>
struct CTr;
template <>
struct CTr<DT::BF16> { using Acc = v8f; static constexpr int BITS = 16; static constexpr bool QX = false; };
template <>
struct CTr<DT::F16> { using Acc = v8f; static constexpr int BITS = 16; static constexpr bool QX = false; };
template <>
struct CTr<DT::I8> { using Acc = v8i; static constexpr int BITS = 8; static constexpr bool QX = true; };
template <>
struct CTr<DT::FP8> { using Acc = v8f; static constexpr int BITS = 8; static constexpr bool QX = true; };
template <>
struct CTr<DT::I4> { using Acc = v8i; static constexpr int BITS = 4; static constexpr bool QX = true; };

constexpr int bits_of(DT t) { return dt_bits(t); }
constexpr bool quantized(DT t) { return dt_quantized(t); }

// one 16-byte LDS fragment per operand -> WMMA(s); A8 = the A (weight) operand holds e5m2 (bf8) codes
template <DT C, bool A8 = false>
__device__ __forceinline__ void mma(typename CTr<C>::Acc& c, const uint4& a, const uint4& b) {
  if constexpr (C == DT::BF16) {
    v8s av, bv;
    __builtin_memcpy(&av, &a, 16);
    __builtin_memcpy(&bv, &b, 16);
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, c);
  } else if constexpr (C == DT::F16) {
    v8h av, bv;
    __builtin_memcpy(&av, &a, 16);
    __builtin_memcpy(&bv, &b, 16);
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, c);
  } else {
    const v2i a0 = {(int)a.x, (int)a.y}, a1 = {(int)a.z, (int)a.w};
    const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
    if constexpr (C == DT::I8) {
      c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
      c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
    } else if constexpr (C == DT::FP8 && A8) {
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a0, b0, c);
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a1, b1, c);
    } else if constexpr (C == DT::FP8) {
      c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c);
      c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c);
    } else {  // I4: 16 nibbles per lane per 16x16x32 WMMA
      c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a0, true, b0, c, false);
      c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a1, true, b1, c, false);
    }
  }
}

// ---------------- weight widening (16 source bytes -> E x 16 LDS bytes) ----------------
// 4 nibbles (one per byte, values 0..15 = int4 two's complement) -> 4 e4m3fn codes of -8..7 with two byte permutes
// and one xor: the nibble u selects from table A, u ^ 8 from table B. A permute selector of 0..7 reads a table byte;
// 8..11 give 0x00 / 0xFF from the sign of table byte 1 / 3 / 5 / 7, 12 gives 0x00, 13..15 give 0xFF. For u < 8 the
// B lookup lands on one of those constants and for u >= 8 the A lookup does, so the tables hold code ^ (the other
// lookup's constant); the sign-bit dependencies between the tables resolve in order (solved and checked for all 16
// nibbles offline): A = FF 38 40 44 48 B5 B3 B1, B = D0 CE 33 35 C8 3B 3F 47.
__device__ __forceinline__ uint32_t nib4_fp8(uint32_t n) {
  return __builtin_amdgcn_perm(0xB1B3B548u, 0x444038FFu, n) ^ __builtin_amdgcn_perm(0x473F3BC8u, 0x3533CED0u, n ^ 0x08080808u);
}

// ---- e2m1 (FP4) -> e5m2 codes. e5m2 (bf8) is the high byte of fp16, and every e2m1 value times 2^e (|e| <= 13) is an
// e5m2 value, so one byte permute over an 8-byte magnitude table (codes 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6) plus a
// bitfield insert of the sign gives exact bf8 codes, and moving them into the high bytes of fp16 halves gives exact
// fp16. A block exponent e is folded into the table (each nonzero magnitude byte + 4 e) instead of multiplying.
constexpr uint32_t E2M1_T0 = 0x3E3C3800u, E2M1_T1 = 0x46444240u;
__device__ __forceinline__ uint32_t bfi32(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
// nibbles of w -> codes: lo = low nibble of each byte (byte j: element 2j), hi = high nibbles (element 2j + 1)
__device__ __forceinline__ void e2m1_codes(uint32_t w, uint32_t t0, uint32_t t1, uint32_t& lo, uint32_t& hi) {
  lo = bfi32(0x80808080u, w << 4, __builtin_amdgcn_perm(t1, t0, w & 0x07070707u));
  hi = bfi32(0x80808080u, w, __builtin_amdgcn_perm(t1, t0, (w >> 4) & 0x07070707u));
}
// magnitude table with the block exponent e = b - 127 folded in (every nonzero entry + 4 e; no byte under- or
// overflows for |e| <= 13, so whole-word arithmetic is byte-wise)
__device__ __forceinline__ void e2m1_table(uint32_t b, uint32_t& t0, uint32_t& t1) {
  const int e = (int)b - 127;
  const uint32_t u = (uint32_t)__mul24(e, 0x010101);
  t0 = E2M1_T0 + (u << 10);
  t1 = E2M1_T1 + (u << 2) + ((uint32_t)e << 26);
}
// codes lo / hi of one input word -> 4 fp16 pairs (elements 2j, 2j + 1), low bytes zero
__device__ __forceinline__ uint32_t f16_pair(uint32_t lo, uint32_t hi, int j) {
  return __builtin_amdgcn_perm(hi, lo, 0x040C000Cu + (uint32_t)j * 0x01000100u);
}

// The widening runs on the same SIMDs as the WMMAs, and a WMMA holds its SIMD's issue for its whole duration, so
// every VALU op here costs WMMA throughput once the K loop saturates the matrix unit: int8 weights are widened
// with as few ops as possible (exact, bit-identical to the plain conversions).
// sc: block-scale bits of the chunk (NVF4: two e4m3 bytes for elements 0..15 / 16..31, MXF4: one exponent byte)
template <DT W, DT C>
__device__ __forceinline__ void widen(const uint4& in, uint4* out, uint32_t sc = 0) {
  const uint32_t w[4] = {in.x, in.y, in.z, in.w};
  if constexpr (W == DT::NVF4 && C == DT::F16) {
    // codes -> fp16 e2m1 values, times the block scale (e4m3 -> fp16 exactly); e2m1 x e4m3 needs at most 5 mantissa
    // bits and stays within [2^-10, 2688], so the fp16 product is exact
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    typedef float f2 __attribute__((ext_vector_type(2)));
    const f2 sf = __builtin_amdgcn_cvt_pk_f32_fp8((int)sc, false);
    const uint32_t sh = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(sf.x, sf.y));
    const h2 s0 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(sh, sh, 0x01000100u));
    const h2 s1 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(sh, sh, 0x03020302u));
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e2m1_codes(w[i], E2M1_T0, E2M1_T1, lo, hi);
#pragma unroll
      for (int j = 0; j < 4; j++)
        o[i * 4 + j] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, f16_pair(lo, hi, j)) * (i < 2 ? s0 : s1));
    }
#pragma unroll
    for (int q = 0; q < 4; q++) out[q] = uint4{o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]};
  } else if constexpr (W == DT::MXF4 && C == DT::F16) {
    uint32_t t0, t1, o[16];
    e2m1_table(sc & 0xFF, t0, t1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e2m1_codes(w[i], t0, t1, lo, hi);
#pragma unroll
      for (int j = 0; j < 4; j++) o[i * 4 + j] = f16_pair(lo, hi, j);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) out[q] = uint4{o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]};
  } else if constexpr (dt_fp4(W) && C == DT::BF16) {
    // codes -> exact fp32 (bf8 converts), NVF4: times the e4m3 block scale in fp32 (exact: <= 6 significant bits),
    // MXF4: exponent folded into the table; bf16 = high halves paired by one byte permute
    typedef float f2 __attribute__((ext_vector_type(2)));
    uint32_t t0 = E2M1_T0, t1 = E2M1_T1;
    if constexpr (W == DT::MXF4) e2m1_table(sc & 0xFF, t0, t1);
    f2 sf = {1.f, 1.f};
    if constexpr (W == DT::NVF4) sf = __builtin_amdgcn_cvt_pk_f32_fp8((int)sc, false);
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e2m1_codes(w[i], t0, t1, lo, hi);
      f2 a = __builtin_amdgcn_cvt_pk_f32_bf8((int)lo, false), b = __builtin_amdgcn_cvt_pk_f32_bf8((int)hi, false);
      f2 c = __builtin_amdgcn_cvt_pk_f32_bf8((int)lo, true), d = __builtin_amdgcn_cvt_pk_f32_bf8((int)hi, true);
      if constexpr (W == DT::NVF4) {
        const float s = i < 2 ? sf.x : sf.y;
        a *= s; b *= s; c *= s; d *= s;
      }
      // a = elements (0, 2), b = (1, 3), c = (4, 6), d = (5, 7)
      o[i * 4 + 0] = __builtin_amdgcn_perm(__float_as_uint(b.x), __float_as_uint(a.x), 0x07060302u);
      o[i * 4 + 1] = __builtin_amdgcn_perm(__float_as_uint(b.y), __float_as_uint(a.y), 0x07060302u);
      o[i * 4 + 2] = __builtin_amdgcn_perm(__float_as_uint(d.x), __float_as_uint(c.x), 0x07060302u);
      o[i * 4 + 3] = __builtin_amdgcn_perm(__float_as_uint(d.y), __float_as_uint(c.y), 0x07060302u);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) out[q] = uint4{o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]};
  } else if constexpr (W == DT::MXF4 && C == DT::FP8) {
    // bf8 codes in element order (the WMMA takes them as e5m2 against e4m3 activations)
    uint32_t t0, t1, o[8];
    e2m1_table(sc & 0xFF, t0, t1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e2m1_codes(w[i], t0, t1, lo, hi);
      o[i * 2] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
      o[i * 2 + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
    }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == C) {
    out[0] = in;
  } else if constexpr (W == DT::I8 && C == DT::F16) {
    // fp16 0x64uu = 1024 + u exactly: with u = w + 128 (byte-wise xor) one byte permute builds two of them and one
    // packed subtraction of 1152 leaves w (1.25 ops per weight instead of ~3)
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 bias = {(_Float16)-1152.f, (_Float16)-1152.f};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t x = w[i] ^ 0x80808080u;
      o[i * 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x04010400u)) + bias);
      o[i * 2 + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, x, 0x04030402u)) + bias);
    }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == DT::I8 && C == DT::BF16) {
    // sign-extending byte extracts, exact fp32 converts, then the high halves of two floats paired by one byte
    // permute (bf16 has too few mantissa bits for the fp16 trick)
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float f0 = (float)(((int)(w[i] << 24)) >> 24), f1 = (float)(((int)(w[i] << 16)) >> 24);
      const float f2 = (float)(((int)(w[i] << 8)) >> 24), f3 = (float)(((int)w[i]) >> 24);
      o[i * 2] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
      o[i * 2 + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == DT::FP8 && (C == DT::BF16 || C == DT::F16)) {
    // two e4m3 -> two exact fp32 per instruction; fp16 packs them with one round-toward-zero convert, bf16 keeps the
    // high halves (both exact: e4m3 has 3 mantissa bits and its range fits fp16 including the subnormals)
    typedef float f2 __attribute__((ext_vector_type(2)));
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const f2 v = j == 0 ? __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], false)   // bytes 0, 1
                            : __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], true);   // bytes 2, 3
        if constexpr (C == DT::BF16)
          o[i * 2 + j] = __builtin_amdgcn_perm(__float_as_uint(v.y), __float_as_uint(v.x), 0x07060302u);
        else
          o[i * 2 + j] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(v.x, v.y));
      }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == DT::FP8B && C == DT::BF16) {
    // as FP8, times the block's power of two in fp32 (exact: 4 significant bits, far inside the normal range)
    typedef float f2 __attribute__((ext_vector_type(2)));
    const float s = __uint_as_float(sc << 23);
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const f2 v = (j == 0 ? __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], false) : __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], true)) * s;
        o[i * 2 + j] = __builtin_amdgcn_perm(__float_as_uint(v.y), __float_as_uint(v.x), 0x07060302u);
      }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == DT::I4 && C == DT::F16) {
    // u = nibble ^ 8 (0..15) in the mantissa of fp16 0x6400: low nibble of a byte -> 1024 + u, high nibble (left in
    // place) -> 1024 + 16 u; one packed fma with per-half constants leaves the signed values exactly
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 mul = {(_Float16)1.f, (_Float16)0.0625f}, add = {(_Float16)-1032.f, (_Float16)-72.f};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t x = w[i] ^ 0x88888888u;
#pragma unroll
      for (int j = 0; j < 4; j++) {  // byte j -> elements 2j (low nibble, low half), 2j + 1 (high nibble)
        const uint32_t t = (__builtin_amdgcn_perm(0u, x, 0x0C000C00u + j * 0x00010001u) & 0x00F0000Fu) | 0x64006400u;
        o[i * 4 + j] = __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(__builtin_bit_cast(h2, t), mul, add));
      }
    }
#pragma unroll
    for (int q = 0; q < 4; q++) out[q] = uint4{o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]};
  } else if constexpr (W == DT::I4 && C == DT::BF16) {
    // sign-extending nibble extracts, exact fp32 converts, high halves paired by one byte permute
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float a = (float)(((int)(w[i] << (28 - 8 * j))) >> 28), b = (float)(((int)(w[i] << (24 - 8 * j))) >> 28);
        o[i * 4 + j] = __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
      }
#pragma unroll
    for (int q = 0; q < 4; q++) out[q] = uint4{o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]};
  } else if constexpr (W == DT::I4 && C == DT::I8) {
    // each nibble moved to the high half of its byte is 16 n as int8: no sign extension needed; the epilogue scales
    // the accumulators by 1 / 16 (I4_KS), which is exact (|acc| <= 16 * 8 * 128 * K stays far below 2^31)
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t lo = (w[i] << 4) & 0xF0F0F0F0u, hi = w[i] & 0xF0F0F0F0u;  // 16 x nibbles 0,2,4,6 / 1,3,5,7
      o[i * 2] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);                   // nibbles 0,1,2,3
      o[i * 2 + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);               // nibbles 4,5,6,7
    }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  } else if constexpr (W == DT::I4 && C == DT::FP8) {
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t lo = w[i] & 0x0F0F0F0Fu, hi = (w[i] >> 4) & 0x0F0F0F0Fu;  // nibbles 0,2,4,6 / 1,3,5,7
      o[i * 2] = nib4_fp8(__builtin_amdgcn_perm(hi, lo, 0x05010400u));          // nibbles 0,1,2,3
      o[i * 2 + 1] = nib4_fp8(__builtin_amdgcn_perm(hi, lo, 0x07030602u));      // nibbles 4,5,6,7
    }
    out[0] = uint4{o[0], o[1], o[2], o[3]};
    out[1] = uint4{o[4], o[5], o[6], o[7]};
  }
}
// accumulator scale of a weight widening (int4 -> int8 widens to 16 n)
template <DT C, DT W>
constexpr float I4_KS = (C == DT::I8 && W == DT::I4) ? 0.0625f : 1.f;

// ---------------- epilogues ----------------
struct EpiArgs {
  void* out; int64_t ldo; int mode; int act; const float* bias; const float* gate; const float* sx; const float* sw;
  int M, N;
  const bf16_t* lx; const bf16_t* lw; int lr;  // low-rank tail (runtime LoRA): + lx[M, lr] lw[N, lr]^T
  const bf16_t* resid;                         // OutMode::ResidBF16: bf16 residual, same layout as out
  const float* post;                           // ResidGateF32: + post[n] after the gated add
};

// Implicit-GEMM convolution (k_gemm CV): X rows are output pixels and the K axis is (tap, input channel) with the
// weights [Cout][kh * kw][Cin], so a 64-byte K tile (32 channels, Cin % 32 == 0) never straddles a tap. Every X chunk
// of a K tile reads 16 bytes of one input pixel (zeros outside the image: padding), optionally through a fused
// nearest 2x upsampling of the input.
struct ConvGeo {
  int W, Hs, Ws, Wo, stride, pad_t, pad_l, ups, kw, tpt;  // Hs / Ws: (upsampled) source size, tpt: K tiles per tap
  uint32_t cinb, nrec;                                   // input pixel stride and total input size in bytes
};

// GELU(erf): gelu_erf_nr (kcommon.h)
__device__ __forceinline__ float apply_act(float v, int a) {
  switch (a) {
    case 1: return gelu_tanh(v);
    case 2: return gelu_erf_nr(v);
    case 3: return silu(v);
    default: return v;
  }
}

// ---------------- kernel ----------------
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
constexpr int RSRC_FLAGS = 0x31004000;  // gfx12 raw buffer: 32-bit format, out-of-range reads return 0
constexpr uint32_t OOB = 0x80000000u;

__device__ __forceinline__ uint4 bload(__amdgpu_buffer_rsrc_t r, uint32_t off) {
  const v4u v = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
  return uint4{v.x, v.y, v.z, v.w};
}
template <int BYTES>
__device__ __forceinline__ uint32_t bload_s(__amdgpu_buffer_rsrc_t r, uint32_t off) {
  if constexpr (BYTES == 2) return __builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 0);
  else return __builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
// Workgroup barrier that waits only for this wave's LDS accesses. (A workgroup fence restricted to LDS still compiles
// to a wait for every outstanding global load on gfx12, which left the global prefetch half an iteration to land.)
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}

// K-loop LDS tiles: 64 bytes (four 16-byte chunks) per row, chunks XOR-swizzled by (row >> 1) & 3 so that any 8
// consecutive rows at one chunk (fragment reads) and any 2 whole rows (tile writes) cover a 128-byte bank window
constexpr int RB = 64;
__device__ __forceinline__ int la(int row, int chunk) { return row * RB + ((chunk ^ ((row >> 1) & 3)) << 4); }

// rows of the fused-QKV epilogue tile in LDS are swizzled by 16-byte chunks so that 16 consecutive rows at one
// chunk, 16 chunks of one row and rows {8 g + i} at one chunk all hit distinct banks
__device__ __forceinline__ int qkv_swz(int r) { return (r ^ (r >> 3)) & 15; }

// 4 floats -> out, p = element offset. The convolution kernels (CV) only use ResidBF16 here (their StoreBF16 goes
// through the bf16 staging path); keeping that case out of the GEMM instantiations keeps their epilogue within the
// full-unroll budget (one more case left the accumulators dynamically indexed, in scratch).
template <bool CV, bool POST = false>
__device__ __forceinline__ void out4(const EpiArgs& e, int64_t p, int n, float4 v) {
  if constexpr (POST) {  // ResidGateF32 + post (EPI 3)
    // the rounding of the former separate pass: the gated sum first (as the plain ResidGateF32 case computes it), then
    // + post; no reassociation of the two additions here (an empty asm barrier instead kept the epilogue loop rolled)
#pragma clang fp reassociate(off)
    float4* q = (float4*)((float*)e.out + p);
    const float4 g = *(const float4*)(e.gate + n);
    float4 o = *q;
    o.x += g.x * v.x; o.y += g.y * v.y; o.z += g.z * v.z; o.w += g.w * v.w;
    const float4 pv = *(const float4*)(e.post + n);
    o.x += pv.x; o.y += pv.y; o.z += pv.z; o.w += pv.w;
    *q = o;
    return;
  }
  if constexpr (CV) {
    const uint2 r = *(const uint2*)(e.resid + p);
    v.x += __uint_as_float(r.x << 16); v.y += __uint_as_float(r.x & 0xffff0000u);
    v.z += __uint_as_float(r.y << 16); v.w += __uint_as_float(r.y & 0xffff0000u);
    *(uint2*)((bf16_t*)e.out + p) = uint2{pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
    return;
  }
  switch (e.mode) {
    case (int)OutMode::StoreBF16: *(uint2*)((bf16_t*)e.out + p) = uint2{pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)}; break;
    case (int)OutMode::AddBF16: {
      bf16_t* q = (bf16_t*)e.out + p;
      const uint2 o = *(const uint2*)q;
      v.x += __uint_as_float(o.x << 16); v.y += __uint_as_float(o.x & 0xffff0000u);
      v.z += __uint_as_float(o.y << 16); v.w += __uint_as_float(o.y & 0xffff0000u);
      *(uint2*)q = uint2{pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
      break;
    }
    case (int)OutMode::StoreF32: *(float4*)((float*)e.out + p) = v; break;
    case (int)OutMode::AddF32: {
      float4* q = (float4*)((float*)e.out + p);
      float4 o = *q;
      o.x += v.x; o.y += v.y; o.z += v.z; o.w += v.w;
      *q = o;
      break;
    }
    default: {  // ResidGateF32
      float4* q = (float4*)((float*)e.out + p);
      const float4 g = *(const float4*)(e.gate + n);
      float4 o = *q;
      o.x += g.x * v.x; o.y += g.y * v.y; o.z += g.z * v.z; o.w += g.w * v.w;
      *q = o;
    }
  }
}

// One BM x BN output tile per workgroup (grouped raster: `group` M tiles per column of N tiles).
// Kel = K in elements. One LDS K-tile row is 64 bytes of the compute type.
// EPI: 0 plain epilogue, 1 paired gate/up GLU, 2 fused QKV norm / RoPE / V transpose (BM = 128, BN % 128 == 0),
// 3 the gated fp32 residual with a vector added after it (ResidGateF32 + GemmOut::post; its own instantiations, so that
// the plain epilogue's code, which sits at LLVM's full-unroll budget, stays as it is).
// LT: low-rank tail (runtime LoRA branch, epi.lx / lw / lr) after the main K loop.
// SB: one LDS K-tile buffer instead of two (refilled between two barriers per K tile) and at most 240 VGPRs, so that
// three 8-wave workgroups (6 waves per SIMD) fit on a WGP instead of two; the extra resident waves hide the per-tile
// prologue / epilogue (EPI 0 / 1 without LT only).
// GR: grouped launch over several problems sharing N, K, types and strides (MoE experts): workgroup b belongs to the
// problem p with gp[p].t0 <= b < gp[p + 1].t0, which supplies its own X, W, scales, output and M, and optionally X rows
// by index (xrow: the gather of the routed tokens) and output rows by index (orow: the scatter to the pair rows).
// CV: implicit-GEMM convolution (geometry cv, see ConvGeo); X is the NHWC input, M = output pixels.
#ifndef CV_DIRECT
#define CV_DIRECT 1
#endif
// RN: N is not a multiple of BN (launched for those only): the K loop is versioned on the wave's columns below N.
// asm K loop (k_gemm AS): generated statements and their operand types
typedef uint32_t gk_v32u __attribute__((ext_vector_type(32)));
typedef uint32_t gk_v16u __attribute__((ext_vector_type(16)));
typedef uint32_t gk_v8u __attribute__((ext_vector_type(8)));
template <int BM, int BN, int WM, int WN>
constexpr bool TILE_OK = (BM == 128 && BN == 256 && WM == 2 && WN == 4) || (BM == 128 && BN == 128 && WM == 2 && WN == 4) ||
                         (BM == 256 && BN == 128 && WM == 4 && WN == 2) || (BM == 64 && BN == 128 && WM == 2 && WN == 4) ||
                         (BM == 192 && BN == 96 && WM == 4 && WN == 3);
// conv tiles with an asm K loop (gen_gemm_kloop.py cv variants): single buffer 128 x 256, 256 x 128, 192 x 96
template <int BM, int BN, int WM, int WN>
constexpr bool CV_TILE_OK = (BM == 128 && BN == 256 && WM == 2 && WN == 4) || (BM == 256 && BN == 128 && WM == 4 && WN == 2) ||
                            (BM == 192 && BN == 96 && WM == 4 && WN == 3);
#include "gemm_kloop.inc"

// f(integral_constant<int, min(v, N)>) for a runtime 0 <= v (loop versioning on a small wave-uniform count)
template <int N, class F>
__device__ __forceinline__ void with_count(int v, F&& f) {
  if constexpr (N == 0) f(std::integral_constant<int, 0>{});
  else if (v >= N) f(std::integral_constant<int, N>{});
  else with_count<N - 1>(v, f);
}

template <DT C, DT W, int BM, int BN, int WM, int WN, int EPI, bool LT, bool SB, bool GR = false, bool CV = false,
          bool RN = false, int AS = 0>
__global__ void __launch_bounds__(WM* WN * 32) __attribute__((amdgpu_waves_per_eu(CV && BM == 192 && AS ? 12 : SB ? 6 : 1)))
    k_gemm(const uint8_t* __restrict__ X_, int64_t ldxb, const uint8_t* __restrict__ Wt_, int64_t ldwb,
           const uint8_t* __restrict__ Ws_, int64_t ldsc, int M_, int N, int Kel, EpiArgs epi_, int group, QKVEpi qe,
           const GemmProb* gp, int ngp, ConvGeo cv) {
  const uint8_t* X = X_;
  const uint8_t* Wt = Wt_;
  const uint8_t* Ws = Ws_;
  int M = M_;
  EpiArgs epi = epi_;
  int tile0 = blockIdx.x;
  const int* xrow = nullptr;  // GR: X row / output row of each problem row (nullptr = in order)
  const int* orow = nullptr;
  if constexpr (GR) {
    int lo = 0, hi = ngp - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (gp[mid].t0 <= (int)blockIdx.x) lo = mid;
      else hi = mid - 1;
    }
    const GemmProb g = gp[lo];
    X = (const uint8_t*)g.x;
    Wt = (const uint8_t*)g.w;
    Ws = g.wsc;
    M = g.M;
    epi.out = g.out;
    epi.sw = g.sw;
    epi.M = g.M;
    tile0 = blockIdx.x - g.t0;
    xrow = g.xrow;
    orow = g.orow;
    if constexpr (CTr<C>::QX) epi.sx = g.sx;  // (16-bit activations: no row scales)
  }
  static_assert(!SB || (EPI != 2 && !LT), "single-buffer K loop: plain / GLU epilogues only");
  constexpr bool PAIRED = EPI == 1;
  constexpr int NW = WM * WN, NT = NW * 32;
  constexpr int WTM = BM / WM, WTN = BN / WN, TM = WTM / 16, TN = WTN / 16;
  constexpr int ELEMS = 64 * 8 / bits_of(C);       // K elements per LDS tile row
  constexpr int XB = 64;                            // X bytes per tile row
  constexpr int WB = ELEMS * bits_of(W) / 8;        // W bytes per tile row (16, 32 or 64)
  constexpr int E = 64 / WB;                        // widening factor
  constexpr int XCH = BM * (XB / 16), WCH = BN * (WB / 16), CHUNKS = XCH + WCH;
  constexpr int CPT = (CHUNKS + NT - 1) / NT;
  static_assert(XCH % NT == 0, "X chunks must fill whole thread rounds");
  static_assert(EPI != 2 || (BM == 128 && BN % 128 == 0 && NT % 16 == 0), "fused QKV epilogue tile");
  constexpr int BUFB = (BM + BN) * RB;              // one K-loop buffer
  constexpr int STW = 32 * WTN;                     // per-wave epilogue staging bytes (EPI 0 / 1, after the K loop)
  constexpr int EPB = EPI == 2 ? BM * BN * 2 : NW * STW;
  constexpr int NBUF = SB ? 1 : 2;
  constexpr int SMB = NBUF * BUFB > EPB ? NBUF * BUFB : EPB;
  __shared__ __attribute__((aligned(16))) uint8_t smem[SMB];
  uint8_t(*sm)[BUFB] = reinterpret_cast<uint8_t(*)[BUFB]>(smem);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave % WM, wn = wave / WM;
  const int ntm = (M + BM - 1) / BM, ntn = (N + BN - 1) / BN;
  const int tile = tile0, per = group * ntn, first = (tile / per) * group, gsz = min(ntm - first, group);
  const int m0 = (first + (tile % per) % gsz) * BM, n0 = ((tile % per) / gsz) * BN;
  const int Kxb = Kel * bits_of(C) / 8, Kwb = Kel * bits_of(W) / 8;
  const __amdgpu_buffer_rsrc_t rx =
      __builtin_amdgcn_make_buffer_rsrc((void*)X, 0, CV ? (int)cv.nrec : GR && xrow ? 0x7fffffff : (int)((int64_t)(M - 1) * ldxb + Kxb),
                                        RSRC_FLAGS);
  const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc((void*)Wt, 0, (int)((int64_t)(N - 1) * ldwb + Kwb), RSRC_FLAGS);
  // FP4 block scales: SCB bytes per 16-byte weight chunk (= one group of 32 elements), group-major, so the lanes of a
  // wave (consecutive rows) read one contiguous run instead of one cache line each
  // FP8B: one byte per 32 rows x 32 columns, row-block-major ((n / 32) * ldsc + k / 32); every chunk of a K tile lies
  // in one 32-column block (16-bit compute: 32 elements per tile row)
  constexpr bool B8 = W == DT::FP8B;
  constexpr bool BS = dt_fp4(W) || B8;
  constexpr int BLK = dt_fp4(W) ? dt_block(W) : 32, SCB = 32 / BLK;
  static_assert(!B8 || C == DT::BF16, "FP8B: bf16 compute");
  const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
      (void*)Ws, 0, B8 ? (int)((int64_t)((N + 31) / 32) * ldsc) : BS ? (int)((int64_t)(Kel / 32) * ldsc) : 0, RSRC_FLAGS);

  // per-thread chunk geometry: chunk c of a step is X row (tid / 4 + c * NT / 4) for c < CX, else W row
  // ((tid + (c - CX) * NT) / (WB / 16)); LDS and global offsets are a per-thread base plus a constant (LDS) or
  // uniform (global) multiple of c, since the swizzle term only depends on tid
  constexpr int CX = XCH / NT, WCPR = WB / 16;   // X chunk rounds, W chunks per row
  constexpr int XRS = NT / 4, WRS = NT / WCPR;   // rows advanced per chunk round
  const int xcol = (tid & 3) * 16, wcol = (tid % WCPR) * 16;
  const int sX = la(tid >> 2, tid & 3);
  const int sW = [&] {
    const int row = BM + tid / WCPR, cb = (tid % WCPR) * E;
    return la(row, cb) - (E > 1 ? ((cb ^ ((row >> 1) & 3)) & (E - 1)) << 4 : 0);
  }();
  auto soff = [&](int c) __attribute__((always_inline)) { return c < CX ? sX + c * XRS * RB : sW + (c - CX) * WRS * RB; };
  // global offsets of this thread's first X / W row (rows past M / N fall outside the buffer range and read zeros)
  const uint32_t gX = (uint32_t)((int64_t)(m0 + (tid >> 2)) * ldxb + xcol), gW = (uint32_t)((int64_t)(n0 + tid / WCPR) * ldwb + wcol);
  const uint32_t xstr = (uint32_t)(XRS * ldxb), wstr = (uint32_t)(WRS * ldwb);
  static_assert(!B8 || WRS % 32 == 0, "FP8B: chunk rounds advance whole row blocks");
  const uint32_t gS = B8   ? (uint32_t)((int64_t)((n0 + tid / WCPR) >> 5) * ldsc)
                      : BS ? (uint32_t)((int64_t)(n0 + tid / WCPR) * SCB + (int64_t)(2 * wcol / 32) * ldsc) : 0;
  const uint32_t sstr = B8 ? (uint32_t)((WRS / 32) * ldsc) : BS ? (uint32_t)(WRS * SCB) : 0;

  const int KTN = (Kxb + XB - 1) / XB;
  // GR: per X chunk the offset of its source row (xrow: gathered, rows past M at OOB; else in order)
  uint32_t gXr[GR ? CX : 1];
  if constexpr (GR) {
#pragma unroll
    for (int c = 0; c < CX; c++) {
      const int m = m0 + (tid >> 2) + c * XRS;
      gXr[c] = !xrow ? gX + (uint32_t)c * xstr : m < M ? (uint32_t)((int64_t)xrow[m] * ldxb + xcol) : OOB;
    }
  }
  // CV: per X chunk the source position of tap (0, 0) (rows past M get a position that fails the bounds check), and
  // the tap / channel tile of the next K tile to load (G_LOAD is called with S = 0, 1, 2, ... in order)
  int cvy[CV ? CX : 1], cvx[CV ? CX : 1];
  int cv_ky = 0, cv_kx = 0, cv_ct = 0;
  if constexpr (CV) {
#pragma unroll
    for (int c = 0; c < CX; c++) {
      const int m = m0 + (tid >> 2) + c * XRS, oy = m / cv.Wo, ox = m - oy * cv.Wo;
      cvy[c] = m < M ? oy * cv.stride - cv.pad_t : -0x10000000;
      cvx[c] = ox * cv.stride - cv.pad_l;
    }
  }
  // K tile S -> registers (the K tail and S >= KTN read zeros)
#define G_LOAD(DST, S)                                                                                 \
  {                                                                                                    \
    const bool kx_ = CV ? (S) < KTN : (S) * XB + xcol < Kxb, kw_ = (S) * WB + wcol < Kwb;             \
    _Pragma("unroll") for (int c = 0; c < CPT; c++) {                                                  \
      const bool w_ = c >= CX;                                                                         \
      uint32_t off = w_ ? gW + (uint32_t)(c - CX) * wstr + (uint32_t)((S) * WB)                        \
                        : (GR ? gXr[c < CX ? c : 0] : gX + (uint32_t)c * xstr) + (uint32_t)((S) * XB); \
      bool cok_ = true;                                                                                \
      if constexpr (CV) {                                                                              \
        if (!w_) {                                                                                     \
          const int sy_ = cvy[c < CX ? c : 0] + cv_ky, sx_ = cvx[c < CX ? c : 0] + cv_kx;              \
          cok_ = (uint32_t)sy_ < (uint32_t)cv.Hs && (uint32_t)sx_ < (uint32_t)cv.Ws;                   \
          const int iy_ = cv.ups ? sy_ >> 1 : sy_, ix_ = cv.ups ? sx_ >> 1 : sx_;                      \
          off = (uint32_t)(iy_ * cv.W + ix_) * cv.cinb + (uint32_t)(cv_ct * XB + xcol);                \
        }                                                                                              \
      }                                                                                                \
      DST[c] = bload(w_ ? rw : rx, cok_ && (w_ ? kw_ : kx_) && (CHUNKS % NT == 0 || tid + c * NT < CHUNKS) ? off : OOB); \
      if (BS && w_)                                                                                    \
        DST##_s[c] = bload_s<SCB>(rs, kw_ && (CHUNKS % NT == 0 || tid + c * NT < CHUNKS)              \
                                          ? gS + (uint32_t)(c - CX) * sstr + (uint32_t)(B8 ? (S) : (S) * (ELEMS / 32) * ldsc) : OOB); \
    }                                                                                                  \
    if constexpr (CV) {                                                                                \
      if (++cv_ct == cv.tpt) {                                                                         \
        cv_ct = 0;                                                                                     \
        if (++cv_kx == cv.kw) { cv_kx = 0; ++cv_ky; }                                                  \
      }                                                                                                \
    }                                                                                                  \
  }
  // registers -> LDS (weights widened to the compute type)
#define G_STORE(SRC, BUF)                                                                             \
  _Pragma("unroll") for (int c = 0; c < CPT; c++) {                                                   \
    if (CHUNKS % NT == 0 || tid + c * NT < CHUNKS) {                                                  \
      if (E > 1 && c * NT >= XCH) {                                                                   \
        uint4 wd[E];                                                                                  \
        widen<W, C>(SRC[c], wd, BS ? SRC##_s[c] : 0u);                                                \
        const int so_ = soff(c), sx_ = (so_ >> 7) & (E - 1);                                          \
        _Pragma("unroll") for (int q = 0; q < E; q++) *(uint4*)&sm[BUF][so_ + ((q ^ sx_) << 4)] = wd[q]; \
      } else {                                                                                        \
        *(uint4*)&sm[BUF][soff(c)] = SRC[c];                                                          \
      }                                                                                               \
    }                                                                                                 \
  }

  uint4 stg[CPT];
  uint32_t stg_s[CPT];
  if constexpr (AS) {  // the asm K loop (below) runs its own prologue
  } else if constexpr (SB) {  // prologue: K tile 0 to LDS, tile 1 in flight
    G_LOAD(stg, 0);
    G_STORE(stg, 0);
    G_LOAD(stg, 1);
  } else {  // prologue: the first two K tiles in flight together
    uint4 stg1[CPT];
    uint32_t stg1_s[CPT];
    G_LOAD(stg, 0);
    G_LOAD(stg1, 1);
    G_STORE(stg, 0);
    G_STORE(stg1, 1);
    G_LOAD(stg, 2);
  }

  // Fragment pipeline: the h1 fragments of step s are loaded while the h0 WMMAs run; after the barrier
  // the h0 fragments of step s+1 are loaded while the h1 WMMAs run, so no wave idles on LDS latency
  // after the barrier. Global data runs two steps ahead (buffer s&1 is refilled with step s+2 as soon
  // as every wave has its h1 fragments of step s in registers).
  // NM / NN (constants in the K loop's scope): this wave's 16-row / 16-column subtiles that take part; TM / TN, except
  // that the K loop is versioned on the wave's subtiles that hold rows / columns (wave-uniform) where tiles are often
  // partly empty: GR rows (ragged experts leave most of their last M tile empty) and RN columns (a 96-channel conv
  // leaves a quarter of a 128-column tile empty). The WMMAs and fragment reads of empty subtiles are not issued
  // and no branch enters the loop; rows past M / columns past N are never stored, and the other accumulators see the
  // same operands in the same K order (bit-identical).
  const int tmv = GR ? max(0, min(TM, (M - m0 - __builtin_amdgcn_readfirstlane(wm) * WTM + 15) >> 4)) : TM;
  const int tnv = RN ? max(0, min(TN, (N - n0 - __builtin_amdgcn_readfirstlane(wn) * WTN + 15) >> 4)) : TN;
  uint4 f0a[TN], f0b[TM], f1a[TN], f1b[TM];
#define LDF(FA, FB, BUF, H)                                                                                   \
  {                                                                                                           \
    const int ch_ = (lane >> 4) + (H) * 2;                                                                    \
    _Pragma("unroll") for (int tn = 0; tn < NN; tn++) FA[tn] =                                                \
        *(const uint4*)&sm[BUF][la(BM + wn * WTN + tn * 16 + (lane & 15), ch_)];                              \
    _Pragma("unroll") for (int tm = 0; tm < NM; tm++) FB[tm] =                                                \
        *(const uint4*)&sm[BUF][la(wm * WTM + tm * 16 + (lane & 15), ch_)];                                   \
  }
#define MMA(FA, FB)                                                                                           \
  _Pragma("unroll") for (int tn = 0; tn < NN; tn++)                                                           \
      _Pragma("unroll") for (int tm = 0; tm < NM; tm++) mma<C, W == DT::MXF4>(acc[tn][tm], FA[tn], FB[tm]);

  typename CTr<C>::Acc acc[TN][TM];
#pragma unroll
  for (int i = 0; i < TN; i++)
#pragma unroll
    for (int j = 0; j < TM; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0;

  // epilogue on accumulators AV(tn, tm) (scaled by sx / sw from `e`, which are null when they are in real units).
  // EPI 0 / 1 stage the results per wave in LDS so that global accesses cover whole row segments (two lanes per
  // token row segment of 16 bytes each instead of 16 tokens x 16 bytes per store instruction).
  auto epilogue = [&](const EpiArgs& e, auto&& AV) __attribute__((always_inline)) {
    const int ln = lane;
    // output row of tile row mm (< M): GR scatter by orow, else mm
    auto orw = [&](int mm) __attribute__((always_inline)) -> int64_t {
      if constexpr (GR) {
        if (orow) return orow[mm];
      }
      return mm;
    };
    // activation scale of tile row mm (< M): quantised grouped rows gathered by xrow take their source row's
    auto sxr = [&](int mm) __attribute__((always_inline)) -> int {
      if constexpr (GR && CTr<C>::QX) {
        if (xrow) return xrow[mm];
      }
      return mm;
    };
    uint8_t* const stw = smem + wave * STW;  // this wave's staging area (EPI 0 / 1)
    if constexpr (CV && CV_DIRECT) {
      // convolutions: every lane holds 8 consecutive output channels of one pixel per subtile; stored straight from
      // registers (16 bytes per lane, + the bf16 residual read the same way), same values as the staged path
#pragma unroll
      for (int tm = 0; tm < TM; tm++) {
        const int m = m0 + wm * WTM + tm * 16 + (lane & 15);
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
          const int n = n0 + wn * WTN + tn * 16 + (lane >> 4) * 8;
          const auto av = AV(tn, tm);
          float v[8];
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = (float)av[i];
          if (m < M && n < N) {
            if (e.bias) {
#pragma unroll
              for (int i = 0; i < 8; i++) v[i] += e.bias[n + i];
            }
            const int64_t p = (int64_t)m * e.ldo + n;
            if (e.mode == (int)OutMode::ResidBF16) {
              const uint4 r = *(const uint4*)(e.resid + p);
              const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
              for (int i = 0; i < 4; i++) {
                v[2 * i] += __uint_as_float(rw[i] << 16);
                v[2 * i + 1] += __uint_as_float(rw[i] & 0xffff0000u);
              }
            }
            store8_bf((bf16_t*)e.out + p, v);
          }
        }
      }
      return;
    }
    if constexpr (EPI != 2) lds_barrier();   // every wave is done with the K-loop buffers
    if constexpr (EPI == 2) {
      constexpr int HD = 128, CPR = BN / 8;  // head dim, 16-byte chunks per tile row
      bf16_t* T = (bf16_t*)smem;
      lds_barrier();  // every wave is done with the K-loop buffers
      // 1. scaled accumulators -> bf16 tile [BM][BN] (exactly the values the unfused path stores)
#pragma unroll
      for (int tm = 0; tm < TM; tm++) {
        const int r = wm * WTM + tm * 16 + (lane & 15), m = m0 + r;
        const float s = e.sx ? (m < M ? e.sx[sxr(m)] * I4_KS<C, W> : 0.f) : 1.f;
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
          const int nl = wn * WTN + tn * 16 + (lane >> 4) * 8, n = n0 + nl;
          const auto av = AV(tn, tm);
          float v[8];
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = (float)av[i] * s;
          if (e.sw) {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] *= e.sw[n + i];
          }
          if (e.bias) {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] += e.bias[n + i];
          }
          store8_bf(T + (r * CPR + ((nl >> 3) ^ qkv_swz(r))) * 8, v);
        }
      }
      lds_barrier();
      const int Hk = qe.Hk ? qe.Hk : qe.H, nq = qe.H * HD, nk = Hk * HD;
      const int region = n0 < nq ? 0 : n0 < nq + nk ? 1 : n0 < nq + 2 * nk ? 2 : 3;
      const int hbase = region == 0 ? n0 / HD : (n0 - nq) / HD;
      if (region == 3) {
        // 2c. plain columns (bf16 as stored by the unfused path)
        for (int it = tid; it < BM * CPR; it += NT) {
          const int r = it / CPR, ch = it % CPR, m = m0 + r;
          if (m < M)
            *(uint4*)(qe.rest + (int64_t)m * qe.ld_rest + (n0 - nq - 2 * nk) + ch * 8) =
                *(const uint4*)(T + (r * CPR + (ch ^ qkv_swz(r))) * 8);
        }
      } else if (region < 2) {
        // 2a. q / k: 16 lanes per (row, head), lane j holds dims 8j..8j+7; RoPE partner dims in lane j ^ 8
        const int j = lane & 15;
        const float* wn_ = region == 0 ? qe.qw : qe.kw;
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) wv[i] = wn_ ? wn_[8 * j + i] : 1.f;
        bf16_t* yb = region == 0 ? qe.q : qe.k;
        int8_t* y8 = region == 0 ? qe.q8 : qe.k8;
        float* ys = region == 0 ? qe.sq : qe.sk;
        const int64_t ldy = region == 0 ? qe.ldq : qe.ldk;
        for (int it = tid >> 4; it < BM * (BN / HD); it += NT / 16) {
          const int r = it % BM, hh = it / BM, m = m0 + r;
          float x[8];
          load8_bf(T + (r * CPR + ((hh * 16 + j) ^ qkv_swz(r))) * 8, x);
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) ss += x[i] * x[i];
          ss += xor16<1>(ss); ss += xor16<2>(ss); ss += xor16<4>(ss); ss += xor16<8>(ss);
          if (wn_) {
            const float rs = rsqrtf(ss / HD + qe.eps);
#pragma unroll
            for (int i = 0; i < 8; i++) x[i] *= rs * wv[i];
          }
          float o[8];
          if (qe.cs && qe.rope_il) {
            // interleaved pairs: lane j holds pairs 4j..4j+3 (dims 2p, 2p + 1 side by side)
            const float* cp = qe.cs + ((int64_t)(m < M ? m : 0) * (HD / 2) + 4 * j) * 2;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
              const float2 c = *(const float2*)(cp + i);
              o[i] = x[i] * c.x - x[i + 1] * c.y;
              o[i + 1] = x[i + 1] * c.x + x[i] * c.y;
            }
          } else if (qe.cs) {
            const float* cp = qe.cs + ((int64_t)(m < M ? m : 0) * (HD / 2) + (j & 7) * 8) * 2;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              const float y = xor16<8>(x[i]);
              const float2 c = *(const float2*)(cp + 2 * i);
              o[i] = j < 8 ? x[i] * c.x - y * c.y : x[i] * c.x + y * c.y;
            }
          } else {
#pragma unroll
            for (int i = 0; i < 8; i++) o[i] = x[i];
          }
          const int64_t off = (int64_t)m * ldy + (int64_t)(hbase + hh) * HD + 8 * j;
          if (y8) {  // int8 with one scale per (row, head)
            float am = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(o[i]));
            am = fmaxf(am, xor16<1>(am)); am = fmaxf(am, xor16<2>(am)); am = fmaxf(am, xor16<4>(am)); am = fmaxf(am, xor16<8>(am));
            const float sc = fmaxf(am / 127.f, 1e-30f), inv = 1.f / sc;
            if (m < M) {
              uint32_t w2[2] = {0, 0};
#pragma unroll
              for (int i = 0; i < 8; i++) w2[i >> 2] |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(o[i] * inv))) << (8 * (i & 3));
              *(uint2*)(y8 + off) = uint2{w2[0], w2[1]};
              if (j == 0) ys[(int64_t)m * (region == 0 ? qe.H : Hk) + hbase + hh] = sc;
            }
          } else if (m < M) {
            store8_bf(yb + off, o);
          }
        }
      } else {
        // 2b. v^T: lane g (0..15) takes rows 8g..8g+7, each half-wave a pair of columns -> two 16-byte runs of keys
        const int g = lane & 15;
        for (int fp = tid >> 4; fp < BN / 2; fp += NT / 16) {
          const int f = 2 * fp;
          uint32_t u[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int r = 8 * g + i;
            u[i] = *(const uint32_t*)(T + (r * CPR + ((f >> 3) ^ qkv_swz(r))) * 8 + (f & 7));
          }
          const uint4 c0 = {__builtin_amdgcn_perm(u[1], u[0], 0x05040100u), __builtin_amdgcn_perm(u[3], u[2], 0x05040100u),
                            __builtin_amdgcn_perm(u[5], u[4], 0x05040100u), __builtin_amdgcn_perm(u[7], u[6], 0x05040100u)};
          const uint4 c1 = {__builtin_amdgcn_perm(u[1], u[0], 0x07060302u), __builtin_amdgcn_perm(u[3], u[2], 0x07060302u),
                            __builtin_amdgcn_perm(u[5], u[4], 0x07060302u), __builtin_amdgcn_perm(u[7], u[6], 0x07060302u)};
          const int fl = n0 - nq - nk + f, h = fl / HD, d = fl % HD, m = m0 + 8 * g;
          bf16_t* p0 = qe.vt + (int64_t)h * qe.vt_hs + (int64_t)d * qe.vt_ds + m;
          bf16_t* p1 = p0 + qe.vt_ds;
          if (m + 8 <= M) {
            *(uint4*)p0 = c0;
            *(uint4*)p1 = c1;
          } else {
            const uint32_t a0[4] = {c0.x, c0.y, c0.z, c0.w}, a1[4] = {c1.x, c1.y, c1.z, c1.w};
            for (int i = 0; i < 8 && m + i < M; i++) {
              p0[i] = (bf16_t)(a0[i >> 1] >> (16 * (i & 1)));
              p1[i] = (bf16_t)(a1[i >> 1] >> (16 * (i & 1)));
            }
          }
        }
      }
      return;
    }

    if constexpr (PAIRED) {
      // gate / up tiles of the same 16 features -> act(gate) * up as 16-bit; per 16-token slice the wave's
      // WTN / 2 outputs per token are staged as WTN / 16 chunks of 16 bytes
      constexpr int CH = WTN / 16, RPI = 32 / CH;
#pragma unroll
      for (int tm = 0; tm < TM; tm++) {
        const int r = ln & 15, m = m0 + wm * WTM + tm * 16 + r;
        const float s = e.sx ? (m < M ? e.sx[sxr(m)] * I4_KS<C, W> : 0.f) : 1.f;
#pragma unroll
        for (int tn = 0; tn < TN; tn += 2) {
          const int nrow = n0 + wn * WTN + tn * 16 + (ln >> 4) * 8;
          const auto g = AV(tn, tm), u = AV(tn + 1, tm);
          float v[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float gs = e.sw && nrow < N ? e.sw[nrow + i] : 1.f, us = e.sw && nrow < N ? e.sw[nrow + 16 + i] : 1.f;
            const float gv = (float)g[i] * s * gs, uv = (float)u[i] * s * us;
            v[i] = e.act == 1 ? situ(gv, uv) : silu(gv) * uv;
          }
          bf16_t* p = (bf16_t*)(stw + (r * CH + ((tn / 2 * 2 + (ln >> 4)) ^ (r & (CH - 1)))) * 16);
          if (e.mode == 1) store8_h(p, v);
          else store8_bf(p, v);
        }
        const int mb = m0 + wm * WTM + tm * 16, nb = (n0 + wn * WTN) / 2;
#pragma unroll
        for (int i = 0; i < 16 / RPI; i++) {
          const int rr = i * RPI + ln / CH, cc = ln % CH, mm = mb + rr, nn = nb + cc * 8;
          const uint4 d = *(const uint4*)(stw + (rr * CH + (cc ^ (rr & (CH - 1)))) * 16);
          if (mm < M && nn < N / 2) *(uint4*)((bf16_t*)e.out + orw(mm) * e.ldo + nn) = d;
        }
      }
      return;
    }

    // plain: scaled values (+ bias, activation) per 16-token slice, staged in LDS and written back as whole row
    // segments: as bf16 for StoreBF16 (WTN / 8 chunks of 8 per token), else as fp32 per half of the wave's features
    // (WTN / 8 chunks of 4 floats per token)
    // CV: conv_gemm passes no row / column scales and no activation; testing them at compile time keeps the
    // epilogue small (with the runtime tests per value it was ~200 KB of branches that the K loops of the other
    // workgroups on the WGP had to share the instruction cache with: 12-11, 6-25 us per tile)
    constexpr int CH = WTN / 8, RPI = 32 / CH;
    const bool sbf = e.mode == (int)OutMode::StoreBF16;
#pragma unroll
    for (int tm = 0; tm < TM; tm++) {
      const int r = ln & 15, m = m0 + wm * WTM + tm * 16 + r;
      const float s = !CV && e.sx ? (m < M ? e.sx[sxr(m)] * I4_KS<C, W> : 0.f) : 1.f;
      const int mb = m0 + wm * WTM + tm * 16;
      auto vals = [&](int tn, float* v) __attribute__((always_inline)) {
        const int n = n0 + wn * WTN + tn * 16 + (ln >> 4) * 8;
        const auto av = AV(tn, tm);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = (float)av[i] * s;
        if (!CV && e.sw && n < N) {
          const float4 w0 = *(const float4*)(e.sw + n), w1 = *(const float4*)(e.sw + n + 4);
          v[0] *= w0.x; v[1] *= w0.y; v[2] *= w0.z; v[3] *= w0.w; v[4] *= w1.x; v[5] *= w1.y; v[6] *= w1.z; v[7] *= w1.w;
        }
        if (e.bias && n < N) {
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] += e.bias[n + i];
        }
        if (!CV && e.act) {
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = apply_act(v[i], e.act);
        }
      };
      if (sbf) {
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
          float v[8];
          vals(tn, v);
          store8_bf((bf16_t*)(stw + (r * CH + ((tn * 2 + (ln >> 4)) ^ (r & (CH - 1)))) * 16), v);
        }
#pragma unroll
        for (int i = 0; i < 16 / RPI; i++) {
          const int rr = i * RPI + ln / CH, cc = ln % CH, mm = mb + rr, nn = n0 + wn * WTN + cc * 8;
          const uint4 d = *(const uint4*)(stw + (rr * CH + (cc ^ (rr & (CH - 1)))) * 16);
          if (mm < M && nn < N) *(uint4*)((bf16_t*)e.out + orw(mm) * e.ldo + nn) = d;
        }
        continue;
      }
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
#pragma unroll
        for (int tn = hh * TN / 2; tn < (hh + 1) * TN / 2; tn++) {
          float v[8];
          vals(tn, v);
          const int c0 = (tn - hh * TN / 2) * 4 + (ln >> 4) * 2;
          *(float4*)(stw + (r * CH + (c0 ^ (r & (CH - 1)))) * 16) = float4{v[0], v[1], v[2], v[3]};
          *(float4*)(stw + (r * CH + ((c0 + 1) ^ (r & (CH - 1)))) * 16) = float4{v[4], v[5], v[6], v[7]};
        }
#pragma unroll
        for (int i = 0; i < 16 / RPI; i++) {
          const int rr = i * RPI + ln / CH, cc = ln % CH, mm = mb + rr, nn = n0 + wn * WTN + hh * WTN / 2 + cc * 4;
          const float4 d = *(const float4*)(stw + (rr * CH + (cc ^ (rr & (CH - 1)))) * 16);
          if (mm < M && nn < N) out4<CV, EPI == 3>(e, orw(mm) * e.ldo + nn, nn, d);
        }
      }
    }
  };

  if constexpr (AS) {
    // hand-scheduled K loop (gen_gemm_kloop.py, AS - 1 = its option): same LDS layout, K tiles and WMMA operands per accumulator in the same
    // K order as KLOOP / KLOOP_SB, so the accumulators are bit-identical; no VALU in the loop: the per-chunk global
    // offsets are constant (rows past M / N out of range), the K advance is the soffset
    // CV: the X chunk offsets follow the tap (recomputed in the loop at tap boundaries as G_LOAD does, from the
    // chunk's tap (0, 0) source position cvy / cvx)
    static_assert(!RN && !LT && (NT == 256 || CV) && !BS, "asm K loop: plain / grouped GEMMs, convolutions");
    static_assert((C == W && E == 1) || (GR && C == DT::BF16 && (W == DT::I8 || W == DT::FP8)),
                  "asm K loop: same-type GEMMs, or grouped bf16 x int8 / fp8 (widened in the loop as widen<>)");
    static_assert(!GR || ((C == DT::BF16 || (C == W && (C == DT::I8 || C == DT::FP8 || C == DT::I4))) && BM == 64),
                  "asm K loop, grouped: bf16 or same-type int8 / fp8 / int4, 64 x 128 tiles");
    static_assert(!CV || (C == DT::BF16 && W == DT::BF16 && SB && AS == 1 && CV_TILE_OK<BM, BN, WM, WN>),
                  "asm K loop, conv: bf16, single buffer, 128 x 256 / 256 x 128 / 192 x 96");
    constexpr int CFGN = BM == 128 && BN == 256 ? 1 : BM == 256 ? 2 : BM == 64 ? 3 : BM == 192 ? 8 : 0;
    static_assert(TILE_OK<BM, BN, WM, WN>, "asm K loop tiles: 128 x 128, 128 x 256, 256 x 128, 64 x 128 (grouped), 192 x 96 (conv)");
    gk_v32u gk0 = {}, gk1 = {}, gk2 = {}, gk3 = {};
    gk_v16u gkh = {};  // 192 x 96: accumulators 32..47
    // the chunk's tap (0, 0) position as one integer cvy * 65536 + cvx (rows past M: cvy -16384, out of range at
    // every tap); conv_gemm keeps sizes below 32768
    uint32_t gkcp[CV ? CX : 1];
    if constexpr (CV) {
#pragma unroll
      for (int c = 0; c < CX; c++) gkcp[c] = (uint32_t)max(cvy[c], -0x4000) * 65536u + (uint32_t)cvx[c];
    }
    const uint32_t gkxcol = xcol;
    const uint32_t gk_hs16 = (uint32_t)cv.Hs << 16, gk_ws = cv.Ws, gk_cw = cv.W, gk_cinb = cv.cinb,
                   gk_ups = cv.ups ? 1 : 0, gk_sh = 16 + gk_ups, gk_kw = cv.kw, gk_kwr = 0x10000u - cv.kw + 1, gk_tpt = cv.tpt;
    uint32_t gko[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) {
      if (c < CX) {
        const int m = m0 + (tid >> 2) + c * XRS;
        if constexpr (GR) gko[c] = xrow ? gXr[c] : m < M ? gX + (uint32_t)c * xstr : OOB;  // gathered rows: OOB past M
        else gko[c] = m < M ? gX + (uint32_t)c * xstr : OOB;
      } else {
        const int n = n0 + tid / WCPR + (c - CX) * WRS;
        gko[c] = n < N ? gW + (uint32_t)(c - CX) * wstr : OOB;
      }
    }
    const uint32_t gksx = sX, gksw = sW;
    // widened weights: LDS address of the chunk's half q (as G_STORE: so_ + ((q ^ sx_) << 4))
    const uint32_t gksw0 = sW + (((0 ^ (sW >> 7)) & (E - 1)) << 4), gksw1 = sW + (((1 ^ (sW >> 7)) & (E - 1)) << 4);
    // fragment rows as in LDF; chunk + 2 (K half 1) = address ^ 32
    const uint32_t gkah0 = la(BM + wn * WTN + (lane & 15), lane >> 4), gkah1 = gkah0 ^ 32;
    const uint32_t gkbh0 = la(wm * WTM + (lane & 15), lane >> 4), gkbh1 = gkbh0 ^ 32;
    const uint32_t gk_xlo = (uint32_t)(uintptr_t)X, gk_xhi = (uint32_t)((uintptr_t)X >> 32);
    const uint32_t gk_wlo = (uint32_t)(uintptr_t)Wt, gk_whi = (uint32_t)((uintptr_t)Wt >> 32);
    const int gk_xn = CV ? (int)cv.nrec : GR && xrow ? 0x7fffffff : (int)((int64_t)(M - 1) * ldxb + Kxb);
    const int gk_wn = (int)((int64_t)(N - 1) * ldwb + Kwb), gk_ktn = KTN;
    // the K loop addresses LDS from offset 0 (smem is the kernel's only LDS object); its address escapes here so that
    // the allocation stays when no C++ code touches it (the conv epilogue stores from registers)
    asm volatile("; lds base %0" ::"s"((uint32_t)(uintptr_t)smem));
    if constexpr (GR) {  // versioned on the wave's subtiles that hold rows, as the compiled loop
      with_count<TM>(tmv, [&](auto nmc) __attribute__((always_inline)) {
        constexpr int NM = decltype(nmc)::value;
        if constexpr (C == DT::I8) { GKL_STMT_I8(CFGN, SB, AS - 1, NM) }
        else if constexpr (C == DT::FP8) { GKL_STMT_FP8(CFGN, SB, AS - 1, NM) }
        else if constexpr (C == DT::I4) { GKL_STMT_I4(CFGN, SB, AS - 1, NM) }
        else if constexpr (W == DT::I8) { GKL_STMT_BF16_I8(CFGN, SB, AS - 1, NM) }
        else if constexpr (W == DT::FP8) { GKL_STMT_BF16_FP8(CFGN, SB, AS - 1, NM) }
        else { GKL_STMT_BF16(CFGN, SB, AS - 1, NM) }
      });
    }
    else if constexpr (CV) { GKL_STMT_CV_BF16(CFGN) }
    else if constexpr (C == DT::BF16) { GKL_STMT_BF16(CFGN, SB, AS - 1, TM) }
    else if constexpr (C == DT::F16) { GKL_STMT_F16(CFGN, SB, AS - 1, TM) }
    else if constexpr (C == DT::I8) { GKL_STMT_I8(CFGN, SB, AS - 1, TM) }
    else if constexpr (C == DT::FP8) { GKL_STMT_FP8(CFGN, SB, AS - 1, TM) }
    else { GKL_STMT_I4(CFGN, SB, AS - 1, TM) }
    const gk_v32u gks[4] = {gk0, gk1, gk2, gk3};
#pragma unroll
    for (int tn = 0; tn < TN; tn++)
#pragma unroll
      for (int tm = 0; tm < TM; tm++) {
        const int i = tn * TM + tm;
        gk_v8u t;
#pragma unroll
        for (int e = 0; e < 8; e++) t[e] = TN * TM % 4 && i >= TN * TM / 4 * 4 ? gkh[(i % 4) * 8 + e] : gks[i / 4][(i % 4) * 8 + e];
        acc[tn][tm] = __builtin_bit_cast(typename CTr<C>::Acc, t);
      }
  } else if constexpr (SB) {
    // single buffer: all fragments of tile kt are in registers before the buffer is refilled with tile kt + 1
    // (first barrier); the h0 fragments of tile kt + 1 are read after the second barrier while the rest of the h1
    // WMMAs of tile kt run, the h1 fragments right after them
#define MMA_H(FA, FB, P)                                                                                      \
  _Pragma("unroll") for (int tn = (P) * TN / 2; tn < ((P) + 1) * TN / 2 && tn < NN; tn++)                     \
      _Pragma("unroll") for (int tm = 0; tm < NM; tm++) mma<C, W == DT::MXF4>(acc[tn][tm], FA[tn], FB[tm]);
#define KLOOP_SB                                                                                              \
  {                                                                                                           \
    lds_barrier();                                                                                            \
    LDF(f0a, f0b, 0, 0);                                                                                      \
    LDF(f1a, f1b, 0, 1);                                                                                      \
    for (int kt = 0; kt < KTN - 1; kt++) {                                                                    \
      MMA(f0a, f0b);                                                                                          \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      lds_barrier(); /* every wave holds all its fragments of tile kt */                                      \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      G_STORE(stg, 0); /* K tile kt + 1 */                                                                    \
      G_LOAD(stg, kt + 2);                                                                                    \
      MMA_H(f1a, f1b, 0);                                                                                     \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      lds_barrier(); /* K tile kt + 1 visible */                                                              \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      LDF(f0a, f0b, 0, 0);                                                                                    \
      MMA_H(f1a, f1b, 1);                                                                                     \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      LDF(f1a, f1b, 0, 1);                                                                                    \
    }                                                                                                         \
    MMA(f0a, f0b);                                                                                            \
    __builtin_amdgcn_sched_barrier(0);                                                                        \
    lds_barrier(); /* every fragment read is done before the epilogue reuses LDS */                           \
    __builtin_amdgcn_sched_barrier(0);                                                                        \
    MMA(f1a, f1b);                                                                                            \
  }
    if constexpr (RN) {
      with_count<TN>(tnv, [&](auto nnc) __attribute__((always_inline)) {
        constexpr int NM = TM, NN = decltype(nnc)::value;
        KLOOP_SB
      });
    } else {
      constexpr int NM = TM, NN = TN;
      KLOOP_SB
    }
#undef KLOOP_SB
#undef MMA_H
  } else {
#define KLOOP                                                                                                 \
  {                                                                                                           \
    lds_barrier();                                                                                            \
    LDF(f0a, f0b, 0, 0);                                                                                      \
    int cur = 0;                                                                                              \
    for (int kt = 0; kt < KTN - 1; kt++) {                                                                    \
      LDF(f1a, f1b, cur, 1);                                                                                  \
      MMA(f0a, f0b);                                                                                          \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      lds_barrier(); /* every wave holds its fragments of this step; the next step is visible */             \
      __builtin_amdgcn_sched_barrier(0);                                                                      \
      LDF(f0a, f0b, cur ^ 1, 0);                                                                              \
      MMA(f1a, f1b);                                                                                          \
      __builtin_amdgcn_sched_barrier(0); /* keep the LDS stores (they wait on the global loads) after the WMMAs */ \
      G_STORE(stg, cur); /* K tile kt + 2 */                                                                  \
      G_LOAD(stg, kt + 3);                                                                                    \
      cur ^= 1;                                                                                               \
    }                                                                                                         \
    LDF(f1a, f1b, cur, 1); /* last K tile */                                                                  \
    MMA(f0a, f0b);                                                                                            \
    __builtin_amdgcn_sched_barrier(0);                                                                        \
    lds_barrier();                                                                                            \
    __builtin_amdgcn_sched_barrier(0);                                                                        \
    MMA(f1a, f1b);                                                                                            \
  }
    if constexpr (GR) {
      with_count<TM>(tmv, [&](auto nmc) __attribute__((always_inline)) {
        constexpr int NM = decltype(nmc)::value, NN = TN;
        KLOOP
      });
    } else if constexpr (RN) {
      with_count<TN>(tnv, [&](auto nnc) __attribute__((always_inline)) {
        constexpr int NM = TM, NN = decltype(nnc)::value;
        KLOOP
      });
    } else {
      constexpr int NM = TM, NN = TN;
      KLOOP
    }
#undef KLOOP
  }
#undef LDF
#undef MMA
#undef G_LOAD
#undef G_STORE

  using Acc = typename CTr<C>::Acc;
  if constexpr (LT) {
    // runtime LoRA branch (x A^T) B^T as a low-rank tail of lr more K elements (bf16 WMMAs on lx [M, lr] and
    // lw [N, lr]) accumulated in fp32 on top of the main product: the accumulators are scaled to real units in place
    // (integer ones then hold float bits), with the tile's row / column scales staged in LDS buffer 1 so that no
    // long-latency loads keep registers busy here
    constexpr int TCH = (BM + BN) * 4, TPT = TCH / NT;  // 16-byte chunks of one 32-wide tail step, per thread
    static_assert(TCH % NT == 0, "tail chunks must fill whole thread rounds");
    static_assert((BM + BN) * 4 <= BUFB, "scales fit in buffer 1");
    float* sc = (float*)sm[1];
    lds_barrier();  // the K loop is done with both buffers
    for (int c = tid; c < BM + BN; c += NT) {
      const bool xr = c < BM;
      const int g = xr ? m0 + c : n0 + c - BM;
      const float* sp = xr ? epi.sx : epi.sw;
      sc[c] = (sp && g < (xr ? M : N)) ? sp[g] : 1.f;
    }
    lds_barrier();
#pragma unroll
    for (int tm = 0; tm < TM; tm++) {
      const float s = sc[wm * WTM + tm * 16 + (lane & 15)] * I4_KS<C, W>;
#pragma unroll
      for (int tn = 0; tn < TN; tn++) {
        const int nl = BM + wn * WTN + tn * 16 + (lane >> 4) * 8;
        const float4 w0 = *(const float4*)&sc[nl], w1 = *(const float4*)&sc[nl + 4];
        const float w8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        v8f f;
#pragma unroll
        for (int i = 0; i < 8; i++) f[i] = (float)acc[tn][tm][i] * s * w8[i];
        acc[tn][tm] = __builtin_bit_cast(Acc, f);
      }
    }
    uint4 tv[TPT];
    auto tload = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
      for (int i = 0; i < TPT; i++) {
        const int c = tid + i * NT, row = c >> 2, k = k0 + (c & 3) * 8;
        const bool xr = row < BM;
        const int g = xr ? m0 + row : n0 + row - BM;
        const bool ok = (xr ? g < M : g < N) && k < epi.lr;
        tv[i] = ok ? *(const uint4*)((xr ? epi.lx : epi.lw) + (int64_t)g * epi.lr + k) : uint4{0, 0, 0, 0};
      }
    };
    tload(0);
    for (int k0 = 0; k0 < epi.lr; k0 += 32) {
      lds_barrier();  // the K loop's (or the previous tail step's) readers are done with buffer 0
#pragma unroll
      for (int i = 0; i < TPT; i++) {
        const int c = tid + i * NT;
        *(uint4*)&sm[0][la(c >> 2, c & 3)] = tv[i];
      }
      lds_barrier();
      if (k0 + 32 < epi.lr) tload(k0 + 32);
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int ch = (lane >> 4) + hh * 2;
        uint4 fa[TN], fb[TM];
#pragma unroll
        for (int tn = 0; tn < TN; tn++) fa[tn] = *(const uint4*)&sm[0][la(BM + wn * WTN + tn * 16 + (lane & 15), ch)];
#pragma unroll
        for (int tm = 0; tm < TM; tm++) fb[tm] = *(const uint4*)&sm[0][la(wm * WTM + tm * 16 + (lane & 15), ch)];
#pragma unroll
        for (int tn = 0; tn < TN; tn++)
#pragma unroll
          for (int tm = 0; tm < TM; tm++) {
            v8f t = __builtin_bit_cast(v8f, acc[tn][tm]);
            mma<DT::BF16>(t, fa[tn], fb[tm]);
            acc[tn][tm] = __builtin_bit_cast(Acc, t);
          }
      }
    }
    EpiArgs e2 = epi;  // already in real units
    e2.sx = nullptr;
    e2.sw = nullptr;
    epilogue(e2, [&](int tn, int tm) __attribute__((always_inline)) { return __builtin_bit_cast(v8f, acc[tn][tm]); });
  } else {
    epilogue(epi, [&](int tn, int tm) __attribute__((always_inline)) { return acc[tn][tm]; });
  }
}

#ifdef GEMM_KERNELS_ONLY  // kforge / tests lab: the kernel template alone
}  // namespace
}  // namespace kern
#else
// asm K loop (k_gemm AS): weights stored in the compute type, K rows of whole 64-byte tiles, enough K tiles for the
// prologue (single buffer 2, double buffer 4: the double-buffered loop keeps global loads four K tiles ahead)
template <DT C, DT W>
constexpr bool GKL_T = C == W && (C == DT::BF16 || C == DT::F16 || C == DT::I8 || C == DT::FP8 || C == DT::I4);
bool gkl_fits(const GemmA& a, bool sb) {
  const int64_t kb = (int64_t)a.K * bits_of(a.xt) / 8;
  return a.xt == a.wt && kb % RB == 0 && kb / RB >= (sb ? 2 : 4);
}
// grouped (MoE) GEMM, 64 x 128 tiles: bf16 activations with bf16 / int8 / fp8 weights (widened in the loop), option
// deep8 (gen_gemm_kloop.py: loads eight K tiles ahead, so at least eight K tiles)
template <DT C, DT W>
constexpr bool GKL_GR_T = C == DT::BF16 && (W == DT::BF16 || W == DT::I8 || W == DT::FP8);
constexpr int GKL_GR_OPT = 7;  // AS of option deep8
bool gkl_gr_fits(const GemmA& a) {
  const int64_t kb = (int64_t)a.K * bits_of(a.xt) / 8;
  return a.xt == DT::BF16 && (a.wt == DT::BF16 || a.wt == DT::I8 || a.wt == DT::FP8) && kb % RB == 0 && kb / RB >= 8;
}

// as: run the asm K loop where the tile has one (option base for the single buffer, deep for the double buffer)
template <DT C, DT W, int BM, int BN, int WM, int WN, int EPI, bool LT = false, bool SB = false>
void launch_cfg(const GemmA& a, const EpiArgs& e, const QKVEpi& q, int group, hipStream_t st, bool as = false) {
  const int ntm = (a.M + BM - 1) / BM, ntn = (a.N + BN - 1) / BN;
  const int64_t ldxb = a.ldx * bits_of(C) / 8, ldwb = a.ldw * bits_of(W) / 8;
  if constexpr (GKL_T<C, W> && !LT && TILE_OK<BM, BN, WM, WN> && !(SB && BM == 256)) {
    if (as) {
      hipLaunchKernelGGL((k_gemm<C, W, BM, BN, WM, WN, EPI, LT, SB, false, false, false, SB ? 1 : 2>), dim3(ntm * ntn),
                         dim3(WM * WN * 32), 0, st, (const uint8_t*)a.x, ldxb, (const uint8_t*)a.w, ldwb, a.wsc, a.ldsc, a.M,
                         a.N, a.K, e, group, q, (const GemmProb*)nullptr, 0, ConvGeo{});
      return;
    }
  }
  hipLaunchKernelGGL((k_gemm<C, W, BM, BN, WM, WN, EPI, LT, SB>), dim3(ntm * ntn), dim3(WM * WN * 32), 0, st,
                     (const uint8_t*)a.x, ldxb, (const uint8_t*)a.w, ldwb, a.wsc, a.ldsc, a.M, a.N, a.K, e, group, q,
                     (const GemmProb*)nullptr, 0, ConvGeo{});
}

// Which tile shape, residency and raster order a GEMM gets is the runtime's choice (runtime/sched/gemm.h: gemm_plan,
// conv_plan, the testing overrides); this file provides the variants and runs the one the plan names.
template <DT C, DT W, int EPI>
void launch(const GemmA& a, const EpiArgs& e, const QKVEpi& q, const GemmPlan& p, hipStream_t st) {
  const int group = p.group;
  const bool as_sb = p.as && gkl_fits(a, true), as_db = p.as && gkl_fits(a, false);
  if (a.lr > 0) {  // low-rank tail: one tile shape only (LoRA'd DiT layers are large)
    launch_cfg<C, W, 128, 256, 2, 4, EPI, true>(a, e, q, group, st);
  } else if constexpr (EPI == 2) {  // the fused QKV epilogue needs 128-row tiles of whole heads
    launch_cfg<C, W, 128, 256, 2, 4, EPI>(a, e, q, group, st, as_db);
  } else {
    const int cfg = p.cfg;
    const bool sb = p.sb;
    switch (cfg) {
      case 1:
        if (sb) launch_cfg<C, W, 128, 256, 2, 4, EPI, false, true>(a, e, q, group, st, as_sb);
        else launch_cfg<C, W, 128, 256, 2, 4, EPI>(a, e, q, group, st, as_db);
        break;
      case 2: launch_cfg<C, W, 256, 128, 4, 2, EPI>(a, e, q, group, st, as_db); break;
      case 3: launch_cfg<C, W, 64, 128, 2, 4, EPI>(a, e, q, group, st); break;
      case 4: launch_cfg<C, W, 16, 64, 1, 2, EPI>(a, e, q, group, st); break;
      default:
        if (sb) launch_cfg<C, W, 128, 128, 2, 4, EPI, false, true>(a, e, q, group, st, as_sb);
        else launch_cfg<C, W, 128, 128, 2, 4, EPI>(a, e, q, group, st, as_db);
        break;
    }
  }
}

template <int EPI>
void dispatch(const GemmA& a, const EpiArgs& e, const QKVEpi& q, const GemmPlan& p, hipStream_t st) {
  const DT C = a.xt, W = a.wt;
#define CASE(c, w) \
  if (C == DT::c && W == DT::w) return launch<DT::c, DT::w, EPI>(a, e, q, p, st);
  CASE(BF16, BF16) CASE(BF16, I8) CASE(BF16, FP8) CASE(BF16, I4) CASE(BF16, NVF4) CASE(BF16, MXF4)
  CASE(F16, F16) CASE(F16, I8) CASE(F16, FP8) CASE(F16, I4) CASE(F16, NVF4) CASE(F16, MXF4)
  CASE(I8, I8) CASE(I8, I4)
  CASE(FP8, FP8) CASE(FP8, I4) CASE(FP8, MXF4)
  CASE(I4, I4)
  if constexpr (EPI == 0) { CASE(BF16, FP8B) }
#undef CASE
  fprintf(stderr, "gemm: unsupported activation/weight types %d/%d\n", (int)C, (int)W);
  abort();
}

// EPI 3 (ResidGateF32 + post): the large-shape tiles of launch() only (128 x 256 for cfg 1, else 128 x 128)
template <DT C, DT W>
void launch_post(const GemmA& a, const EpiArgs& e, const GemmPlan& p, hipStream_t st) {
  const int group = p.group;
  const bool sb = p.sb;
  const bool as = p.as && gkl_fits(a, sb);
  if (p.cfg == 1) {
    if (sb) launch_cfg<C, W, 128, 256, 2, 4, 3, false, true>(a, e, QKVEpi{}, group, st, as);
    else launch_cfg<C, W, 128, 256, 2, 4, 3>(a, e, QKVEpi{}, group, st, as);
  } else {
    if (sb) launch_cfg<C, W, 128, 128, 2, 4, 3, false, true>(a, e, QKVEpi{}, group, st, as);
    else launch_cfg<C, W, 128, 128, 2, 4, 3>(a, e, QKVEpi{}, group, st, as);
  }
}
void dispatch_post(const GemmA& a, const EpiArgs& e, const GemmPlan& p, hipStream_t st) {
  const DT C = a.xt, W = a.wt;
#define CASE(c, w) \
  if (C == DT::c && W == DT::w) return launch_post<DT::c, DT::w>(a, e, p, st);
  CASE(BF16, BF16) CASE(BF16, I8) CASE(BF16, FP8) CASE(BF16, I4) CASE(BF16, NVF4) CASE(BF16, MXF4)
  CASE(F16, F16) CASE(F16, I8) CASE(F16, FP8) CASE(F16, I4) CASE(F16, NVF4) CASE(F16, MXF4)
  CASE(I8, I8) CASE(I8, I4)
  CASE(FP8, FP8) CASE(FP8, I4) CASE(FP8, MXF4)
  CASE(I4, I4)
#undef CASE
  fprintf(stderr, "gemm: unsupported activation/weight types %d/%d\n", (int)C, (int)W);
  abort();
}

void check(const GemmA& a, bool paired, bool grouped = false) {
  const int64_t xrow = (int64_t)a.K * bits_of(a.xt) / 8, wrow = (int64_t)a.K * bits_of(a.wt) / 8;
  if (a.N % (paired ? 32 : 8) != 0 || xrow % 16 != 0 || wrow % 16 != 0) {
    fprintf(stderr, "gemm: unsupported shape N=%d K=%d (types %d/%d)\n", a.N, a.K, (int)a.xt, (int)a.wt);
    abort();
  }
  if (quantized(a.xt) && !a.sx && !grouped) { fprintf(stderr, "gemm: quantised activations need sx\n"); abort(); }
  if (dt_fp4(a.wt) && (a.K % 32 != 0 || (!a.wsc && !grouped) || a.ldsc < (int64_t)a.N * 32 / dt_block(a.wt) || (a.ldsc & 1))) {
    fprintf(stderr, "gemm: FP4 weights need K %% 32 == 0 and group-major block scales (N=%d K=%d ldsc=%" PRId64 ")\n", a.N, a.K, a.ldsc);
    abort();
  }
  if (a.wt == DT::FP8B && (a.xt != DT::BF16 || paired || a.lr > 0 || a.K % 32 != 0 || (!a.wsc && !grouped) || a.ldsc < a.K / 32)) {
    fprintf(stderr, "gemm: FP8B weights need bf16 activations, the plain epilogue, K %% 32 == 0 and block scales (N=%d K=%d ldsc=%" PRId64 ")\n", a.N, a.K, a.ldsc);
    abort();
  }
  if (a.lr > 0 && (a.lr % 8 != 0 || !a.lx || !a.lw || ((uintptr_t)a.lx & 15) || ((uintptr_t)a.lw & 15))) {
    fprintf(stderr, "gemm: low-rank tail needs 16-byte aligned rows (rank %d)\n", a.lr);
    abort();
  }
  const int64_t xb = (int64_t)(a.M - 1) * a.ldx * bits_of(a.xt) / 8 + xrow, wb = (int64_t)(a.N - 1) * a.ldw * bits_of(a.wt) / 8 + wrow;
  if (xb >= (int64_t(1) << 31) || wb >= (int64_t(1) << 31)) { fprintf(stderr, "gemm: operand larger than 2 GiB\n"); abort(); }
  // rows past the end of a tile are addressed (and read as zeros) with 32-bit offsets
  if ((int64_t)a.ldx * bits_of(a.xt) / 8 > (int64_t(4) << 20) || (int64_t)a.ldw * bits_of(a.wt) / 8 > (int64_t(4) << 20)) {
    fprintf(stderr, "gemm: row stride larger than 4 MiB\n");
    abort();
  }
}

}  // namespace

void gemm(const GemmA& a, const GemmOut& o, const GemmPlan& p, hipStream_t st) {
  if (a.M <= 0) return;
  check(a, false);
  EpiArgs e{o.out, o.ldo, (int)o.mode, (int)o.act, o.bias, o.gate, a.sx, a.sw, a.M, a.N, a.lx, a.lw, a.lr, nullptr, o.post};
  if (o.post) {
    if (o.mode != OutMode::ResidGateF32) { fprintf(stderr, "gemm: post needs ResidGateF32\n"); abort(); }
    if (gemm_post_fused(a, o)) return dispatch_post(a, e, p, st);
    dispatch<0>(a, e, QKVEpi{}, p, st);  // shapes without an EPI 3 tile: the separate pass
    add_row_vec((float*)o.out, o.ldo, a.M, a.N, o.post, st);
    return;
  }
  dispatch<0>(a, e, QKVEpi{}, p, st);
}

void gemm_qkv(const GemmA& a, const float* bias, const QKVEpi& q, const GemmPlan& p, hipStream_t st) {
  if (a.M <= 0) return;
  check(a, false);
  const int hk = q.Hk ? q.Hk : q.H, nqkv = (q.H + 2 * hk) * 128;
  if (q.H <= 0 || a.N < nqkv || (a.N > nqkv && (!q.rest || (a.N - nqkv) % 256 != 0)) || (q.H * 128) % 256 != 0 ||
      (hk * 128) % 256 != 0 || !q.vt || (!q.q && !q.q8) || (!q.k && !q.k8) || (q.q8 && !q.sq) || (q.k8 && !q.sk) ||
      q.vt_ds % 8 != 0 || q.vt_hs % 8 != 0) {
    fprintf(stderr, "gemm_qkv: unsupported arguments (N=%d H=%d)\n", a.N, q.H);
    abort();
  }
  EpiArgs e{nullptr, 0, 0, 0, bias, nullptr, a.sx, a.sw, a.M, a.N, a.lx, a.lw, a.lr, nullptr};
  dispatch<2>(a, e, q, p, st);
}

// ---------------- implicit-GEMM convolution ----------------
// Tile shapes (pixels x output channels, runtime/sched/gemm.cpp conv_plan): 128 x 256 when the channels fill whole
// 256-column tiles, else 256 x 128 (a ragged last tile runs the RN kernel, which skips the empty columns' WMMAs; in 256 x 128 the
// empty columns of a tile fall on the second wave of every SIMD, in 128 x 256 on both waves of two SIMDs, which then
// set the tile's time), 192 x 96 for multiples of 96 channels that are not of 128, 256 x 32 / 256 x 16 for the narrow
// output convs. Plan numbering (GemmPlan::cfg): 1 = 128 x 256, 2 = 128 x 256 single buffer, 3 = 256 x 128,
// 4 = 256 x 128 single buffer, 5 = 256 x 32, 6 = 256 x 16, 7 = 128 x 128, 8 = 192 x 96 single buffer.
namespace {
// as: the asm K loop (gen_gemm_kloop.py cv variants; single-buffer 128 x 256 / 256 x 128 / 192 x 96 tiles without
// ragged columns, >= 2 K tiles); same bits as the compiled loop
template <int BM, int BN, int WM, int WN, bool SB, bool RN = false>
void conv_launch(const ConvParams& p, const EpiArgs& e, const ConvGeo& g, int M, int K, int group, hipStream_t st,
                 bool as = false) {
  const int ntm = (M + BM - 1) / BM, ntn = (p.Cout + BN - 1) / BN;
  if constexpr (SB && !RN && CV_TILE_OK<BM, BN, WM, WN>) {
    if (as && K * 2 / RB >= 2) {
      hipLaunchKernelGGL((k_gemm<DT::BF16, DT::BF16, BM, BN, WM, WN, 0, false, SB, false, true, RN, 1>), dim3(ntm * ntn),
                         dim3(WM * WN * 32), 0, st, (const uint8_t*)p.in, int64_t(0), (const uint8_t*)p.w, (int64_t)K * 2,
                         (const uint8_t*)nullptr, int64_t(0), M, p.Cout, K, e, group, QKVEpi{}, (const GemmProb*)nullptr, 0, g);
      return;
    }
  }
  hipLaunchKernelGGL((k_gemm<DT::BF16, DT::BF16, BM, BN, WM, WN, 0, false, SB, false, true, RN>), dim3(ntm * ntn),
                     dim3(WM * WN * 32), 0, st, (const uint8_t*)p.in, int64_t(0), (const uint8_t*)p.w, (int64_t)K * 2,
                     (const uint8_t*)nullptr, int64_t(0), M, p.Cout, K, e, group, QKVEpi{}, (const GemmProb*)nullptr, 0, g);
}

}  // namespace

void conv_gemm(const ConvParams& p, const GemmPlan& pl, hipStream_t st) {
  const int M = p.Ho * p.Wo, K = p.kh * p.kw * p.Cin;
  const int64_t nrec = (int64_t)p.H * p.W * p.Cin * 2;
  if (p.Cin % 32 || p.Cout % 16 || nrec >= (int64_t(1) << 31) || (int64_t)p.Cout * K * 2 >= (int64_t(1) << 31) ||
      (p.upsample ? 2 : 1) * std::max(p.H, p.W) >= 32768 || std::max(p.Ho, p.Wo) * p.stride >= 32768) {
    fprintf(stderr, "conv: unsupported shape Cin %d Cout %d (%dx%d)\n", p.Cin, p.Cout, p.H, p.W);
    abort();
  }
  EpiArgs e{p.out, p.Cout, (int)(p.resid ? OutMode::ResidBF16 : OutMode::StoreBF16), 0, p.bias, nullptr, nullptr,
            nullptr, M, p.Cout, nullptr, nullptr, 0, p.resid};
  ConvGeo g{p.W, p.upsample ? 2 * p.H : p.H, p.upsample ? 2 * p.W : p.W, p.Wo, p.stride, p.pad_t, p.pad_l,
            p.upsample, p.kw, p.Cin / 32, (uint32_t)(p.Cin * 2), (uint32_t)nrec};
  // tile shape: the plan's (runtime/sched/gemm.cpp conv_plan)
  const int group = pl.group;
  switch (pl.cfg) {
    case 1: conv_launch<128, 256, 2, 4, false>(p, e, g, M, K, group, st); break;
    case 2: conv_launch<128, 256, 2, 4, true>(p, e, g, M, K, group, st, pl.as); break;
    case 3: conv_launch<256, 128, 4, 2, false>(p, e, g, M, K, group, st); break;
    case 4:
      if (p.Cout % 128) conv_launch<256, 128, 4, 2, true, true>(p, e, g, M, K, group, st);
      else conv_launch<256, 128, 4, 2, true>(p, e, g, M, K, group, st, pl.as);
      break;
    case 5: conv_launch<256, 32, 8, 1, false>(p, e, g, M, K, group, st); break;
    case 6: conv_launch<256, 16, 8, 1, false>(p, e, g, M, K, group, st); break;
    case 8: conv_launch<192, 96, 4, 3, true>(p, e, g, M, K, group, st, pl.as); break;  // 12 waves of 48 x 32
    default:
      if (p.Cout % 128) conv_launch<128, 128, 2, 4, false, true>(p, e, g, M, K, group, st);
      else conv_launch<128, 128, 2, 4, false>(p, e, g, M, K, group, st);
      break;
  }
}

// grouped tiles (GemmPlan::cfg, runtime/sched grouped_plan): 0 = 64 x 128 (problems are small: MoE experts with a
// few dozen rows each), 1 = 128 x 128, 2 = 128 x 256, 3 = 32 x 128, 4 = 64 x 128 of 4 waves, 5 = 64 x 256
template <DT C, DT W, int EPI>
void launch_grouped(const GemmA& a, const EpiArgs& e, const GemmProb* dp, int np, int tiles, const GemmPlan& p,
                    hipStream_t st) {
  const int64_t ldxb = a.ldx * bits_of(C) / 8, ldwb = a.ldw * bits_of(W) / 8;
  if constexpr (GKL_GR_T<C, W>) {  // the asm K loop (bit-identical to the compiled one; 2026-12-10 moe_lab)
    if (p.as && p.cfg == 0 && gkl_gr_fits(a)) {
      hipLaunchKernelGGL((k_gemm<C, W, 64, 128, 2, 4, EPI, false, false, true, false, false, GKL_GR_OPT>), dim3(tiles), dim3(256), 0,
                         st, (const uint8_t*)nullptr, ldxb, (const uint8_t*)nullptr, ldwb, (const uint8_t*)nullptr, a.ldsc, 0,
                         a.N, a.K, e, p.group, QKVEpi{}, dp, np, ConvGeo{});
      return;
    }
  }
#define GL(BM, BN, WM, WN)                                                                                          \
  hipLaunchKernelGGL((k_gemm<C, W, BM, BN, WM, WN, EPI, false, false, true>), dim3(tiles), dim3(WM * WN * 32), 0, st, \
                     (const uint8_t*)nullptr, ldxb, (const uint8_t*)nullptr, ldwb, (const uint8_t*)nullptr, a.ldsc, 0, \
                     a.N, a.K, e, p.group, QKVEpi{}, dp, np, ConvGeo{})
  switch (p.cfg) {
    case 1: GL(128, 128, 2, 4); break;
    case 2: GL(128, 256, 2, 4); break;
    case 3: GL(32, 128, 1, 4); break;
    case 4: GL(64, 128, 2, 2); break;  // 4 waves of 32 x 64
    case 5: GL(64, 256, 2, 4); break;  // 8 waves of 32 x 64
    default: GL(64, 128, 2, 4); break;
  }
#undef GL
}
template <int EPI>
void dispatch_grouped(const GemmA& a, const EpiArgs& e, const GemmProb* dp, int np, int tiles, const GemmPlan& p,
                      hipStream_t st) {
  const DT C = a.xt, W = a.wt;
#define CASE(c, w) \
  if (C == DT::c && W == DT::w) return launch_grouped<DT::c, DT::w, EPI>(a, e, dp, np, tiles, p, st);
  CASE(BF16, BF16) CASE(BF16, I8) CASE(BF16, FP8) CASE(BF16, I4) CASE(BF16, NVF4) CASE(BF16, MXF4)
  if constexpr (EPI == 0) { CASE(BF16, FP8B) }
#undef CASE
  fprintf(stderr, "gemm_grouped: unsupported activation/weight types %d/%d\n", (int)C, (int)W);
  abort();
}

int gemm_grouped_tiles(int M, int N, int cfg) {
  const int bm = cfg == 1 || cfg == 2 ? 128 : (cfg == 3 ? 32 : 64);
  const int bn = cfg == 2 || cfg == 5 ? 256 : 128;
  return ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
}

// gemm_grouped_q.hip: the grouped GEMMs with quantised activations (own translation unit)
void gemm_grouped_q(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o,
                    const GemmPlan& p, hipStream_t st);

void gemm_grouped(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o,
                  const GemmPlan& p, hipStream_t st) {
  if (nprob <= 0 || tiles <= 0) return;
  GemmA c = a;
  c.M = 1;
  check(c, swiglu, true);  // FP4 block scales and activation row scales come per problem (GemmProb::wsc / sx)
  if (quantized(a.xt)) return gemm_grouped_q(a, dev, nprob, tiles, swiglu, o, p, st);
  if (swiglu) {
    EpiArgs e{nullptr, o.ldo, 0, (int)Glu::Silu, nullptr, nullptr, nullptr, nullptr, 0, a.N, nullptr, nullptr, 0};
    dispatch_grouped<1>(a, e, dev, nprob, tiles, p, st);
  } else {
    EpiArgs e{nullptr, o.ldo, (int)o.mode, (int)o.act, nullptr, nullptr, nullptr, nullptr, 0, a.N, nullptr, nullptr, 0};
    dispatch_grouped<0>(a, e, dev, nprob, tiles, p, st);
  }
}

const char* dt_name(DT t) {
  switch (t) {
    case DT::BF16: return "bf16";
    case DT::F16: return "fp16";
    case DT::I8: return "int8";
    case DT::FP8: return "fp8";
    case DT::I4: return "int4";
    case DT::NVF4: return "nvfp4";
    case DT::MXF4: return "mxfp4";
    case DT::FP8B: return "fp8b";
    case DT::GG: return "gguf";
    case DT::NF4: return "nf4";
  }
  return "?";
}

bool fp4_pack_scales(DT wt, const uint8_t* sc, int N, int K, int64_t lds, uint8_t* out, float* sw) {
  const int nb = K / dt_block(wt), sb = 32 / dt_block(wt);
  const int64_t ldo = (int64_t)N * sb;
  std::vector<int> ref(N, 127);
  if (wt == DT::MXF4) {  // e8m0 255 = NaN is not a valid weight scale; treat it as out of range
    for (int n = 0; n < N; n++) {
      int lo = 255, hi = 0;
      for (int b = 0; b < nb; b++) { const int e = sc[(int64_t)n * lds + b]; lo = std::min(lo, e); hi = std::max(hi, e); }
      if (hi == 255 || hi - lo > 26) return false;
      ref[n] = hi - 13;  // largest block at +13: products stay within the e5m2 / fp16 range
    }
  }
  for (int n = 0; n < N; n++) {
    for (int b = 0; b < nb; b++) {
      const uint8_t v = sc[(int64_t)n * lds + b];
      out[(int64_t)(b / sb) * ldo + (int64_t)n * sb + b % sb] = wt == DT::MXF4 ? (uint8_t)(v - ref[n] + 127) : v;
    }
    if (wt == DT::MXF4 && sw) sw[n] *= ldexpf(1.f, ref[n] - 127);
  }
  return true;
}

void gemm_glu(const GemmA& a, void* out, int64_t ldo, bool out_f16, Glu kind, const GemmPlan& p, hipStream_t st) {
  if (a.M <= 0) return;
  check(a, true);
  EpiArgs e{out, ldo, out_f16 ? 1 : 0, (int)kind, nullptr, nullptr, a.sx, a.sw, a.M, a.N, a.lx, a.lw, a.lr, nullptr};
  dispatch<1>(a, e, QKVEpi{}, p, st);
}

}  // namespace kern
#endif
