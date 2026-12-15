// Device decoders of the GGUF (ggml) block-quantised weight types for the fused GGUF GEMV / GEMM kernels.
//
// Every type decodes per 32-element granule g of a block to int8 codes and two (scale, offset) pairs, one per
// 16-element half:  x[i] = d[i / 16] * code[i] + m[i / 16].  All products are exact in fp32 (scale <= 19
// significant bits, code <= 7 bits), so fmaf(d, code, m) is the value ggml's dequantize_row_* produces, bit for bit
// (checked against core/gguf.cpp dequant_row by tools/gguf_test). IQ1_S / IQ1_M (grid -1/0/1 plus a +-1/8 shift) use
// codes 8 * grid +- 1 with d = dl / 8.
//
// Codes come packed four per uint32 (element 4j + b in byte b of c[j]); the A8 kernels use them as they are
// (sdot4 / WMMA iu8), the A16 ones convert them.
#pragma once
#include "kcommon.h"

namespace kern::gg {

enum : int {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
  Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
  IQ1_M = 29, BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42
};

// the block-quantised types the kernels decode: X(type) for each
#define GG_TYPES(X)                                                                                                  \
  X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ2_XXS) X(IQ2_XS) X(IQ3_XXS)  \
  X(IQ1_S) X(IQ4_NL) X(IQ3_S) X(IQ2_S) X(IQ4_XS) X(IQ1_M) X(TQ1_0) X(TQ2_0) X(MXFP4) X(NVFP4) X(Q1_0) X(Q2_0)

template <int T> struct Tr;
#define GG_TR(T_, BLCK, BYTES, AFFINE, HALF)                                                                         \
  template <> struct Tr<T_> {                                                                                        \
    static constexpr int blck = BLCK, bytes = BYTES, gpb = BLCK / 32;                                                \
    static constexpr bool affine = AFFINE; /* m != 0 */                                                              \
    static constexpr bool half = HALF;     /* the two halves of a granule may have different scales */              \
  };
GG_TR(Q4_0, 32, 18, false, false)
GG_TR(Q4_1, 32, 20, true, false)
GG_TR(Q5_0, 32, 22, false, false)
GG_TR(Q5_1, 32, 24, true, false)
GG_TR(Q8_0, 32, 34, false, false)
GG_TR(Q2_K, 256, 84, true, true)
GG_TR(Q3_K, 256, 110, false, true)
GG_TR(Q4_K, 256, 144, true, false)
GG_TR(Q5_K, 256, 176, true, false)
GG_TR(Q6_K, 256, 210, false, true)
GG_TR(IQ2_XXS, 256, 66, false, false)
GG_TR(IQ2_XS, 256, 74, false, true)
GG_TR(IQ3_XXS, 256, 98, false, false)
GG_TR(IQ1_S, 256, 50, false, false)
GG_TR(IQ4_NL, 32, 18, false, false)
GG_TR(IQ3_S, 256, 110, false, false)
GG_TR(IQ2_S, 256, 82, false, true)
GG_TR(IQ4_XS, 256, 136, false, false)
GG_TR(IQ1_M, 256, 56, false, true)
GG_TR(TQ1_0, 256, 54, false, false)
GG_TR(TQ2_0, 256, 66, false, false)
GG_TR(MXFP4, 32, 17, false, false)
GG_TR(NVFP4, 64, 36, false, true)
GG_TR(Q1_0, 128, 18, false, false)
GG_TR(Q2_0, 64, 18, false, false)
#undef GG_TR

// ---- lookup tables (ggml-common.h) in device memory ----
#define GG_TABLE_BEGIN(type, name, size) __device__ __constant__ type name[size] = {
#define GG_TABLE_END() };
#include "core/ggml_tables.inc"
#undef GG_TABLE_BEGIN
#undef GG_TABLE_END

// ---- loads (blocks are 2-byte aligned unless the block size is odd; rows start 16-byte aligned) ----
__device__ __forceinline__ uint32_t ld8(const uint8_t* p) { return *p; }
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }
template <int A>  // known alignment of p in bytes
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
  if constexpr (A >= 4) return *(const uint32_t*)p;
  else if constexpr (A == 2) return ld16(p) | (ld16(p + 2) << 16);
  else return ld8(p) | (ld8(p + 1) << 8) | (ld8(p + 2) << 16) | (ld8(p + 3) << 24);
}
// 16 bytes at any 2-byte-aligned address in one load (HSA runs in unaligned access mode, LLVM emits one b128)
__device__ __forceinline__ uint4 ld128u(const uint8_t* p) {
  uint4 v;
  __builtin_memcpy(&v, p, 16);
  return v;
}
template <int T> constexpr int align_of() { return Tr<T>::bytes % 4 == 0 ? 4 : (Tr<T>::bytes % 2 == 0 ? 2 : 1); }

__device__ __forceinline__ float h2f(uint32_t h) {
  _Float16 v;
  const uint16_t u = (uint16_t)h;
  __builtin_memcpy(&v, &u, 2);
  return (float)v;
}
// per-byte x - k without borrows across bytes (bytes of x <= 0x7f, of k <= 0x80)
__device__ __forceinline__ uint32_t bsub(uint32_t x, uint32_t k) { return ((x | 0x80808080u) - k) ^ 0x80808080u; }
// bits 0..3 of h -> bit 0 of bytes 0..3
__device__ __forceinline__ uint32_t spread4(uint32_t h) { return ((h & 15u) * 0x00204081u) & 0x01010101u; }
// four 2-bit fields of a byte -> bytes
__device__ __forceinline__ uint32_t spread2x4(uint32_t v) {
  // (a multiply-spread would overlap the copies and carry between fields)
  return (v & 0x03u) | ((v & 0x0cu) << 6) | ((v & 0x30u) << 12) | ((v & 0xc0u) << 18);
}
// 16-entry int8 code book lookup of four nibbles (bytes 0..15): t0..t3 hold the table's 16 bytes
__device__ __forceinline__ uint32_t tab16(uint32_t q, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
  const uint32_t s = q & 0x07070707u;
  const uint32_t lo = __builtin_amdgcn_perm(t1, t0, s), hi = __builtin_amdgcn_perm(t3, t2, s);
  const uint32_t msk = ((q & 0x08080808u) >> 3) * 0xffu;
  return (lo & ~msk) | (hi & msk);
}
// eight sign bits -> byte masks of codes 0..7 (two words); grid bytes are >= 1 so (v ^ m) + (m & 1) is -v per byte
__device__ __forceinline__ void apply_signs(uint32_t& a, uint32_t& b, uint32_t s) {
  const uint32_t m0 = spread4(s) * 0xffu, m1 = spread4(s >> 4) * 0xffu;
  a = (a ^ m0) + (m0 & 0x01010101u);
  b = (b ^ m1) + (m1 & 0x01010101u);
}
// 3^n for n = 0..4
__device__ __forceinline__ uint32_t pow3_81(int n) { return n >= 4 ? 81u : (0x1b090301u >> (8 * n)) & 255u; }
// ggml's TQ1_0 trit ((uint8_t)(q * p) * 3) >> 8 of each byte q of w (p = 3^n <= 81 for all four), as -1 / 0 / 1 bytes.
// Bytes 0 / 2 and 1 / 3 go to the 16-bit halves of two words: q * p <= 20655 and (q * p mod 256) * 3 < 768 stay inside
// their half, so bits 8-9 of each half are the trit.
__device__ __forceinline__ uint32_t trits4(uint32_t w, uint32_t p) {
  const uint32_t e = (((w & 0x00ff00ffu) * p) & 0x00ff00ffu) * 3u;
  const uint32_t o = ((__builtin_amdgcn_perm(0u, w, 0x0c030c01u) * p) & 0x00ff00ffu) * 3u;  // bytes 1, 3 -> 0, 2
  return __builtin_amdgcn_perm(0u, 0x000100ffu, __builtin_amdgcn_perm(o, e, 0x07030501u));  // 0, 1, 2 -> -1, 0, 1
}
// ksigns_iq2xs: 7 sign bits + the parity bit
__device__ __forceinline__ uint32_t ksigns(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

// kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} and kvalues_fp4 {0,1,2,3,4,6,8,12,0,-1,..}
__device__ __forceinline__ uint32_t iq4nl(uint32_t q) {
  return tab16(q, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
}
__device__ __forceinline__ uint32_t fp4(uint32_t q) { return tab16(q, 0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu); }

// ---- the decoders: blk = start of the block, g = granule within it ----
template <int T>
__device__ __forceinline__ void dec(const uint8_t* __restrict__ b, int g, uint32_t c[8], float d[2], float m[2]) {
  constexpr int A = align_of<T>();
  m[0] = m[1] = 0.f;
  if constexpr (T == Q4_0 || T == Q4_1 || T == IQ4_NL) {
    const int o = T == Q4_1 ? 4 : 2;
    d[0] = d[1] = h2f(ld16(b));
    if constexpr (T == Q4_1) m[0] = m[1] = h2f(ld16(b + 2));
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t w = ld32<A>(b + o + 4 * j);
      uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
      if constexpr (T == Q4_0) { lo = bsub(lo, 0x08080808u); hi = bsub(hi, 0x08080808u); }
      if constexpr (T == IQ4_NL) { lo = iq4nl(lo); hi = iq4nl(hi); }
      c[j] = lo;
      c[4 + j] = hi;
    }
  } else if constexpr (T == Q5_0 || T == Q5_1) {
    const int o = T == Q5_1 ? 4 : 2;
    d[0] = d[1] = h2f(ld16(b));
    if constexpr (T == Q5_1) m[0] = m[1] = h2f(ld16(b + 2));
    const uint32_t qh = ld32<A>(b + o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t w = ld32<A>(b + o + 4 + 4 * j);
      uint32_t lo = (w & 0x0f0f0f0fu) | (spread4(qh >> (4 * j)) << 4);
      uint32_t hi = ((w >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * j)) << 4);
      if constexpr (T == Q5_0) { lo = bsub(lo, 0x10101010u); hi = bsub(hi, 0x10101010u); }
      c[j] = lo;
      c[4 + j] = hi;
    }
  } else if constexpr (T == Q8_0) {
    d[0] = d[1] = h2f(ld16(b));
#pragma unroll
    for (int j = 0; j < 8; j++) c[j] = ld32<A>(b + 2 + 4 * j);
  } else if constexpr (T == MXFP4) {
    const uint32_t e = ld8(b);
    d[0] = d[1] = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t w = ld32<1>(b + 1 + 4 * j);
      c[j] = fp4(w & 0x0f0f0f0fu);
      c[4 + j] = fp4((w >> 4) & 0x0f0f0f0fu);
    }
  } else if constexpr (T == NVFP4) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t x = ld8(b + 2 * g + h);
      const uint32_t e = (x >> 3) & 15, mm = x & 7;
      // ue4m3 / 2: exponent bias 7 (subnormals at e = 0), 0 and 0x7f decode to 0
      const float raw = e == 0 ? (float)mm * 0x1p-9f : __uint_as_float(((e + 120) << 23) | (mm << 20));
      d[h] = (x == 0 || x == 0x7f) ? 0.f : raw * 0.5f;
      const uint32_t w0 = ld32<4>(b + 4 + 16 * g + 8 * h), w1 = ld32<4>(b + 8 + 16 * g + 8 * h);
      c[4 * h + 0] = fp4(w0 & 0x0f0f0f0fu);
      c[4 * h + 1] = fp4(w1 & 0x0f0f0f0fu);
      c[4 * h + 2] = fp4((w0 >> 4) & 0x0f0f0f0fu);
      c[4 * h + 3] = fp4((w1 >> 4) & 0x0f0f0f0fu);
    }
  } else if constexpr (T == Q1_0) {
    d[0] = d[1] = h2f(ld16(b));
    const uint32_t bits = ld32<A>(b + 2 + 4 * g);
#pragma unroll
    for (int j = 0; j < 8; j++) c[j] = 0xffffffffu ^ (spread4(bits >> (4 * j)) * 0xfeu);
  } else if constexpr (T == Q2_0) {
    d[0] = d[1] = h2f(ld16(b));
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const uint32_t w = ld16(b + 2 + 8 * g + j);
      c[j] = bsub(spread2x4(w), 0x01010101u);
      c[j + 1] = bsub(spread2x4(w >> 8), 0x01010101u);
    }
  } else if constexpr (T == Q2_K) {
    const int n = g >> 2, shift = 2 * (g & 3);
    const uint32_t dd = ld32<4>(b + 80);
    const float D = h2f(dd & 0xffff), MN = h2f(dd >> 16);
    const uint32_t sc = ld16(b + 2 * g);
    d[0] = D * (float)(sc & 0xf);
    m[0] = -(MN * (float)((sc >> 4) & 0xf));
    d[1] = D * (float)((sc >> 8) & 0xf);
    m[1] = -(MN * (float)(sc >> 12));
#pragma unroll
    for (int j = 0; j < 8; j++) c[j] = (ld32<4>(b + 16 + 32 * n + 4 * j) >> shift) & 0x03030303u;
  } else if constexpr (T == Q3_K) {
    const int n = g >> 2, shift = 2 * (g & 3);
    const float D = h2f(ld16(b + 108));
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int k = 2 * g + h;
      const uint32_t low = k < 8 ? (ld8(b + 96 + k) & 0xf) : (ld8(b + 96 + k - 8) >> 4);
      const uint32_t hi2 = (ld8(b + 104 + (k & 3)) >> (2 * (k >> 2))) & 3;
      d[h] = D * (float)((int)(low | (hi2 << 4)) - 32);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t q = (ld32<A>(b + 32 + 32 * n + 4 * j) >> shift) & 0x03030303u;
      const uint32_t hb = (ld32<A>(b + 4 * j) >> g) & 0x01010101u;
      c[j] = bsub(q | (hb << 2), 0x04040404u);
    }
  } else if constexpr (T == Q4_K || T == Q5_K) {
    const uint32_t dd = ld32<4>(b);
    const float D = h2f(dd & 0xffff), MN = h2f(dd >> 16);
    uint32_t sc, mn;
    if (g < 4) {
      sc = ld8(b + 4 + g) & 63;
      mn = ld8(b + 8 + g) & 63;
    } else {
      sc = (ld8(b + 8 + g) & 0xf) | ((ld8(b + g) >> 6) << 4);
      mn = (ld8(b + 8 + g) >> 4) | ((ld8(b + 4 + g) >> 6) << 4);
    }
    d[0] = d[1] = D * (float)sc;
    m[0] = m[1] = -(MN * (float)mn);
    const int o = T == Q5_K ? 48 : 16, s = 4 * (g & 1);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint32_t q = (ld32<4>(b + o + 32 * (g >> 1) + 4 * j) >> s) & 0x0f0f0f0fu;
      if constexpr (T == Q5_K) q |= ((ld32<4>(b + 16 + 4 * j) >> g) & 0x01010101u) << 4;
      c[j] = q;
    }
  } else if constexpr (T == Q6_K) {
    const int n = g >> 2, r = g & 3;
    const float D = h2f(ld16(b + 208));
    const uint32_t sc = ld16(b + 192 + 8 * n + 2 * r);
    d[0] = D * (float)(int8_t)(sc & 0xff);
    d[1] = D * (float)(int8_t)(sc >> 8);
    const int lo = 64 * n + 32 * (r & 1), ns = 4 * (r >> 1);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t l4 = (ld32<A>(b + lo + 4 * j) >> ns) & 0x0f0f0f0fu;
      const uint32_t h2 = (ld32<A>(b + 128 + 32 * n + 4 * j) >> (2 * r)) & 0x03030303u;
      c[j] = bsub(l4 | (h2 << 4), 0x20202020u);
    }
  } else if constexpr (T == TQ1_0) {
    // qs (b + 0..47) and qh (b + 48..51) hold 5 / 4 trits per byte: trit n of qs[i] is element 32 n + i (i < 32) or
    // 160 + 16 n + (i - 32), trit n of qh[i] element 240 + 4 n + i. So word j of granule g (elements 32 g + 4 j ..) is
    //   g < 5:     trit g of qs[4 j ..]
    //   g = 5, 6:  trit 2 (g - 5) + j / 4 of qs[32 + 4 (j % 4) ..]
    //   g = 7:     j < 4 trit 4 of qs[32 + 4 j ..], j >= 4 trit j - 4 of qh
    // Offsets and powers depend on g only; the trits come four per word (trits4), no per-element selects.
    d[0] = d[1] = h2f(ld16(b + 52));
    const bool hi = g >= 5, q7 = g == 7;
    const int nlo = hi ? 2 * g - 10 : g, nhi = hi ? 2 * g - 9 : g;  // trit of words 0..3 / 4..7 (g < 7)
    const uint8_t* plo = b + (hi ? 32 : 0);
    const uint8_t* phi = b + (g < 5 ? 16 : q7 ? 36 : 32);  // g = 7: word 7 = qh, which replaces words 4..6
    // both 16-byte runs loaded whole and unconditionally (phi + 0..15 lies inside the block for every g): no branches,
    // one load each (as 2-byte pieces LLVM merged them into a 16-byte load plus a 4-byte reload of the first word)
    const uint4 L = ld128u(plo), H = ld128u(phi);
    const uint32_t wl[4] = {L.x, L.y, L.z, L.w}, wh[4] = {H.x, H.y, H.z, H.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      c[j] = trits4(wl[j], pow3_81(nlo));
      c[4 + j] = trits4(q7 ? wh[3] : wh[j], q7 ? pow3_81(j) : pow3_81(nhi));
    }
  } else if constexpr (T == TQ2_0) {
    d[0] = d[1] = h2f(ld16(b + 64));
    const int o = 32 * (g >> 2), s = 2 * (g & 3);
#pragma unroll
    for (int j = 0; j < 8; j++) c[j] = bsub((ld32<A>(b + o + 4 * j) >> s) & 0x03030303u, 0x01010101u);
  } else if constexpr (T == IQ2_XXS) {
    const float D = h2f(ld16(b));
    const uint32_t a0 = ld32<A>(b + 2 + 8 * g), a1 = ld32<A>(b + 6 + 8 * g);
    d[0] = d[1] = D * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint64_t gr = iq2xxs_grid[(a0 >> (8 * l)) & 255];
      uint32_t x = (uint32_t)gr, y = (uint32_t)(gr >> 32);
      apply_signs(x, y, ksigns((a1 >> (7 * l)) & 127));
      c[2 * l] = x;
      c[2 * l + 1] = y;
    }
  } else if constexpr (T == IQ2_XS) {
    const float D = h2f(ld16(b));
    const uint32_t s = ld8(b + 66 + g);
    d[0] = D * (0.5f + (float)(s & 0xf)) * 0.25f;
    d[1] = D * (0.5f + (float)(s >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t q = ld16(b + 2 + 2 * (4 * g + l));
      const uint64_t gr = iq2xs_grid[q & 511];
      uint32_t x = (uint32_t)gr, y = (uint32_t)(gr >> 32);
      apply_signs(x, y, ksigns(q >> 9));
      c[2 * l] = x;
      c[2 * l + 1] = y;
    }
  } else if constexpr (T == IQ2_S) {
    const float D = h2f(ld16(b));
    const uint32_t s = ld8(b + 74 + g), qh = ld8(b + 66 + g);
    d[0] = D * (0.5f + (float)(s & 0xf)) * 0.25f;
    d[1] = D * (0.5f + (float)(s >> 4)) * 0.25f;
    const uint32_t qs = ld32<A>(b + 2 + 4 * g), sg = ld32<A>(b + 34 + 4 * g);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint64_t gr = iq2s_grid[((qs >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
      uint32_t x = (uint32_t)gr, y = (uint32_t)(gr >> 32);
      apply_signs(x, y, (sg >> (8 * l)) & 255);
      c[2 * l] = x;
      c[2 * l + 1] = y;
    }
  } else if constexpr (T == IQ3_XXS) {
    const float D = h2f(ld16(b));
    const uint32_t aux = ld32<A>(b + 66 + 4 * g);
    d[0] = d[1] = D * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint32_t q0 = ld32<A>(b + 2 + 8 * g), q1 = ld32<A>(b + 6 + 8 * g);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t qq = l < 2 ? q0 : q1;
      uint32_t x = iq3xxs_grid[(qq >> (16 * (l & 1))) & 255], y = iq3xxs_grid[(qq >> (16 * (l & 1) + 8)) & 255];
      apply_signs(x, y, ksigns((aux >> (7 * l)) & 127));
      c[2 * l] = x;
      c[2 * l + 1] = y;
    }
  } else if constexpr (T == IQ3_S) {
    const float D = h2f(ld16(b));
    const uint32_t sc = ld8(b + 106 + (g >> 1)), qh = ld8(b + 66 + g);
    d[0] = d[1] = D * (float)(1 + 2 * ((sc >> (4 * (g & 1))) & 0xf));
    const uint32_t q0 = ld32<A>(b + 2 + 8 * g), q1 = ld32<A>(b + 6 + 8 * g), sg = ld32<A>(b + 74 + 4 * g);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t qq = l < 2 ? q0 : q1;
      const uint32_t i1 = ((qq >> (16 * (l & 1))) & 255) | ((qh << (8 - 2 * l)) & 256);
      const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 255) | ((qh << (7 - 2 * l)) & 256);
      uint32_t x = iq3s_grid[i1], y = iq3s_grid[i2];
      apply_signs(x, y, (sg >> (8 * l)) & 255);
      c[2 * l] = x;
      c[2 * l + 1] = y;
    }
  } else if constexpr (T == IQ1_S) {
    const float D = h2f(ld16(b));
    const uint32_t qh = ld16(b + 34 + 2 * g), qs = ld32<A>(b + 2 + 4 * g);
    d[0] = d[1] = D * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    const uint32_t k = qh & 0x8000 ? 0x09090909u : 0x07070707u;  // 8 (q - 1) -+ 1 with q = grid + 1
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t gr = iq1s_grid_gpu[((qs >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)];
      c[2 * l] = bsub((gr & 0x0f0f0f0fu) << 3, k);
      c[2 * l + 1] = bsub(((gr >> 4) & 0x0f0f0f0fu) << 3, k);
    }
  } else if constexpr (T == IQ1_M) {
    const uint32_t s01 = ld32<A>(b + 48), s23 = ld32<A>(b + 52);
    const uint32_t sf = ((s01 & 0xffff) >> 12) | (((s01 >> 16) >> 8) & 0x00f0) | (((s23 & 0xffff) >> 4) & 0x0f00) |
                        ((s23 >> 16) & 0xf000);
    const float D = h2f(sf);
    const uint32_t sc = (g >> 1) == 0 ? (s01 & 0xffff) : (g >> 1) == 1 ? (s01 >> 16) : (g >> 1) == 2 ? (s23 & 0xffff) : (s23 >> 16);
    d[0] = D * (float)(2 * ((sc >> (6 * (g & 1) + 0)) & 7) + 1) * 0.125f;
    d[1] = D * (float)(2 * ((sc >> (6 * (g & 1) + 3)) & 7) + 1) * 0.125f;
    const uint32_t qs = ld32<A>(b + 4 * g), qh = ld16(b + 32 + 2 * g);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t h = (qh >> (8 * (l >> 1))) & 255;
      const uint32_t idx = ((qs >> (8 * l)) & 255) | ((l & 1 ? (h << 4) : (h << 8)) & 0x700);
      const uint32_t neg = l & 1 ? (h & 0x80) : (h & 0x08);
      const uint32_t k = neg ? 0x09090909u : 0x07070707u;
      const uint32_t gr = iq1s_grid_gpu[idx];
      c[2 * l] = bsub((gr & 0x0f0f0f0fu) << 3, k);
      c[2 * l + 1] = bsub(((gr >> 4) & 0x0f0f0f0fu) << 3, k);
    }
  } else if constexpr (T == IQ4_XS) {
    const float D = h2f(ld16(b));
    const uint32_t sh = ld16(b + 2), sl = ld8(b + 4 + (g >> 1));
    const int ls = (int)(((sl >> (4 * (g & 1))) & 0xf) | (((sh >> (2 * g)) & 3) << 4));
    d[0] = d[1] = D * (float)(ls - 32);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t w = ld32<4>(b + 8 + 16 * g + 4 * j);
      c[j] = iq4nl(w & 0x0f0f0f0fu);
      c[4 + j] = iq4nl((w >> 4) & 0x0f0f0f0fu);
    }
  }
}

// signed byte b of w as float
template <int B>
__device__ __forceinline__ float sbyte(uint32_t w) { return (float)(int)(int8_t)(w >> (8 * B)); }
__device__ __forceinline__ float sbyte(uint32_t w, int b) { return (float)(int)(int8_t)(w >> (8 * b)); }

// decoded granule as 32 floats: fma(d, code, m) (= ggml's value), optionally rounded to bf16 / fp16 (RNE)
template <int R>  // 0: fp32, 1: bf16, 2: fp16
__device__ __forceinline__ float round_to(float f) {
  if constexpr (R == 1) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
  } else if constexpr (R == 2) {
    // the barrier keeps fast-math from narrowing fma(d, code, m) -> fp16 into an fp16 FMA (one rounding of the exact
    // value instead of ggml's fp32 value rounded): emits nothing
    asm("" : "+v"(f));
    return (float)(_Float16)f;
  } else {
    return f;
  }
}

}  // namespace kern::gg
