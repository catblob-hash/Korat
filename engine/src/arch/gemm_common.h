// Shared WMMA GEMM building blocks (gfx12).
#pragma once
#include "kcommon.h"

namespace kern {
namespace gemmc {

constexpr int ROWB = 80;  // LDS bytes per tile row: 64 data + 16 pad (conflict-free 16-lane b128 reads)

template <bool INT8>
struct AccT;
template <>
struct AccT<true> { using T = v8i; };
template <>
struct AccT<false> { using T = v8f; };

template <bool INT8>
__device__ __forceinline__ void mma(typename AccT<INT8>::T& c, const uint4& a, const uint4& b);
template <>
__device__ __forceinline__ void mma<true>(v8i& c, const uint4& a, const uint4& b) {
  v2i a0 = {(int)a.x, (int)a.y}, a1 = {(int)a.z, (int)a.w};
  v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
}
template <>
__device__ __forceinline__ void mma<false>(v8f& c, const uint4& a, const uint4& b) {
  v8s av, bv;
  __builtin_memcpy(&av, &a, 16);
  __builtin_memcpy(&bv, &b, 16);
  c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, c);
}

template <int BM, int BN, int WM, int WN>
struct Cfg {
  static constexpr int NT = WM * WN * 32;
  static constexpr int WTM = BM / WM, WTN = BN / WN;
  static constexpr int TM = WTM / 16, TN = WTN / 16;
  static constexpr int CHUNKS = (BM + BN) * 4;
  static constexpr int CPT = (CHUNKS + NT - 1) / NT;
  static_assert(TM >= 1 && TN >= 1, "wave tile too small");
};


}  // namespace gemmc
}  // namespace kern
