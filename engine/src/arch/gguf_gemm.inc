// GGUF GEMM kernels (included by gguf_gemm_a.hip / gguf_gemm_b.hip, which instantiate them for groups of types so
// the type-specialised kernels compile in parallel). See arch/gguf.h.
//
// C^T = W X^T per 128-row x BM-token tile, 256 threads (8 waves), K steps of 64 columns:
//  - every thread decodes one 32-column granule of one weight row per step (gguf_dec.h) straight from global memory
//    into the LDS tile (A16: values rounded to the compute type; A8: the int8 codes plus per-16 scales / offsets);
//  - the activation tile is prefetched into registers one step ahead;
//  - WMMA 16x16x16 (bf16 / fp16 -> fp32, or iu8 -> int32 rescaled in fp32 per granule / half).
#include "arch/gguf.h"
#include "arch/gguf_dec.h"
#include "arch/gguf_kern.h"

namespace kern::gg {
namespace {

typedef _Float16 v8h_ __attribute__((ext_vector_type(8)));

constexpr int BN = 128, KS = 64;

template <int R>
__device__ __forceinline__ uint32_t pack16(float a, float b) {
  if constexpr (R == 1) {
    return (__float_as_uint(round_to<1>(a)) >> 16) | (__float_as_uint(round_to<1>(b)) & 0xffff0000u);
  } else {
    asm("" : "+v"(a), "+v"(b));  // fp32 value first, then RNE to fp16 (see round_to)
    const _Float16 x = (_Float16)a, y = (_Float16)b;
    uint16_t ux, uy;
    __builtin_memcpy(&ux, &x, 2);
    __builtin_memcpy(&uy, &y, 2);
    return (uint32_t)ux | ((uint32_t)uy << 16);
  }
}

// ---------------- A16: weights decoded to bf16 (R = 1) / fp16 (R = 2) ----------------
template <int T, int R, int BM>
__global__ void __launch_bounds__(256) k_gm16(GmArgs a) {
  constexpr int LDW = KS + 8;           // LDS row stride (elements): 144 bytes, conflict-free 16-byte fragment reads
  constexpr int WNW = 8 / (BM / 32);    // waves along N
  constexpr int RW = BN / WNW, TN = RW / 16;
  constexpr int XC = BM * 8 / 256;      // 16-byte activation chunks per thread
  __shared__ __attribute__((aligned(16))) uint16_t Ws[BN * LDW];
  __shared__ __attribute__((aligned(16))) uint16_t Xs[BM * LDW];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int wn = wv % WNW, wm = wv / WNW;
  const int dr = t >> 1, dk = t & 1;
  const bool drow = n0 + dr < a.N;
  const uint8_t* wrow = a.w + (int64_t)(n0 + dr) * a.rb;
  const uint16_t* X = (const uint16_t*)a.x;
  v8f acc[TN][2];
#pragma unroll
  for (int i = 0; i < TN; i++) acc[i][0] = acc[i][1] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  uint4 xr[XC];
  auto load_x = [&](int k0) {
#pragma unroll
    for (int i = 0; i < XC; i++) {
      const int c = t + 256 * i, r = c >> 3, k = k0 + (c & 7) * 8;
      xr[i] = (m0 + r < a.M && k < a.K) ? *(const uint4*)(X + (int64_t)(m0 + r) * a.ldx + k) : uint4{0, 0, 0, 0};
    }
  };
  load_x(0);
  for (int k0 = 0; k0 < a.K; k0 += KS) {
    uint32_t wq[16];
    const int gi = (k0 >> 5) + dk;
    if (drow && gi * 32 < a.K) {
      uint32_t c[8];
      float d[2], m[2];
      dec<T>(wrow + (int64_t)(gi / Tr<T>::gpb) * Tr<T>::bytes, gi % Tr<T>::gpb, c, d, m);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float dd = d[j >> 2], mm = m[j >> 2];
        wq[2 * j] = pack16<R>(fmaf(dd, sbyte<0>(c[j]), mm), fmaf(dd, sbyte<1>(c[j]), mm));
        wq[2 * j + 1] = pack16<R>(fmaf(dd, sbyte<2>(c[j]), mm), fmaf(dd, sbyte<3>(c[j]), mm));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; j++) wq[j] = 0;
    }
    __syncthreads();  // the previous step's fragment reads are done
    {
      uint4* dst = (uint4*)(Ws + dr * LDW + dk * 32);
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j] = uint4{wq[4 * j], wq[4 * j + 1], wq[4 * j + 2], wq[4 * j + 3]};
#pragma unroll
      for (int i = 0; i < XC; i++) {
        const int c = t + 256 * i;
        *(uint4*)(Xs + (c >> 3) * LDW + (c & 7) * 8) = xr[i];
      }
    }
    __syncthreads();
    if (k0 + KS < a.K) load_x(k0 + KS);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint4 fa[TN], fb[2];
#pragma unroll
      for (int i = 0; i < TN; i++)
        fa[i] = *(const uint4*)(Ws + (wn * RW + i * 16 + (lane & 15)) * LDW + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int i = 0; i < 2; i++)
        fb[i] = *(const uint4*)(Xs + (wm * 32 + i * 16 + (lane & 15)) * LDW + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int i = 0; i < TN; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          if constexpr (R == 1) {
            v8s av, bv;
            __builtin_memcpy(&av, &fa[i], 16);
            __builtin_memcpy(&bv, &fb[j], 16);
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc[i][j]);
          } else {
            v8h_ av, bv;
            __builtin_memcpy(&av, &fa[i], 16);
            __builtin_memcpy(&bv, &fb[j], 16);
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[i][j]);
          }
        }
    }
  }
#pragma unroll
  for (int i = 0; i < TN; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int m = m0 + wm * 32 + j * 16 + (lane & 15), n = n0 + wn * RW + i * 16 + (lane >> 4) * 8;
      if (m < a.M && n < a.N) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; e++) v[e] = acc[i][j][e];
        epi8(a, m, n, v, min(8, a.N - n));
      }
    }
}

// ---------------- A8 / A4: int8 codes x int8 activation codes, rescaled per granule (or half) ----------------
template <int T, int BM>
__global__ void __launch_bounds__(256) k_gm8(GmArgs a) {
  constexpr int LDB = KS + 8;           // LDS row stride (bytes): 72, conflict-free 8-byte fragment reads
  constexpr int WNW = 8 / (BM / 32);
  constexpr int RW = BN / WNW, TN = RW / 16;
  constexpr int XC = BM * 8 / 256;      // 8-byte activation chunks per thread
  constexpr bool AFF = Tr<T>::affine, HALF = Tr<T>::half;
  __shared__ __attribute__((aligned(16))) uint8_t Wq[BN * LDB];
  __shared__ __attribute__((aligned(16))) uint8_t Xq[BM * LDB];
  __shared__ __attribute__((aligned(16))) float Wd[4 * BN];
  __shared__ __attribute__((aligned(16))) float Wm[AFF ? 4 * BN : 4];
  __shared__ float Xd[BM * 2];
  __shared__ float Xh[AFF ? BM * 4 : 4];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int wn = wv % WNW, wm = wv / WNW;
  const int dr = t >> 1, dk = t & 1;
  const bool drow = n0 + dr < a.N;
  const uint8_t* wrow = a.w + (int64_t)(n0 + dr) * a.rb;
  const int8_t* X = (const int8_t*)a.x;
  const int64_t lds_ = a.ldx / 32, ldh = a.ldx / 16;
  v8f acc[TN][2];
#pragma unroll
  for (int i = 0; i < TN; i++) acc[i][0] = acc[i][1] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  uint2 xr[XC];
  float xs_r = 0.f, xh_r[2] = {0.f, 0.f};  // thread t < 2 BM: scale (t / 2, t & 1); AFF: half sums
  auto load_x = [&](int k0) {
#pragma unroll
    for (int i = 0; i < XC; i++) {
      const int c = t + 256 * i, r = c >> 3, k = k0 + (c & 7) * 8;
      xr[i] = (m0 + r < a.M && k < a.K) ? *(const uint2*)(X + (int64_t)(m0 + r) * a.ldx + k) : uint2{0, 0};
    }
    if (t < 2 * BM) {
      const int r = t >> 1, g = (k0 >> 5) + (t & 1);
      const bool ok = m0 + r < a.M && g * 32 < a.K;
      xs_r = ok ? a.xs[(int64_t)(m0 + r) * lds_ + g] : 0.f;
      if constexpr (AFF) {
        xh_r[0] = ok ? a.xh[(int64_t)(m0 + r) * ldh + 2 * g] : 0.f;
        xh_r[1] = ok ? a.xh[(int64_t)(m0 + r) * ldh + 2 * g + 1] : 0.f;
      }
    }
  };
  load_x(0);
  for (int k0 = 0; k0 < a.K; k0 += KS) {
    uint32_t c[8];
    float d[2] = {0.f, 0.f}, m[2] = {0.f, 0.f};
    const int gi = (k0 >> 5) + dk;
    if (drow && gi * 32 < a.K) {
      dec<T>(wrow + (int64_t)(gi / Tr<T>::gpb) * Tr<T>::bytes, gi % Tr<T>::gpb, c, d, m);
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) c[j] = 0;
    }
    __syncthreads();
    {
      uint2* dst = (uint2*)(Wq + dr * LDB + dk * 32);
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j] = uint2{c[2 * j], c[2 * j + 1]};
      Wd[(2 * dk) * BN + dr] = d[0];
      Wd[(2 * dk + 1) * BN + dr] = d[1];
      if constexpr (AFF) {
        Wm[(2 * dk) * BN + dr] = m[0];
        Wm[(2 * dk + 1) * BN + dr] = m[1];
      }
#pragma unroll
      for (int i = 0; i < XC; i++) {
        const int cc = t + 256 * i;
        *(uint2*)(Xq + (cc >> 3) * LDB + (cc & 7) * 8) = xr[i];
      }
      if (t < 2 * BM) {
        Xd[t] = xs_r;
        if constexpr (AFF) {
          Xh[(t >> 1) * 4 + 2 * (t & 1)] = xh_r[0];
          Xh[(t >> 1) * 4 + 2 * (t & 1) + 1] = xh_r[1];
        }
      }
    }
    __syncthreads();
    if (k0 + KS < a.K) load_x(k0 + KS);
#pragma unroll
    for (int g = 0; g < 2; g++) {
#pragma unroll
      for (int i = 0; i < TN; i++) {
        const int rbase = wn * RW + i * 16;
        const uint8_t* wa = Wq + (rbase + (lane & 15)) * LDB + g * 32 + (lane >> 4) * 8;
        const uint2 a0 = *(const uint2*)wa, a1 = *(const uint2*)(wa + 16);
        const int nr = rbase + (lane >> 4) * 8;  // this lane's 8 rows
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int tok = wm * 32 + j * 16 + (lane & 15);
          const uint8_t* xb = Xq + tok * LDB + g * 32 + (lane >> 4) * 8;
          const uint2 b0 = *(const uint2*)xb, b1 = *(const uint2*)(xb + 16);
          const float dx = Xd[tok * 2 + g];
          const v2i A0 = {(int)a0.x, (int)a0.y}, A1 = {(int)a1.x, (int)a1.y};
          const v2i B0 = {(int)b0.x, (int)b0.y}, B1 = {(int)b1.x, (int)b1.y};
          if constexpr (!HALF) {
            v8i p = {0, 0, 0, 0, 0, 0, 0, 0};
            p = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B0, p, false);
            p = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B1, p, false);
            const float4 w0 = *(const float4*)(Wd + (2 * g) * BN + nr), w1 = *(const float4*)(Wd + (2 * g) * BN + nr + 4);
            const float dw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int e = 0; e < 8; e++) acc[i][j][e] = fmaf((float)p[e] * dw[e], dx, acc[i][j][e]);
            if constexpr (AFF) {
              const float hs = Xh[tok * 4 + 2 * g] + Xh[tok * 4 + 2 * g + 1];
              const float4 q0 = *(const float4*)(Wm + (2 * g) * BN + nr), q1 = *(const float4*)(Wm + (2 * g) * BN + nr + 4);
              const float mw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
              for (int e = 0; e < 8; e++) acc[i][j][e] = fmaf(mw[e], hs, acc[i][j][e]);
            }
          } else {
#pragma unroll
            for (int h = 0; h < 2; h++) {
              v8i p = {0, 0, 0, 0, 0, 0, 0, 0};
              p = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, h ? A1 : A0, true, h ? B1 : B0, p, false);
              const int hh = 2 * g + h;
              const float4 w0 = *(const float4*)(Wd + hh * BN + nr), w1 = *(const float4*)(Wd + hh * BN + nr + 4);
              const float dw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
              for (int e = 0; e < 8; e++) acc[i][j][e] = fmaf((float)p[e] * dw[e], dx, acc[i][j][e]);
              if constexpr (AFF) {
                const float hs = Xh[tok * 4 + hh];
                const float4 q0 = *(const float4*)(Wm + hh * BN + nr), q1 = *(const float4*)(Wm + hh * BN + nr + 4);
                const float mw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int e = 0; e < 8; e++) acc[i][j][e] = fmaf(mw[e], hs, acc[i][j][e]);
              }
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TN; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int m = m0 + wm * 32 + j * 16 + (lane & 15), n = n0 + wn * RW + i * 16 + (lane >> 4) * 8;
      if (m < a.M && n < a.N) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; e++) v[e] = acc[i][j][e];
        epi8(a, m, n, v, min(8, a.N - n));
      }
    }
}

template <int T>
void launch_gm(const GmArgs& a, hipStream_t st) {
  const int bm = a.M <= 32 ? 32 : (a.M <= 64 ? 64 : 128);
  const dim3 grid((a.N + BN - 1) / BN, (a.M + bm - 1) / bm);
  if (a.xt == 0 || a.xt == 1) {
    if (a.xt == 0) {
      if (bm == 32) hipLaunchKernelGGL((k_gm16<T, 1, 32>), grid, dim3(256), 0, st, a);
      else if (bm == 64) hipLaunchKernelGGL((k_gm16<T, 1, 64>), grid, dim3(256), 0, st, a);
      else hipLaunchKernelGGL((k_gm16<T, 1, 128>), grid, dim3(256), 0, st, a);
    } else {
      if (bm == 32) hipLaunchKernelGGL((k_gm16<T, 2, 32>), grid, dim3(256), 0, st, a);
      else if (bm == 64) hipLaunchKernelGGL((k_gm16<T, 2, 64>), grid, dim3(256), 0, st, a);
      else hipLaunchKernelGGL((k_gm16<T, 2, 128>), grid, dim3(256), 0, st, a);
    }
  } else {
    if (bm == 32) hipLaunchKernelGGL((k_gm8<T, 32>), grid, dim3(256), 0, st, a);
    else if (bm == 64) hipLaunchKernelGGL((k_gm8<T, 64>), grid, dim3(256), 0, st, a);
    else hipLaunchKernelGGL((k_gm8<T, 128>), grid, dim3(256), 0, st, a);
  }
}

}  // namespace
}  // namespace kern::gg
