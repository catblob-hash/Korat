// 2D convolution (bf16 WMMA), NHWC activations with channels padded to a multiple of 32. conv2d runs the implicit-GEMM
// path in gemm.hip (conv_gemm); this file keeps the original direct kernel as the reference (KORAT_CONV=old).
// out[pix, co] = bias[co] + sum_{tap, ci} W[co, tap, ci] * in[src(pix, tap), ci]  (+ resid[pix, co])
// A K-tile (32 channels) never straddles a tap, so the tap is uniform per K-tile.
// Optional fused nearest-2x upsampling of the input (decoder Resample: Upsample + Conv3x3).
#include "gemm_common.h"
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kern {
namespace {
using namespace gemmc;

template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM* WN * 32) k_conv(ConvParams p) {
  using C = Cfg<BM, BN, WM, WN>;
  __shared__ __attribute__((aligned(16))) uint8_t sm[2][(BM + BN) * ROWB];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave % WM, wn = wave / WM;
  const int M = p.Ho * p.Wo, N = p.Cout;
  const int ntm = (M + BM - 1) / BM;
  const int mt = blockIdx.x % ntm, nt = blockIdx.x / ntm;
  const int m0 = mt * BM, n0 = nt * BN;
  const int Kb = p.kh * p.kw * p.Cin * 2;
  const int tiles_per_tap = p.Cin / 32;
  const int Hs = p.upsample ? 2 * p.H : p.H, Ws = p.upsample ? 2 * p.W : p.W;

  // per-chunk precompute
  int crow[C::CPT], ccol[C::CPT], oy[C::CPT], ox[C::CPT];
  bool cok[C::CPT];
#pragma unroll
  for (int c = 0; c < C::CPT; c++) {
    const int chunk = tid + c * C::NT;
    const int row = chunk >> 2;
    crow[c] = row;
    ccol[c] = (chunk & 3) * 16;
    if (row < BM) {
      const int m = m0 + row;
      cok[c] = chunk < C::CHUNKS && m < M;
      oy[c] = m / p.Wo;
      ox[c] = m % p.Wo;
    } else {
      cok[c] = chunk < C::CHUNKS && (n0 + row - BM) < N;
      oy[c] = ox[c] = 0;
    }
  }

  typename AccT<false>::T acc[C::TN][C::TM];
#pragma unroll
  for (int i = 0; i < C::TN; i++)
#pragma unroll
    for (int j = 0; j < C::TM; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0.f;

  const int KT = Kb / 64;
  uint4 stg[C::CPT];

#define CONV_GLOAD(KT_)                                                                                   \
  {                                                                                                       \
    const int kt_ = (KT_);                                                                                \
    const int tap = kt_ / tiles_per_tap, ci0 = (kt_ % tiles_per_tap) * 32;                               \
    const int ky = tap / p.kw, kx = tap % p.kw;                                                           \
    _Pragma("unroll") for (int c = 0; c < C::CPT; c++) {                                                  \
      uint4 v = {0, 0, 0, 0};                                                                             \
      if (cok[c]) {                                                                                       \
        if (crow[c] < BM) {                                                                               \
          const int sy = oy[c] * p.stride - p.pad_t + ky, sx = ox[c] * p.stride - p.pad_l + kx;           \
          if (sy >= 0 && sy < Hs && sx >= 0 && sx < Ws) {                                                 \
            const int iy = p.upsample ? (sy >> 1) : sy, ix = p.upsample ? (sx >> 1) : sx;                 \
            v = *(const uint4*)((const uint8_t*)(p.in + ((int64_t)iy * p.W + ix) * p.Cin + ci0) + ccol[c]);  \
          }                                                                                               \
        } else {                                                                                          \
          const int n = n0 + crow[c] - BM;                                                                \
          v = *(const uint4*)((const uint8_t*)p.w + (int64_t)n * Kb + (int64_t)kt_ * 64 + ccol[c]);             \
        }                                                                                                 \
      }                                                                                                   \
      stg[c] = v;                                                                                         \
    }                                                                                                     \
  }
#define CONV_SSTORE(BUF)                                                                                  \
  _Pragma("unroll") for (int c = 0; c < C::CPT; c++) if (tid + c * C::NT < C::CHUNKS)                     \
      *(uint4*)&sm[BUF][crow[c] * ROWB + ccol[c]] = stg[c];

  CONV_GLOAD(0);
  CONV_SSTORE(0);
  __syncthreads();
  for (int kt = 0; kt < KT; kt++) {
    const int cur = kt & 1;
    if (kt + 1 < KT) CONV_GLOAD(kt + 1);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint4 a[C::TN], b[C::TM];
      const int ko = (lane >> 4) * 16 + h * 32;
#pragma unroll
      for (int tn = 0; tn < C::TN; tn++)
        a[tn] = *(const uint4*)&sm[cur][(BM + wn * C::WTN + tn * 16 + (lane & 15)) * ROWB + ko];
#pragma unroll
      for (int tm = 0; tm < C::TM; tm++)
        b[tm] = *(const uint4*)&sm[cur][(wm * C::WTM + tm * 16 + (lane & 15)) * ROWB + ko];
#pragma unroll
      for (int tn = 0; tn < C::TN; tn++)
#pragma unroll
        for (int tm = 0; tm < C::TM; tm++) mma<false>(acc[tn][tm], a[tn], b[tm]);
    }
    if (kt + 1 < KT) { CONV_SSTORE(cur ^ 1); }
    __syncthreads();
  }
#undef CONV_GLOAD
#undef CONV_SSTORE

#pragma unroll
  for (int tm = 0; tm < C::TM; tm++) {
    const int m = m0 + wm * C::WTM + tm * 16 + (lane & 15);
    if (m >= M) continue;
#pragma unroll
    for (int tn = 0; tn < C::TN; tn++) {
      const int n = n0 + wn * C::WTN + tn * 16 + (lane >> 4) * 8;
      if (n >= N) continue;
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = acc[tn][tm][i] + (p.bias ? p.bias[n + i] : 0.f);
      if (p.resid) {
        float r[8];
        load8_bf(p.resid + (int64_t)m * N + n, r);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] += r[i];
      }
      store8_bf(p.out + (int64_t)m * N + n, v);
    }
  }
}

}  // namespace

// the original direct kernel (one 32-channel K tile per barrier, register-staged double buffer)
void conv2d_ref(const ConvParams& p, hipStream_t st) {
  if (p.Cin % 32 != 0 || p.Cout % 16 != 0) {
    fprintf(stderr, "conv2d: Cin %d must be a multiple of 32 and Cout %d of 16\n", p.Cin, p.Cout);
    abort();
  }
  const int M = p.Ho * p.Wo;
  if (p.Cout >= 256) {
    const int ntm = (M + 127) / 128, ntn = (p.Cout + 127) / 128;
    hipLaunchKernelGGL((k_conv<128, 128, 2, 4>), dim3(ntm * ntn), dim3(256), 0, st, p);
  } else {
    const int ntm = (M + 127) / 128, ntn = (p.Cout + 63) / 64;
    hipLaunchKernelGGL((k_conv<128, 64, 4, 2>), dim3(ntm * ntn), dim3(256), 0, st, p);
  }
}

}  // namespace kern
