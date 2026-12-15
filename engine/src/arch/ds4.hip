// DeepSeek-V4.1 kernels (see ds4_kernels.h for the numerics contract).
#include "kcommon.h"
#include "kernels.h"
#include "ds4_kernels.h"
#include "ds4_common.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace kern::ds4 {

// ---------------------------------------------------------------------------------------------- GEMV
// One wave: RPW weight rows x up to MM activation rows; lanes stride K in 16-byte weight chunks.
template <WF F>
struct WTraits;
template <>
struct WTraits<WF::FP8B> { static constexpr int EPC = 16; };
template <>
struct WTraits<WF::FP4> { static constexpr int EPC = 32; };
template <>
struct WTraits<WF::BF16> { static constexpr int EPC = 8; };

template <WF F>
__device__ __forceinline__ int64_t w_row_bytes(int K) {
  return F == WF::FP4 ? K / 2 : F == WF::FP8B ? (int64_t)K : int64_t(2) * K;
}

template <WF F, int MM, int RPW, bool XF>
__device__ __forceinline__ void gemv_body(const GemvA& a) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 8 + wave) * RPW;
  if (n0 >= a.w.N) return;
  const int K = a.w.K;
  constexpr int EPC = WTraits<F>::EPC;
  const int64_t ldw = a.w.ldw ? a.w.ldw : w_row_bytes<F>(K);
  const int64_t lds = a.w.lds ? a.w.lds : (int64_t)(K / 32);
  float acc[RPW][MM];
#pragma unroll
  for (int r = 0; r < RPW; r++)
#pragma unroll
    for (int m = 0; m < MM; m++) acc[r][m] = 0.f;
  const int nch = K / EPC;
  for (int c = lane; c < nch; c += 32) {
    const int k0 = c * EPC;
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      const int n = n0 + r;
      if (n >= a.w.N) break;
      const uint4 wv = *(const uint4*)(a.w.w + (int64_t)n * ldw + (int64_t)c * 16);
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
      float wf[EPC];
      float sc = 1.f;
      if constexpr (F == WF::FP8B) {
#pragma unroll
        for (int i = 0; i < 4; i++) fp8x4(ww[i], wf + 4 * i);
        sc = e8m0f(a.w.s[(int64_t)(n >> 5) * lds + (k0 >> 5)]);
      } else if constexpr (F == WF::FP4) {
#pragma unroll
        for (int i = 0; i < 4; i++) fp4x8(ww[i], wf + 8 * i);
        sc = e8m0f(a.w.s[(int64_t)n * lds + (k0 >> 5)]);
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) bf8x(ww[i], wf + 2 * i);
      }
      const int64_t xoff = a.xgrp ? (int64_t)(n / a.xgrp) * K : 0;
#pragma unroll
      for (int m = 0; m < MM; m++) {
        if (m >= a.M) break;
        float xv[EPC];
        if constexpr (XF) {
          const float* xp = a.xf + (int64_t)m * a.ldx + xoff + k0;
#pragma unroll
          for (int i = 0; i < EPC; i += 4) {
            const float4 v = *(const float4*)(xp + i);
            xv[i] = v.x; xv[i + 1] = v.y; xv[i + 2] = v.z; xv[i + 3] = v.w;
          }
        } else {
          const bf16_t* xp = a.x + (int64_t)m * a.ldx + xoff + k0;
#pragma unroll
          for (int i = 0; i < EPC; i += 8) load8_bf(xp + i, xv + i);
        }
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < EPC; i++) p = fmaf(wf[i], xv[i], p);
        acc[r][m] = fmaf(p, sc, acc[r][m]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; r++) {
    const int n = n0 + r;
#pragma unroll
    for (int m = 0; m < MM; m++) {
      const float v = wave_sum(acc[r][m]);
      if (lane == 0 && n < a.w.N && m < a.M) {
        if (a.of) {
          float* o = a.of + (int64_t)m * a.ldo + n;
          *o = a.add ? *o + v : v;
        } else {
          a.ob[(int64_t)m * a.ldo + n] = f2bf(v);
        }
      }
    }
  }
}

template <WF F, int MM, int RPW, bool XF>
__global__ void __launch_bounds__(256) k_gemv(GemvA a) {
  gemv_body<F, MM, RPW, XF>(a);
}
template <WF F, int MM, int RPW>
__global__ void __launch_bounds__(256) k_gemv_b(GemvBatch b) {
  gemv_body<F, MM, RPW, false>(b.a[blockIdx.y]);
}

// M = 1 (the decode case): the activation chunk is loaded once per chunk and reused by RPW rows; FP8 block scales
// (one per 32 rows) are loaded once per chunk for the wave's rows (RPW divides 32, rows aligned)
template <WF F, int RPW, bool XF>
__global__ void __launch_bounds__(256) k_gemv1(GemvA a) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 8 + wave) * RPW;
  if (n0 >= a.w.N) return;
  const int K = a.w.K;
  constexpr int EPC = WTraits<F>::EPC;
  const int64_t ldw = a.w.ldw ? a.w.ldw : w_row_bytes<F>(K);
  const int64_t lds = a.w.lds ? a.w.lds : (int64_t)(K / 32);
  float acc[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) acc[r] = 0.f;
  const int nch = K / EPC;
  const int64_t xoff = a.xgrp ? (int64_t)(n0 / a.xgrp) * K : 0;  // RPW rows never straddle a group (xgrp % RPW == 0)
  const int rows = min(RPW, a.w.N - n0);
  const int iters = (nch + 31) / 32;  // uniform trip count (the fused act_quant shuffles between lane pairs)
  for (int it = 0; it < iters; it++) {
    const int c = it * 32 + lane;
    const bool on = c < nch;
    const int k0 = (on ? c : 0) * EPC;
    float xv[EPC];
    if constexpr (XF) {
      const float* xp = a.xf + xoff + k0;
#pragma unroll
      for (int i = 0; i < EPC; i += 4) {
        const float4 v = *(const float4*)(xp + i);
        xv[i] = v.x; xv[i + 1] = v.y; xv[i + 2] = v.z; xv[i + 3] = v.w;
      }
    } else {
      const bf16_t* xp = a.x + xoff + k0;
#pragma unroll
      for (int i = 0; i < EPC; i += 8) load8_bf(xp + i, xv + i);
      if constexpr (F == WF::FP8B) {
        if (a.qx) {  // act_quant of this 16-element half of a 32-block; the partner lane holds the other half
          float am = 0.f;
#pragma unroll
          for (int i = 0; i < EPC; i++) am = fmaxf(am, fabsf(xv[i]));
          am = fmaxf(am, __shfl_xor(am, 1, 32));
          am = fmaxf(am, 1e-4f);
          const int e = log2_ceil(am * (1.f / 448.f));
          const float s = pow2i(e), inv = pow2i(-e);
#pragma unroll
          for (int i = 0; i < EPC; i++) xv[i] = bfround(rne_e4m3(fminf(fmaxf(xv[i] * inv, -448.f), 448.f)) * s);
        }
      }
    }
    if (!on) continue;
    float sc8 = 1.f;
    if constexpr (F == WF::FP8B) sc8 = e8m0f(a.w.s[(int64_t)(n0 >> 5) * lds + (k0 >> 5)]);
    uint4 wv[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++)
      if (r < rows) wv[r] = *(const uint4*)(a.w.w + (int64_t)(n0 + r) * ldw + (int64_t)c * 16);
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      if (r >= rows) break;
      const uint32_t ww[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
      float p = 0.f;
      if constexpr (F == WF::FP8B) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float f[4];
          fp8x4(ww[i], f);
#pragma unroll
          for (int j = 0; j < 4; j++) p = fmaf(f[j], xv[4 * i + j], p);
        }
        acc[r] = fmaf(p, sc8, acc[r]);
      } else if constexpr (F == WF::FP4) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float f[8];
          fp4x8(ww[i], f);
#pragma unroll
          for (int j = 0; j < 8; j++) p = fmaf(f[j], xv[8 * i + j], p);
        }
        acc[r] = fmaf(p, e8m0f(a.w.s[(int64_t)(n0 + r) * lds + (k0 >> 5)]), acc[r]);
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float f[2];
          bf8x(ww[i], f);
          p = fmaf(f[0], xv[2 * i], p);
          p = fmaf(f[1], xv[2 * i + 1], p);
        }
        acc[r] += p;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; r++) {
    const float v = wave_sum(acc[r]);
    const int n = n0 + r;
    if (lane == 0 && n < a.w.N) {
      if (a.of) {
        float* o = a.of + n;
        *o = a.add ? *o + v : v;
      } else {
        a.ob[n] = f2bf(v);
      }
    }
  }
}

template <WF F, bool XF>
static void gemv_f(const GemvA& a, hipStream_t st) {
  if (F == WF::FP8B && a.M == 1 && !getenv("DS4_GEMV_OLD")) {  // (bf16 / small-K FP4 are faster with RPW 4)
    constexpr int RPW1 = 8;
    if (!a.xgrp || a.xgrp % RPW1 == 0) {
      hipLaunchKernelGGL((k_gemv1<F, RPW1, XF>), dim3(cdiv(a.w.N, 8 * RPW1)), dim3(256), 0, st, a);
      DS4_LAUNCH_CHECK();
      return;
    }
  }
  constexpr int RPW = 4;
  const dim3 grid(cdiv(a.w.N, 8 * RPW)), block(256);
  if (a.M <= 1) hipLaunchKernelGGL((k_gemv<F, 1, RPW, XF>), grid, block, 0, st, a);
  else if (a.M <= 2) hipLaunchKernelGGL((k_gemv<F, 2, RPW, XF>), grid, block, 0, st, a);
  else if (a.M <= 4) hipLaunchKernelGGL((k_gemv<F, 4, RPW, XF>), grid, block, 0, st, a);
  else hipLaunchKernelGGL((k_gemv<F, 8, RPW, XF>), grid, block, 0, st, a);
  DS4_LAUNCH_CHECK();
}

bool gemv_qx_ok(const W& w, int M, int xgrp) { return M == 1 && w.f == WF::FP8B && (!xgrp || xgrp % 8 == 0) && !getenv("DS4_GEMV_OLD"); }

void gemv(const GemvA& a, hipStream_t st) {
  if (a.M <= 0 || a.w.N <= 0) return;
  if (a.qx && !gemv_qx_ok(a.w, a.M, a.xgrp)) { fprintf(stderr, "ds4::gemv: fused act_quant needs M = 1, FP8B\n"); abort(); }
  if (a.M > 8) { fprintf(stderr, "ds4::gemv: M %d > 8\n", a.M); abort(); }
  if (a.w.K % 32) { fprintf(stderr, "ds4::gemv: K %d %% 32\n", a.w.K); abort(); }
  const bool xf = a.xf != nullptr;
  switch (a.w.f) {
    case WF::FP8B: xf ? gemv_f<WF::FP8B, true>(a, st) : gemv_f<WF::FP8B, false>(a, st); break;
    case WF::FP4: xf ? gemv_f<WF::FP4, true>(a, st) : gemv_f<WF::FP4, false>(a, st); break;
    case WF::BF16: xf ? gemv_f<WF::BF16, true>(a, st) : gemv_f<WF::BF16, false>(a, st); break;
  }
}

template <WF F>
static void gemv_batch_f(const GemvBatch& b, int mm, hipStream_t st) {
  constexpr int RPW = 4;
  const dim3 grid(cdiv(b.a[0].w.N, 8 * RPW), b.n), block(256);
  if (mm <= 1) hipLaunchKernelGGL((k_gemv_b<F, 1, RPW>), grid, block, 0, st, b);
  else if (mm <= 2) hipLaunchKernelGGL((k_gemv_b<F, 2, RPW>), grid, block, 0, st, b);
  else if (mm <= 4) hipLaunchKernelGGL((k_gemv_b<F, 4, RPW>), grid, block, 0, st, b);
  else hipLaunchKernelGGL((k_gemv_b<F, 8, RPW>), grid, block, 0, st, b);
  DS4_LAUNCH_CHECK();
}

void gemv_batch(const GemvBatch& b, hipStream_t st) {
  if (b.n <= 0) return;
  if (b.n > 8) { fprintf(stderr, "ds4::gemv_batch: %d > 8 entries\n", b.n); abort(); }
  int mm = 0;
  for (int i = 0; i < b.n; i++) {
    const GemvA& a = b.a[i];
    if (a.w.N != b.a[0].w.N || a.w.K != b.a[0].w.K || a.w.f != b.a[0].w.f || a.xf || a.qx || a.M < 1 || a.M > 8 ||
        a.w.K % 32) {
      fprintf(stderr, "ds4::gemv_batch: entries differ in shape / format or unsupported\n");
      abort();
    }
    mm = std::max(mm, a.M);
  }
  switch (b.a[0].w.f) {
    case WF::FP8B: gemv_batch_f<WF::FP8B>(b, mm, st); break;
    case WF::FP4: gemv_batch_f<WF::FP4>(b, mm, st); break;
    case WF::BF16: gemv_batch_f<WF::BF16>(b, mm, st); break;
  }
}

// ---------------------------------------------------------------------------------------------- dequant
template <WF F>
__global__ void k_dequant(W w, bf16_t* out) {
  constexpr int EPC = WTraits<F>::EPC;
  const int K = w.K, nch = K / EPC;
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)w.N * nch) return;
  const int n = (int)(t / nch), c = (int)(t % nch), k0 = c * EPC;
  const int64_t ldw = w.ldw ? w.ldw : w_row_bytes<F>(K);
  const int64_t lds = w.lds ? w.lds : (int64_t)(K / 32);
  const uint4 wv = *(const uint4*)(w.w + (int64_t)n * ldw + (int64_t)c * 16);
  const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
  float wf[EPC];
  float sc;
  if constexpr (F == WF::FP8B) {
#pragma unroll
    for (int i = 0; i < 4; i++) fp8x4(ww[i], wf + 4 * i);
    sc = e8m0f(w.s[(int64_t)(n >> 5) * lds + (k0 >> 5)]);
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) fp4x8(ww[i], wf + 8 * i);
    sc = e8m0f(w.s[(int64_t)n * lds + (k0 >> 5)]);
  }
#pragma unroll
  for (int i = 0; i < EPC; i++) wf[i] *= sc;
#pragma unroll
  for (int i = 0; i < EPC; i += 8) store8_bf(out + (int64_t)n * K + k0 + i, wf + i);
}

__global__ void k_grouped_probs(kern::GemmProb* pr, int n, const uint8_t* x, int64_t xs, const uint8_t* w, int64_t ws,
                                const uint8_t* wsc, int64_t wscs, uint8_t* out, int64_t os, int M, int tiles) {
  const int i = threadIdx.x;
  if (i >= n) return;
  kern::GemmProb p;
  p.x = x + i * xs; p.w = w + i * ws; p.sw = nullptr; p.out = out + i * os; p.M = M; p.t0 = i * tiles;
  p.wsc = wsc ? wsc + i * wscs : nullptr;
  pr[i] = p;
}

void grouped_probs(void* probs, int n, const void* x, int64_t xs, const void* w, int64_t ws, const uint8_t* wsc, int64_t wscs,
                   void* out, int64_t os, int M, int tiles, hipStream_t st) {
  if (n <= 0 || n > 64) { fprintf(stderr, "ds4::grouped_probs: %d problems\n", n); abort(); }
  hipLaunchKernelGGL(k_grouped_probs, dim3(1), dim3(64), 0, st, (kern::GemmProb*)probs, n, (const uint8_t*)x, xs,
                     (const uint8_t*)w, ws, wsc, wscs, (uint8_t*)out, os, M, tiles);
  DS4_LAUNCH_CHECK();
}

void dequant_bf16(const W& w, bf16_t* out, hipStream_t st) {
  if (w.f == WF::FP8B) {
    hipLaunchKernelGGL(k_dequant<WF::FP8B>, dim3(cdiv((int64_t)w.N * (w.K / 16), 256)), dim3(256), 0, st, w, out);
  } else if (w.f == WF::FP4) {
    hipLaunchKernelGGL(k_dequant<WF::FP4>, dim3(cdiv((int64_t)w.N * (w.K / 32), 256)), dim3(256), 0, st, w, out);
  } else {
    hipMemcpy2DAsync(out, (size_t)w.K * 2, w.w, w.ldw ? w.ldw : (size_t)w.K * 2, (size_t)w.K * 2, w.N,
                     hipMemcpyDeviceToDevice, st);
  }
  DS4_LAUNCH_CHECK();
}

__global__ void k_mxf4_pack(const uint8_t* sc, int N, int nb, uint8_t* wsc, float* sw, int* bad) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (n >= N) return;
  const uint8_t* r = sc + (int64_t)n * nb;
  int lo = 255, hi = 0;
  for (int b = 0; b < nb; b++) { lo = min(lo, (int)r[b]); hi = max(hi, (int)r[b]); }
  if (hi == 255 || hi - lo > 26) *bad = 1;
  const int ref = hi - 13;
  for (int b = 0; b < nb; b++) wsc[(int64_t)b * N + n] = (uint8_t)(r[b] - ref + 127);
  sw[n] = ldexpf(1.f, ref - 127);
}
void mxf4_pack(const uint8_t* sc, int N, int nb, uint8_t* wsc, float* sw, int* bad, hipStream_t st) {
  hipLaunchKernelGGL(k_mxf4_pack, dim3(cdiv(N, 256)), dim3(256), 0, st, sc, N, nb, wsc, sw, bad);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- act_quant
__global__ void k_act_quant(const bf16_t* x, const float* xf, int64_t ldx, int M, int K, bf16_t* y, int64_t ldy) {
  const int nb = K / 32;
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * nb) return;
  const int m = (int)(t / nb), b = (int)(t % nb);
  float v[32];
  if (xf) {
    const float* p = xf + (int64_t)m * ldx + b * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 q = *(const float4*)(p + i);
      v[i] = q.x; v[i + 1] = q.y; v[i + 2] = q.z; v[i + 3] = q.w;
    }
  } else {
    const bf16_t* p = x + (int64_t)m * ldx + b * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 8) load8_bf(p + i, v + i);
  }
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, 1e-4f);
  const int e = log2_ceil(amax * (1.f / 448.f));
  const float s = pow2i(e), inv = pow2i(-e);
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] = rne_e4m3(fminf(fmaxf(v[i] * inv, -448.f), 448.f)) * s;
  bf16_t* o = y + (int64_t)m * ldy + b * 32;
#pragma unroll
  for (int i = 0; i < 32; i += 8) store8_bf(o + i, v + i);
}

void act_quant(const bf16_t* x, const float* xf, int64_t ldx, int M, int K, bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_act_quant, dim3(cdiv((int64_t)M * (K / 32), 256)), dim3(256), 0, st, x, xf, ldx, M, K, y, ldy);
  DS4_LAUNCH_CHECK();
}

template <int B, bool E4M3>
__global__ void k_fp4_quant(bf16_t* x, int64_t ldx, int M, int K) {
  const int nb = K / B;
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * nb) return;
  const int m = (int)(t / nb), b = (int)(t % nb);
  bf16_t* p = x + (int64_t)m * ldx + b * B;
  float v[B];
#pragma unroll
  for (int i = 0; i < B; i += 8) load8_bf(p + i, v + i);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < B; i++) amax = fmaxf(amax, fabsf(v[i]));
  if constexpr (E4M3) {
    amax = fmaxf(amax, 6.f * 0.001953125f);
    const float s = rne_e4m3(__fdiv_rn(amax, 6.f));
#pragma unroll
    for (int i = 0; i < B; i++) v[i] = rne_e2m1(fminf(fmaxf(__fdiv_rn(v[i], s), -6.f), 6.f)) * s;
  } else {
    amax = fmaxf(amax, 6.f * 1.1754943508222875e-38f);
    const int e = log2_ceil(amax * (1.f / 6.f));
    const float s = pow2i(e), inv = pow2i(-e);
#pragma unroll
    for (int i = 0; i < B; i++) v[i] = rne_e2m1(fminf(fmaxf(v[i] * inv, -6.f), 6.f)) * s;
  }
#pragma unroll
  for (int i = 0; i < B; i += 8) store8_bf(p + i, v + i);
}

void fp4_quant(bf16_t* x, int64_t ldx, int M, int K, bool e4m3_block16, hipStream_t st) {
  if (M <= 0) return;
  if (e4m3_block16)
    hipLaunchKernelGGL((k_fp4_quant<16, true>), dim3(cdiv((int64_t)M * (K / 16), 256)), dim3(256), 0, st, x, ldx, M, K);
  else
    hipLaunchKernelGGL((k_fp4_quant<32, false>), dim3(cdiv((int64_t)M * (K / 32), 256)), dim3(256), 0, st, x, ldx, M, K);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- rmsnorm
__global__ void __launch_bounds__(256) k_rmsnorm(const bf16_t* x, int64_t ldx, int K, const float* w, float eps,
                                                 bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const int m = blockIdx.x;
  const bf16_t* xr = x + (int64_t)m * ldx;
  float ss = 0.f;
  for (int i = threadIdx.x; i < K; i += 256) {
    const float v = bf2f(xr[i]);
    ss = fmaf(v, v, ss);
  }
  ss = block_sum<8>(ss, red);
  const float rs = rsqrtf(ss / (float)K + eps);
  for (int i = threadIdx.x; i < K; i += 256) y[(int64_t)m * ldy + i] = f2bf(w[i] * (bf2f(xr[i]) * rs));
}

void rmsnorm(const bf16_t* x, int64_t ldx, int M, int K, const float* w, float eps, bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_rmsnorm, dim3(M), dim3(256), 0, st, x, ldx, K, w, eps, y, ldy);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- hyper-connections
constexpr int HC = 4, HCM = (2 + HC) * HC;  // 24 mixes
constexpr int HSL = 1024;                   // K slice of hc_mix_partial
int hc_mix_slices(int D) { return HC * D / HSL; }

__global__ void __launch_bounds__(256) k_hc_mix_partial(const bf16_t* h, int D, const float* fn, float* part) {
  __shared__ float red[8][HCM + 1];
  const int m = blockIdx.x, s = blockIdx.y, nsl = gridDim.y;
  const int K = HC * D;
  const int k0 = s * HSL + threadIdx.x * 4;
  float xv[4];
  {
    const uint2 v = *(const uint2*)(h + (int64_t)m * K + k0);
    bf8x(v.x, xv);
    bf8x(v.y, xv + 2);
  }
  float acc[HCM + 1];
  acc[HCM] = xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2] + xv[3] * xv[3];
#pragma unroll
  for (int j = 0; j < HCM; j++) {
    const float4 f = *(const float4*)(fn + (int64_t)j * K + k0);
    acc[j] = xv[0] * f.x + xv[1] * f.y + xv[2] * f.z + xv[3] * f.w;
  }
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j <= HCM; j++) {
    const float v = wave_sum(acc[j]);
    if (lane == 0) red[wave][j] = v;
  }
  __syncthreads();
  if (threadIdx.x <= HCM) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) t += red[w][threadIdx.x];
    part[((int64_t)m * nsl + s) * (HCM + 1) + threadIdx.x] = t;
  }
}

void hc_mix_partial(const bf16_t* h, int M, int D, const float* fn, float* part, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_mix_partial, dim3(M, hc_mix_slices(D)), dim3(256), 0, st, h, D, fn, part);
  DS4_LAUNCH_CHECK();
}

__global__ void k_hc_finish(const float* part, int M, int D, int nsl, const float* scale, const float* base, float eps,
                            float hc_eps, int iters, float* pre, float* post, float* comb) {
  const int m = blockIdx.x * 64 + threadIdx.x;
  if (m >= M) return;
  float mix[HCM + 1];
#pragma unroll
  for (int j = 0; j <= HCM; j++) mix[j] = 0.f;
  for (int s = 0; s < nsl; s++)
#pragma unroll
    for (int j = 0; j <= HCM; j++) mix[j] += part[((int64_t)m * nsl + s) * (HCM + 1) + j];
  const float rs = rsqrtf(mix[HCM] / (float)(HC * D) + eps);
#pragma unroll
  for (int j = 0; j < HCM; j++) mix[j] *= rs;
  const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
#pragma unroll
  for (int j = 0; j < HC; j++) {
    pre[m * HC + j] = __fdiv_rn(1.f, 1.f + expf(-(mix[j] * s0 + base[j]))) + hc_eps;
    post[m * HC + j] = 2.f * __fdiv_rn(1.f, 1.f + expf(-(mix[j + HC] * s1 + base[j + HC])));
  }
  float c[HC][HC];
#pragma unroll
  for (int j = 0; j < HC; j++) {
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < HC; k++) {
      c[j][k] = mix[2 * HC + j * HC + k] * s2 + base[2 * HC + j * HC + k];
      mx = fmaxf(mx, c[j][k]);
    }
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < HC; k++) {
      c[j][k] = expf(c[j][k] - mx);
      sum += c[j][k];
    }
#pragma unroll
    for (int k = 0; k < HC; k++) c[j][k] = __fdiv_rn(c[j][k], sum) + hc_eps;
  }
  auto colnorm = [&]() {
#pragma unroll
    for (int k = 0; k < HC; k++) {
      float cs = 0.f;
#pragma unroll
      for (int j = 0; j < HC; j++) cs += c[j][k];
#pragma unroll
      for (int j = 0; j < HC; j++) c[j][k] = __fdiv_rn(c[j][k], cs + hc_eps);
    }
  };
  colnorm();
  for (int it = 0; it < iters - 1; it++) {
#pragma unroll
    for (int j = 0; j < HC; j++) {
      float rsum = 0.f;
#pragma unroll
      for (int k = 0; k < HC; k++) rsum += c[j][k];
#pragma unroll
      for (int k = 0; k < HC; k++) c[j][k] = __fdiv_rn(c[j][k], rsum + hc_eps);
    }
    colnorm();
  }
#pragma unroll
  for (int j = 0; j < HC; j++)
#pragma unroll
    for (int k = 0; k < HC; k++) comb[(int64_t)m * HC * HC + j * HC + k] = c[j][k];
}

void hc_finish(const float* part, int M, int D, int slices, const float* scale, const float* base, float eps,
               float hc_eps, int iters, float* pre, float* post, float* comb, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_finish, dim3(cdiv(M, 64)), dim3(64), 0, st, part, M, D, slices, scale, base, eps, hc_eps,
                     iters, pre, post, comb);
  DS4_LAUNCH_CHECK();
}

template <bool NORM>
__global__ void __launch_bounds__(256) k_hc_pre(const bf16_t* h, const float* pre, int D, const float* w, float eps,
                                                bf16_t* x) {
  __shared__ float red[8];
  const int m = blockIdx.x;
  const float p0 = pre[m * HC], p1 = pre[m * HC + 1], p2 = pre[m * HC + 2], p3 = pre[m * HC + 3];
  const bf16_t* hr = h + (int64_t)m * HC * D;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float v = bfround(p0 * bf2f(hr[d]) + p1 * bf2f(hr[D + d]) + p2 * bf2f(hr[2 * D + d]) + p3 * bf2f(hr[3 * D + d]));
    ss = fmaf(v, v, ss);
    x[(int64_t)m * D + d] = f2bf(v);
  }
  if constexpr (NORM) {
    ss = block_sum<8>(ss, red);
    const float rs = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += 256) x[(int64_t)m * D + d] = f2bf(w[d] * (bf2f(x[(int64_t)m * D + d]) * rs));
  }
}

void hc_pre_norm(const bf16_t* h, const float* pre, int M, int D, const float* w, float eps, bf16_t* x, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_pre<true>, dim3(M), dim3(256), 0, st, h, pre, D, w, eps, x);
  DS4_LAUNCH_CHECK();
}
void hc_pre(const bf16_t* h, const float* pre, int M, int D, bf16_t* x, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_pre<false>, dim3(M), dim3(256), 0, st, h, pre, D, nullptr, 0.f, x);
  DS4_LAUNCH_CHECK();
}

__global__ void k_hc_post(bf16_t* h, const bf16_t* y, const float* post, const float* comb, int M, int D) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * D) return;
  const int m = (int)(t / D), d = (int)(t % D);
  bf16_t* hr = h + (int64_t)m * HC * D + d;
  const float r0 = bf2f(hr[0]), r1 = bf2f(hr[D]), r2 = bf2f(hr[2 * D]), r3 = bf2f(hr[3 * D]);
  const float yv = bf2f(y[(int64_t)m * D + d]);
  const float* c = comb + (int64_t)m * HC * HC;
#pragma unroll
  for (int k = 0; k < HC; k++) {
    const float s = c[k] * r0 + c[HC + k] * r1 + c[2 * HC + k] * r2 + c[3 * HC + k] * r3;
    hr[(int64_t)k * D] = f2bf(post[m * HC + k] * yv + s);
  }
}

void hc_post(bf16_t* h, const bf16_t* y, const float* post, const float* comb, int M, int D, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_post, dim3(cdiv((int64_t)M * D, 256)), dim3(256), 0, st, h, y, post, comb, M, D);
  DS4_LAUNCH_CHECK();
}

__global__ void k_hc_expand(const bf16_t* e, int M, int D, bf16_t* h) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * D) return;
  const int m = (int)(t / D), d = (int)(t % D);
  const bf16_t v = e[t];
#pragma unroll
  for (int k = 0; k < HC; k++) h[((int64_t)m * HC + k) * D + d] = v;
}

void hc_expand(const bf16_t* emb, int M, int D, bf16_t* h, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_expand, dim3(cdiv((int64_t)M * D, 256)), dim3(256), 0, st, emb, M, D, h);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- RoPE
__global__ void k_rope(bf16_t* x, int64_t ldx, int M, int H, int Dh, const float* freq, int pos0, int pstride,
                       const int* pos, bool inverse) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * H * 32) return;
  const int i = (int)(t % 32);
  const int64_t mh = t / 32;
  const int m = (int)(mh / H), hh = (int)(mh % H);
  const int p = pos ? pos[m] : pos0 + m * pstride;
  bf16_t* e = x + (int64_t)m * ldx + (int64_t)hh * Dh + Dh - 64 + 2 * i;
  rope_pair(bf2f(e[0]), bf2f(e[1]), p, freq[i], inverse, e, e + 1);
}

void rope(bf16_t* x, int64_t ldx, int M, int H, int Dh, const float* freq, int pos0, int pstride, const int* pos,
          bool inverse, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_rope, dim3(cdiv((int64_t)M * H * 32, 256)), dim3(256), 0, st, x, ldx, M, H, Dh, freq, pos0,
                     pstride, pos, inverse);
  DS4_LAUNCH_CHECK();
}

__global__ void k_ring_write(const bf16_t* kv, int M, int D, bf16_t* ring, int R, int pos0) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * D / 8) return;
  const int m = (int)(t / (D / 8)), c = (int)(t % (D / 8));
  *(uint4*)(ring + (int64_t)((pos0 + m) % R) * D + c * 8) = *(const uint4*)(kv + (int64_t)m * D + c * 8);
}

void ring_write(const bf16_t* kv, int M, int D, bf16_t* ring, int R, int pos0, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_ring_write, dim3(cdiv((int64_t)M * D / 8, 256)), dim3(256), 0, st, kv, M, D, ring, R, pos0);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- sparse attention
constexpr int AH = 8;    // heads per workgroup (one wave each)
constexpr int AR = 32;   // key rows per chunk (one lane each in the score pass)
constexpr int AD = 512;
constexpr int ASTR = AD + 2;  // LDS row stride (bf16): rows land on different banks

size_t attn_scratch(int, int, int, int, int) { return 0; }

__global__ void __launch_bounds__(256) k_sparse_attn(AttnA a) {
  __shared__ float qs[AH][AD];
  __shared__ bf16_t kvs[AR * ASTR];
  __shared__ float ps[AH][AR];
  __shared__ int rowsrc[AR];
  const int m = blockIdx.x, hg = blockIdx.y;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int p = a.pos0 + m;
  const int wlo = p - a.win + 1 > 0 ? p - a.win + 1 : 0;
  const int nwin = p - wlo + 1;
  const int ntot = nwin + a.nc;
  for (int i = tid; i < AH * AD / 8; i += 256) {
    const int h = i / (AD / 8), d8 = i % (AD / 8);
    load8_bf(a.q + ((int64_t)(m * a.H + hg * AH + h)) * AD + d8 * 8, &qs[h][d8 * 8]);
  }
  float mrun = -1e30f, lrun = 0.f;
  float o[16];
#pragma unroll
  for (int i = 0; i < 16; i++) o[i] = 0.f;
  // entry e (window oldest first, then the valid compressed ones) sits in slot col(e) of the official index list;
  // the official kernel runs its online softmax over blocks of 64 slots (the empty slots score -inf)
  const bool pre = p < a.pf_len;
  const int wc = pre ? min(a.pf_len, a.win) : a.win;  // first compressed slot
  const int wcol0 = pre ? 0 : a.win - nwin;           // slot of the oldest window entry
  auto col_of = [&](int e) { return e < nwin ? wcol0 + e : wc + (e - nwin); };
  auto entries_below = [&](int c) { return min(nwin, max(0, c - wcol0)) + min(ntot - nwin, max(0, c - wc)); };
  // rows e0 .. e0 + n - 1 into LDS
  auto load_rows = [&](int e0, int n) {
    __syncthreads();
    if (tid < AR) {
      const int e = e0 + tid;
      int src = -1;
      if (tid < n) {
        if (e < nwin) {
          src = (wlo + e) % a.R;
        } else {
          const int ci = a.cidx[(int64_t)m * a.ldc + (e - nwin)];
          src = ci >= 0 ? (int)(0x40000000u | (uint32_t)ci) : -1;
        }
      }
      rowsrc[tid] = src;
    }
    __syncthreads();
    for (int i = tid; i < AR * (AD / 8); i += 256) {
      const int r = i / (AD / 8), c = i % (AD / 8);
      const int src = rowsrc[r];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (src >= 0) {
        const bf16_t* ptr = (src & 0x40000000) ? a.comp + (int64_t)(src & 0x3fffffff) * AD : a.ring + (int64_t)src * AD;
        v = *(const uint4*)(ptr + c * 8);
      }
      uint32_t* d = (uint32_t*)(kvs + r * ASTR + c * 8);
      d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    }
    __syncthreads();
  };
  // scores: wave = head, lane = key row
  auto score = [&]() {
    float s = -INFINITY;
    if (rowsrc[lane] >= 0) {
      const uint32_t* kr = (const uint32_t*)(kvs + lane * ASTR);
      const float2* qq = (const float2*)qs[wave];
      float acc = 0.f;
#pragma unroll 8
      for (int d2 = 0; d2 < AD / 2; d2++) {
        const uint32_t kk = kr[d2];
        const float2 qv = qq[d2];
        acc = fmaf(qv.x, __uint_as_float(kk << 16), acc);
        acc = fmaf(qv.y, __uint_as_float(kk & 0xffff0000u), acc);
      }
      s = acc * a.scale;
    }
    return s;
  };
  auto pv_rows = [&](float pr) {  // o += bf16(p) * kv over the rows in LDS
    ps[wave][lane] = bfround(pr);
    __builtin_amdgcn_wave_barrier();
    for (int r = 0; r < AR; r++) {
      const float pv = ps[wave][r];
      if (pv == 0.f) continue;
      const uint32_t* kr = (const uint32_t*)(kvs + r * ASTR);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint32_t kk = kr[i * 32 + lane];
        o[2 * i] = fmaf(pv, __uint_as_float(kk << 16), o[2 * i]);
        o[2 * i + 1] = fmaf(pv, __uint_as_float(kk & 0xffff0000u), o[2 * i + 1]);
      }
    }
    __builtin_amdgcn_wave_barrier();
  };
  for (int e_lo = 0; e_lo < ntot;) {
    const int blk = col_of(e_lo) >> 6;
    const int e_hi = entries_below(64 * (blk + 1));  // this block's entries: [e_lo, e_hi), at most 64
    const int na = min(AR, e_hi - e_lo), nb = e_hi - e_lo - na;
    load_rows(e_lo, na);
    const float sa = score();
    float sb = -INFINITY;
    if (nb > 0) {
      load_rows(e_lo + AR, nb);
      sb = score();
    }
    const float mnew = fmaxf(mrun, wave_max(fmaxf(sa, sb)));
    const float pa = sa == -INFINITY ? 0.f : expf(sa - mnew);
    const float pb = sb == -INFINITY ? 0.f : expf(sb - mnew);
    const float alpha = expf(mrun - mnew);
    lrun = lrun * alpha + wave_sum(pa + pb);
    mrun = mnew;
#pragma unroll
    for (int i = 0; i < 16; i++) o[i] *= alpha;
    if (nb > 0) {  // the second half is in LDS: accumulate it, then reload the first
      pv_rows(pb);
      load_rows(e_lo, na);
    }
    pv_rows(pa);
    e_lo = e_hi;
  }
  const float den = lrun + expf(a.sink[hg * AH + wave] - mrun);
  bf16_t* out = a.out + ((int64_t)(m * a.H + hg * AH + wave)) * AD;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int d = i * 64 + 2 * lane;
    *(uint32_t*)(out + d) = pack_bf2(__fdiv_rn(o[2 * i], den), __fdiv_rn(o[2 * i + 1], den));
  }
  if (a.rope_inv) {  // the inverse RoPE of dims 448..511 (pair `lane`) on the rounded output, as rope() after the kernel
    bf16_t e0, e1;
    rope_pair(bfround(__fdiv_rn(o[14], den)), bfround(__fdiv_rn(o[15], den)), p, a.rope_inv[lane], true, &e0, &e1);
    *(uint32_t*)(out + 448 + 2 * lane) = (uint32_t)e0 | ((uint32_t)e1 << 16);
  }
}

// WMMA variant (many queries): one workgroup per (query, 32 heads); 8 waves = 2 head tiles x 4 dim slices of 128.
// Per 64-slot block of the official index list:
//  1. S^T = K Q^T over the wave's dim slice for the block's 4 key tiles (A = the gathered K rows straight from
//     global, B = the wave's Q^T fragments, kept in registers) -> LDS;
//  2. wave (ht, j) sums the 4 slices of key tile j in slice order, masks the empty slots, scales, takes the max of
//     its 16 keys;
//  3. every wave takes the max over the 4 key tiles -> running max; wave j: P of key tile j (expf, bf16) and its
//     row sum -> LDS;
//  4. every wave sums the 4 row sums in tile order and runs O^T += V^T P^T over its dim slice: the V^T fragments
//     come from global_load_tr_b128 (8x8 transposes within groups of 8 lanes, each lane one key row), P^T is the C
//     layout of S^T as is.
// Softmax as k_sparse_attn (scale, expf, online over the 64-slot blocks, bf16 P, the sink in the denominator); the
// dot products and the block row sums run in WMMA / tree order instead of the per-lane chains.
typedef __attribute__((address_space(1))) v8s gv8s;
__device__ __forceinline__ v8s ld_tr(const bf16_t* p) { return __builtin_amdgcn_global_load_tr_b128_v8i16((gv8s*)p); }
__device__ bf16_t g_attn_zero[AD];  // empty slots read this row (zero-initialised)

__global__ void __launch_bounds__(256) k_sparse_attn_mma(AttnA a) {
  constexpr int DS = 128, NC = DS / 16;
  __shared__ v8f sp[4][2][4][32];  // [slice][ht][kt][lane] partial S^T
  __shared__ float smax[2][4][32];
  __shared__ float ssum[2][4][32];
  __shared__ uint4 spk[2][4][32];  // P^T (bf16) per key tile
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int ht = wave & 1, ds = wave >> 1;  // ds: dim slice, and the key tile of this wave's softmax share
  const int m = blockIdx.x, h0 = (blockIdx.y * 2 + ht) * 16;
  const int p = a.pos0 + m;
  const int wlo = p - a.win + 1 > 0 ? p - a.win + 1 : 0;
  const int nwin = p - wlo + 1, wr = wlo % a.R;
  const bool pre = p < a.pf_len;
  const int wc = pre ? min(a.pf_len, a.win) : a.win;
  const int wcol0 = pre ? 0 : a.win - nwin;
  const int nc = a.nc;
  const int* ci = a.cidx + (int64_t)m * a.ldc;
  auto row = [&](int c) -> const bf16_t* {  // slot c of the index list (g_attn_zero = empty), branch-free
    const int e = c - wcol0, k = c - wc;
    const bool isw = (unsigned)e < (unsigned)nwin, isc = (unsigned)k < (unsigned)nc;
    const int civ = nc > 0 ? ci[isc ? k : 0] : -1;
    int wi = wr + e;
    wi -= wi >= a.R ? a.R : 0;
    const bool okc = isc && civ >= 0;
    const bf16_t* base = isw ? a.ring : okc ? a.comp : g_attn_zero;
    return base + (int64_t)(isw ? wi : okc ? civ : 0) * AD;
  };
  uint4 qf[NC];
  {
    const bf16_t* qp = a.q + ((int64_t)m * a.H + h0 + (lane & 15)) * AD + ds * DS + (lane >> 4) * 8;
#pragma unroll
    for (int c = 0; c < NC; c++) qf[c] = *(const uint4*)(qp + c * 16);
  }
  v8f o[NC];
#pragma unroll
  for (int c = 0; c < NC; c++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[c][i] = 0.f;
  float mrun = -1e30f, lrun = 0.f;
  const int wend = wcol0 + nwin, cend = nc > 0 ? wc + nc : 0;
  const int last = (wend > cend ? wend : cend) - 1;
  for (int b = wcol0 >> 6; b <= last >> 6; b++) {
    const int c0 = b * 64;
    // a block without entries is a no-op of the online softmax (alpha = 1, p = 0)
    if (!(c0 < wend && c0 + 64 > wcol0) && !(c0 < cend && c0 + 64 > wc)) continue;
    // K side: lane l reads slot c0 + kt*16 + (l&15)
    const bf16_t* kr[4];
#pragma unroll
    for (int kt = 0; kt < 4; kt++) kr[kt] = row(c0 + kt * 16 + (lane & 15)) + ds * DS + (lane >> 4) * 8;
#pragma unroll
    for (int kt = 0; kt < 4; kt++) {
      v8f s = {};
#pragma unroll
      for (int c = 0; c < NC; c++) {
        const uint4 kf = *(const uint4*)(kr[kt] + c * 16);
        v8s av, bv;
        __builtin_memcpy(&av, &kf, 16);
        __builtin_memcpy(&bv, &qf[c], 16);
        s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s);
      }
      sp[ds][ht][kt][lane] = s;
    }
    // V side: lane l loads slot c0 + kt*16 + (l>>4)*8 + (l&7); the C-layout element i of lane l is slot
    // c0 + kt*16 + (l>>4)*8 + i, i.e. the slot of lane (l & 16) + i
    const bf16_t* vr[4];
#pragma unroll
    for (int kt = 0; kt < 4; kt++) vr[kt] = row(c0 + kt * 16 + (lane >> 4) * 8 + (lane & 7));
    const uint32_t vb =
        __builtin_amdgcn_ballot_w32(row(c0 + ds * 16 + (lane >> 4) * 8 + (lane & 7)) != g_attn_zero) >> (lane & 16);
    __syncthreads();
    float sv[8], mx = -INFINITY;
    {
      v8f t = sp[0][ht][ds][lane];
      t += sp[1][ht][ds][lane];
      t += sp[2][ht][ds][lane];
      t += sp[3][ht][ds][lane];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        sv[i] = (vb >> i) & 1 ? t[i] * a.scale : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
    }
    smax[ht][ds][lane] = fmaxf(mx, xor_half(mx));
    __syncthreads();
    const float mnew =
        fmaxf(mrun, fmaxf(fmaxf(smax[ht][0][lane], smax[ht][1][lane]), fmaxf(smax[ht][2][lane], smax[ht][3][lane])));
    {
      float pv[8], ls = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        pv[i] = sv[i] == -INFINITY ? 0.f : expf(sv[i] - mnew);
        ls += pv[i];
      }
      ssum[ht][ds][lane] = ls + xor_half(ls);
      spk[ht][ds][lane] =
          uint4{pack_bf2(pv[0], pv[1]), pack_bf2(pv[2], pv[3]), pack_bf2(pv[4], pv[5]), pack_bf2(pv[6], pv[7])};
    }
    __syncthreads();
    const float alpha = expf(mrun - mnew);
    lrun = lrun * alpha + (((ssum[ht][0][lane] + ssum[ht][1][lane]) + ssum[ht][2][lane]) + ssum[ht][3][lane]);
    if (__builtin_amdgcn_ballot_w32(mnew != mrun)) {  // alpha == 1 leaves o as is
#pragma unroll
      for (int c = 0; c < NC; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[c][i] *= alpha;
    }
    mrun = mnew;
#pragma unroll
    for (int kt = 0; kt < 4; kt++) {
      const uint4 pk = spk[ht][kt][lane];
      const bf16_t* vp = vr[kt] + ds * DS + ((lane >> 3) & 1) * 8;
      v8s bv;
      __builtin_memcpy(&bv, &pk, 16);
#pragma unroll
      for (int c = 0; c < NC; c++) o[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ld_tr(vp + c * 16), bv, o[c]);
    }
  }
  const int h = h0 + (lane & 15);
  const float den = lrun + expf(a.sink[h] - mrun);
  bf16_t* out = a.out + ((int64_t)m * a.H + h) * AD;
#pragma unroll
  for (int c = 0; c < NC; c++) {
    const int d = ds * DS + c * 16 + (lane >> 4) * 8;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = __fdiv_rn(o[c][i], den);
    if (a.rope_inv && d >= AD - 64) {  // inverse RoPE of dims 448..511 on the rounded output, as k_sparse_attn
#pragma unroll
      for (int j = 0; j < 4; j++) {
        bf16_t e0, e1;
        rope_pair(bfround(v[2 * j]), bfround(v[2 * j + 1]), p, a.rope_inv[(d - (AD - 64)) / 2 + j], true, &e0, &e1);
        v[2 * j] = bf2f(e0);
        v[2 * j + 1] = bf2f(e1);
      }
    }
    store8_bf(out + d, v);
  }
}

void sparse_attn(const AttnA& a, hipStream_t st) {
  if (a.M <= 0) return;
  if (a.D != AD || a.H % AH) { fprintf(stderr, "ds4::sparse_attn: D %d H %d\n", a.D, a.H); abort(); }
  if (a.mma && a.H % 32 == 0) {
    hipLaunchKernelGGL(k_sparse_attn_mma, dim3(a.M, a.H / 32), dim3(256), 0, st, a);
  } else {
    hipLaunchKernelGGL(k_sparse_attn, dim3(a.M, a.H / AH), dim3(256), 0, st, a);
  }
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- compressor
__global__ void __launch_bounds__(256) k_compress_pool(const float* kv, const float* sc, int64_t ld, int first_pos, int g0,
                                                       int D, const float* w, float eps, bf16_t* latent) {
  __shared__ float red[8];
  __shared__ float pooled[1024];
  const int g = g0 + blockIdx.x;
  const int64_t r0 = int64_t(2) * g - first_pos;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float k0 = kv[r0 * ld + d], k1 = kv[(r0 + 1) * ld + d];
    const float s0 = sc[r0 * ld + d], s1 = sc[(r0 + 1) * ld + d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    const float sum = e0 + e1;
    const float v = bfround(k0 * __fdiv_rn(e0, sum) + k1 * __fdiv_rn(e1, sum));
    pooled[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = block_sum<8>(ss, red);
  const float rs = rsqrtf(ss / (float)D + eps);
  for (int d = threadIdx.x; d < D; d += 256) latent[(int64_t)blockIdx.x * D + d] = f2bf(w[d] * (pooled[d] * rs));
}

void compress_pool(const float* kv, const float* sc, int64_t ld, int first_pos, int g0, int ng, int D, const float* w,
                   float eps, bf16_t* latent, hipStream_t st) {
  if (ng <= 0) return;
  hipLaunchKernelGGL(k_compress_pool, dim3(ng), dim3(256), 0, st, kv, sc, ld, first_pos, g0, D, w, eps, latent);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- indexer
__global__ void __launch_bounds__(256) k_index_score(IdxScoreA a) {
  __shared__ float qs[32 * 128];
  __shared__ float ws[32];
  const int m = blockIdx.x;
  const int H = a.H, D = a.D;
  if (a.qfreq) {  // raw q: rope (last 64 dims of each head, at pos0 + m) then fp4_quant (E8M0 / 32), as the kernels
    for (int b = threadIdx.x; b < H * D / 32; b += 256) {
      const int blk = b % (D / 32);
      float v[32];
#pragma unroll
      for (int i = 0; i < 32; i += 8) load8_bf(a.q + (int64_t)m * H * D + b * 32 + i, v + i);
      if (blk * 32 >= D - 64) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
          bf16_t e0, e1;
          rope_pair(v[2 * j], v[2 * j + 1], a.pos0 + m, a.qfreq[(blk * 32 - (D - 64)) / 2 + j], false, &e0, &e1);
          v[2 * j] = bf2f(e0);
          v[2 * j + 1] = bf2f(e1);
        }
      }
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
      amax = fmaxf(amax, 6.f * 1.1754943508222875e-38f);
      const int e = log2_ceil(amax * (1.f / 6.f));
      const float sc = pow2i(e), inv = pow2i(-e);
#pragma unroll
      for (int i = 0; i < 32; i++) qs[b * 32 + i] = bfround(rne_e2m1(fminf(fmaxf(v[i] * inv, -6.f), 6.f)) * sc);
    }
  } else {
    for (int i = threadIdx.x; i < H * D / 8; i += 256) load8_bf(a.q + (int64_t)m * H * D + i * 8, qs + i * 8);
  }
  if (threadIdx.x < H) {
    const float wv = bf2f(a.wt[(int64_t)m * H + threadIdx.x]);
    ws[threadIdx.x] = a.wt_scale != 0.f ? bfround(wv * a.wt_scale) : wv;
  }
  __syncthreads();
  const int j = blockIdx.y * 256 + threadIdx.x;
  if (j >= a.ncomp) return;
  const int vis = (a.pos0 + m + 1) / a.ratio;
  float out = -INFINITY;
  const bool ok = j < vis && (!a.cand || a.cand[(int64_t)m * a.ldcand + j / 8]);
  if (ok) {
    float kf[128];
    const bf16_t* kr = a.k + (int64_t)j * D;
#pragma unroll
    for (int d = 0; d < 128; d += 8) load8_bf(kr + d, kf + d);
    float acc = 0.f;
    for (int h = 0; h < H; h++) {
      const float* qh = qs + h * D;
      float dot = 0.f;
#pragma unroll
      for (int d = 0; d < 128; d++) dot = fmaf(qh[d], kf[d], dot);
      const float r = fmaxf(bfround(dot), 0.f);
      acc += bfround(r * ws[h]);
    }
    out = bfround(acc);
  }
  a.score[(int64_t)m * a.lds + j] = out;
}

void index_score(const IdxScoreA& a, hipStream_t st) {
  if (a.M <= 0 || a.ncomp <= 0) return;
  if (a.D != 128 || a.H > 32) { fprintf(stderr, "ds4::index_score: H %d D %d\n", a.H, a.D); abort(); }
  hipLaunchKernelGGL(k_index_score, dim3(a.M, cdiv(a.ncomp, 256)), dim3(256), 0, st, a);
  DS4_LAUNCH_CHECK();
}

// block-wide exclusive scan of one int per thread (256 threads); returns the total
__device__ __forceinline__ int block_scan_excl(int v, int* buf, int& total) {
  const int tid = threadIdx.x;
  buf[tid] = v;
  __syncthreads();
  for (int off = 1; off < 256; off <<= 1) {
    const int t = tid >= off ? buf[tid - off] : 0;
    __syncthreads();
    buf[tid] += t;
    __syncthreads();
  }
  const int incl = buf[tid];
  total = buf[255];
  __syncthreads();
  return incl - v;
}

__global__ void __launch_bounds__(256) k_topk(const float* score, int64_t lds, int n, int k, int* idx, int64_t ldi) {
  __shared__ int hist[256];
  __shared__ int scan[256];
  __shared__ uint32_t sh_prefix;
  __shared__ int sh_kk;
  const int m = blockIdx.x, tid = threadIdx.x;
  const float* s = score + (int64_t)m * lds;
  int* out = idx + (int64_t)m * ldi;
  // finite count
  int cnt = 0;
  for (int i = tid; i < n; i += 256) cnt += s[i] != -INFINITY;
  {
    int tot;
    block_scan_excl(cnt, scan, tot);
    cnt = tot;
  }
  uint32_t T = 0;
  int kk = 0;
  const bool all = cnt <= k;
  if (!all) {
    uint32_t prefix = 0, mask = 0;
    int rem = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[tid] = 0;
      __syncthreads();
      for (int i = tid; i < n; i += 256) {
        const float v = s[i];
        if (v == -INFINITY) continue;
        const uint32_t u = fkey(v);
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
      }
      __syncthreads();
      if (tid == 0) {
        int cum = 0, d = 255;
        for (; d >= 0; d--) {
          if (cum + hist[d] >= rem) break;
          cum += hist[d];
        }
        sh_prefix = prefix | ((uint32_t)d << shift);
        sh_kk = rem - cum;
      }
      __syncthreads();
      prefix = sh_prefix;
      rem = sh_kk;
      mask |= 0xffu << shift;
      __syncthreads();
    }
    T = prefix;
    kk = rem;  // how many of the keys == T to take (the lowest indices)
  }
  // ordered compaction
  int base = 0, eqseen = 0;
  for (int i0 = 0; i0 < n; i0 += 256) {
    const int i = i0 + tid;
    bool sel = false, eq = false;
    if (i < n) {
      const float v = s[i];
      if (v != -INFINITY) {
        if (all) {
          sel = true;
        } else {
          const uint32_t u = fkey(v);
          sel = u > T;
          eq = u == T;
        }
      }
    }
    int eqtot;
    const int eqpre = block_scan_excl(eq ? 1 : 0, scan, eqtot);
    if (eq && eqseen + eqpre < kk) sel = true;
    eqseen += eqtot;
    int seltot;
    const int selpre = block_scan_excl(sel ? 1 : 0, scan, seltot);
    if (sel && base + selpre < k) out[base + selpre] = i;
    base += seltot;
    if (base >= k) break;
  }
  // -1 to the end of the row: a later layer may read more entries than this call selected (layer-major prefill: a
  // chunk's lists are shorter than the last chunk's, whose count the layers that reuse them take)
  for (int64_t i = base + tid; i < ldi; i += 256) out[i] = -1;
}

void topk_sorted(const float* score, int64_t lds, int M, int n, int k, int* idx, int64_t ldi, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_topk, dim3(M), dim3(256), 0, st, score, lds, n, k, idx, ldi);
  DS4_LAUNCH_CHECK();
}

__global__ void k_block_max(const float* score, int64_t lds, int n, int ratio, int pos0, int bs, int nb, float* blk) {
  const int m = blockIdx.y;
  const int b = blockIdx.x * 256 + threadIdx.x;
  if (b >= nb) return;
  float mx = -INFINITY;
  for (int i = b * bs; i < b * bs + bs && i < n; i++) mx = fmaxf(mx, score[(int64_t)m * lds + i]);
  const int vis = (pos0 + m + 1) / ratio;
  if (vis >= 1 && b == (vis - 1) / bs) mx = INFINITY;
  blk[(int64_t)m * nb + b] = mx;
}
__global__ void k_cand_clear(int nb, uint8_t* cand, int64_t ldcand) {
  const int m = blockIdx.y;
  const int b = blockIdx.x * 256 + threadIdx.x;
  if (b < nb) cand[(int64_t)m * ldcand + b] = 0;
}
__global__ void k_cand_set(const int* sel, int k, uint8_t* cand, int64_t ldcand) {
  const int m = blockIdx.y;
  const int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= k) return;
  const int b = sel[(int64_t)m * k + j];
  if (b >= 0) cand[(int64_t)m * ldcand + b] = 1;
}

void candidate_blocks(const float* score, int64_t lds, int M, int n, int ratio, int pos0, int bs, int nb_keep,
                      uint8_t* cand, int64_t ldcand, float* scratch, hipStream_t st) {
  if (M <= 0 || n <= 0) return;
  const int nb = (n + bs - 1) / bs;
  float* blk = scratch;                          // [M][nb]
  int* sel = (int*)(scratch + (int64_t)M * nb);     // [M][nb_keep]
  hipLaunchKernelGGL(k_block_max, dim3(cdiv(nb, 256), M), dim3(256), 0, st, score, lds, n, ratio, pos0, bs, nb, blk);
  DS4_LAUNCH_CHECK();
  topk_sorted(blk, nb, M, nb, nb_keep, sel, nb_keep, st);
  hipLaunchKernelGGL(k_cand_clear, dim3(cdiv(nb, 256), M), dim3(256), 0, st, nb, cand, ldcand);
  DS4_LAUNCH_CHECK();
  hipLaunchKernelGGL(k_cand_set, dim3(cdiv(nb_keep, 256), M), dim3(256), 0, st, sel, nb_keep, cand, ldcand);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- engram
__global__ void k_engram_dequant(const uint8_t* rw, const uint8_t* rs, int nrows, bf16_t* e) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)nrows * 8) return;
  const int64_t r = t / 8;
  const int b = (int)(t % 8);
  const float sc = e8m0f(rs[r * 8 + b]);
  const uint4* src = (const uint4*)(rw + r * 256 + b * 32);
  float v[32];
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const uint4 w = src[q];
    fp8x4(w.x, v + q * 16);
    fp8x4(w.y, v + q * 16 + 4);
    fp8x4(w.z, v + q * 16 + 8);
    fp8x4(w.w, v + q * 16 + 12);
  }
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] *= sc;
#pragma unroll
  for (int i = 0; i < 32; i += 8) store8_bf(e + r * 256 + b * 32 + i, v + i);
}

void engram_dequant(const uint8_t* rw, const uint8_t* rs, int nrows, bf16_t* e, hipStream_t st) {
  if (nrows <= 0) return;
  hipLaunchKernelGGL(k_engram_dequant, dim3(cdiv((int64_t)nrows * 8, 256)), dim3(256), 0, st, rw, rs, nrows, e);
  DS4_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256) k_engram_gate(bf16_t* h, const bf16_t* kv, const float* w, int D, float eps) {
  __shared__ float red[8];
  __shared__ float gate[HC];
  const int m = blockIdx.x;
  bf16_t* hr = h + (int64_t)m * HC * D;
  const bf16_t* kr = kv + (int64_t)m * (HC + 1) * D;
  for (int j = 0; j < HC; j++) {
    float sh = 0.f, sk = 0.f, dot = 0.f;
    for (int d = threadIdx.x; d < D; d += 256) {
      const float hv = bf2f(hr[(int64_t)j * D + d]), kvv = bf2f(kr[(int64_t)j * D + d]);
      sh = fmaf(hv, hv, sh);
      sk = fmaf(kvv, kvv, sk);
      dot += hv * w[(int64_t)j * D + d] * kvv;
    }
    sh = block_sum<8>(sh, red);
    sk = block_sum<8>(sk, red);
    dot = block_sum<8>(dot, red);
    if (threadIdx.x == 0) {
      const float r = rsqrtf(sh / (float)D + eps) * rsqrtf(sk / (float)D + eps);
      const float dv = dot * r * rsqrtf((float)D);
      const float sq = sqrtf(fmaxf(fabsf(dv), 1e-6f));
      gate[j] = __fdiv_rn(1.f, 1.f + expf(-copysignf(sq, dv)));
    }
  }
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += 256) {
    const float vv = bf2f(kr[(int64_t)HC * D + d]);
#pragma unroll
    for (int j = 0; j < HC; j++) hr[(int64_t)j * D + d] = f2bf(bf2f(hr[(int64_t)j * D + d]) + gate[j] * vv);
  }
}

void engram_gate(bf16_t* h, const bf16_t* kv, const float* w, int M, int D, float eps, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_engram_gate, dim3(M), dim3(256), 0, st, h, kv, w, D, eps);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- MoE
__global__ void __launch_bounds__(128) k_moe_route(const float* logits, const float* bias, int E, int k, float scale,
                                                   int* idx, float* w) {
  __shared__ float sc[512];
  __shared__ float bs[512];
  __shared__ float rv[4];
  __shared__ int ri[4];
  const int m = blockIdx.x;
  for (int e = threadIdx.x; e < E; e += 128) {
    const float l = logits[(int64_t)m * E + e];
    const float sp = l > 20.f ? l : log1pf(expf(l));
    const float s = sqrtf(sp);
    sc[e] = s;
    bs[e] = s + bias[e];
  }
  __syncthreads();
  float wsum = 0.f;
  int sel[16];
  for (int j = 0; j < k; j++) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = threadIdx.x; e < E; e += 128) {
      const float v = bs[e];
      if (v > best || (v == best && e < bi)) { best = v; bi = e; }
    }
    // wave argmax
    for (int off = 16; off; off >>= 1) {
      const float ov = __shfl_xor(best, off, 32);
      const int oi = __shfl_xor(bi, off, 32);
      if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { rv[threadIdx.x >> 5] = best; ri[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
      float b = rv[0];
      int i = ri[0];
      for (int q = 1; q < 4; q++)
        if (rv[q] > b || (rv[q] == b && ri[q] < i)) { b = rv[q]; i = ri[q]; }
      ri[0] = i;
      bs[i] = -INFINITY;
    }
    __syncthreads();
    sel[j] = ri[0];
    wsum += sc[sel[j]];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int j = 0; j < k; j++) {
      idx[(int64_t)m * k + j] = sel[j];
      w[(int64_t)m * k + j] = __fdiv_rn(sc[sel[j]], wsum + 1e-20f) * scale;
    }
  }
}

void moe_route(const float* logits, const float* bias, int M, int E, int k, float scale, int* idx, float* w,
               hipStream_t st) {
  if (M <= 0) return;
  if (E > 512 || k > 16) { fprintf(stderr, "ds4::moe_route: E %d k %d\n", E, k); abort(); }
  hipLaunchKernelGGL(k_moe_route, dim3(M), dim3(128), 0, st, logits, bias, E, k, scale, idx, w);
  DS4_LAUNCH_CHECK();
}

__device__ __forceinline__ void swiglu_quant_body(const bf16_t* g, const bf16_t* u, int64_t ldgu, int m, int b, float lim,
                                                  const float* wt, bf16_t* xq, int64_t ldx) {
  float gv[32], uv[32];
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    load8_bf(g + (int64_t)m * ldgu + b * 32 + i, gv + i);
    load8_bf(u + (int64_t)m * ldgu + b * 32 + i, uv + i);
  }
  const float w = wt ? wt[m] : 1.f;
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float uu = fminf(fmaxf(uv[i], -lim), lim);
    const float gg = fminf(gv[i], lim);
    float hv = silu_acc(gg) * uu;
    if (wt) hv = w * hv;
    hv = bfround(hv);
    gv[i] = hv;
    amax = fmaxf(amax, fabsf(hv));
  }
  amax = fmaxf(amax, 1e-4f);
  const int e = log2_ceil(amax * (1.f / 448.f));
  const float s = pow2i(e), inv = pow2i(-e);
#pragma unroll
  for (int i = 0; i < 32; i++) gv[i] = rne_e4m3(fminf(fmaxf(gv[i] * inv, -448.f), 448.f)) * s;
#pragma unroll
  for (int i = 0; i < 32; i += 8) store8_bf(xq + (int64_t)m * ldx + b * 32 + i, gv + i);
}

__global__ void k_swiglu_quant(const bf16_t* g, const bf16_t* u, int64_t ldgu, int M, int F, float lim, const float* wt,
                               bf16_t* xq, int64_t ldx) {
  const int nb = F / 32;
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * nb) return;
  swiglu_quant_body(g, u, ldgu, (int)(t / nb), (int)(t % nb), lim, wt, xq, ldx);
}

__global__ void k_swiglu_quant_segs(const bf16_t* g, const bf16_t* u, int64_t ldgu, RowSegs sg, int F, float lim,
                                    const float* wt, bf16_t* xq, int64_t ldx) {
  const int nb = F / 32;
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  const int y = blockIdx.y;
  if (t >= (int64_t)sg.n[y] * nb) return;
  swiglu_quant_body(g, u, ldgu, sg.a[y] + (int)(t / nb), (int)(t % nb), lim, wt, xq, ldx);
}

void swiglu_quant_segs(const bf16_t* g, const bf16_t* u, int64_t ldgu, const RowSegs& sg, int F, float lim, const float* wt,
                       bf16_t* xq, int64_t ldx, hipStream_t st) {
  if (sg.cnt <= 0) return;
  int mx = 0;
  for (int i = 0; i < sg.cnt; i++) mx = std::max(mx, sg.n[i]);
  hipLaunchKernelGGL(k_swiglu_quant_segs, dim3(cdiv((int64_t)mx * (F / 32), 256), sg.cnt), dim3(256), 0, st, g, u, ldgu,
                     sg, F, lim, wt, xq, ldx);
  DS4_LAUNCH_CHECK();
}

void swiglu_quant(const bf16_t* g, const bf16_t* u, int64_t ldgu, int M, int F, float lim, const float* wt, bf16_t* xq,
                  int64_t ldx, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_swiglu_quant, dim3(cdiv((int64_t)M * (F / 32), 256)), dim3(256), 0, st, g, u, ldgu, M, F, lim, wt,
                     xq, ldx);
  DS4_LAUNCH_CHECK();
}

__global__ void k_moe_combine(const bf16_t* eo, int64_t lde, const int* pidx, int T, int k, int N, float* y, int64_t ldy) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)T * N) return;
  const int r = (int)(t / N), c = (int)(t % N);
  float s = y[(int64_t)r * ldy + c];
  for (int j = 0; j < k; j++) s += bf2f(eo[(int64_t)pidx[r * k + j] * lde + c]);
  y[(int64_t)r * ldy + c] = s;
}
void moe_combine(const bf16_t* eo, int64_t lde, const int* pidx, int T, int k, int N, float* y, int64_t ldy, hipStream_t st) {
  if (T <= 0) return;
  hipLaunchKernelGGL(k_moe_combine, dim3(cdiv((int64_t)T * N, 256)), dim3(256), 0, st, eo, lde, pidx, T, k, N, y, ldy);
  DS4_LAUNCH_CHECK();
}

__global__ void k_add_bf16_f32(const bf16_t* src, int64_t lds, const int* rows, int n, int N, float* y, int64_t ldy) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)n * N) return;
  const int i = (int)(t / N), c = (int)(t % N);
  const int r = rows ? rows[i] : i;
  y[(int64_t)r * ldy + c] += bf2f(src[(int64_t)i * lds + c]);
}
void add_bf16_f32(const bf16_t* src, int64_t lds, const int* rows, int n, int N, float* y, int64_t ldy, hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_add_bf16_f32, dim3(cdiv((int64_t)n * N, 256)), dim3(256), 0, st, src, lds, rows, n, N, y, ldy);
  DS4_LAUNCH_CHECK();
}

__global__ void k_f32_to_bf16_rows(const float* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)M * N) return;
  const int m = (int)(t / N), c = (int)(t % N);
  y[(int64_t)m * ldy + c] = f2bf(x[(int64_t)m * ldx + c]);
}
void f32_to_bf16_rows(const float* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_f32_to_bf16_rows, dim3(cdiv((int64_t)M * N, 256)), dim3(256), 0, st, x, ldx, M, N, y, ldy);
  DS4_LAUNCH_CHECK();
}

__global__ void k_gather_rows_bf16(const bf16_t* src, int64_t lds, const int* rows, int n, int N, bf16_t* dst, int64_t ldd) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t >= (int64_t)n * N) return;
  const int i = (int)(t / N), c = (int)(t % N);
  dst[(int64_t)i * ldd + c] = src[(int64_t)rows[i] * lds + c];
}
void gather_rows_bf16(const bf16_t* src, int64_t lds, const int* rows, int n, int N, bf16_t* dst, int64_t ldd,
                      hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_gather_rows_bf16, dim3(cdiv((int64_t)n * N, 256)), dim3(256), 0, st, src, lds, rows, n, N, dst,
                     ldd);
  DS4_LAUNCH_CHECK();
}

__global__ void k_scale_bf16(bf16_t* x, int64_t n, float s) {
  const int64_t t = blockIdx.x * int64_t(256) + threadIdx.x;
  if (t < n) x[t] = f2bf(bf2f(x[t]) * s);
}
void scale_bf16(bf16_t* x, int64_t n, float s, hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_scale_bf16, dim3(cdiv(n, 256)), dim3(256), 0, st, x, n, s);
  DS4_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------- sampling
__global__ void __launch_bounds__(256) k_argmax(const float* x, int64_t ldx, int V, int* out) {
  __shared__ float bv[8];
  __shared__ int bi[8];
  const int m = blockIdx.x;
  float best = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += 256) {
    const float v = x[(int64_t)m * ldx + i];
    if (v > best) { best = v; idx = i; }
  }
  for (int off = 16; off; off >>= 1) {
    const float ov = __shfl_xor(best, off, 32);
    const int oi = __shfl_xor(idx, off, 32);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; w++)
      if (bv[w] > bv[0] || (bv[w] == bv[0] && bi[w] < bi[0])) { bv[0] = bv[w]; bi[0] = bi[w]; }
    out[m] = bi[0];
  }
}
void argmax_rows(const float* x, int64_t ldx, int M, int V, int* out, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_argmax, dim3(M), dim3(256), 0, st, x, ldx, V, out);
  DS4_LAUNCH_CHECK();
}

}  // namespace kern::ds4
