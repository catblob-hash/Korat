// LLM engine kernels: decode GEMV, batched decode attention / Gated DeltaNet, K/V cache writes, MoE routing.
#include "kcommon.h"
#include "llm_kernels.h"
#include "llm_gemv.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace kern {
namespace {

using namespace gv;

typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplus_(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// MODE: 0 store bf16, 1 store f32, 2 add f32, 3 swiglu pairs (bf16). KS: the 8 waves of a block split K for one
// row unit (small N: more blocks in flight), partial sums reduced in a fixed order through LDS.
template <int MT, DT W, DT X, int MODE, bool KS>
__global__ void __launch_bounds__(256) k_gemv(GemvA a) {
  constexpr int ROWS = 2;
  constexpr int E = WC<W>::E;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if constexpr (!KS) {
    gemv_unit<MT, W, X, MODE>(a, blockIdx.x * 8 + wave, lane, a.x);
    return;
  }
  const int unit = KS ? blockIdx.x : blockIdx.x * 8 + wave;
  const int c0 = KS ? wave * 32 + lane : lane, cstep = KS ? 256 : 32;
  __shared__ float part[KS ? 8 : 1][MT * ROWS];
  __shared__ int ipart[KS ? 8 : 1][MT * ROWS];  // A8: integer partial sums (exact)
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
    const uint8_t* xb = (const uint8_t*)a.x;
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
        if constexpr (KS) {
          if (lane == 0) part[wave][m * ROWS + r] = v;
        }
        res[m][r] = m < a.M ? v * a.sx[m] * a.sw[rows[r]] : 0.f;
      }
    if constexpr (KS) {
      __syncthreads();
      if (wave) return;
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) v += part[w][m * ROWS + r];
          res[m][r] = m < a.M ? v * a.sx[m] * a.sw[rows[r]] : 0.f;
        }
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
    const int8_t* xb = (const int8_t*)a.x;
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
        if constexpr (KS) {
          if (lane == 0) ipart[wave][m * ROWS + r] = v;
        }
        res[m][r] = m < a.M ? (float)v * a.sx[m] * a.sw[rows[r]] : 0.f;
      }
    if constexpr (KS) {
      __syncthreads();
      if (wave) return;
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          int v = 0;
#pragma unroll
          for (int w = 0; w < 8; w++) v += ipart[w][m * ROWS + r];
          res[m][r] = m < a.M ? (float)v * a.sx[m] * a.sw[rows[r]] : 0.f;
        }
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
    const uint16_t* xb = (const uint16_t*)a.x;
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
        if constexpr (KS) {
          if (lane == 0) part[wave][m * ROWS + r] = v;
        }
        if constexpr (W == DT::I8 || W == DT::FP8 || W == DT::I4) v *= a.sw[rows[r]];
        res[m][r] = v;
      }
    if constexpr (KS) {
      __syncthreads();
      if (wave) return;
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) v += part[w][m * ROWS + r];
          if constexpr (W == DT::I8 || W == DT::FP8 || W == DT::I4) v *= a.sw[rows[r]];
          res[m][r] = v;
        }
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

template <int MT, DT W, DT X, bool KS>
void launch_gemv_ks(const GemvA& a, int mode, hipStream_t st) {
  const int units = a.swiglu ? a.N / 2 : (a.N + 1) / 2;
  const dim3 grid(KS ? units : (units + 7) / 8), block(256);
  switch (mode) {
    case 0: hipLaunchKernelGGL((k_gemv<MT, W, X, 0, KS>), grid, block, 0, st, a); break;
    case 1: hipLaunchKernelGGL((k_gemv<MT, W, X, 1, KS>), grid, block, 0, st, a); break;
    case 2: hipLaunchKernelGGL((k_gemv<MT, W, X, 2, KS>), grid, block, 0, st, a); break;
    default: hipLaunchKernelGGL((k_gemv<MT, W, X, 3, KS>), grid, block, 0, st, a); break;
  }
}
template <int MT, DT W, DT X>
void launch_gemv(const GemvA& a, int mode, hipStream_t st) {
  // few output rows and long rows: split K over the block's waves (more blocks in flight)
  const int units = a.swiglu ? a.N / 2 : (a.N + 1) / 2;
  if (units <= 1024 && a.K >= 2048) launch_gemv_ks<MT, W, X, true>(a, mode, st);
  else launch_gemv_ks<MT, W, X, false>(a, mode, st);
}

template <int MT>
void gemv_mt(const GemvA& a, int mode, hipStream_t st) {
  if (a.xt == DT::I8) { launch_gemv<MT, DT::I8, DT::I8>(a, mode, st); return; }
  if (a.xt == DT::FP8) { launch_gemv<MT, DT::FP8, DT::FP8>(a, mode, st); return; }
  if (a.xt == DT::F16) { launch_gemv<MT, DT::F16, DT::F16>(a, mode, st); return; }
  switch (a.wt) {
    case DT::BF16: launch_gemv<MT, DT::BF16, DT::BF16>(a, mode, st); break;
    case DT::I8: launch_gemv<MT, DT::I8, DT::BF16>(a, mode, st); break;
    case DT::FP8: launch_gemv<MT, DT::FP8, DT::BF16>(a, mode, st); break;
    case DT::I4: launch_gemv<MT, DT::I4, DT::BF16>(a, mode, st); break;
    default: fprintf(stderr, "gemv: bad weight type\n"); abort();
  }
}

// ---------------- decode attention ----------------
constexpr int AD = 256;  // head dim
template <int G>
__global__ void __launch_bounds__(256) k_attn_dec(AttnDecA a, int nsplit) {
  const int it = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31;
  const int len = a.len[it];
  const int per = (len + nsplit - 1) / nsplit;
  const int s0 = sp * per, s1 = min(len, s0 + per);
  const int64_t kvts = (int64_t)a.kv_heads * AD;
  float* part = a.scratch + (((int64_t)it * a.heads + kh * G) * nsplit + sp) * (AD + 2);
  const int64_t hstride = (int64_t)nsplit * (AD + 2);
  __shared__ float qs[G][AD];
  __shared__ float sc[G][256];
  __shared__ float red[G][8];
  __shared__ int kpg[256], kof[256];  // cache page / in-page offset of the tile's keys
#pragma unroll
  for (int h = 0; h < G; h++) qs[h][t] = bf2f(a.q[(int64_t)(a.qrow ? a.qrow[it] : it) * a.ldq + (kh * G + h) * AD + t]) * a.scale;
  float mrun[G], lrun[G], acc[G];
#pragma unroll
  for (int h = 0; h < G; h++) { mrun[h] = -INFINITY; lrun[h] = 0.f; acc[h] = 0.f; }
  (void)kvts;
  constexpr int64_t PE = (int64_t)KV_PAGE * AD;  // one kv head of one page
  const int64_t pstride = (int64_t)a.kv.kv_heads * PE;
  const int* pt = a.kv.ptab + (int64_t)a.slot[it] * a.kv.maxp;
  for (int j0 = s0; j0 < s1; j0 += 256) {
    __syncthreads();
    const int j = j0 + t;
    const int jp = j < s1 ? (a.kv_idx ? a.kv_idx[(int64_t)it * a.kv_ld + j] : j) : 0;
    const int pg = pt[jp / KV_PAGE];
    kpg[t] = pg;
    kof[t] = jp % KV_PAGE;
    float s[G];
    if (j < s1) {
      const bf16_t* kr = a.kv.k + (int64_t)pg * pstride + kh * PE;
      const int ko = jp % KV_PAGE;
#pragma unroll
      for (int h = 0; h < G; h++) s[h] = 0.f;
      for (int d = 0; d < AD; d += 8) {
        float kf[8];
        load8_bf(kr + kv_k_at(ko, d), kf);
#pragma unroll
        for (int h = 0; h < G; h++) {
          float v = s[h];
#pragma unroll
          for (int i = 0; i < 8; i++) v += qs[h][d + i] * kf[i];
          s[h] = v;
        }
      }
    } else {
#pragma unroll
      for (int h = 0; h < G; h++) s[h] = -INFINITY;
    }
#pragma unroll
    for (int h = 0; h < G; h++) {
      const float mx = wave_max(s[h]);
      if (lane == 0) red[h][wave] = mx;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; h++) {
      float tm = red[h][0];
#pragma unroll
      for (int w = 1; w < 8; w++) tm = fmaxf(tm, red[h][w]);
      const float mn = fmaxf(mrun[h], tm);
      sc[h][t] = j < s1 ? __expf(s[h] - mn) : 0.f;
      const float corr = __expf(mrun[h] - mn);
      acc[h] *= corr;
      lrun[h] *= corr;
      mrun[h] = mn;
    }
    __syncthreads();
    const int nk = min(256, s1 - j0);
    const bf16_t* vb = a.kv.v + kh * PE;
#define VAT(q) bf2f(vb[(int64_t)kpg[q] * pstride + kv_v_at(kof[q], t)])
    int jj = 0;
    for (; jj + 4 <= nk; jj += 4) {
      const float v0 = VAT(jj), v1 = VAT(jj + 1);
      const float v2 = VAT(jj + 2), v3 = VAT(jj + 3);
#pragma unroll
      for (int h = 0; h < G; h++) {
        const float p0 = sc[h][jj], p1 = sc[h][jj + 1], p2 = sc[h][jj + 2], p3 = sc[h][jj + 3];
        acc[h] += p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
        lrun[h] += (p0 + p1) + (p2 + p3);
      }
    }
    for (; jj < nk; jj++) {
      const float v0 = VAT(jj);
#pragma unroll
      for (int h = 0; h < G; h++) {
        acc[h] += sc[h][jj] * v0;
        lrun[h] += sc[h][jj];
      }
    }
  }
#undef VAT
#pragma unroll
  for (int h = 0; h < G; h++) {
    part[h * hstride + t] = acc[h];
    if (t == 0) {
      part[h * hstride + AD] = mrun[h];
      part[h * hstride + AD + 1] = lrun[h];
    }
  }
}

__global__ void __launch_bounds__(256) k_attn_dec_comb(AttnDecA a, int nsplit) {
  const int it = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  const float* part = a.scratch + ((int64_t)it * a.heads + h) * nsplit * (AD + 2);
  float M = -INFINITY;
  for (int s = 0; s < nsplit; s++) M = fmaxf(M, part[s * (AD + 2) + AD]);
  float num = 0.f, den = 0.f;
  for (int s = 0; s < nsplit; s++) {
    const float m = part[s * (AD + 2) + AD], l = part[s * (AD + 2) + AD + 1];
    if (l <= 0.f) continue;
    const float f = __expf(m - M);
    num += part[s * (AD + 2) + t] * f;
    den += l * f;
  }
  const int64_t row = a.qrow ? a.qrow[it] : it;
  float v = den > 0.f ? num / den : 0.f;
  if (a.gate) v = bf2f(f2bf(v)) * sigmoidf_(bf2f(a.gate[row * a.ldg + (int64_t)h * a.ghs + t]));  // as gate8_bf
  a.out[row * a.ldo + h * AD + t] = f2bf(v);
}

// ---------------- q / k norm + rope + cache writes ----------------
__global__ void __launch_bounds__(256) k_qkv_cache(QKVCacheA a) {
  const int nh = a.heads + 2 * a.kv_heads;
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= a.M * nh) return;
  const int m = wid / nh, h = wid % nh;
  constexpr int EPL = 8;  // D = 256
  const bf16_t* src;
  bf16_t* dst;
  const float* w = nullptr;
  const int pos = a.pos[m];
  const int64_t pg = a.kv.ptab[(int64_t)a.slot[m] * a.kv.maxp + pos / KV_PAGE];
  const int off = pos % KV_PAGE;
  int kind = 0;  // 0 q, 1 K (8 dims of one key: 16 contiguous bytes), 2 V (one element per dim, stride 8 elements)
  if (h < a.heads) {
    src = a.qkv + (int64_t)m * a.ld + (int64_t)h * 2 * a.D;
    dst = a.q_out + (int64_t)m * a.ldq + (int64_t)h * a.D;
    w = a.qw;
  } else if (h < a.heads + a.kv_heads) {
    const int kh = h - a.heads;
    src = a.qkv + (int64_t)m * a.ld + (int64_t)a.heads * 2 * a.D + (int64_t)kh * a.D;
    dst = a.kv.k + (pg * a.kv_heads + kh) * KV_PAGE * AD + kv_k_at(off, lane * EPL);
    w = a.kw;
    kind = 1;
  } else {
    const int kh = h - a.heads - a.kv_heads;
    src = a.qkv + (int64_t)m * a.ld + (int64_t)a.heads * 2 * a.D + (int64_t)(a.kv_heads + kh) * a.D;
    dst = a.kv.v + (pg * a.kv_heads + kh) * KV_PAGE * AD + kv_v_at(off, lane * EPL);
    kind = 2;
  }
  float x[EPL];
  load8_bf(src + lane * EPL, x);
  if (w) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; i++) ss += x[i] * x[i];
    ss = wave_sum(ss);
    const float r = rsqrtf(ss / a.D + a.eps);
#pragma unroll
    for (int i = 0; i < EPL; i++) x[i] = x[i] * r * w[lane * EPL + i];
    // rotate-half RoPE on the first `rot` dims: pairs (i, i + rot/2); partner lane = lane +- rot/16
    const int half = a.rot / 2, pl = half / EPL;
    const bool in_rot = lane * EPL < a.rot;
    float y[EPL];
#pragma unroll
    for (int i = 0; i < EPL; i++) y[i] = __shfl(x[i], lane < pl ? lane + pl : lane - pl, 32);
    if (in_rot) {
      const bool first = lane < pl;
#pragma unroll
      for (int i = 0; i < EPL; i++) {
        const int f = (first ? lane : lane - pl) * EPL + i;
        const float c = a.cs[((int64_t)m * half + f) * 2], s = a.cs[((int64_t)m * half + f) * 2 + 1];
        x[i] = first ? x[i] * c - y[i] * s : x[i] * c + y[i] * s;
      }
    }
  }
  if (kind == 2) {  // dims lane * 8 + i of one key: consecutive dims are consecutive lanes of a V fragment
#pragma unroll
    for (int i = 0; i < EPL; i++) dst[i * 8] = f2bf(x[i]);
  } else {
    store8_bf(kind ? dst : dst + lane * EPL, x);
  }
}

// ---------------- paged cache helpers ----------------
// block (page q of the slot, kv head): fragment-tiled K / V (llm_kernels.h) -> token rows
__global__ void __launch_bounds__(256) k_kv_gather(KvPages kv, int slot, int len, bf16_t* ko, bf16_t* vo) {
  const int q = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
  const int64_t pg = kv.ptab[(int64_t)slot * kv.maxp + q];
  const int n = min(KV_PAGE, len - q * KV_PAGE);
  const int64_t kvts = (int64_t)kv.kv_heads * AD;
  const bf16_t* ks = kv.k + (pg * kv.kv_heads + kh) * KV_PAGE * AD;
  const bf16_t* vs = kv.v + (pg * kv.kv_heads + kh) * KV_PAGE * AD;
  // K: 64 rows x 32 chunks of 8 dims
  for (int c = t; c < n * (AD / 8); c += 256) {
    const int r = c / (AD / 8), d = (c % (AD / 8)) * 8;
    *(uint4*)(ko + ((int64_t)q * KV_PAGE + r) * kvts + kh * AD + d) = *(const uint4*)(ks + kv_k_at(r, d));
  }
  // V: 256 dims x 8 chunks of 8 keys, transposed through LDS
  __shared__ bf16_t tv[AD][KV_PAGE + 2];
  for (int c = t; c < AD * KV_PAGE / 2; c += 256) {
    const int d = c / (KV_PAGE / 2), j = (c % (KV_PAGE / 2)) * 2;
    const uint32_t w = *(const uint32_t*)(vs + kv_v_at(j, d));
    tv[d][j] = (bf16_t)(w & 0xffffu);
    tv[d][j + 1] = (bf16_t)(w >> 16);
  }
  __syncthreads();
  for (int c = t; c < n * AD; c += 256) {
    const int r = c / AD, d = c % AD;
    vo[((int64_t)q * KV_PAGE + r) * kvts + kh * AD + d] = tv[d][r];
  }
}

__global__ void k_scatter_i32(int* dst, const int* idx, const int* val, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[idx[i]] = val[i];
}

// ---------------- Gated DeltaNet decode ----------------
// scratch layout (floats): q [M][KD], k [M][KD], v [M][VD], qk [M][nk], g [M][nv][2] (k_gdn_prep -> k_gdn_scan);
// o [M][VD] (unnormalised output), ss [M][nv][dv / 32] (32-column sums of o^2) (k_gdn_dec_f's slices -> the last)
struct GdnScr {
  float *q, *k, *v, *qk, *g, *o, *ss;
};
__device__ __forceinline__ GdnScr gdn_scr(const GdnDecA& a) {
  const int64_t KD = (int64_t)a.nk * a.dk, VD = (int64_t)a.nv * a.dv;
  GdnScr s;
  s.q = a.scratch;
  s.k = s.q + a.M * KD;
  s.v = s.k + a.M * KD;
  s.qk = s.v + a.M * VD;
  s.g = s.qk + (int64_t)a.M * a.nk;
  s.o = s.g + (int64_t)a.M * a.nv * 2;
  s.ss = s.o + a.M * VD;
  return s;
}

// The decode paths (k_gdn_prep + k_gdn_scan, k_gdn_dec_f) must round alike (a sequence's bits may not depend on how
// many sequences share its step), but -ffast-math leaves LLVM free to contract a * b + c * d either way and to
// reassociate products, and it chose differently per kernel. So the arithmetic below is spelled out with explicit
// fmas in the forms LLVM had picked for k_gdn_prep / k_gdn_scan (ISA of 2026-12-15), which keeps their bits.
// 4-tap causal conv: ((s0 w0 + s1 w1) + s2 w2) + x w3 as an fma chain
__device__ __forceinline__ float gdn_conv(const float* w, float s0, float s1, float s2, float x) {
  float y = s0 * w[0];
  y = __builtin_fmaf(s1, w[1], y);
  y = __builtin_fmaf(s2, w[2], y);
  return __builtin_fmaf(x, w[3], y);
}
// S^T k over a thread's rows: sequential fma chain
template <int N>
__device__ __forceinline__ float gdn_dot(const float* S, const float* k) {
  float v = S[0] * k[0];
#pragma unroll
  for (int r = 1; r < N; r++) v = __builtin_fmaf(S[r], k[r], v);
  return v;
}
// u = beta (v - e^g S^T k); new state row r = e^g S[r] + k[r] u; o = e^g S^T q + (q.k) u
__device__ __forceinline__ float gdn_u(float beta, float vj, float eg, float sa) { return beta * __builtin_fmaf(-eg, sa, vj); }
__device__ __forceinline__ float gdn_new_s(float S, float eg, float k, float u) { return __builtin_fmaf(k, u, eg * S); }
__device__ __forceinline__ float gdn_o(float eg, float sb, float qk, float u) { return __builtin_fmaf(sb, eg, qk * u); }

// The head's gates: g = -e^A softplus(a + dt) (log decay), beta = sigmoid(b). Not inlined: softplus's log1pf was
// expanded differently in each kernel it was inlined into (1-2 ulp in g), so every path calls this one body.
__device__ __noinline__ void gdn_gates(float A_log, float dt_bias, float av, float bv, float* g, float* beta) {
  *g = -__expf(A_log) * softplus_(av + dt_bias);
  *beta = sigm(bv);
}

// Gated RMSNorm output of one column: o r w gate(z). Under -ffast-math LLVM reassociated this product differently in
// each kernel (k_gdn_scan: ((r o) z) w / (1 + e^-z); the slice kernels: ((z r) o) w ...), so the decode paths rounded
// about one bf16 output in 30k differently. Spelled out here in k_gdn_scan's order (its bits as before) with
// reassociation off, every path computes the same bits. sig: sigmoid gate (g' = 1), else silu (g' = z).
__device__ __forceinline__ float gdn_gated_out(float o, float r, float w, float z, bool sig) {
#pragma clang fp reassociate(off) contract(off)
  const float d = 1.f + __expf(-z);
  float v = r * o;
  v = (sig ? 1.f : z) * v;
  v = v * w;
  return v * __builtin_amdgcn_rcpf(d);
}

// block (m, b): b < nk: q and k channels of key head b; else value head b - nk (+ its gates). 128 threads.
__global__ void __launch_bounds__(128) k_gdn_prep(GdnDecA a) {
  const int m = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
  const int KD = a.nk * a.dk, C = 2 * KD + a.nv * a.dv;
  float* cst = a.conv_state + (int64_t)a.slot[m] * a.conv_stride;
  GdnScr s = gdn_scr(a);
  __shared__ float red[2][4];
  auto conv = [&](int c) {
    const float x = bf2f(a.mixed[(int64_t)m * a.ldm + c]);
    const float s0 = cst[c], s1 = cst[C + c], s2 = cst[2 * C + c];
    const float y = gdn_conv(a.conv_w + c * 4, s0, s1, s2, x);
    cst[c] = s1;
    cst[C + c] = s2;
    cst[2 * C + c] = x;
    return silu(y);
  };
  if (b < a.nk) {
    const int cq = b * a.dk + t, ck = KD + b * a.dk + t;
    const float q = conv(cq), k = conv(ck);
    float sq = wave_sum(q * q), sk = wave_sum(k * k);
    if ((t & 31) == 0) { red[0][t >> 5] = sq; red[1][t >> 5] = sk; }
    __syncthreads();
    sq = red[0][0] + red[0][1] + red[0][2] + red[0][3];
    sk = red[1][0] + red[1][1] + red[1][2] + red[1][3];
    const float qn = q * (rsqrtf((float)a.dk) / fmaxf(sqrtf(sq), 1e-12f)), kn = k / fmaxf(sqrtf(sk), 1e-12f);
    s.q[(int64_t)m * KD + cq] = qn;
    s.k[(int64_t)m * KD + cq] = kn;
    __syncthreads();
    float d = wave_sum(qn * kn);
    if ((t & 31) == 0) red[0][t >> 5] = d;
    __syncthreads();
    if (t == 0) s.qk[(int64_t)m * a.nk + b] = red[0][0] + red[0][1] + red[0][2] + red[0][3];
  } else {
    const int h = b - a.nk;
    const int c = 2 * KD + h * a.dv + t;
    s.v[(int64_t)m * a.nv * a.dv + h * a.dv + t] = conv(c);
    if (t == 0) {
      const float av = bf2f(a.ab[(int64_t)m * a.ldab + h]), bv = bf2f(a.ab[(int64_t)m * a.ldab + a.nv + h]);
      float gg, be;
      gdn_gates(a.A_log[h], a.dt_bias[h], av, bv, &gg, &be);
      s.g[((int64_t)m * a.nv + h) * 2] = gg;
      s.g[((int64_t)m * a.nv + h) * 2 + 1] = be;
    }
  }
}

// Block (row m, value head h), 512 threads: thread (g, j) = (t >> 7, t & 127) holds rows [32 g, 32 g + 32) of state
// column j in registers (each wave reads 32 consecutive columns of a state row); the four row-group partials of S.k and
// S.q meet in LDS, then the g = 0 threads finish the column and the gated RMSNorm over the head. (One thread per column
// with all 128 rows in registers spilled 353 VGPRs to scratch.)
// The new state goes out with non-temporal stores: 2 MB per row and layer (64 MB a layer at 32 rows) left dirty in L2 /
// MALL would be written back during the next kernels, the projections' latency-bound small-M GEMMs (a 64 MB dirty fill
// slows a 24576 x 4096 fp8 GEMM at M = 32 from 0.27 to 0.63 ms). Decode steps at 32 / 64 rows: -1.2 / -1.5%. Non-temporal
// loads of the state cost more than they save.
template <int DK>
__global__ void __launch_bounds__(512) k_gdn_scan(GdnDecA a) {
  constexpr int NG = 4, DR = DK / NG;
  const int m = blockIdx.x, h = blockIdx.y, t = threadIdx.x, j = t & (DK - 1), g = t >> 7;
  const int kh = h / (a.nv / a.nk);
  const int KD = a.nk * DK, VD = a.nv * a.dv;
  GdnScr s = gdn_scr(a);
  __shared__ float kq[2][DK];
  __shared__ float part[2][NG][DK];
  __shared__ float red[4];
  if (g < 2) kq[g][j] = (g ? s.q : s.k)[(int64_t)m * KD + kh * DK + j];
  float* st = a.rec_state + (int64_t)a.slot[m] * a.rec_stride + (int64_t)h * DK * a.dv + (int64_t)g * DR * a.dv + j;
  float S[DR];
#pragma unroll
  for (int r = 0; r < DR; r++) S[r] = st[(int64_t)r * a.dv];
  __syncthreads();
  const float* kr = &kq[0][g * DR];
  const float* qr = &kq[1][g * DR];
  float sa = gdn_dot<DR>(S, kr), sb = gdn_dot<DR>(S, qr);
  part[0][g][j] = sa;
  part[1][g][j] = sb;
  __syncthreads();
  sa = part[0][0][j];
#pragma unroll
  for (int q = 1; q < NG; q++) sa += part[0][q][j];
  const float eg = __expf(s.g[((int64_t)m * a.nv + h) * 2]), beta = s.g[((int64_t)m * a.nv + h) * 2 + 1];
  const float qk = s.qk[(int64_t)m * a.nk + kh];
  const float vj = s.v[(int64_t)m * VD + h * a.dv + j];
  const float u = gdn_u(beta, vj, eg, sa);
#pragma unroll
  for (int r = 0; r < DR; r++) __builtin_nontemporal_store(gdn_new_s(S[r], eg, kr[r], u), st + (int64_t)r * a.dv);
  float o = 0.f;
  if (g == 0) {
    sb = part[1][0][j];
#pragma unroll
    for (int q = 1; q < NG; q++) sb += part[1][q][j];
    o = gdn_o(eg, sb, qk, u);
  }
  // gated RMSNorm over the head (the waves of g > 0 sum zeros and take no part in the output)
  float ss = wave_sum(o * o);
  if (g == 0 && (j & 31) == 0) red[j >> 5] = ss;
  __syncthreads();
  if (g != 0) return;
  ss = red[0] + red[1] + red[2] + red[3];
  const float r = rsqrtf(ss / a.dv + a.eps);
  const float z = bf2f(a.z[(int64_t)m * a.ldz + h * a.dv + j]);
  a.out[(int64_t)m * a.ldo + h * a.dv + j] = f2bf(gdn_gated_out(o, r, a.norm_w[j], z, a.gate_sigmoid));
}

// One launch for the whole decode step: k_gdn_prep's conv / L2 norm / gates fused into the state update. Block
// (m, h, slice) owns BV state columns of value head h, 4 BV threads, thread (g, jl) = (t / BV, t % BV) holds rows
// [32 g, 32 g + 32) of column BV slice + jl: every column keeps k_gdn_scan's row groups and sum order, and the head's
// o^2 sum is its four 32-column wave sums in column order, so the output and the new state are bit-identical to
// k_gdn_prep + k_gdn_scan at any BV. BV sets the read pattern: a block reads BV x 4 bytes of each 512-byte state row,
// and DRAM serves 128-byte pieces at a 512-byte stride far worse than whole rows (state alone at b32: 383 GB/s at
// BV 32, 2026-12-15), while BV 128 leaves 32 blocks for a b1 step of a 32-head layer; sched::gdn_dec_path picks
// (BV 64 below 16 heads x rows per WGP, the two-kernel path above).
// Each block computes its key head's q / k (128 channels, threads t < 128: every slice and every value head of a key
// head needs them, so the key head's blocks each redo the 256-channel conv + norm), its BV v channels and its head's
// gates with k_gdn_prep's expressions and sums in k_gdn_prep's order. The conv state is read by every block of a key
// head before any shifts it: a block's own v channels are written back by the block itself, the q / k channels by the
// key head's last block to arrive (counter a.sync[M nv + m nk + kh]); the head's last block (counter a.sync[m nv + h])
// normalises its 128 columns from the o / wave sums the slices park in scratch. Both counters are bumped at the end
// after one agent-scope release and put back to zero by the last arrival.
template <int DK, int BV>
__global__ void __launch_bounds__(4 * BV) k_gdn_dec_f(GdnDecA a) {
  constexpr int NG = 4, DR = DK / NG, NS = DK / BV, NW = DK / 32;
  static_assert(DK == 128 && BV % 32 == 0 && BV <= DK, "one thread per head column for q / k and the merge");
  const int m = blockIdx.x, h = blockIdx.y, sl = blockIdx.z, t = threadIdx.x, jl = t % BV, g = t / BV;
  const int j = sl * BV + jl;
  const int hpk = a.nv / a.nk, kh = h / hpk;
  const int KD = a.nk * DK, VD = a.nv * a.dv, C = 2 * KD + VD;
  const bool qkt = t < DK;  // q / k channel t
  float* cst = a.conv_state + (int64_t)a.slot[m] * a.conv_stride;
  const bf16_t* mx = a.mixed + (int64_t)m * a.ldm;
  GdnScr s = gdn_scr(a);
  __shared__ float kq[2][DK];
  __shared__ float part[2][NG][BV];
  __shared__ float red[2][NW];
  __shared__ float vsh[BV];
  __shared__ float gsh[2];
  __shared__ int last, lastc;
  // the state first: its DRAM latency (cold at decode: every layer's state passes once per step) overlaps the conv
  // and norms below instead of following them
  float* st = a.rec_state + (int64_t)a.slot[m] * a.rec_stride + (int64_t)h * DK * a.dv + (int64_t)g * DR * a.dv + j;
  float S[DR];
#pragma unroll
  for (int r = 0; r < DR; r++) S[r] = st[(int64_t)r * a.dv];
  // conv inputs (old state + new input) of q / k channel t of key head kh and of v channel j (t < BV)
  const int cq = kh * DK + t, ck = KD + kh * DK + t, cv = 2 * KD + h * a.dv + j;
  float xq = 0.f, q0 = 0.f, q1 = 0.f, q2 = 0.f, xk = 0.f, k0 = 0.f, k1 = 0.f, k2 = 0.f;
  if (qkt) {
    xq = bf2f(mx[cq]); q0 = cst[cq]; q1 = cst[C + cq]; q2 = cst[2 * C + cq];
    xk = bf2f(mx[ck]); k0 = cst[ck]; k1 = cst[C + ck]; k2 = cst[2 * C + ck];
  }
  float xv = 0.f, v0 = 0.f, v1 = 0.f, v2 = 0.f;
  if (t < BV) { xv = bf2f(mx[cv]); v0 = cst[cv]; v1 = cst[C + cv]; v2 = cst[2 * C + cv]; }
  auto conv = [&](int c, float s0, float s1, float s2, float x) { return silu(gdn_conv(a.conv_w + c * 4, s0, s1, s2, x)); };
  float q = 0.f, k = 0.f;
  if (qkt) { q = conv(cq, q0, q1, q2, xq); k = conv(ck, k0, k1, k2, xk); }
  float sq = wave_sum(q * q), sk = wave_sum(k * k);
  if (qkt && (t & 31) == 0) { red[0][t >> 5] = sq; red[1][t >> 5] = sk; }
  if (t < BV) {
    vsh[t] = conv(cv, v0, v1, v2, xv);
    cst[cv] = v1;  // v channels: this block's alone
    cst[C + cv] = v2;
    cst[2 * C + cv] = xv;
  }
  if (t == 0) {
    const float av = bf2f(a.ab[(int64_t)m * a.ldab + h]), bv = bf2f(a.ab[(int64_t)m * a.ldab + a.nv + h]);
    float gg, be;
    gdn_gates(a.A_log[h], a.dt_bias[h], av, bv, &gg, &be);
    gsh[0] = gg;
    gsh[1] = be;
  }
  __syncthreads();
  sq = red[0][0] + red[0][1] + red[0][2] + red[0][3];
  sk = red[1][0] + red[1][1] + red[1][2] + red[1][3];
  const float qn = q * (rsqrtf((float)a.dk) / fmaxf(sqrtf(sq), 1e-12f)), kn = k / fmaxf(sqrtf(sk), 1e-12f);
  if (qkt) {
    kq[0][t] = kn;
    kq[1][t] = qn;
  }
  __syncthreads();
  {
    const float d = wave_sum(qn * kn);
    if (qkt && (t & 31) == 0) red[0][t >> 5] = d;
  }
  // state update (k_gdn_scan's per-column order)
  const float* kr = &kq[0][g * DR];
  const float* qr = &kq[1][g * DR];
  float sa = gdn_dot<DR>(S, kr), sb = gdn_dot<DR>(S, qr);
  part[0][g][jl] = sa;
  part[1][g][jl] = sb;
  __syncthreads();
  const float qk = red[0][0] + red[0][1] + red[0][2] + red[0][3];
  sa = part[0][0][jl];
#pragma unroll
  for (int i = 1; i < NG; i++) sa += part[0][i][jl];
  const float eg = __expf(gsh[0]), beta = gsh[1];
  const float vj = vsh[jl];
  const float u = gdn_u(beta, vj, eg, sa);
  float* const ob = s.o + (int64_t)m * VD + (int64_t)h * a.dv;
  float* const ssb = s.ss + ((int64_t)m * a.nv + h) * NW;
  if (g == 0) {  // the first BV threads: this slice's columns, one 32-column wave sum per wave
    sb = part[1][0][jl];
#pragma unroll
    for (int i = 1; i < NG; i++) sb += part[1][i][jl];
    const float o = gdn_o(eg, sb, qk, u);
    const float ss = wave_sum(o * o);
    ob[j] = o;
    if ((jl & 31) == 0) ssb[j >> 5] = ss;
  }
  // one release for both counters: it orders this block's conv-state reads (key head counter) and its o / ss writes
  // (head counter); the two atomics go out back to back
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (t == 0) {
    int* cnt = a.sync + (int64_t)m * a.nv + h;
    int* cntc = a.sync + (int64_t)a.M * a.nv + (int64_t)m * a.nk + kh;
    const int o1 = NS > 1 ? __hip_atomic_fetch_add(cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) : 0;
    const int o2 = __hip_atomic_fetch_add(cntc, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    last = o1 == NS - 1;
    lastc = o2 == hpk * NS - 1;
    if (NS > 1 && last) __hip_atomic_store(cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (lastc) __hip_atomic_store(cntc, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  // the new state: nothing in this step reads it, so it leaves after the counters (no release waits on it)
#pragma unroll
  for (int r = 0; r < DR; r++) __builtin_nontemporal_store(gdn_new_s(S[r], eg, kr[r], u), st + (int64_t)r * a.dv);
  __syncthreads();
  if ((!last && !lastc) || !qkt) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (lastc) {  // every block of the key head has read the q / k conv state
    cst[cq] = q1; cst[C + cq] = q2; cst[2 * C + cq] = xq;
    cst[ck] = k1; cst[C + ck] = k2; cst[2 * C + ck] = xk;
  }
  if (!last) return;
  float ss = ssb[0];
#pragma unroll
  for (int i = 1; i < NW; i++) ss += ssb[i];
  const float r = rsqrtf(ss / a.dv + a.eps);
  const float z = bf2f(a.z[(int64_t)m * a.ldz + h * a.dv + t]);
  a.out[(int64_t)m * a.ldo + h * a.dv + t] = f2bf(gdn_gated_out(ob[t], r, a.norm_w[t], z, a.gate_sigmoid));
}

// ---------------- MoE routing ----------------
__global__ void __launch_bounds__(256) k_moe_route(const float* logits, int M, int E, int k, bool renorm, int* idx,
                                                   float* w) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const float* l = logits + (int64_t)row * E;
  constexpr int PL = 16;  // E <= 512
  float v[PL];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < PL; i++) {
    const int e = lane + 32 * i;
    v[i] = e < E ? l[e] : -INFINITY;
    mx = fmaxf(mx, v[i]);
  }
  mx = wave_max(mx);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < PL; i++) {
    const int e = lane + 32 * i;
    v[i] = e < E ? __expf(v[i] - mx) : -1.f;  // probabilities (unnormalised); -1 = absent
    if (e < E) sum += v[i];
  }
  sum = wave_sum(sum);
  float tot = 0.f;
  float sel_w[16];
  int sel_i[16];
  for (int s = 0; s < k; s++) {
    float bv = -1.f;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < PL; i++) {
      const int e = lane + 32 * i;
      if (v[i] > bv || (v[i] == bv && e < bi)) { bv = v[i]; bi = e; }
    }
    // wave argmax (lowest index on ties)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#pragma unroll
    for (int i = 0; i < PL; i++)
      if (lane + 32 * i == bi) v[i] = -1.f;
    sel_w[s] = bv / sum;
    sel_i[s] = bi;
    tot += sel_w[s];
  }
  if (lane == 0)
    for (int s = 0; s < k; s++) {
      idx[(int64_t)row * k + s] = sel_i[s];
      w[(int64_t)row * k + s] = renorm ? sel_w[s] / tot : sel_w[s];
    }
}

// ---------------- misc ----------------
__global__ void k_bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y) {
  const int64_t n = (int64_t)M * N * rep;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t m = i / ((int64_t)N * rep), c = (i % ((int64_t)N * rep)) % N;
    y[i] = bf2f(x[m * N + c]);
  }
}
__global__ void k_moe_combine(const float* src, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo) {
  const int m = blockIdx.y;
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += gridDim.x * blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < k; j++) s += w[(int64_t)m * k + j] * src[((int64_t)m * k + j) * lds + n];
    out[(int64_t)m * ldo + n] += s;
  }
}
__global__ void k_add_sig(const float* src, int64_t lds, const float* g, int64_t ldg, int M, int N, float* out, int64_t ldo) {
  const int m = blockIdx.y;
  const float f = sigm(g[m * ldg]);
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += gridDim.x * blockDim.x)
    out[(int64_t)m * ldo + n] += f * src[(int64_t)m * lds + n];
}


// ---------------- MoE grouped GEMV ----------------
template <int MT, DT W, int MODE, int GS>
__global__ void __launch_bounds__(256) k_moe_gemv(const MoeEntry* ents, const bf16_t* x, int64_t ldx, int N, int K, void* out,
                                                  int64_t ldo) {
  constexpr int ROWS = 2;
  constexpr int E = WC<W>::E;
  const MoeEntry& en = ents[blockIdx.y];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 8 + wave;
  int rows[ROWS];
  if constexpr (MODE == 3) {
    if (unit >= N / 2) return;
    rows[0] = (unit >> 4) * 32 + (unit & 15);
    rows[1] = rows[0] + 16;
  } else {
    if (unit * ROWS >= N) return;
    rows[0] = unit * ROWS;
    rows[1] = min(unit * ROWS + 1, N - 1);
  }
  const int nr = en.n;
  const int nch = K / E;
  const uint8_t* wb = (const uint8_t*)en.w;
  const int64_t wrb = (int64_t)K * dt_bits(W) / 8;
  float acc[MT][ROWS] = {};
  for (int c = lane; c < nch; c += 32) {
    uint32_t wp[ROWS][E / 2];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const uint4 v = *(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16);
      unpack16<W>(v, wp[r]);
    }
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m >= nr) break;
      uint32_t xp[E / 2];
      const uint4* xs = (const uint4*)(x + en.row[m] * ldx + (int64_t)c * E);
#pragma unroll
      for (int q = 0; q < E / 8; q++) {
        const uint4 v = xs[q];
        xp[4 * q] = v.x; xp[4 * q + 1] = v.y; xp[4 * q + 2] = v.z; xp[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        float s = GS ? 0.f : acc[m][r];
#pragma unroll
        for (int i = 0; i < E / 2; i++)
          s = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, wp[r][i]), __builtin_bit_cast(v2bf, xp[i]), s, false);
        if constexpr (GS > 0) acc[m][r] += s * en.sw[(int64_t)rows[r] * (K / GS) + c * E / GS];
        else acc[m][r] = s;
      }
    }
  }
  float res[MT][ROWS];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float v = wave_sum(acc[m][r]);
      if constexpr (W != DT::BF16 && GS == 0) v *= en.sw[rows[r]];
      res[m][r] = v;
    }
  if (lane < MT * ROWS) {
    const int m = lane / ROWS, r = lane % ROWS;
    if (m < nr) {
      const int64_t ob = (int64_t)en.out[m] * ldo;
      if constexpr (MODE == 3) {
        if (r == 0) ((bf16_t*)out)[ob + unit] = f2bf(silu(res[m][0]) * res[m][1]);
      } else if (unit * ROWS + r < N) {
        if constexpr (MODE == 0) ((bf16_t*)out)[ob + rows[r]] = f2bf(res[m][r]);
        else if constexpr (MODE == 1) ((float*)out)[ob + rows[r]] = res[m][r];
        else ((float*)out)[ob + rows[r]] += res[m][r];
      }
    }
  }
}

template <DT W, int GS = 0>
void launch_moe_gemv(const MoeEntry* e, int ne, const bf16_t* x, int64_t ldx, int N, int K, bool swiglu, void* out, int64_t ldo,
                     int mode, hipStream_t st) {
  const int units = swiglu ? N / 2 : (N + 1) / 2;
  const dim3 grid((units + 7) / 8, ne), block(256);
  if (swiglu) hipLaunchKernelGGL((k_moe_gemv<8, W, 3, GS>), grid, block, 0, st, e, x, ldx, N, K, out, ldo);
  else if (mode == 0) hipLaunchKernelGGL((k_moe_gemv<8, W, 0, GS>), grid, block, 0, st, e, x, ldx, N, K, out, ldo);
  else if (mode == 1) hipLaunchKernelGGL((k_moe_gemv<8, W, 1, GS>), grid, block, 0, st, e, x, ldx, N, K, out, ldo);
  else hipLaunchKernelGGL((k_moe_gemv<8, W, 2, GS>), grid, block, 0, st, e, x, ldx, N, K, out, ldo);
}

// MoE GEMV entries with quantised activations: x holds the codes of the rows (per-row scales sx, indexed like x by the
// entry's row[]); weights of the activation type, or int4 widened to it (widen_i4). Products and sums: int8 x int8
// (int4 widened to 16 n) v_dot4_i32_iu8, int4 x int4 v_dot8_i32_iu4, both exact; fp8 v_dot4_f32_fp8_fp8 in fp32. The
// result is scaled as the skinny entries and the grouped GEMM's epilogue scale it (sum -> fp32, * sx * sw), so with
// integer activations the three expert paths give the same bits.
template <int MT, DT X, DT W, int MODE>
__global__ void __launch_bounds__(256) k_moe_gemv_q(const MoeEntry* ents, const void* x, int64_t ldx, const float* sx, int N,
                                                    int K, void* out, int64_t ldo) {
  constexpr int ROWS = 2;
  constexpr int E = WC<W>::E;               // weight elements per 16-byte chunk
  constexpr int XW = E * dt_bits(X) / 32;   // activation words per chunk (4, or 8 for int4 weights widened to 8 bits)
  constexpr bool IA = X != DT::FP8;         // integer sums
  constexpr float KS = WI4_KS<X, W>;
  using A = std::conditional_t<IA, int, float>;
  const MoeEntry& en = ents[blockIdx.y];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 8 + wave;
  int rows[ROWS];
  if constexpr (MODE == 3) {
    if (unit >= N / 2) return;
    rows[0] = (unit >> 4) * 32 + (unit & 15);
    rows[1] = rows[0] + 16;
  } else {
    if (unit * ROWS >= N) return;
    rows[0] = unit * ROWS;
    rows[1] = min(unit * ROWS + 1, N - 1);
  }
  const int nr = en.n;
  const int nch = K / E;
  const uint8_t* wb = (const uint8_t*)en.w;
  const uint8_t* xb = (const uint8_t*)x;
  const int64_t wrb = (int64_t)K * dt_bits(W) / 8, xrb = ldx * dt_bits(X) / 8;
  A acc[MT][ROWS] = {};
  for (int c = lane; c < nch; c += 32) {
    uint32_t wq[ROWS][XW];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const uint4 v = *(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16);
      if constexpr (XW == 8) {
        widen_i4<X>(v, wq[r]);
      } else {
        wq[r][0] = v.x; wq[r][1] = v.y; wq[r][2] = v.z; wq[r][3] = v.w;
      }
    }
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m >= nr) break;
      uint32_t xw[XW];
      const uint4* xs = (const uint4*)(xb + en.row[m] * xrb + (int64_t)c * XW * 4);
#pragma unroll
      for (int q = 0; q < XW / 4; q++) {
        const uint4 v = xs[q];
        xw[4 * q] = v.x; xw[4 * q + 1] = v.y; xw[4 * q + 2] = v.z; xw[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        A s = acc[m][r];
#pragma unroll
        for (int j = 0; j < XW; j++) {
          if constexpr (X == DT::FP8) s = __builtin_amdgcn_dot4_f32_fp8_fp8((int)wq[r][j], (int)xw[j], s);
          else if constexpr (X == DT::I4) s = __builtin_amdgcn_sudot8(true, (int)wq[r][j], true, (int)xw[j], s, false);
          else s = __builtin_amdgcn_sudot4(true, (int)wq[r][j], true, (int)xw[j], s, false);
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
      float v;
      if constexpr (IA) {
        int s = acc[m][r];
        s += __shfl_xor(s, 1, 32); s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 16, 32);
        v = (float)s;
        if constexpr (KS != 1.f) v *= KS;
      } else {
        v = wave_sum(acc[m][r]);
      }
      res[m][r] = m < nr ? v * sx[en.row[m]] * en.sw[rows[r]] : 0.f;
    }
  if (lane < MT * ROWS) {
    const int m = lane / ROWS, r = lane % ROWS;
    if (m < nr) {
      const int64_t ob = (int64_t)en.out[m] * ldo;
      if constexpr (MODE == 3) {
        if (r == 0) ((bf16_t*)out)[ob + unit] = f2bf(silu(res[m][0]) * res[m][1]);
      } else if (unit * ROWS + r < N) {
        if constexpr (MODE == 0) ((bf16_t*)out)[ob + rows[r]] = f2bf(res[m][r]);
        else if constexpr (MODE == 1) ((float*)out)[ob + rows[r]] = res[m][r];
        else ((float*)out)[ob + rows[r]] += res[m][r];
      }
    }
  }
}

template <DT X, DT W>
void launch_moe_gemv_q(const MoeEntry* e, int ne, const void* x, int64_t ldx, const float* sx, int N, int K, bool swiglu,
                       void* out, int64_t ldo, int mode, hipStream_t st) {
  const int units = swiglu ? N / 2 : (N + 1) / 2;
  const dim3 grid((units + 7) / 8, ne), block(256);
  if (swiglu) hipLaunchKernelGGL((k_moe_gemv_q<8, X, W, 3>), grid, block, 0, st, e, x, ldx, sx, N, K, out, ldo);
  else if (mode == 0) hipLaunchKernelGGL((k_moe_gemv_q<8, X, W, 0>), grid, block, 0, st, e, x, ldx, sx, N, K, out, ldo);
  else if (mode == 1) hipLaunchKernelGGL((k_moe_gemv_q<8, X, W, 1>), grid, block, 0, st, e, x, ldx, sx, N, K, out, ldo);
  else hipLaunchKernelGGL((k_moe_gemv_q<8, X, W, 2>), grid, block, 0, st, e, x, ldx, sx, N, K, out, ldo);
}

// group-wise int4: one block per row, threads stride over the row's groups. Per group the scale is searched
// (round-to-nearest with clipping): s = amax / d for d in [7, 10], values clamped to [-8, 7], keeping the scale with
// the smallest squared error (d = 7 is plain absmax; larger d clips the extremes to resolve the bulk better).
__global__ void __launch_bounds__(256) k_quant_g4(const bf16_t* w, int K, int gs, int ncand, uint8_t* q, float* s) {
  const int n = blockIdx.x;
  const bf16_t* wr = w + (int64_t)n * K;
  uint8_t* qr = q + (int64_t)n * K / 2;
  const int ng = K / gs;
  for (int g = threadIdx.x; g < ng; g += blockDim.x) {
    const bf16_t* wg = wr + g * gs;
    float amax = 0.f;
    for (int i = 0; i < gs; i++) amax = fmaxf(amax, fabsf(bf2f(wg[i])));
    float best = amax / 7.f, berr = 3.4e38f;
    if (amax > 0.f)
      for (int c = 0; c < ncand; c++) {
        const float d = 7.f + 0.25f * c, sc = amax / d, inv = d / amax;
        float err = 0.f;
        for (int i = 0; i < gs; i++) {
          const float v = bf2f(wg[i]);
          const float qv = fminf(7.f, fmaxf(-8.f, rintf(v * inv)));
          const float e = v - qv * sc;
          err += e * e;
        }
        if (err < berr) { berr = err; best = sc; }
      }
    const float inv = best > 0.f ? 1.f / best : 0.f;
    s[(int64_t)n * ng + g] = best;
    for (int i = 0; i < gs; i += 2) {
      const int a = (int)fminf(7.f, fmaxf(-8.f, rintf(bf2f(wg[i]) * inv)));
      const int b = (int)fminf(7.f, fmaxf(-8.f, rintf(bf2f(wg[i + 1]) * inv)));
      qr[(g * gs + i) / 2] = (uint8_t)((a & 15) | ((b & 15) << 4));
    }
  }
}
__global__ void k_dequant_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out) {
  const int64_t total = (int64_t)N * K / 2;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t e = i * 2;
    const int n = (int)(e / K), k = (int)(e % K);
    const float sc = s[(int64_t)n * (K / gs) + k / gs];
    const int b = q[i];
    const int lo = (b << 28) >> 28, hi = (b << 24) >> 28;
    out[e] = f2bf(lo * sc);
    out[e + 1] = f2bf(hi * sc);
  }
}

__global__ void k_moe_combine2(const float* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k,
                               int N, float* out, int64_t ldo) {
  const int m = blockIdx.y;
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += gridDim.x * blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < k; j++) {
      const int64_t p = (int64_t)m * k + j;
      s += w[p] * (sel[p] ? b : a)[p * lds + n];
    }
    out[(int64_t)m * ldo + n] += s;
  }
}
// opt-in bf16 expert outputs (sched::lossy().moe_bf16): a = the GPU experts' rows in bf16, b = the CPU experts' rows
// in fp32 (sel = nullptr: all from a); two columns a thread, the same per-column sum order as k_moe_combine2
__global__ void k_moe_combine2_bf16(const bf16_t* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M,
                                    int k, int N, float* out, int64_t ldo) {
  const int m = blockIdx.y;
  for (int n = (blockIdx.x * blockDim.x + threadIdx.x) * 2; n < N; n += gridDim.x * blockDim.x * 2) {
    float s0 = 0.f, s1 = 0.f;
    for (int j = 0; j < k; j++) {
      const int64_t p = (int64_t)m * k + j;
      float v0, v1;
      if (sel && sel[p]) {
        v0 = b[p * lds + n];
        v1 = b[p * lds + n + 1];
      } else {
        const uint32_t u = *(const uint32_t*)(a + p * lds + n);
        v0 = __uint_as_float(u << 16);
        v1 = __uint_as_float(u & 0xffff0000u);
      }
      s0 += w[p] * v0;
      s1 += w[p] * v1;
    }
    out[(int64_t)m * ldo + n] += s0;
    out[(int64_t)m * ldo + n + 1] += s1;
  }
}
__global__ void k_gather_bf16(const bf16_t* src, int64_t lds, const int* idx, int n, int K, bf16_t* dst, int64_t ldd) {
  const int i = blockIdx.y;
  const bf16_t* s = src + (int64_t)idx[i] * lds;
  bf16_t* d = dst + (int64_t)i * ldd;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < K; c += gridDim.x * blockDim.x) d[c] = s[c];
}
__global__ void k_scatter_add_w(const float* y, int64_t ldy, const int* idx, const float* w, int n, int N, float* out, int64_t ldo) {
  const int i = blockIdx.y;
  const float f = w[i];
  const float* s = y + (int64_t)i * ldy;
  float* d = out + (int64_t)idx[i] * ldo;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N; c += gridDim.x * blockDim.x) d[c] += f * s[c];
}

// ---------------- Qwen4 hyper-connections ----------------
// block (m, s): 256 threads over H
__global__ void __launch_bounds__(256) k_hc_norm(const float* x, int S, int H, const float* w, float eps, bf16_t* nb, float* rs) {
  const int m = blockIdx.x, s = blockIdx.y;
  const float* r = x + ((int64_t)m * S + s) * H;
  __shared__ float red[8];
  float ss = 0.f;
  for (int h = threadIdx.x; h < H; h += 256) ss += r[h] * r[h];
  ss = block_sum<8>(ss, red);
  const float f = rsqrtf(ss / H + eps);
  if (threadIdx.x == 0) rs[(int64_t)m * S + s] = f;
  bf16_t* o = nb + ((int64_t)m * S + s) * H;
  for (int h = threadIdx.x; h < H; h += 256) o[h] = f2bf(r[h] * f * w[s * H + h]);
}
__global__ void k_hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj) {
  const int m = blockIdx.y;
  const float is = 1.f / S;
  const int n = inj ? R + S : R;  // the final mixer has no injection projection (d has only R columns)
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float v = d[(int64_t)m * ldd + i];
    if (i < R) a[(int64_t)m * R + i] = f2bf(silu(v * is));
    else if (inj) inj[(int64_t)m * S + i - R] = 2.f * sigm(v * is);
  }
}
__global__ void k_hc_mix(const float* x, const float* u, const float* rs, const float* w, int S, int H, float* mixed) {
  const int m = blockIdx.y;
  for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < H; h += gridDim.x * blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) {
      const int64_t i = ((int64_t)m * S + s) * H + h;
      acc += sigm(u[i]) * (x[i] * rs[(int64_t)m * S + s] * w[s * H + h]);
    }
    mixed[(int64_t)m * H + h] = acc / S;
  }
}
__global__ void k_hc_inject(float* x, const float* o, const float* inj, int S, int H) {
  const int m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S * H; i += gridDim.x * blockDim.x) {
    const int s = i / H, h = i % H;
    x[(int64_t)m * S * H + i] += o[(int64_t)m * H + h] * inj[(int64_t)m * S + s];
  }
}

// ---------------- Qwen4 PLE ----------------
// block (m, s)
__global__ void __launch_bounds__(256) k_ple_gate(PleA a) {
  const int m = blockIdx.x, s = blockIdx.y, H = a.H;
  const int64_t base = ((int64_t)m * a.S + s) * H;
  __shared__ float red[8];
  const float* kr = a.key + base;
  const float* xr = a.x + base;
  const float* vr = a.value + (int64_t)m * H;
  float sk = 0.f, sx = 0.f, sv = 0.f;
  for (int h = threadIdx.x; h < H; h += 256) {
    sk += kr[h] * kr[h];
    sx += xr[h] * xr[h];
  }
  sk = block_sum<8>(sk, red);
  sx = block_sum<8>(sx, red);
  const float fk = rsqrtf(sk / H + a.eps), fx = rsqrtf(sx / H + a.eps);
  float dot = 0.f;
  for (int h = threadIdx.x; h < H; h += 256) dot += (kr[h] * fk * a.wk[s * H + h]) * (xr[h] * fx * a.wq[s * H + h]);
  dot = block_sum<8>(dot, red) * rsqrtf((float)H);
  const float g = sqrtf(fmaxf(fabsf(dot), 1e-6f)) * (dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f));
  const float sg = sigm(g);
  for (int h = threadIdx.x; h < H; h += 256) {
    const float v = sg * vr[h];
    a.gv[base + h] = v;
    sv += v * v;
  }
  sv = block_sum<8>(sv, red);
  const float fv = rsqrtf(sv / H + a.eps);
  for (int h = threadIdx.x; h < H; h += 256) a.gvn[base + h] = a.gv[base + h] * fv * a.wc[s * H + h];
}
__global__ void k_ple_conv(PleA a) {
  const int m = blockIdx.y, C = a.S * a.H;
  const int j = m - a.r0[m];
  const int hist = 3 * a.dil;
  const float* stt = a.state + (int64_t)a.slot[m] * a.state_stride;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int tau = j - (3 - i) * a.dil;
      const float in = tau >= 0 ? a.gvn[(int64_t)(a.r0[m] + tau) * C + c] : stt[(int64_t)(hist + tau) * C + c];
      acc += a.conv_w[(int64_t)c * 4 + i] * in;
    }
    a.x[(int64_t)m * C + c] += a.gv[(int64_t)m * C + c] + silu(acc);
  }
}
__global__ void k_ple_state(PleA a, const int* seg_slot, const int* seg_r0, const int* seg_n) {
  const int g = blockIdx.y, C = a.S * a.H, hist = 3 * a.dil;
  float* stt = a.state + (int64_t)seg_slot[g] * a.state_stride;
  const int n = seg_n[g], r0 = seg_r0[g];
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x)
    for (int k = 0; k < hist; k++) {
      const int tau = n - hist + k;
      stt[(int64_t)k * C + c] = tau >= 0 ? a.gvn[(int64_t)(r0 + tau) * C + c] : stt[(int64_t)(hist + tau) * C + c];
    }
}

// ---------------- Qwen4 QSA indexer ----------------
// RMSNorm (1 + w) over D = 128 (4 per lane) + rotate-half RoPE on the first `rot` dims at position `pos`
__device__ __forceinline__ void qsa_norm_rope(float* x, const float* w, float eps, const float* inv_freq, int rot, int pos,
                                              int lane) {
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
  ss = wave_sum(ss);
  const float r = rsqrtf(ss / 128.f + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) x[i] = x[i] * r * w[lane * 4 + i];
  const int half = rot / 2, pl = half / 4;
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; i++) y[i] = __shfl(x[i], lane < pl ? lane + pl : lane - pl, 32);
  if (lane * 4 < rot) {
    const bool first = lane < pl;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int f = (first ? lane : lane - pl) * 4 + i;
      const float ang = (float)pos * inv_freq[f];
      const float c = cosf(ang), sn = sinf(ang);
      x[i] = first ? x[i] * c - y[i] * sn : x[i] * c + y[i] * sn;
    }
  }
}
__global__ void __launch_bounds__(256) k_qsa_group(QsaKeyA a) {
  const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gi >= a.ng) return;
  const int slot = a.g_slot[gi], g = a.g_idx[gi], start = a.g_start[gi], r0 = a.g_r0[gi];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = 0; t < 4; t++) {
    const int pos = 4 * g + t;
    if (pos >= start) {
      const bf16_t* k = a.qk + (int64_t)(r0 + pos - start) * a.ldqk + a.nh * a.D + lane * 4;
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i] += bf2f(k[i]);
    } else {
      const float* k = a.tail + (int64_t)slot * a.tail_stride + (pos & 3) * a.D + lane * 4;
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i] += k[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] *= 0.25f;
  qsa_norm_rope(acc, a.kw, a.eps, a.inv_freq, a.rot, 4 * g, lane);
  float* o = a.kc + (int64_t)slot * a.kc_stride + (int64_t)g * a.D + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; i++) o[i] = acc[i];
}
__global__ void __launch_bounds__(256) k_qsa_tail(QsaKeyA a) {
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (i >= a.nt) return;
  const bf16_t* k = a.qk + (int64_t)a.t_row[i] * a.ldqk + a.nh * a.D + lane * 4;
  float* o = a.tail + (int64_t)a.t_slot[i] * a.tail_stride + (a.t_pos[i] & 3) * a.D + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; j++) o[j] = bf2f(k[j]);
}
__global__ void __launch_bounds__(256) k_qsa_q(QsaSelA a) {
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= a.R * a.nh) return;
  const int r = wid / a.nh, h = wid % a.nh;
  const bf16_t* q = a.qk + (int64_t)a.row[r] * a.ldqk + h * a.D + lane * 4;
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; i++) x[i] = bf2f(q[i]);
  qsa_norm_rope(x, a.qw, a.eps, a.inv_freq, a.rot, a.pos[r], lane);
  float* o = a.qn + ((int64_t)r * a.nh + h) * a.D + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; i++) o[i] = x[i];
}
__global__ void __launch_bounds__(256) k_qsa_scores(QsaSelA a) {
  const int r = blockIdx.y, g = blockIdx.x * 256 + threadIdx.x;
  __shared__ float q[4][128];
  for (int i = threadIdx.x; i < a.nh * a.D; i += 256) q[i / a.D][i % a.D] = a.qn[(int64_t)r * a.nh * a.D + i];
  __syncthreads();
  if (g >= a.max_groups) return;
  const int ng = (a.pos[r] + 1) / 4;
  float s = -1.f;
  if (g < ng) {
    const float* k = a.kc + (int64_t)a.slot[r] * a.kc_stride + (int64_t)g * a.D;
    s = 0.f;
    for (int h = 0; h < a.nh; h++) {
      float d = 0.f;
      for (int i = 0; i < 128; i += 4) {
        const float4 kv = *(const float4*)(k + i);
        d += q[h][i] * kv.x + q[h][i + 1] * kv.y + q[h][i + 2] * kv.z + q[h][i + 3] * kv.w;
      }
      s += fmaxf(d, 0.f);
    }
    s *= rsqrtf((float)a.D);
  }
  a.scores[(int64_t)r * a.max_groups + g] = s;
}
// block per row: radix-select the budget-th largest score (scores >= 0: float bits are ordered), then compact in
// index order (ties at the threshold go to the lowest indices)
__global__ void __launch_bounds__(256) k_qsa_topk(QsaSelA a) {
  const int r = blockIdx.x, t = threadIdx.x;
  const int pos = a.pos[r], ng = (pos + 1) / 4;
  const float* sc = a.scores + (int64_t)r * a.max_groups;
  int* out = a.idx + (int64_t)r * a.idx_ld;
  __shared__ int hist[256];
  __shared__ int sh[4];
  __shared__ int scan[256];
  int k = min(a.budget_groups, ng);
  uint32_t prefix = 0, mask = 0;
  int need_eq = k;
  if (ng > a.budget_groups) {
    int remaining = k;
    for (int pass = 3; pass >= 0; pass--) {
      hist[t] = 0;
      __syncthreads();
      for (int g = t; g < ng; g += 256) {
        const uint32_t u = __float_as_uint(sc[g]);
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * pass)) & 255], 1);
      }
      __syncthreads();
      if (t == 0) {
        int acc = 0, b = 255;
        for (; b >= 0; b--) {
          if (acc + hist[b] >= remaining) break;
          acc += hist[b];
        }
        sh[0] = b;
        sh[1] = remaining - acc;
      }
      __syncthreads();
      prefix |= (uint32_t)sh[0] << (8 * pass);
      mask |= 255u << (8 * pass);
      remaining = sh[1];
      __syncthreads();
    }
    need_eq = remaining;  // entries equal to the threshold to take
  }
  const uint32_t T = prefix;
  const bool all = ng <= a.budget_groups;
  int base = 0, eq_seen = 0;
  for (int g0 = 0; g0 < ng; g0 += 256) {
    const int g = g0 + t;
    int sel = 0, eq = 0;
    if (g < ng) {
      const uint32_t u = __float_as_uint(sc[g]);
      if (all || u > T) sel = 1;
      else if (u == T) eq = 1;
    }
    // exclusive scan of eq in index order
    scan[t] = eq;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    const int eq_rank = scan[t] - eq + eq_seen;
    const int eq_tot = scan[255];
    __syncthreads();
    if (eq && eq_rank < need_eq) sel = 1;
    scan[t] = sel;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    if (sel) {
      const int p = base + scan[t] - 1;
#pragma unroll
      for (int i = 0; i < 4; i++) out[4 * p + i] = 4 * g + i;
    }
    base += scan[255];
    eq_seen += eq_tot;
    __syncthreads();
  }
  // the incomplete group's tokens
  const int tail0 = 4 * ng;
  if (t < pos + 1 - tail0) out[4 * base + t] = tail0 + t;
  if (t == 0) a.cnt[r] = 4 * base + (pos + 1 - tail0);
}

// ---------------- fused decode hyper-connection ----------------
template <int MT, DT W>
__global__ void __launch_bounds__(256) k_hc_down(HcFusedA a) {
  constexpr int ROWS = 2, E = WC<W>::E;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int SH = a.S * a.H;
  __shared__ float rsv[MT][4];
  // per (row, stream) RMS factors (every block; block 0 stores them)
  for (int p = wave; p < MT * a.S; p += 8) {
    const int m = p / a.S, s = p % a.S;
    float ss = 0.f;
    if (m < a.M) {
      const float* r = a.x + (int64_t)m * SH + (int64_t)s * a.H;
      for (int h = lane; h < a.H; h += 32) ss += r[h] * r[h];
    }
    ss = wave_sum(ss);
    const float f = rsqrtf(ss / a.H + a.eps);
    if (lane == 0) {
      rsv[m][s] = f;
      if (blockIdx.x == 0 && m < a.M) a.rs[(int64_t)m * a.S + s] = f;
    }
  }
  __syncthreads();
  const int unit = blockIdx.x;  // the 8 waves split K
  const int rows[ROWS] = {unit * ROWS, min(unit * ROWS + 1, a.Nd - 1)};
  const uint8_t* wb = (const uint8_t*)a.wd;
  const int64_t wrb = (int64_t)SH * dt_bits(W) / 8;
  const int nch = SH / E;
  float acc[MT][ROWS] = {};
  __shared__ float part[8][MT * ROWS];
  for (int c = wave * 32 + lane; c < nch; c += 256) {
    uint32_t wp[ROWS][E / 2];
#pragma unroll
    for (int r = 0; r < ROWS; r++) unpack16<W>(*(const uint4*)(wb + rows[r] * wrb + (int64_t)c * 16), wp[r]);
    const int k0 = c * E, s = k0 / a.H;
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m >= a.M) break;
      uint32_t xp[E / 2];
      const float* xr = a.x + (int64_t)m * SH + k0;
      const float f = rsv[m][s];
#pragma unroll
      for (int i = 0; i < E / 2; i++)
        xp[i] = (uint32_t)f2bf(xr[2 * i] * f * a.wn[k0 + 2 * i]) | ((uint32_t)f2bf(xr[2 * i + 1] * f * a.wn[k0 + 2 * i + 1]) << 16);
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        float v = acc[m][r];
#pragma unroll
        for (int i = 0; i < E / 2; i++)
          v = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, wp[r][i]), __builtin_bit_cast(v2bf, xp[i]), v, false);
        acc[m][r] = v;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float v = wave_sum(acc[m][r]);
      if (lane == 0) part[wave][m * ROWS + r] = v;
    }
  __syncthreads();
  if (wave == 0 && lane < MT * ROWS) {
    const int m = lane / ROWS, r = lane % ROWS;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) v += part[w][m * ROWS + r];
    if constexpr (W != DT::BF16) v *= a.swd[rows[r]];
    if (m < a.M && unit * ROWS + r < a.Nd) a.d[(int64_t)m * a.Nd + rows[r]] = v;
  }
}

// one wave per output element h: the S up rows (s H + h), K = R split over the lanes (R = 32 * E)
template <int MT, DT W>
__global__ void __launch_bounds__(256) k_hc_up_mix(HcFusedA a) {
  constexpr int E = WC<W>::E;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + wave;
  const float is = 1.f / a.S;
  if (blockIdx.x == 0 && a.inj && threadIdx.x < a.M * a.S) {
    const int m = threadIdx.x / a.S, s = threadIdx.x % a.S;
    a.inj[(int64_t)m * a.S + s] = 2.f * sigm(a.d[(int64_t)m * a.Nd + a.R + s] * is);
  }
  if (h >= a.H) return;
  // this lane's activation chunk per row: bf16(silu(d / S)) of elements [lane E, lane E + E)
  uint32_t xp[MT][E / 2];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int i = 0; i < E / 2; i++) {
      if (m < a.M) {
        const float* dr = a.d + (int64_t)m * a.Nd + lane * E + 2 * i;
        xp[m][i] = (uint32_t)f2bf(silu(dr[0] * is)) | ((uint32_t)f2bf(silu(dr[1] * is)) << 16);
      } else {
        xp[m][i] = 0;
      }
    }
  const uint8_t* wb = (const uint8_t*)a.wu;
  const int64_t wrb = (int64_t)a.R * dt_bits(W) / 8;
  float u[MT][4];
  for (int s = 0; s < a.S; s++) {
    const int row = s * a.H + h;
    uint32_t wp[E / 2];
    unpack16<W>(*(const uint4*)(wb + row * wrb + (int64_t)lane * 16), wp);
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < E / 2; i++)
        v = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, wp[i]), __builtin_bit_cast(v2bf, xp[m][i]), v, false);
      v = wave_sum(v);
      if constexpr (W != DT::BF16) v *= a.swu[row];
      u[m][s] = v;
    }
  }
  if (lane < MT && lane < a.M) {
    const int m = lane;
    float acc = 0.f;
    for (int s = 0; s < a.S; s++) {
      const int64_t i = ((int64_t)m * a.S + s) * a.H + h;
      acc += sigm(u[m][s]) * (a.x[i] * a.rs[(int64_t)m * a.S + s] * a.wn[s * a.H + h]);
    }
    a.mixed[(int64_t)m * a.H + h] = acc / a.S;
  }
}

template <int MT>
void hc_fused_launch(const HcFusedA& a, bool up, hipStream_t st) {
  const DT w = up ? a.wtu : a.wtd;
  if (!up) {
    const dim3 grid((a.Nd + 1) / 2);
    switch (w) {
      case DT::BF16: hipLaunchKernelGGL((k_hc_down<MT, DT::BF16>), grid, dim3(256), 0, st, a); break;
      case DT::I8: hipLaunchKernelGGL((k_hc_down<MT, DT::I8>), grid, dim3(256), 0, st, a); break;
      case DT::FP8: hipLaunchKernelGGL((k_hc_down<MT, DT::FP8>), grid, dim3(256), 0, st, a); break;
      default: hipLaunchKernelGGL((k_hc_down<MT, DT::I4>), grid, dim3(256), 0, st, a); break;
    }
  } else {
    const dim3 grid((a.H + 7) / 8);
    switch (w) {
      case DT::BF16: hipLaunchKernelGGL((k_hc_up_mix<MT, DT::BF16>), grid, dim3(256), 0, st, a); break;
      case DT::I8: hipLaunchKernelGGL((k_hc_up_mix<MT, DT::I8>), grid, dim3(256), 0, st, a); break;
      case DT::FP8: hipLaunchKernelGGL((k_hc_up_mix<MT, DT::FP8>), grid, dim3(256), 0, st, a); break;
      default: hipLaunchKernelGGL((k_hc_up_mix<MT, DT::I4>), grid, dim3(256), 0, st, a); break;
    }
  }
}
template <int MT>
void hc_fused_dispatch(const HcFusedA& a, bool up, hipStream_t st) { hc_fused_launch<MT>(a, up, st); }

// ---------------- sampling ----------------
__global__ void k_logit_pen(float* x, int64_t ldx, const int* row, const int* tok, const float* a, const float* b,
                            const float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float* p = x + (int64_t)row[i] * ldx + tok[i];
  const float v = *p;
  *p = (v > 0.f ? v * a[i] : v * b[i]) + c[i];
}
__device__ __forceinline__ uint32_t ord_key(float f) {  // monotonic float -> uint32
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// one block of 1024 per row: 4 x 8-bit radix select of the K-th largest key, then an ordered compaction
__global__ void __launch_bounds__(1024) k_topk_rows(const float* x, int64_t ldx, int V, int K, float* val, int* idx) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* xr = x + (int64_t)r * ldx;
  __shared__ int hist[256];
  __shared__ int sh[2];
  __shared__ int scan[1024];
  uint32_t prefix = 0, mask = 0;
  int remaining = K;
  for (int pass = 3; pass >= 0; pass--) {
    if (t < 256) hist[t] = 0;
    __syncthreads();
    for (int i = t; i < V; i += 1024) {
      const uint32_t u = ord_key(xr[i]);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * pass)) & 255], 1);
    }
    __syncthreads();
    if (t == 0) {
      int acc = 0, b = 255;
      for (; b > 0; b--) {
        if (acc + hist[b] >= remaining) break;
        acc += hist[b];
      }
      sh[0] = b;
      sh[1] = remaining - acc;
    }
    __syncthreads();
    prefix |= (uint32_t)sh[0] << (8 * pass);
    mask |= 255u << (8 * pass);
    remaining = sh[1];
    __syncthreads();
  }
  const uint32_t T = prefix;
  const int need_eq = remaining;
  int base = 0, eq_seen = 0;
  for (int i0 = 0; i0 < V; i0 += 1024) {
    const int i = i0 + t;
    int sel = 0, eq = 0;
    if (i < V) {
      const uint32_t u = ord_key(xr[i]);
      if (u > T) sel = 1;
      else if (u == T) eq = 1;
    }
    scan[t] = eq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    const int er = scan[t] - eq + eq_seen, et = scan[1023];
    __syncthreads();
    if (eq && er < need_eq) sel = 1;
    scan[t] = sel;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    if (sel) {
      const int p = base + scan[t] - 1;
      if (p < K) {
        val[(int64_t)r * K + p] = xr[i];
        idx[(int64_t)r * K + p] = i;
      }
    }
    base += scan[1023];
    eq_seen += et;
    __syncthreads();
    if (base >= K) break;
  }
}

// ---- multi-workgroup top-K. Same selection and order as k_topk_rows (the K largest keys, ties to the lower index,
// written in index order), so the outputs are identical. Per row, G workgroups of TK_CH elements:
//   k_tk_zero: clears the per-row histogram and counters (TkHead).
//   k_tk_hist: 12-bit key histogram; the last workgroup finds the bin b* that holds the K-th largest key.
//   k_tk_cand: per workgroup the count of keys above b*; keys in b* go to a candidate list; the last workgroup finds
//              the exact K-th key T and the tie cut I (index of the need-th key equal to T in index order) by 8-bit
//              radix passes over the candidates held in registers, then each workgroup's output offset.
//   k_tk_out:  ordered compaction of key > T or (key == T and index <= I).
// More than TK_CAP keys in b* (e.g. most of a row masked to one value) -> k_tk_out runs k_topk_rows' algorithm in one
// workgroup per row (tk_fallback, same code at the same 1024 threads), same result.
constexpr int TK_TH = 256, TK_PER = 16, TK_CH = TK_TH * TK_PER, TK_BITS = 12, TK_BINS = 1 << TK_BITS;
constexpr int TK_OTH = 1024, TK_OPER = TK_CH / TK_OTH;
constexpr int TK_CAP = 4096, TK_CPT = TK_CAP / TK_TH, TK_GMAX = 256;
struct TkHead {  // cleared by k_tk_zero
  int hist[TK_BINS];
  int tick1, tick2, ncand, ovf;
};
struct TkBody {
  int bstar, krem, T, itie;
  int above[TK_GMAX], off[TK_GMAX];
  uint32_t ckey[TK_CAP];
  int cidx[TK_CAP];
};

__device__ __forceinline__ int tk_wave_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}
template <int NT>
__device__ __forceinline__ int tk_block_sum(int v, int* red) {  // red >= NT / 32 ints
  v = tk_wave_sum(v);
  const int w = threadIdx.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  int s = 0;
#pragma unroll
  for (int i = 0; i < NT / 32; i++) s += red[i];
  return s;
}
template <int NT>
__device__ __forceinline__ int tk_block_scan(int v, int* red) {  // inclusive prefix over threadIdx.x
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up(v, o, 32);
    if (l >= o) v += a;
  }
  __syncthreads();
  if (l == 31) red[w] = v;
  __syncthreads();
  int pre = 0;
#pragma unroll
  for (int i = 0; i < NT / 32; i++) pre += i < w ? red[i] : 0;
  return v + pre;
}

// q-th largest (1-based) of the active register values v[0..TK_CPT) of the TK_TH threads, all of which share `prefix`
// above bit `low`: 8-bit radix passes from bit low - 1 down. Returns the value; *qo = q minus the count above it.
__device__ uint32_t tk_select(const uint32_t* v, uint32_t act, int q, uint32_t prefix, int low, int* h, int* red,
                              int* sh, int* qo) {
  const int t = threadIdx.x;
  uint32_t mask = low >= 32 ? 0u : ~0u << low;
  while (low > 0) {
    const int w = low >= 8 ? 8 : low, s = low - w;
    h[t] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TK_CPT; j++)
      if ((act >> j & 1) && (v[j] & mask) == prefix) atomicAdd(&h[(v[j] >> s) & ((1u << w) - 1)], 1);
    __syncthreads();
    const int c = h[TK_TH - 1 - t];  // thread 0: top bin
    const int incl = tk_block_scan<TK_TH>(c, red);
    if (incl - c < q && q <= incl) {
      sh[0] = TK_TH - 1 - t;
      sh[1] = q - (incl - c);
    }
    __syncthreads();
    prefix |= (uint32_t)sh[0] << s;
    mask |= ((1u << w) - 1) << s;
    q = sh[1];
    __syncthreads();
    low = s;
  }
  *qo = q;
  return prefix;
}

__global__ void __launch_bounds__(TK_TH) k_tk_zero(TkHead* hd) {
  int4* p = (int4*)(hd + blockIdx.x);
  for (int i = threadIdx.x; i < (int)(sizeof(TkHead) / 16); i += TK_TH) p[i] = int4{0, 0, 0, 0};
}

__global__ void __launch_bounds__(TK_TH) k_tk_hist(const float* x, int64_t ldx, int V, int K, TkHead* hd, TkBody* bd) {
  __shared__ int h[TK_BINS];
  __shared__ int red[TK_TH / 32];
  __shared__ int last;
  const int r = blockIdx.y, g = blockIdx.x, t = threadIdx.x;
  TkHead& s = hd[r];
  const float* xr = x + (int64_t)r * ldx;
  for (int b = t; b < TK_BINS; b += TK_TH) h[b] = 0;
  __syncthreads();
  const int i0 = g * TK_CH + t * TK_PER;
#pragma unroll
  for (int e = 0; e < TK_PER; e++)
    if (i0 + e < V) atomicAdd(&h[ord_key(xr[i0 + e]) >> (32 - TK_BITS)], 1);
  __syncthreads();
  for (int b = t; b < TK_BINS; b += TK_TH)
    if (h[b]) atomicAdd(&s.hist[b], h[b]);
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(&s.tick1, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  // thread t holds the bins [B0, B0 + BPT), B0 = (TK_TH - 1 - t) * BPT: thread 0 the top ones
  constexpr int BPT = TK_BINS / TK_TH;
  const int B0 = (TK_TH - 1 - t) * BPT;
  int c[BPT], sum = 0;
#pragma unroll
  for (int j = 0; j < BPT; j++) {
    c[j] = __hip_atomic_load(&s.hist[B0 + j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    sum += c[j];
  }
  const int incl = tk_block_scan<TK_TH>(sum, red);  // keys in bins >= B0
  int acc = incl - sum;                              // keys above this thread's bins
  if (acc < K && K <= incl) {
    int b = BPT - 1;
    for (; b > 0; b--) {
      if (acc + c[b] >= K) break;
      acc += c[b];
    }
    bd[r].bstar = B0 + b;
    bd[r].krem = K - acc;
  }
}

__global__ void __launch_bounds__(TK_TH) k_tk_cand(const float* x, int64_t ldx, int V, TkHead* hd, TkBody* bd) {
  __shared__ int red[TK_TH / 32];
  __shared__ int h[TK_TH];
  __shared__ int sh[2];
  __shared__ int last;
  const int r = blockIdx.y, g = blockIdx.x, t = threadIdx.x, lane = t & 31;
  const int G = gridDim.x;
  TkHead& s = hd[r];
  TkBody& b = bd[r];
  const float* xr = x + (int64_t)r * ldx;
  const uint32_t bs = (uint32_t)b.bstar;
  const int i0 = g * TK_CH + t * TK_PER;
  int above = 0;
#pragma unroll
  for (int e = 0; e < TK_PER; e++) {
    const int i = i0 + e;
    const uint32_t u = i < V ? ord_key(xr[i]) : 0u;
    const uint32_t d = u >> (32 - TK_BITS);
    const bool in = i < V && d == bs;
    above += i < V && d > bs;
    const uint64_t m = __ballot(in);
    if (m) {
      const int lead = __ffsll((unsigned long long)m) - 1;
      int base = 0;
      if (lane == lead) base = atomicAdd(&s.ncand, __popcll(m));
      base = __shfl(base, lead, 32);
      if (in) {
        const int p = base + __popcll(m & ((1ull << lane) - 1));
        if (p < TK_CAP) {
          b.ckey[p] = u;
          b.cidx[p] = i;
        }
      }
    }
  }
  above = tk_block_sum<TK_TH>(above, red);
  if (t == 0) b.above[g] = above;
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(&s.tick2, 1) == G - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int n = __hip_atomic_load(&s.ncand, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  if (n > TK_CAP) {
    if (t == 0) s.ovf = 1;
    return;
  }
  uint32_t ck[TK_CPT], ci[TK_CPT], act = 0;
#pragma unroll
  for (int j = 0; j < TK_CPT; j++) {
    const int p = t + j * TK_TH;
    ck[j] = p < n ? b.ckey[p] : 0u;
    ci[j] = p < n ? ~(uint32_t)b.cidx[p] : 0u;  // complemented: the largest ~index is the lowest index
    act |= (uint32_t)(p < n) << j;
  }
  int need, q1;
  const uint32_t T = tk_select(ck, act, b.krem, bs << (32 - TK_BITS), 32 - TK_BITS, h, red, sh, &need);
  uint32_t eq = 0;
#pragma unroll
  for (int j = 0; j < TK_CPT; j++) eq |= (uint32_t)((act >> j & 1) && ck[j] == T) << j;
  const int nb = 32 - __clz(max(V - 1, 1));  // index bits
  const int I = (int)~tk_select(ci, eq, need, nb >= 32 ? 0u : ~0u << nb, nb, h, red, sh, &q1);
  for (int i = t; i < G; i += TK_TH) h[i] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < TK_CPT; j++)
    if ((act >> j & 1) && (ck[j] > T || (ck[j] == T && (int)~ci[j] <= I))) atomicAdd(&h[(int)~ci[j] / TK_CH], 1);
  __syncthreads();
  const int v = t < G ? b.above[t] + h[t] : 0;  // G <= TK_GMAX == TK_TH
  const int incl = tk_block_scan<TK_TH>(v, red);
  if (t < G) b.off[t] = incl - v;
  if (t == 0) {
    b.T = (int)T;
    b.itie = I;
  }
}

// k_topk_rows' radix select and ordered compaction (one workgroup of TK_OTH threads per row)
__device__ void tk_fallback(const float* xr, int V, int K, float* val, int* idx) {
  __shared__ int hist[256];
  __shared__ int sh[2];
  __shared__ int scan[TK_OTH];
  const int t = threadIdx.x;
  uint32_t prefix = 0, mask = 0;
  int remaining = K;
  for (int pass = 3; pass >= 0; pass--) {
    if (t < 256) hist[t] = 0;
    __syncthreads();
    for (int i = t; i < V; i += TK_OTH) {
      const uint32_t u = ord_key(xr[i]);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * pass)) & 255], 1);
    }
    __syncthreads();
    if (t == 0) {
      int acc = 0, b = 255;
      for (; b > 0; b--) {
        if (acc + hist[b] >= remaining) break;
        acc += hist[b];
      }
      sh[0] = b;
      sh[1] = remaining - acc;
    }
    __syncthreads();
    prefix |= (uint32_t)sh[0] << (8 * pass);
    mask |= 255u << (8 * pass);
    remaining = sh[1];
    __syncthreads();
  }
  const uint32_t T = prefix;
  const int need_eq = remaining;
  int base = 0, eq_seen = 0;
  for (int i0 = 0; i0 < V; i0 += TK_OTH) {
    const int i = i0 + t;
    int sel = 0, eq = 0;
    if (i < V) {
      const uint32_t u = ord_key(xr[i]);
      if (u > T) sel = 1;
      else if (u == T) eq = 1;
    }
    scan[t] = eq;
    __syncthreads();
    for (int o = 1; o < TK_OTH; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    const int er = scan[t] - eq + eq_seen, et = scan[TK_OTH - 1];
    __syncthreads();
    if (eq && er < need_eq) sel = 1;
    scan[t] = sel;
    __syncthreads();
    for (int o = 1; o < TK_OTH; o <<= 1) {
      const int v = t >= o ? scan[t - o] : 0;
      __syncthreads();
      scan[t] += v;
      __syncthreads();
    }
    if (sel) {
      const int p = base + scan[t] - 1;
      if (p < K) {
        val[p] = xr[i];
        idx[p] = i;
      }
    }
    base += scan[TK_OTH - 1];
    eq_seen += et;
    __syncthreads();
    if (base >= K) break;
  }
}

__global__ void __launch_bounds__(TK_OTH) k_tk_out(const float* x, int64_t ldx, int V, int K, const TkHead* hd,
                                                   const TkBody* bd, float* val, int* idx) {
  __shared__ int red[TK_OTH / 32];
  const int r = blockIdx.y, g = blockIdx.x, t = threadIdx.x;
  const float* xr = x + (int64_t)r * ldx;
  float* vr = val + (int64_t)r * K;
  int* ir = idx + (int64_t)r * K;
  if (hd[r].ovf) {
    if (g == 0) tk_fallback(xr, V, K, vr, ir);
    return;
  }
  const TkBody& b = bd[r];
  const uint32_t T = (uint32_t)b.T;
  const int I = b.itie;
  const int i0 = g * TK_CH + t * TK_OPER;
  float v[TK_OPER];
  uint32_t sel = 0;
  int c = 0;
#pragma unroll
  for (int e = 0; e < TK_OPER; e++) {
    const int i = i0 + e;
    v[e] = i < V ? xr[i] : 0.f;
    const uint32_t u = ord_key(v[e]);
    if (i < V && (u > T || (u == T && i <= I))) {
      sel |= 1u << e;
      c++;
    }
  }
  int p = b.off[g] + tk_block_scan<TK_OTH>(c, red) - c;
#pragma unroll
  for (int e = 0; e < TK_OPER; e++)
    if (sel >> e & 1) {
      if (p < K) {
        vr[p] = v[e];
        ir[p] = i0 + e;
      }
      p++;
    }
}
}  // namespace

bool gemv_supported(DT xt, DT wt, int M, int K) {
  if (M < 1 || M > 8) return false;
  if (xt == DT::I8) return wt == DT::I8 && K % 16 == 0;
  if (xt == DT::FP8) return wt == DT::FP8 && K % 16 == 0;
  if (xt == DT::F16) return wt == DT::F16 && K % 8 == 0;
  if (xt != DT::BF16) return false;
  switch (wt) {
    case DT::BF16: return K % 8 == 0;
    case DT::I8: case DT::FP8: return K % 16 == 0;
    case DT::I4: return K % 32 == 0;
    default: return false;
  }
}

void gemv(const GemvA& a, hipStream_t st) {
  if (!gemv_supported(a.xt, a.wt, a.M, a.K)) {
    fprintf(stderr, "gemv: unsupported xt %d wt %d M %d K %d\n", (int)a.xt, (int)a.wt, a.M, a.K);
    abort();
  }
  int mode = a.swiglu ? 3 : (a.mode == OutMode::StoreBF16 ? 0 : a.mode == OutMode::StoreF32 ? 1 : 2);
  if (!a.swiglu && a.mode != OutMode::StoreBF16 && a.mode != OutMode::StoreF32 && a.mode != OutMode::AddF32) {
    fprintf(stderr, "gemv: unsupported out mode\n");
    abort();
  }
  if (a.M == 1) gemv_mt<1>(a, mode, st);
  else if (a.M == 2) gemv_mt<2>(a, mode, st);
  else if (a.M <= 4) gemv_mt<4>(a, mode, st);
  else gemv_mt<8>(a, mode, st);
}

size_t attn_decode_scratch(int items, int heads, int ns) {
  // + 8 rows: the in-kernel merge reads its splits 8 rows at a time at constant offsets, up to 7 rows past the last
  // head's partials (those rows are skipped, never used)
  return ((size_t)items * heads * ns + 8) * (AD + 2) * sizeof(float);
}

void kv_gather(const KvPages& kv, int slot, int len, bf16_t* k, bf16_t* v, hipStream_t st) {
  if (len <= 0) return;
  hipLaunchKernelGGL(k_kv_gather, dim3((len + KV_PAGE - 1) / KV_PAGE, kv.kv_heads), dim3(256), 0, st, kv, slot, len, k, v);
}

void scatter_i32(int* dst, const int* idx, const int* val, int n, hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_scatter_i32, dim3((n + 255) / 256), dim3(256), 0, st, dst, idx, val, n);
}

void attn_decode(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st) {
  const int G = a.heads / a.kv_heads;
  if (p.w) {
    attn_decode_w(a, p, st);
    if (!a.sync) hipLaunchKernelGGL(k_attn_dec_comb, dim3(a.items, a.heads), dim3(256), 0, st, a, p.ns);  // else merged in-kernel
    return;
  }
  const int ns = p.ns;
  if (ns < 1 || ns > 64) { fprintf(stderr, "attn_decode: %d splits\n", ns); abort(); }
  const dim3 grid(a.items, a.kv_heads, ns);
  switch (G) {
    case 1: hipLaunchKernelGGL(k_attn_dec<1>, grid, dim3(256), 0, st, a, ns); break;
    case 2: hipLaunchKernelGGL(k_attn_dec<2>, grid, dim3(256), 0, st, a, ns); break;
    case 4: hipLaunchKernelGGL(k_attn_dec<4>, grid, dim3(256), 0, st, a, ns); break;
    case 6: hipLaunchKernelGGL(k_attn_dec<6>, grid, dim3(256), 0, st, a, ns); break;
    case 8: hipLaunchKernelGGL(k_attn_dec<8>, grid, dim3(256), 0, st, a, ns); break;
    default: fprintf(stderr, "attn_decode: unsupported group %d\n", G); abort();
  }
  hipLaunchKernelGGL(k_attn_dec_comb, dim3(a.items, a.heads), dim3(256), 0, st, a, ns);
}

void qkv_cache(const QKVCacheA& a, hipStream_t st) {
  if (a.D != 256 || a.rot % 16 || a.rot > 256) { fprintf(stderr, "qkv_cache: D %d rot %d\n", a.D, a.rot); abort(); }
  const int waves = a.M * (a.heads + 2 * a.kv_heads);
  hipLaunchKernelGGL(k_qkv_cache, dim3((waves + 7) / 8), dim3(256), 0, st, a);
}

size_t gdn_decode_scratch(int M, int nk, int nv, int dk, int dv) {
  // + o [M][nv * dv] and ss [M][nv][dv / 32] of the split state update
  return ((size_t)M * (2 * nk * dk + nv * dv + nk + 2 * nv + nv * dv + nv * (dv / 32))) * sizeof(float);
}

void gdn_decode(const GdnDecA& a, int path, hipStream_t st) {
  if (a.dk != 128 || a.dv != 128) { fprintf(stderr, "gdn_decode: dk %d dv %d\n", a.dk, a.dv); abort(); }
  if (path && !a.sync) { fprintf(stderr, "gdn_decode: path %d needs sync counters\n", path); abort(); }
  if (path && (a.nv % a.nk || a.nk > a.nv)) { fprintf(stderr, "gdn_decode: nk %d nv %d\n", a.nk, a.nv); abort(); }
  if (path) {  // fused, BV 32 / 64 / 128
    if (path == 1) hipLaunchKernelGGL((k_gdn_dec_f<128, 32>), dim3(a.M, a.nv, 4), dim3(128), 0, st, a);
    else if (path == 2) hipLaunchKernelGGL((k_gdn_dec_f<128, 64>), dim3(a.M, a.nv, 2), dim3(256), 0, st, a);
    else hipLaunchKernelGGL((k_gdn_dec_f<128, 128>), dim3(a.M, a.nv, 1), dim3(512), 0, st, a);
    return;
  }
  hipLaunchKernelGGL(k_gdn_prep, dim3(a.M, a.nk + a.nv), dim3(128), 0, st, a);
  hipLaunchKernelGGL(k_gdn_scan<128>, dim3(a.M, a.nv), dim3(512), 0, st, a);
}

void moe_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w, hipStream_t st) {
  if (E > 512 || k > 16) { fprintf(stderr, "moe_route: E %d k %d\n", E, k); abort(); }
  hipLaunchKernelGGL(k_moe_route, dim3((M + 7) / 8), dim3(256), 0, st, logits, M, E, k, renorm, idx, w);
}

void bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y, int max_wg, hipStream_t st) {
  const int64_t n = (int64_t)M * N * rep;
  hipLaunchKernelGGL(k_bf16_rows_to_f32, dim3((unsigned)std::min<int64_t>((n + 255) / 256, max_wg)), dim3(256), 0, st, x,
                     M, N, rep, y);
}
void moe_combine(const float* src, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo, hipStream_t st) {
  hipLaunchKernelGGL(k_moe_combine, dim3((N + 255) / 256, M), dim3(256), 0, st, src, lds, w, M, k, N, out, ldo);
}
void add_sigmoid_scaled(const float* src, int64_t lds, const float* g, int64_t ldg, int M, int N, float* out, int64_t ldo,
                        hipStream_t st) {
  hipLaunchKernelGGL(k_add_sig, dim3((N + 255) / 256, M), dim3(256), 0, st, src, lds, g, ldg, M, N, out, ldo);
}

bool moe_gemv_supported(DT xt, DT wt, int K) {
  switch (xt) {
    case DT::BF16: return (wt == DT::BF16 && K % 8 == 0) || ((wt == DT::I8 || wt == DT::FP8) && K % 16 == 0) || (wt == DT::I4 && K % 32 == 0);
    case DT::I8: case DT::FP8: return (wt == xt && K % 16 == 0) || (wt == DT::I4 && K % 32 == 0);
    case DT::I4: return wt == DT::I4 && K % 32 == 0;
    default: return false;
  }
}
void moe_gemv(const MoeEntry* e, int ne, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu, void* out, int64_t ldo,
              OutMode mode, hipStream_t st, int gs, DT xt, const float* sx) {
  if (gs && (wt != DT::I4 || gs != 64 || xt != DT::BF16)) { fprintf(stderr, "moe_gemv: group scales need int4 g64, bf16 x\n"); abort(); }
  if (!moe_gemv_supported(xt, wt, K) || (dt_quantized(xt) && !sx)) {
    fprintf(stderr, "moe_gemv: unsupported x %d w %d K %d\n", (int)xt, (int)wt, K);
    abort();
  }
  if (ne <= 0) return;
  const int md = mode == OutMode::StoreBF16 ? 0 : mode == OutMode::StoreF32 ? 1 : 2;
  if (xt != DT::BF16) {
    if (xt == DT::I8 && wt == DT::I8) launch_moe_gemv_q<DT::I8, DT::I8>(e, ne, x, ldx, sx, N, K, swiglu, out, ldo, md, st);
    else if (xt == DT::I8) launch_moe_gemv_q<DT::I8, DT::I4>(e, ne, x, ldx, sx, N, K, swiglu, out, ldo, md, st);
    else if (xt == DT::FP8 && wt == DT::FP8) launch_moe_gemv_q<DT::FP8, DT::FP8>(e, ne, x, ldx, sx, N, K, swiglu, out, ldo, md, st);
    else if (xt == DT::FP8) launch_moe_gemv_q<DT::FP8, DT::I4>(e, ne, x, ldx, sx, N, K, swiglu, out, ldo, md, st);
    else launch_moe_gemv_q<DT::I4, DT::I4>(e, ne, x, ldx, sx, N, K, swiglu, out, ldo, md, st);
    return;
  }
  const bf16_t* xb = (const bf16_t*)x;
  switch (wt) {
    case DT::BF16: launch_moe_gemv<DT::BF16>(e, ne, xb, ldx, N, K, swiglu, out, ldo, md, st); break;
    case DT::I8: launch_moe_gemv<DT::I8>(e, ne, xb, ldx, N, K, swiglu, out, ldo, md, st); break;
    case DT::FP8: launch_moe_gemv<DT::FP8>(e, ne, xb, ldx, N, K, swiglu, out, ldo, md, st); break;
    case DT::I4:
      if (gs == 64) launch_moe_gemv<DT::I4, 64>(e, ne, xb, ldx, N, K, swiglu, out, ldo, md, st);
      else launch_moe_gemv<DT::I4>(e, ne, xb, ldx, N, K, swiglu, out, ldo, md, st);
      break;
    default: fprintf(stderr, "moe_gemv: weight type\n"); abort();
  }
}
void quant_rows_g4(const bf16_t* w, int N, int K, int gs, uint8_t* q, float* s, hipStream_t st, bool search) {
  hipLaunchKernelGGL(k_quant_g4, dim3(N), dim3(64), 0, st, w, K, gs, search ? 13 : 1, q, s);
}
void dequant_rows_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out, int max_wg, hipStream_t st) {
  const int64_t total = (int64_t)N * K / 2;
  hipLaunchKernelGGL(k_dequant_g4, dim3((unsigned)std::min<int64_t>((total + 255) / 256, max_wg)), dim3(256), 0, st, q, s,
                     N, K, gs, out);
}
void moe_combine2(const float* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_moe_combine2, dim3((N + 255) / 256, M), dim3(256), 0, st, a, b, sel, lds, w, M, k, N, out, ldo);
}
void moe_combine2(const bf16_t* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st) {
  if (M <= 0) return;
  if (N % 2 || lds % 2) { fprintf(stderr, "moe_combine2: bf16 rows need even N / stride\n"); abort(); }
  // (few rows: smaller workgroups, so one row still spreads over 16 of them; every shape gives the same bits)
  const int th = M < 32 ? 64 : 256;
  hipLaunchKernelGGL(k_moe_combine2_bf16, dim3((N + 2 * th - 1) / (2 * th), M), dim3(th), 0, st, a, b, sel, lds, w, M, k, N,
                     out, ldo);
}
void gather_bf16(const bf16_t* src, int64_t lds, const int* idx, int n, int K, bf16_t* dst, int64_t ldd, hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_gather_bf16, dim3((K + 255) / 256, n), dim3(256), 0, st, src, lds, idx, n, K, dst, ldd);
}
void scatter_add_w(const float* y, int64_t ldy, const int* idx, const float* w, int n, int N, float* out, int64_t ldo,
                   hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_scatter_add_w, dim3((N + 255) / 256, n), dim3(256), 0, st, y, ldy, idx, w, n, N, out, ldo);
}


void hc_norm(const float* x, int M, int S, int H, const float* w, float eps, bf16_t* nb, float* rs, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_norm, dim3(M, S), dim3(256), 0, st, x, S, H, w, eps, nb, rs);
}
void hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_act, dim3((R + S + 255) / 256, M), dim3(256), 0, st, d, ldd, M, R, S, a, inj);
}
void hc_mix(const float* x, const float* u, const float* rs, const float* w, int M, int S, int H, float* mixed, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_mix, dim3((H + 255) / 256, M), dim3(256), 0, st, x, u, rs, w, S, H, mixed);
}
void hc_inject(float* x, const float* o, const float* inj, int M, int S, int H, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_hc_inject, dim3((S * H + 255) / 256, M), dim3(256), 0, st, x, o, inj, S, H);
}
void ple_gate(const PleA& a, hipStream_t st) {
  if (a.M <= 0) return;
  hipLaunchKernelGGL(k_ple_gate, dim3(a.M, a.S), dim3(256), 0, st, a);
}
void ple_conv(const PleA& a, hipStream_t st) {
  if (a.M <= 0) return;
  hipLaunchKernelGGL(k_ple_conv, dim3((a.S * a.H + 255) / 256, a.M), dim3(256), 0, st, a);
}
void ple_state(const PleA& a, const int* seg_slot, const int* seg_r0, const int* seg_n, int nseg, hipStream_t st) {
  if (nseg <= 0) return;
  hipLaunchKernelGGL(k_ple_state, dim3((a.S * a.H + 255) / 256, nseg), dim3(256), 0, st, a, seg_slot, seg_r0, seg_n);
}

void qsa_keys(const QsaKeyA& a, hipStream_t st) {
  if (a.D != 128 || a.rot % 8) { fprintf(stderr, "qsa: D %d rot %d\n", a.D, a.rot); abort(); }
  if (a.ng) hipLaunchKernelGGL(k_qsa_group, dim3((a.ng + 7) / 8), dim3(256), 0, st, a);
  if (a.nt) hipLaunchKernelGGL(k_qsa_tail, dim3((a.nt + 7) / 8), dim3(256), 0, st, a);
}
void qsa_select(const QsaSelA& a, hipStream_t st) {
  if (a.R <= 0) return;
  if (a.D != 128 || a.nh > 4) { fprintf(stderr, "qsa: D %d heads %d\n", a.D, a.nh); abort(); }
  hipLaunchKernelGGL(k_qsa_q, dim3((a.R * a.nh + 7) / 8), dim3(256), 0, st, a);
  hipLaunchKernelGGL(k_qsa_scores, dim3((a.max_groups + 255) / 256, a.R), dim3(256), 0, st, a);
  hipLaunchKernelGGL(k_qsa_topk, dim3(a.R), dim3(256), 0, st, a);
}

bool hc_fused_supported(DT wtd, DT wtu, int M, int S, int H, int R) {
  auto ok = [](DT w) { return w == DT::BF16 || w == DT::I8 || w == DT::FP8 || w == DT::I4; };
  auto E = [](DT w) { return w == DT::BF16 ? 8 : (w == DT::I4 ? 32 : 16); };
  return M >= 1 && M <= 8 && S <= 4 && ok(wtd) && ok(wtu) && H % E(wtd) == 0 && R == 32 * E(wtu);
}
static void hc_fused(const HcFusedA& a, bool up, hipStream_t st) {
  if (a.M == 1) hc_fused_dispatch<1>(a, up, st);
  else if (a.M == 2) hc_fused_dispatch<2>(a, up, st);
  else if (a.M <= 4) hc_fused_dispatch<4>(a, up, st);
  else hc_fused_dispatch<8>(a, up, st);
}
void hc_down(const HcFusedA& a, hipStream_t st) { hc_fused(a, false, st); }
void hc_up_mix(const HcFusedA& a, hipStream_t st) { hc_fused(a, true, st); }

void logit_penalties(float* x, int64_t ldx, const int* row, const int* tok, const float* a, const float* b, const float* c,
                     int n, hipStream_t st) {
  if (n <= 0) return;
  hipLaunchKernelGGL(k_logit_pen, dim3((n + 255) / 256), dim3(256), 0, st, x, ldx, row, tok, a, b, c, n);
}
size_t topk_scratch_bytes(int R, int V) {
  return (V + TK_CH - 1) / TK_CH <= TK_GMAX ? (size_t)R * (sizeof(TkHead) + sizeof(TkBody)) : 0;
}
void topk_rows(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, void* scratch, hipStream_t st) {
  if (R <= 0) return;
  if (K < 1 || K > 1024 || K > V) { fprintf(stderr, "topk_rows: K %d\n", K); abort(); }
  const int G = (V + TK_CH - 1) / TK_CH;
  if (!scratch || G > TK_GMAX) {
    hipLaunchKernelGGL(k_topk_rows, dim3(R), dim3(1024), 0, st, x, ldx, V, K, val, idx);
    return;
  }
  TkHead* hd = (TkHead*)scratch;
  TkBody* bd = (TkBody*)(hd + R);
  hipLaunchKernelGGL(k_tk_zero, dim3(R), dim3(TK_TH), 0, st, hd);
  hipLaunchKernelGGL(k_tk_hist, dim3(G, R), dim3(TK_TH), 0, st, x, ldx, V, K, hd, bd);
  hipLaunchKernelGGL(k_tk_cand, dim3(G, R), dim3(TK_TH), 0, st, x, ldx, V, hd, bd);
  hipLaunchKernelGGL(k_tk_out, dim3(G, R), dim3(TK_OTH), 0, st, x, ldx, V, K, hd, bd, val, idx);
}
void topk_rows_ref(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, hipStream_t st) {
  if (R <= 0) return;
  hipLaunchKernelGGL(k_topk_rows, dim3(R), dim3(1024), 0, st, x, ldx, V, K, val, idx);
}

}  // namespace kern
