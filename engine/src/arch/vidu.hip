// Vidu S3 helpers (models/vidu_dit.cpp): the grouped W8A8 GEMM of the official INT8 checkpoints, the bf16 norm /
// modulation / gated-residual chain, per-head RMSNorm with the per-axis split-half RoPE and the low-precision segment
// rotation, and the SwiGLU, each with the rounding of the official PyTorch / Triton code (built without fast-math and
// without FP contraction, see CMakeLists.txt).
#include <hip/hip_runtime.h>
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace vidu {
namespace {

__device__ __forceinline__ float rbf(float v) { return bf2f(f2bf(v)); }

// ---------------- RMSNorm (no weight or fp32 weight) of bf16 rows, times a bf16 modulation ----------------
// y = bf16(bf16(x * rsqrt(mean(x^2) + eps) [* w]) * mod)   (mod null: y = bf16(x * rs [* w]))
// wbf16 (Pro RMSNorm): the weight multiplies the bf16 normalised value, bf16(bf16(x * rs) * w)
__global__ void __launch_bounds__(256) k_norm_mod(const bf16_t* __restrict__ x, int64_t ldx, int K, const float* __restrict__ w,
                                                  const bf16_t* __restrict__ mod, float eps, bf16_t* __restrict__ y, int64_t ldy,
                                                  bool wbf16) {
  __shared__ float red[8];
  const bf16_t* xr = x + (int64_t)blockIdx.x * ldx;
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) {
    const float v = bf2f(xr[k]);
    ss += v * v;
  }
  ss = block_sum<8>(ss, red);
  const float rs = rsqrtf(ss / (float)K + eps);
  bf16_t* yr = y + (int64_t)blockIdx.x * ldy;
  for (int k = threadIdx.x; k < K; k += 256) {
    float v = bf2f(xr[k]) * rs;
    if (w && wbf16) v = rbf(v);
    if (w) v *= w[k];
    v = rbf(v);
    if (mod) v = v * bf2f(mod[k]);
    yr[k] = f2bf(v);
  }
}

// x = bf16(x + bf16(bf16(y * rsqrt(mean(y^2) + eps)) * g))
__global__ void __launch_bounds__(256) k_resid_gate(bf16_t* __restrict__ x, int64_t ldx, const bf16_t* __restrict__ y, int64_t ldy,
                                                    int K, const bf16_t* __restrict__ g, float eps) {
  __shared__ float red[8];
  const bf16_t* yr = y + (int64_t)blockIdx.x * ldy;
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) {
    const float v = bf2f(yr[k]);
    ss += v * v;
  }
  ss = block_sum<8>(ss, red);
  const float rs = rsqrtf(ss / (float)K + eps);
  bf16_t* xr = x + (int64_t)blockIdx.x * ldx;
  for (int k = threadIdx.x; k < K; k += 256) {
    const float t = rbf(rbf(bf2f(yr[k]) * rs) * bf2f(g[k]));
    xr[k] = f2bf(bf2f(xr[k]) + t);
  }
}

// ---------------- per-row, per-group int8 activations (Triton quantize_groups) ----------------
// s = max(amax, 1e-6) * (1 / 127), q = clamp(rint(x / s), -127, 127); one block per row, one wave per group
__global__ void __launch_bounds__(256) k_quant_g(const bf16_t* __restrict__ x, int64_t ldx, int G, int KG, int8_t* __restrict__ q,
                                                 int64_t ldq, float* __restrict__ s) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const bf16_t* xr = x + (int64_t)blockIdx.x * ldx;
  int8_t* qr = q + (int64_t)blockIdx.x * ldq;
  for (int g = wv; g < KG; g += 8) {
    float am = 0.f;
    for (int j = lane; j < G; j += 32) {
      const float v = fabsf(bf2f(xr[g * G + j]));
      am = (v > am || v != v) ? v : am;
    }
    am = wave_max(am);
    const float sc = fmaxf(am, 1e-6f) * (1.0f / 127.0f);
    for (int j = lane; j < G; j += 32) {
      float v = rintf(__fdiv_rn(bf2f(xr[g * G + j]), sc));
      v = fminf(fmaxf(v, -127.f), 127.f);
      qr[g * G + j] = (int8_t)(int)v;
    }
    if (lane == 0) s[(int64_t)blockIdx.x * KG + g] = sc;
  }
}

// ---------------- grouped W8A8 GEMM ----------------
// out[m, n] = bf16(acc), acc = fma(float(dot_g(xq[m], wq[n])), sx[m, g] * sw[g, n], acc) over the groups g in order
// (Triton grouped_matmul: one int32 dot per group of G columns). 128 features x 128 tokens per workgroup, 8 waves of
// 64 x 32; K steps of 64 bytes staged global -> registers -> LDS. C^T = W X^T: the WMMA A operand is a weight row,
// so every lane owns one token and 8 consecutive features.
constexpr int TN = 128, TM = 128, KT = 64, LDP = 80;

__device__ __forceinline__ void mma_i8(v8i& c, const uint4& a, const uint4& b) {
  const v2i a0 = {(int)a.x, (int)a.y}, a1 = {(int)a.z, (int)a.w};
  const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
}

__global__ void __launch_bounds__(256) k_gemm_i8g(const int8_t* __restrict__ x, int64_t ldx, const float* __restrict__ sx,
                                                  const int8_t* __restrict__ w, int64_t ldw, const float* __restrict__ swt, int M,
                                                  int N, int K, int G, bf16_t* __restrict__ out, int64_t ldo) {
  __shared__ __attribute__((aligned(16))) uint8_t lw[TN * LDP];
  __shared__ __attribute__((aligned(16))) uint8_t lx[TM * LDP];
  const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
  const int n0 = blockIdx.x * TN, m0 = blockIdx.y * TM;
  const int wn = (wv & 1) * 64, wm = (wv >> 1) * 32;
  const int KG = K / G, spg = G / KT, nk = K / KT;
  const int lr = tid >> 2, lc = (tid & 3) * 16;
  const int8_t* pw0 = w + (int64_t)min(n0 + lr, N - 1) * ldw + lc;
  const int8_t* pw1 = w + (int64_t)min(n0 + lr + 64, N - 1) * ldw + lc;
  const int8_t* px0 = x + (int64_t)min(m0 + lr, M - 1) * ldx + lc;
  const int8_t* px1 = x + (int64_t)min(m0 + lr + 64, M - 1) * ldx + lc;
  uint4 rw0, rw1, rx0, rx1;
  rw0 = *(const uint4*)pw0; rw1 = *(const uint4*)pw1;
  rx0 = *(const uint4*)px0; rx1 = *(const uint4*)px1;
  v8i ci[4][2];
  v8f cf[4][2];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) { ci[i][j][e] = 0; cf[i][j][e] = 0.f; }
  const int r = lane & 15, half = (lane >> 4) * 16;
  for (int kt = 0; kt < nk; kt++) {
    __syncthreads();
    *(uint4*)(lw + lr * LDP + lc) = rw0;
    *(uint4*)(lw + (lr + 64) * LDP + lc) = rw1;
    *(uint4*)(lx + lr * LDP + lc) = rx0;
    *(uint4*)(lx + (lr + 64) * LDP + lc) = rx1;
    __syncthreads();
    if (kt + 1 < nk) {
      const int64_t o = (int64_t)(kt + 1) * KT;
      rw0 = *(const uint4*)(pw0 + o); rw1 = *(const uint4*)(pw1 + o);
      rx0 = *(const uint4*)(px0 + o); rx1 = *(const uint4*)(px1 + o);
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 32) {
      uint4 a[4], b[2];
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = *(const uint4*)(lw + (wn + i * 16 + r) * LDP + kk + half);
#pragma unroll
      for (int j = 0; j < 2; j++) b[j] = *(const uint4*)(lx + (wm + j * 16 + r) * LDP + kk + half);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) mma_i8(ci[i][j], a[i], b[j]);
    }
    if ((kt + 1) % spg == 0) {
      const int g = kt / spg;
      float sa[2];
#pragma unroll
      for (int j = 0; j < 2; j++) sa[j] = sx[(int64_t)min(m0 + wm + j * 16 + r, M - 1) * KG + g];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int nb = min(n0 + wn + i * 16 + (lane >> 4) * 8, N - 8);
        const float4 s0 = *(const float4*)(swt + (int64_t)g * N + nb), s1 = *(const float4*)(swt + (int64_t)g * N + nb + 4);
        const float s8[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            cf[i][j][e] = fmaf((float)ci[i][j][e], sa[j] * s8[e], cf[i][j][e]);
            ci[i][j][e] = 0;
          }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int t = m0 + wm + j * 16 + r, nb = n0 + wn + i * 16 + (lane >> 4) * 8;
      if (t >= M || nb >= N) continue;
      uint4 v;
      v.x = pack_bf2(cf[i][j][0], cf[i][j][1]);
      v.y = pack_bf2(cf[i][j][2], cf[i][j][3]);
      v.z = pack_bf2(cf[i][j][4], cf[i][j][5]);
      v.w = pack_bf2(cf[i][j][6], cf[i][j][7]);
      *(uint4*)(out + (int64_t)t * ldo + nb) = v;
    }
}

// grouped int8 weights -> bf16 rows: y[n, k] = bf16(float(q[n, k]) * sw[k / G, n])
__global__ void k_dequant_i8g(const int8_t* __restrict__ w, int64_t ldw, const float* __restrict__ swt, int N, int K, int G,
                              bf16_t* __restrict__ y, int64_t ldy) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (int64_t)N * K) return;
  const int n = (int)(i / K), k = (int)(i % K);
  y[(int64_t)n * ldy + k] = f2bf((float)w[(int64_t)n * ldw + k] * swt[(int64_t)(k / G) * N + n]);
}

// [N][KG] -> [KG][N]
__global__ void k_transpose_f32(const float* __restrict__ a, int R, int C, float* __restrict__ b) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (int64_t)R * C) return;
  const int rr = (int)(i / C), cc = (int)(i % C);
  b[(int64_t)cc * R + rr] = a[i];
}

// h = bf16(silu(float(gate)) * float(up)); rows [gate (F) | up (F)]
__global__ void k_swiglu(const bf16_t* __restrict__ gu, int64_t ld, int F, bf16_t* __restrict__ h, int64_t ldh) {
  const bf16_t* r = gu + (int64_t)blockIdx.y * ld;
  bf16_t* o = h + (int64_t)blockIdx.y * ldh;
  for (int f = blockIdx.x * 256 + threadIdx.x; f < F; f += gridDim.x * 256) {
    const float g = bf2f(r[f]), u = bf2f(r[F + f]);
    o[f] = f2bf(g / (1.f + expf(-g)) * u);
  }
}

// ---------------- per-head RMSNorm + RoPE (+ segment rotation, + additive embedding) ----------------
// one wave per (token, head), 4 channels per lane; partners exchanged through LDS
__global__ void __launch_bounds__(256) k_head_rope(HeadRope a) {
  __shared__ float buf[8][128];
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int64_t item = (int64_t)blockIdx.x * 8 + wv;
  if (item >= (int64_t)a.M * a.H) return;
  const int t = (int)(item / a.H), h = (int)(item % a.H);
  const int D = a.D;  // 128
  float* sb = buf[wv];
  const bf16_t* xr = a.x + (int64_t)t * a.ts + (int64_t)h * a.hs;
  float v[4];
#pragma unroll
  for (int e = 0; e < 4; e++) v[e] = bf2f(xr[lane * 4 + e]);
  if (a.nw) {
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) ss += v[e] * v[e];
    ss = wave_sum(ss);
    const float rs = rsqrtf(ss / (float)D + a.eps);
#pragma unroll
    for (int e = 0; e < 4; e++)
      v[e] = a.f32norm ? v[e] * rs * a.nw[lane * 4 + e]
                       : a.wbf16 ? rbf(rbf(v[e] * rs) * a.nw[lane * 4 + e]) : rbf(v[e] * rs * a.nw[lane * 4 + e]);
  }
  if (a.raw) {
    bf16_t* rr = a.raw + (int64_t)t * a.rts + (int64_t)h * a.rhs;
#pragma unroll
    for (int e = 0; e < 4; e++) rr[lane * 4 + e] = f2bf(v[e]);
  }
  if (a.cos) {
    const float* cr = a.cos + (int64_t)t * a.tab_ts;
    const float* sr = a.sin + (int64_t)t * a.tab_ts;
#pragma unroll
    for (int e = 0; e < 4; e++) sb[lane * 4 + e] = v[e];
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int c = lane * 4 + e;
      int start, width;
      if (a.axes == 3) {
        const int w0 = D / 4, w1 = 3 * D / 8;
        if (c < w0) { start = 0; width = w0; }
        else if (c < w0 + w1) { start = w0; width = w1; }
        else { start = w0 + w1; width = w1; }
      } else {
        start = 0; width = a.rw;
      }
      if (c >= start + width) continue;  // past the rotary width
      const int local = c - start, hw = width / 2;
      const bool first = local < hw;
      const float other = sb[first ? c + hw : c - hw];
      const int col = start / 2 + local % hw;
      const float cs = cr[col], sn = sr[col];
      const float so = first ? -other : other;
      v[e] = a.fused ? rbf(fmaf(v[e], cs, __fmul_rn(so, sn))) : rbf(__fadd_rn(__fmul_rn(v[e], cs), __fmul_rn(so, sn)));
    }
    __builtin_amdgcn_wave_barrier();
  }
  if (a.scos) {  // full-width split-half rotation by one bf16 row, each product and the sum rounded to bf16
#pragma unroll
    for (int e = 0; e < 4; e++) sb[lane * 4 + e] = v[e];
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int c = lane * 4 + e, hw = D / 2;
      const bool first = c < hw;
      const float other = sb[first ? c + hw : c - hw];
      const float cs = bf2f(a.scos[c % hw]), sn = bf2f(a.ssin[c % hw]);
      const float so = first ? -other : other;
      v[e] = rbf(rbf(v[e] * cs) + rbf(so * sn));
    }
    __builtin_amdgcn_wave_barrier();
  }
  if (a.add) {
    const bf16_t* ar = a.add + (int64_t)t * a.add_ts;
#pragma unroll
    for (int e = 0; e < 4; e++) v[e] = rbf(v[e] + bf2f(ar[lane * 4 + e]));
  }
  bf16_t* yr = a.y + (int64_t)t * a.yts + (int64_t)h * a.yhs;
#pragma unroll
  for (int e = 0; e < 4; e++) yr[lane * 4 + e] = f2bf(v[e]);
}

// ---------------- Refiner (dense_refiner.py) ----------------
// refiner_affine: y = bf16(x * rsqrt(mean(x^2) + eps) * mod[row]) (+ residual: y = bf16(res + y)); mod fp32, row 1 from
// token `first1` on (row 0 before)
__global__ void __launch_bounds__(256) k_ref_affine(const bf16_t* __restrict__ x, int64_t ldx, int K, const float* __restrict__ mod,
                                                    int64_t mod_ts, int first1, const bf16_t* __restrict__ res, int64_t ldr,
                                                    bf16_t* __restrict__ y, int64_t ldy) {
  __shared__ float red[8];
  const int64_t t = blockIdx.x;
  const bf16_t* xr = x + t * ldx;
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) {
    const float v = bf2f(xr[k]);
    ss += v * v;
  }
  ss = block_sum<8>(ss, red);
  const float rs = rsqrtf(ss / (float)K + 1e-6f);
  const float* m = mod + (t >= first1 ? mod_ts : 0);
  bf16_t* yr = y + t * ldy;
  const bf16_t* rr = res ? res + t * ldr : nullptr;
  for (int k = threadIdx.x; k < K; k += 256) {
    float d = rbf(bf2f(xr[k]) * rs * m[k]);
    if (rr) d = bf2f(rr[k]) + d;
    yr[k] = f2bf(d);
  }
}

// fp32 convolution, channels last: x [T][H][W][Cin] -> y [T][H][W][Cout], kernel kt x 3 x 3, zero padding (kt / 2, 1, 1),
// as an implicit GEMM over K = kt * 9 * Cin (taps then input channels); wk [K][Cout]. 64 x 64 tiles, 4 x 4 per thread.
__global__ void __launch_bounds__(256) k_conv_f32(const float* __restrict__ x, int T, int H, int W, int Cin,
                                                  const float* __restrict__ wk, const float* __restrict__ bias, int Cout, int kt,
                                                  float* __restrict__ y) {
  __shared__ float As[16][68], Bs[16][68];
  const int tid = threadIdx.x;
  const int64_t P = (int64_t)T * H * W;
  const int64_t m0 = (int64_t)blockIdx.y * 64;
  const int n0 = blockIdx.x * 64;
  const int K = kt * 9 * Cin, pt = kt / 2;
  // A loader: position m0 + (tid >> 2), channels (tid & 3) * 4 .. + 3 of the chunk
  const int64_t pa = m0 + (tid >> 2);
  int at = 0, ay = 0, ax = 0;
  if (pa < P) {
    at = (int)(pa / ((int64_t)H * W));
    const int r = (int)(pa % ((int64_t)H * W));
    ay = r / W;
    ax = r % W;
  }
  const int bk = tid >> 4, bn = (tid & 15) * 4;
  const int tm = tid >> 4, tn = tid & 15;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += 16) {
    {
      const int k = k0 + (tid & 3) * 4, tap = k / Cin, ci = k % Cin;
      const int ti = at + tap / 9 - pt, yi = ay + (tap / 3) % 3 - 1, xi = ax + tap % 3 - 1;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (pa < P && ti >= 0 && ti < T && yi >= 0 && yi < H && xi >= 0 && xi < W)
        v = *(const float4*)(x + (((int64_t)ti * H + yi) * W + xi) * Cin + ci);
      const int c = (tid & 3) * 4, r = tid >> 2;
      As[c][r] = v.x; As[c + 1][r] = v.y; As[c + 2][r] = v.z; As[c + 3][r] = v.w;
    }
    {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      const int n = n0 + bn;
      const float* src = wk + (int64_t)(k0 + bk) * Cout + n;
      if (n + 3 < Cout) v = *(const float4*)src;
      else {
        if (n < Cout) v.x = src[0];
        if (n + 1 < Cout) v.y = src[1];
        if (n + 2 < Cout) v.z = src[2];
      }
      *(float4*)&Bs[bk][bn] = v;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      const float4 a = *(const float4*)&As[kk][tm * 4];
      const float4 b = *(const float4*)&Bs[kk][tn * 4];
      const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int64_t p = m0 + tm * 4 + i;
    if (p >= P) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + tn * 4 + j;
      if (n < Cout) y[p * Cout + n] = acc[i][j] + (bias ? bias[n] : 0.f);
    }
  }
}

// PyTorch conv weight [Cout][Cin][kt][3][3] -> [(dt, dy, dx, ci)][Cout]
__global__ void k_conv_wt(const float* __restrict__ w, int Cout, int Cin, int kt, float* __restrict__ wk) {
  const int64_t n = (int64_t)Cout * Cin * kt * 9;
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int co = (int)(i % Cout);
  const int64_t k = i / Cout;
  const int ci = (int)(k % Cin), tap = (int)(k / Cin);
  wk[i] = w[((int64_t)co * Cin + ci) * kt * 9 + tap];
}

// GroupNorm statistics over [P][C] (G groups of C / G channels): one block per group, fp64 sums -> mean, rstd
__global__ void __launch_bounds__(1024) k_gn_stats(const float* __restrict__ x, int64_t P, int C, int G, float eps,
                                                   float* __restrict__ stats) {
  __shared__ double red[2][32];
  const int g = blockIdx.x, cg = C / G;
  double s = 0, q = 0;
  for (int64_t i = threadIdx.x; i < P * cg; i += 1024) {
    const float v = x[(i / cg) * C + (int64_t)g * cg + i % cg];
    s += v;
    q += (double)v * v;
  }
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor(s, o);
    q += __shfl_xor(q, o);
  }
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (!l) { red[0][w] = s; red[1][w] = q; }
  __syncthreads();
  if (threadIdx.x < 32) {
    s = red[0][threadIdx.x];
    q = red[1][threadIdx.x];
    for (int o = 16; o; o >>= 1) {
      s += __shfl_xor(s, o);
      q += __shfl_xor(q, o);
    }
    if (!threadIdx.x) {
      const double n = (double)P * cg, mean = s / n, var = fmax(q / n - mean * mean, 0.0);
      stats[2 * g] = (float)mean;
      stats[2 * g + 1] = rsqrtf((float)var + eps);
    }
  }
}

// y = x * a + b' with a = rstd * w, b' = bias - mean * a (PyTorch's fused form); + res; silu
__global__ void k_gn_apply(const float* __restrict__ x, int64_t n, int C, int G, const float* __restrict__ stats,
                           const float* __restrict__ w, const float* __restrict__ b, const float* __restrict__ res, bool silu,
                           float* __restrict__ y) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int c = (int)(i % C), g = c / (C / G);
  const float a = stats[2 * g + 1] * w[c], bb = b[c] - stats[2 * g] * a;
  float v = x[i] * a + bb;
  if (res) v = res[i] + v;
  if (silu) v = v / (1.f + expf(-v));
  y[i] = v;
}

// [F][H][W][4C] -> [F][2H][2W][C]: out(c, 2y + i, 2x + j) = in(4c + 2i + j, y, x)
__global__ void k_pixel_shuffle2(const float* __restrict__ x, int F, int H, int W, int C, float* __restrict__ y) {
  const int64_t n = (int64_t)F * 4 * H * W * C;
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int c = (int)(i % C);
  int64_t r = i / C;
  const int ox = (int)(r % (2 * W));
  r /= 2 * W;
  const int oy = (int)(r % (2 * H));
  const int64_t f = r / (2 * H);
  y[i] = x[(((f * H) + oy / 2) * W + ox / 2) * int64_t(4) * C + 4 * c + 2 * (oy & 1) + (ox & 1)];
}

// y [F][2H][2W][C] += bilinear 2x (align_corners false) of x [F][H][W][C]
__global__ void k_bilinear2_add(const float* __restrict__ x, int F, int H, int W, int C, float* __restrict__ y) {
  const int64_t n = (int64_t)F * 4 * H * W * C;
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int c = (int)(i % C);
  int64_t r = i / C;
  const int ox = (int)(r % (2 * W));
  r /= 2 * W;
  const int oy = (int)(r % (2 * H));
  const int64_t f = r / (2 * H);
  const float sy = fmaxf(0.5f * ((float)oy + 0.5f) - 0.5f, 0.f), sx = fmaxf(0.5f * ((float)ox + 0.5f) - 0.5f, 0.f);
  const int y0 = (int)sy, x0 = (int)sx;
  const int y1 = y0 + (y0 < H - 1), x1 = x0 + (x0 < W - 1);
  const float ly = sy - (float)y0, lx = sx - (float)x0, hy = 1.f - ly, hx = 1.f - lx;
  const float* b = x + f * H * W * C + c;
  const float v00 = b[((int64_t)y0 * W + x0) * C], v01 = b[((int64_t)y0 * W + x1) * C];
  const float v10 = b[((int64_t)y1 * W + x0) * C], v11 = b[((int64_t)y1 * W + x1) * C];
  y[i] = y[i] + (hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11));
}

// rows copy: dst[t][h][d] = src[t * sts + h * shs + d]
__global__ void k_copy_heads(const bf16_t* __restrict__ s, int64_t sts, int64_t shs, int H, int D, bf16_t* __restrict__ d, int64_t dts,
                             int64_t dhs, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int dd = (int)(i % D);
  const int64_t th = i / D;
  const int h = (int)(th % H);
  const int64_t t = th / H;
  d[t * dts + (int64_t)h * dhs + dd] = s[t * sts + (int64_t)h * shs + dd];
}

// x += v * dt (fp32 product and sum, as video + velocity * (s - t)); bf16_upd: the product rounded to bf16 first
// (an Avatar velocity is bf16, so its product with the Python scalar is a bf16 tensor)
__global__ void k_euler(float* __restrict__ x, const float* __restrict__ v, int64_t n, float dt, bool bf16_upd) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  float u = v[i] * dt;
  if (bf16_upd) u = rbf(u);
  x[i] = x[i] + u;
}

// x = float(bf16(x))
__global__ void k_round_bf16(float* __restrict__ x, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) x[i] = rbf(x[i]);
}

// ---------------- W4A8 (Pro): row-wise int8 activations with inverse smoothing (Triton quantize_rows) ----------------
// v = x * inv_smooth (fp32), s = max(amax, 1e-8) * (1 / 127), q = clamp(rint(v / s), -127, 127) over the padded row
// (columns >= K are 0). gather: row r reads token tok[r]; per-expert smoothing: inv + ex[r] * Kp.
__global__ void __launch_bounds__(256) k_quant_smooth(const bf16_t* __restrict__ x, int64_t ldx, const int* __restrict__ tok,
                                                      const int* __restrict__ ex, const float* __restrict__ inv, int K, int Kp,
                                                      int8_t* __restrict__ q, float* __restrict__ s) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  const bf16_t* xr = x + (int64_t)(tok ? tok[r] : r) * ldx;
  const float* iv = inv + (ex ? (int64_t)ex[r] * Kp : 0);
  float am = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) am = fmaxf(am, fabsf(bf2f(xr[k]) * iv[k]));
  am = block_max<8>(am, red);
  const float sc = fmaxf(am, 1.0e-8f) * (1.0f / 127.0f);
  int8_t* qr = q + (int64_t)r * Kp;
  for (int k = threadIdx.x; k < Kp; k += 256) {
    float v = 0.f;
    if (k < K) {
      v = rintf(__fdiv_rn(bf2f(xr[k]) * iv[k], sc));
      v = fminf(fmaxf(v, -127.f), 127.f);
    }
    qr[k] = (int8_t)(int)v;
  }
  if (threadIdx.x == 0) s[r] = sc;
}

// 4 sign-magnitude nibbles (low nibbles of the 4 bytes of n4) times their group scale g -> 4 int8 (|value| <= 7 g)
__device__ __forceinline__ uint32_t expand4(uint32_t n4, uint32_t g) {
  const uint32_t mag = n4 & 0x07070707u, sgn = (n4 >> 3) & 0x01010101u;
  const uint32_t v = mag * g;                              // per byte <= 126 for g <= 18: no carries
  const uint32_t neg = (0x80808080u - v) ^ 0x80808080u;    // per-byte two's complement negation, borrow-free
  const uint32_t m = sgn * 0xFFu;
  return (neg & m) | (v & ~m);
}

// out[m, n] = bf16((float(sum_k q[m, k] w[n, k]) * rs[m]) * cs[n]), int32 over the whole padded K (Triton
// packed_matmul / grouped_matmul). Weights: [N][Kp / 2] bytes, byte j of a K128 block holds columns j (low nibble)
// and j + 64 (high), sign-magnitude, times the uint8 group scale of each 16 columns ([N][Kp / 16]). 128 features x
// 128 rows per workgroup as k_gemm_i8g, 128 K per step: the weight tile is expanded to int8 on its way to LDS.
// Grouped: tile blockIdx.y = {expert, first row, end row}; the expert's weights at w + e * wst (and gs, cs).
constexpr int WLDP = 144;
__global__ void __launch_bounds__(256) k_gemm_w4a8(const int8_t* __restrict__ q, const float* __restrict__ rs, int M,
                                                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ gs,
                                                   const float* __restrict__ cs, int64_t wst, int64_t gst, int64_t cst, int N, int Kp,
                                                   const int4* __restrict__ tiles, bf16_t* __restrict__ out, int64_t ldo) {
  __shared__ __attribute__((aligned(16))) uint8_t lw[TN * WLDP];
  __shared__ __attribute__((aligned(16))) uint8_t lx[TM * WLDP];
  const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
  int r0 = blockIdx.y * TM, r1 = min(M, r0 + TM);
  int64_t e = 0;
  if (tiles) {
    const int4 tl = tiles[blockIdx.y];
    e = tl.x; r0 = tl.y; r1 = tl.z;
  }
  w += e * wst; gs += e * gst; cs += e * cst;
  const int n0 = blockIdx.x * TN;
  const int wn = (wv & 1) * 64, wm = (wv >> 1) * 32;
  const int nk = Kp / 128;
  // loaders: weights row (tid >> 1), packed bytes (tid & 1) * 32 .. + 32; activations row (tid >> 1), 64 bytes
  const int lr = tid >> 1, hh = tid & 1;
  const uint8_t* pw = w + (int64_t)min(n0 + lr, N - 1) * (Kp / 2) + hh * 32;
  const uint8_t* pg = gs + (int64_t)min(n0 + lr, N - 1) * (Kp / 16);
  const int8_t* px = q + (int64_t)min(r0 + lr, r1 - 1) * Kp + hh * 64;
  uint4 rw0 = *(const uint4*)pw, rw1 = *(const uint4*)(pw + 16);
  uint2 rg = *(const uint2*)pg;
  uint4 rx[4];
#pragma unroll
  for (int i = 0; i < 4; i++) rx[i] = *(const uint4*)(px + i * 16);
  v8i ci[4][2];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int t = 0; t < 8; t++) ci[i][j][t] = 0;
  const int r = lane & 15, half = (lane >> 4) * 16;
  for (int kt = 0; kt < nk; kt++) {
    __syncthreads();
    {
      // group scales of this K128 block: low nibbles of bytes hh*32 .. +15 -> group 2 hh, +16 .. +31 -> 2 hh + 1;
      // high nibbles 4 + 2 hh, 5 + 2 hh
      const uint32_t g8lo = hh ? rg.x >> 16 : rg.x, g8hi = hh ? rg.y >> 16 : rg.y;
      const uint32_t gl0 = g8lo & 255u, gl1 = (g8lo >> 8) & 255u, gh0 = g8hi & 255u, gh1 = (g8hi >> 8) & 255u;
      uint4 lo0, lo1, hi0, hi1;
      lo0.x = expand4(rw0.x, gl0); lo0.y = expand4(rw0.y, gl0); lo0.z = expand4(rw0.z, gl0); lo0.w = expand4(rw0.w, gl0);
      lo1.x = expand4(rw1.x, gl1); lo1.y = expand4(rw1.y, gl1); lo1.z = expand4(rw1.z, gl1); lo1.w = expand4(rw1.w, gl1);
      hi0.x = expand4(rw0.x >> 4, gh0); hi0.y = expand4(rw0.y >> 4, gh0); hi0.z = expand4(rw0.z >> 4, gh0); hi0.w = expand4(rw0.w >> 4, gh0);
      hi1.x = expand4(rw1.x >> 4, gh1); hi1.y = expand4(rw1.y >> 4, gh1); hi1.z = expand4(rw1.z >> 4, gh1); hi1.w = expand4(rw1.w >> 4, gh1);
      uint8_t* dw = lw + lr * WLDP + hh * 32;
      *(uint4*)dw = lo0; *(uint4*)(dw + 16) = lo1; *(uint4*)(dw + 64) = hi0; *(uint4*)(dw + 80) = hi1;
      uint8_t* dx = lx + lr * WLDP + hh * 64;
#pragma unroll
      for (int i = 0; i < 4; i++) *(uint4*)(dx + i * 16) = rx[i];
    }
    __syncthreads();
    if (kt + 1 < nk) {
      rw0 = *(const uint4*)(pw + (int64_t)(kt + 1) * 64); rw1 = *(const uint4*)(pw + (int64_t)(kt + 1) * 64 + 16);
      rg = *(const uint2*)(pg + (int64_t)(kt + 1) * 8);
#pragma unroll
      for (int i = 0; i < 4; i++) rx[i] = *(const uint4*)(px + (int64_t)(kt + 1) * 128 + i * 16);
    }
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      uint4 a[4], b[2];
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = *(const uint4*)(lw + (wn + i * 16 + r) * WLDP + kk + half);
#pragma unroll
      for (int j = 0; j < 2; j++) b[j] = *(const uint4*)(lx + (wm + j * 16 + r) * WLDP + kk + half);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) mma_i8(ci[i][j], a[i], b[j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int t = r0 + wm + j * 16 + r, nb = n0 + wn + i * 16 + (lane >> 4) * 8;
      if (t >= r1 || nb >= N) continue;
      const float sr = rs[t];
      const float4 c0 = *(const float4*)(cs + nb), c1 = *(const float4*)(cs + nb + 4);
      const float c8[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = __fmul_rn(__fmul_rn((float)ci[i][j][k], sr), c8[k]);
      uint4 v;
      v.x = pack_bf2(o[0], o[1]); v.y = pack_bf2(o[2], o[3]); v.z = pack_bf2(o[4], o[5]); v.w = pack_bf2(o[6], o[7]);
      *(uint4*)(out + (int64_t)t * ldo + nb) = v;
    }
}

// y = bf16(gelu(float(x))), exact (erf) GELU of torch.nn.functional.gelu
__global__ void k_gelu(const bf16_t* __restrict__ x, int64_t ldx, int N, bf16_t* __restrict__ y, int64_t ldy) {
  const bf16_t* xr = x + (int64_t)blockIdx.y * ldx;
  bf16_t* yr = y + (int64_t)blockIdx.y * ldy;
  for (int n = blockIdx.x * 256 + threadIdx.x; n < N; n += gridDim.x * 256) {
    const float v = bf2f(xr[n]);
    yr[n] = f2bf(v * 0.5f * (1.0f + erff(v * 0.70710678118654752f)));
  }
}

// Router: scores = sigmoid(logits); the top k of scores + bias (ties: lower expert); weights = the chosen scores over
// their sum. One wave per token, E <= 256.
__global__ void __launch_bounds__(256) k_route(const float* __restrict__ logits, const float* __restrict__ bias, int M, int E,
                                               int k, float* __restrict__ wts, int* __restrict__ idx) {
  const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (t >= M) return;
  float sc[8], key[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int ex = lane + 32 * i;
    if (ex < E) {
      const float l = logits[(int64_t)t * E + ex];
      sc[i] = 1.0f / (1.0f + expf(-l));
      key[i] = sc[i] + bias[ex];
    } else {
      sc[i] = 0.f;
      key[i] = -INFINITY;
    }
  }
  float chosen[16];
  int cidx[16];
  for (int s = 0; s < k; s++) {
    float bk = -INFINITY;
    int be = 1 << 30;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int ex = lane + 32 * i;
      if (key[i] > bk || (key[i] == bk && ex < be)) { bk = key[i]; be = ex; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ok = __shfl_xor(bk, o, 32);
      const int oe = __shfl_xor(be, o, 32);
      if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
    }
    float sv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++)
      if (lane + 32 * i == be) { sv = sc[i]; key[i] = -INFINITY; }
    sv = __shfl(sv, be & 31, 32);
    chosen[s] = sv;
    cidx[s] = be;
  }
  if (lane == 0) {
    float sum = 0.f;
    for (int s = 0; s < k; s++) sum += chosen[s];
    for (int s = 0; s < k; s++) {
      wts[(int64_t)t * k + s] = chosen[s] / sum;
      idx[(int64_t)t * k + s] = cidx[s];
    }
  }
}

// out[t, n] = bf16(sum over the slots s in order: fma(float(v[rev[t, s], n]), w[t, s], acc))
__global__ void k_moe_combine(const bf16_t* __restrict__ v, const int* __restrict__ rev, const float* __restrict__ wts, int k,
                              int N, bf16_t* __restrict__ out, int64_t ldo) {
  const int t = blockIdx.y;
  for (int n = blockIdx.x * 256 + threadIdx.x; n < N; n += gridDim.x * 256) {
    float acc = 0.f;
    for (int s = 0; s < k; s++) acc = fmaf(bf2f(v[(int64_t)rev[(int64_t)t * k + s] * N + n]), wts[(int64_t)t * k + s], acc);
    out[(int64_t)t * ldo + n] = f2bf(acc);
  }
}

}  // namespace

void quant_smooth(const bf16_t* x, int64_t ldx, int M, const int* tok, const int* ex, const float* inv, int K, int Kp, int8_t* q,
                  float* s, hipStream_t st) {
  if (M > 0) k_quant_smooth<<<M, 256, 0, st>>>(x, ldx, tok, ex, inv, K, Kp, q, s);
}
void gemm_w4a8(const int8_t* q, const float* rs, int M, const uint8_t* w, const uint8_t* gs, const float* cs, int64_t wst, int64_t gst,
               int64_t cst, int N, int Kp, const int4* tiles, int ntiles, bf16_t* out, int64_t ldo, hipStream_t st) {
  if (M <= 0 || (tiles && ntiles <= 0)) return;
  if (Kp % 128 || N % 8 || ldo % 8) {
    fprintf(stderr, "vidu::gemm_w4a8: unsupported shape M %d N %d Kp %d\n", M, N, Kp);
    abort();
  }
  const int ny = tiles ? ntiles : (M + TM - 1) / TM;
  k_gemm_w4a8<<<dim3((N + TN - 1) / TN, ny), 256, 0, st>>>(q, rs, M, w, gs, cs, wst, gst, cst, N, Kp, tiles, out, ldo);
}
void gelu(const bf16_t* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M > 0) k_gelu<<<dim3((N + 255) / 256 < 16 ? (N + 255) / 256 : 16, M), 256, 0, st>>>(x, ldx, N, y, ldy);
}
void route(const float* logits, const float* bias, int M, int E, int k, float* wts, int* idx, hipStream_t st) {
  if (E > 256 || k > 16) {
    fprintf(stderr, "vidu::route: %d experts, top %d\n", E, k);
    abort();
  }
  if (M > 0) k_route<<<(M + 7) / 8, 256, 0, st>>>(logits, bias, M, E, k, wts, idx);
}
void moe_combine(const bf16_t* v, const int* rev, const float* wts, int M, int k, int N, bf16_t* out, int64_t ldo, hipStream_t st) {
  if (M > 0) k_moe_combine<<<dim3((N + 255) / 256 < 16 ? (N + 255) / 256 : 16, M), 256, 0, st>>>(v, rev, wts, k, N, out, ldo);
}

void euler(float* x, const float* v, int64_t n, float dt, bool bf16_upd, hipStream_t st) {
  if (n) k_euler<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, v, n, dt, bf16_upd);
}
void round_bf16(float* x, int64_t n, hipStream_t st) {
  if (n) k_round_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, n);
}

void norm_mod(const bf16_t* x, int64_t ldx, int M, int K, const float* w, const bf16_t* mod, float eps, bf16_t* y, int64_t ldy,
              hipStream_t st, bool wbf16) {
  if (M > 0) k_norm_mod<<<M, 256, 0, st>>>(x, ldx, K, w, mod, eps, y, ldy, wbf16);
}
void resid_gate(bf16_t* x, int64_t ldx, const bf16_t* y, int64_t ldy, int M, int K, const bf16_t* g, float eps, hipStream_t st) {
  if (M > 0) k_resid_gate<<<M, 256, 0, st>>>(x, ldx, y, ldy, K, g, eps);
}
void quant_g(const bf16_t* x, int64_t ldx, int M, int K, int G, int8_t* q, int64_t ldq, float* s, hipStream_t st) {
  if (M > 0) k_quant_g<<<M, 256, 0, st>>>(x, ldx, G, K / G, q, ldq, s);
}
void gemm_i8g(const int8_t* x, int64_t ldx, const float* sx, const int8_t* w, int64_t ldw, const float* swt, int M, int N, int K,
              int G, bf16_t* out, int64_t ldo, hipStream_t st) {
  if (M <= 0) return;
  if (K % KT || G % KT || K % G || N % 8 || ldx % 16 || ldw % 16 || ldo % 8) {
    fprintf(stderr, "vidu::gemm_i8g: unsupported shape M %d N %d K %d G %d\n", M, N, K, G);
    abort();
  }
  k_gemm_i8g<<<dim3((N + TN - 1) / TN, (M + TM - 1) / TM), 256, 0, st>>>(x, ldx, sx, w, ldw, swt, M, N, K, G, out, ldo);
}
void dequant_i8g(const int8_t* w, int64_t ldw, const float* swt, int N, int K, int G, bf16_t* y, int64_t ldy, hipStream_t st) {
  const int64_t n = (int64_t)N * K;
  k_dequant_i8g<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w, ldw, swt, N, K, G, y, ldy);
}
void transpose_f32(const float* a, int R, int C, float* b, hipStream_t st) {
  const int64_t n = (int64_t)R * C;
  if (n) k_transpose_f32<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(a, R, C, b);
}
void swiglu(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st) {
  if (M > 0) k_swiglu<<<dim3((F + 255) / 256 < 16 ? (F + 255) / 256 : 16, M), 256, 0, st>>>(gu, ld, F, h, ldh);
}
void head_rope(const HeadRope& a, hipStream_t st) {
  if (a.D != 128) {
    fprintf(stderr, "vidu::head_rope: head dim %d (128 only)\n", a.D);
    abort();
  }
  const int64_t n = (int64_t)a.M * a.H;
  if (n) k_head_rope<<<(unsigned)((n + 7) / 8), 256, 0, st>>>(a);
}
void copy_heads(const bf16_t* s, int64_t sts, int64_t shs, int M, int H, int D, bf16_t* d, int64_t dts, int64_t dhs, hipStream_t st) {
  const int64_t n = (int64_t)M * H * D;
  if (n) k_copy_heads<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(s, sts, shs, H, D, d, dts, dhs, n);
}

void ref_affine(const bf16_t* x, int64_t ldx, int M, int K, const float* mod, int64_t mod_ts, int first1, const bf16_t* res, int64_t ldr,
                bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M > 0) k_ref_affine<<<M, 256, 0, st>>>(x, ldx, K, mod, mod_ts, first1, res, ldr, y, ldy);
}
void conv_wt(const float* w, int Cout, int Cin, int kt, float* wk, hipStream_t st) {
  const int64_t n = (int64_t)Cout * Cin * kt * 9;
  k_conv_wt<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w, Cout, Cin, kt, wk);
}
void conv_f32(const float* x, int T, int H, int W, int Cin, const float* wk, const float* bias, int Cout, int kt, float* y,
              hipStream_t st) {
  if (Cin % 16 || (kt != 1 && kt != 3)) {
    fprintf(stderr, "vidu::conv_f32: unsupported Cin %d kt %d\n", Cin, kt);
    abort();
  }
  const int64_t P = (int64_t)T * H * W;
  k_conv_f32<<<dim3((Cout + 63) / 64, (unsigned)((P + 63) / 64)), 256, 0, st>>>(x, T, H, W, Cin, wk, bias, Cout, kt, y);
}
void group_norm_f32(const float* x, int64_t P, int C, int G, const float* w, const float* b, float eps, const float* res, bool silu,
                    float* stats, float* y, hipStream_t st) {
  k_gn_stats<<<G, 1024, 0, st>>>(x, P, C, G, eps, stats);
  const int64_t n = P * C;
  k_gn_apply<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, n, C, G, stats, w, b, res, silu, y);
}
void pixel_shuffle2(const float* x, int F, int H, int W, int C, float* y, hipStream_t st) {
  const int64_t n = (int64_t)F * 4 * H * W * C;
  k_pixel_shuffle2<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, F, H, W, C, y);
}
void bilinear2_add(const float* x, int F, int H, int W, int C, float* y, hipStream_t st) {
  const int64_t n = (int64_t)F * 4 * H * W * C;
  k_bilinear2_add<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, F, H, W, C, y);
}


// ---------------- audio front-ends (DAC encoder fp32, wav2vec2) ----------------
namespace {
// fp32 1D convolution, channels last, as an implicit GEMM per group over K = kw * Cig (taps then channels):
// y[l][g Cog + o] = b + sum x[l s - p + k d][g Cig + c] * w[g][k Cig + c][o]; 64 x 64 tiles, 4 x 4 per thread
__global__ void __launch_bounds__(256) k_conv1d(Conv1d a) {
  __shared__ float As[16][68], Bs[16][68];
  const int tid = threadIdx.x, g = blockIdx.z;
  const int Cig = a.Cin / a.groups, Cog = a.Cout / a.groups, K = a.kw * Cig;
  const int64_t m0 = (int64_t)blockIdx.y * 64;
  const int n0 = blockIdx.x * 64;
  const float* wg = a.w + (int64_t)g * K * Cog;
  const int tm = tid >> 4, tn = tid & 15;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
    for (int e = 0; e < 4; e++) {  // A: 64 positions x 16 k
      const int idx = tid + e * 256, r = idx & 63, c = idx >> 6;
      const int64_t m = m0 + r;
      const int k = k0 + c;
      float v = 0.f;
      if (m < a.Lout && k < K) {
        const int64_t pos = m * a.stride - a.pad + (int64_t)(k / Cig) * a.dil;
        if (pos >= 0 && pos < a.L) v = a.x[pos * a.ldx + g * Cig + k % Cig];
      }
      As[c][r] = v;
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {  // B: 16 k x 64 outputs
      const int idx = tid + e * 256, c = idx & 63, r = idx >> 6;
      const int k = k0 + r, n = n0 + c;
      Bs[r][c] = (k < K && n < Cog) ? wg[(int64_t)k * Cog + n] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      const float4 av4 = *(const float4*)&As[kk][tm * 4];
      const float4 bv4 = *(const float4*)&Bs[kk][tn * 4];
      const float av[4] = {av4.x, av4.y, av4.z, av4.w}, bv[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int64_t m = m0 + tm * 4 + i;
    if (m >= a.Lout) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + tn * 4 + j;
      if (n >= Cog) continue;
      float v = acc[i][j] + (a.b ? a.b[g * Cog + n] : 0.f);
      if (a.round_bf16) v = bf2f(f2bf(v));
      if (a.add) v = a.y[m * a.ldy + g * Cog + n] + v;
      a.y[m * a.ldy + g * Cog + n] = v;
    }
  }
}

// DAC Snake: x + 1 / (alpha + 1e-9) * sin(alpha x)^2 per channel
__global__ void k_snake(const float* __restrict__ x, int64_t n, int C, const float* __restrict__ alpha, float* __restrict__ y) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const float al = alpha[i % C], v = x[i];
  const float s = sinf(al * v);
  const float r = 1.f / (al + 1e-9f);
  y[i] = v + r * (s * s);
}

// GroupNorm with one channel per group (normalised over time), affine, then optionally GELU; bf16 rounding of the
// output (wav2vec2's first feature conv layer in bf16). One block per channel.
__global__ void __launch_bounds__(256) k_chan_norm(const float* __restrict__ x, int64_t L, int C, const float* __restrict__ w,
                                                   const float* __restrict__ b, float eps, int gelu, float* __restrict__ y) {
  __shared__ float red[8];
  const int c = blockIdx.x;
  float s = 0.f;
  for (int64_t l = threadIdx.x; l < L; l += 256) s += x[l * C + c];
  s = block_sum<8>(s, red);
  const float mean = s / (float)L;
  float q = 0.f;
  for (int64_t l = threadIdx.x; l < L; l += 256) {
    const float d = x[l * C + c] - mean;
    q += d * d;
  }
  q = block_sum<8>(q, red);
  const float rstd = 1.f / sqrtf(q / (float)L + eps);
  for (int64_t l = threadIdx.x; l < L; l += 256) {
    float v = bf2f(f2bf((x[l * C + c] - mean) * rstd * w[c] + b[c]));
    if (gelu) v = bf2f(f2bf(v * 0.5f * (1.0f + erff(v * 0.70710678118654752f))));
    y[l * C + c] = v;
  }
}

// y = bf16(gelu(x)) on fp32 rows holding bf16 values
__global__ void k_gelu_f32(float* __restrict__ x, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  x[i] = bf2f(f2bf(v * 0.5f * (1.0f + erff(v * 0.70710678118654752f))));
}
}  // namespace

void conv1d(const Conv1d& a, hipStream_t st) {
  if (a.Lout <= 0) return;
  const int Cog = a.Cout / a.groups;
  k_conv1d<<<dim3((Cog + 63) / 64, (unsigned)((a.Lout + 63) / 64), a.groups), 256, 0, st>>>(a);
}

void snake(const float* x, int64_t L, int C, const float* alpha, float* y, hipStream_t st) {
  const int64_t n = L * C;
  if (n) k_snake<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, n, C, alpha, y);
}

void chan_norm(const float* x, int64_t L, int C, const float* w, const float* b, float eps, bool gelu, float* y,
               hipStream_t st) {
  k_chan_norm<<<C, 256, 0, st>>>(x, L, C, w, b, eps, gelu ? 1 : 0, y);
}

void gelu_f32(float* x, int64_t n, hipStream_t st) {
  if (n) k_gelu_f32<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, n);
}


// ---------------- T5Gemma encoder (bf16 module as transformers runs it) ----------------
namespace {
// HF apply_rotary_pos_emb in bf16: y = bf16(bf16(x * cos) + bf16(rotate_half(x) * sin)), cos / sin bf16 rows [M][D]
// (cat(freqs, freqs)); in place over rows x[t * ts + h * D]. One thread per (t, h, i < D / 2).
__global__ void k_rope_hf(bf16_t* __restrict__ x, int64_t ts, int H, int D, const bf16_t* __restrict__ cs,
                          const bf16_t* __restrict__ sn, int64_t M) {
  const int half = D / 2;
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= M * H * half) return;
  const int d = (int)(i % half);
  const int64_t th = i / half;
  const int h = (int)(th % H);
  const int64_t t = th / H;
  bf16_t* r = x + t * ts + (int64_t)h * D;
  const float a = bf2f(r[d]), b = bf2f(r[d + half]);
  const float c0 = bf2f(cs[t * D + d]), s0 = bf2f(sn[t * D + d]);
  const float c1 = bf2f(cs[t * D + d + half]), s1 = bf2f(sn[t * D + d + half]);
  r[d] = f2bf(rbf(a * c0) + rbf(-b * s0));
  r[d + half] = f2bf(rbf(b * c1) + rbf(a * s1));
}

// h = bf16(bf16(gelu_tanh(gate)) * up), rows [gate F | up F] (torch's tanh GELU in fp32)
__global__ void k_gelu_tanh_mul(const bf16_t* __restrict__ gu, int64_t ld, int F, bf16_t* __restrict__ h, int64_t ldh) {
  const bf16_t* r = gu + (int64_t)blockIdx.y * ld;
  bf16_t* o = h + (int64_t)blockIdx.y * ldh;
  const float kBeta = (float)(M_SQRT2 * M_2_SQRTPI * 0.5), kKappa = 0.044715f;
  for (int n = blockIdx.x * 256 + threadIdx.x; n < F; n += gridDim.x * 256) {
    const float x = bf2f(r[n]);
    const float cube = x * x * x;
    const float inner = kBeta * (x + kKappa * cube);
    const float g = rbf(0.5f * x * (1.f + tanhf(inner)));
    o[n] = f2bf(g * bf2f(r[F + n]));
  }
}
}  // namespace

void rope_hf(bf16_t* x, int64_t ts, int M, int H, int D, const bf16_t* cos, const bf16_t* sin, hipStream_t st) {
  const int64_t n = (int64_t)M * H * (D / 2);
  if (n) k_rope_hf<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, ts, H, D, cos, sin, M);
}

void gelu_tanh_mul(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st) {
  if (M > 0) k_gelu_tanh_mul<<<dim3((F + 255) / 256 < 16 ? (F + 255) / 256 : 16, M), 256, 0, st>>>(gu, ld, F, h, ldh);
}

}  // namespace vidu
}  // namespace kern
