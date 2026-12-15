// MiniMax H3 audio VAE decoder kernels (BigVGAN): 1D convolutions as fp32 implicit GEMMs, the anti-aliased
// SnakeBeta activation (2x Kaiser upsample -> SnakeBeta -> 2x low-pass downsample, replicate padding) fused into
// one pass, and the output head. Everything is fp32 (plain FMA, no reduced-precision paths), activations are
// channel-major [B][C][L] like the official torch code.
#include <cstdio>
#include <cstdlib>
#include "arch/kcommon.h"
#include "arch/kernels.h"

namespace kern {

namespace {

constexpr int kNT = 256;

// Block tile BM (output channels) x BN (time) with BK-deep K steps; each thread owns TM x TN outputs laid out
// as 4-wide groups strided by the thread grid (conflict-free float4 LDS reads). BK divides Cin, so a K step
// never crosses a tap and the input tile is a plain shifted window of BK channel rows.
template <int BM, int TM, int TN, int BK>
__global__ __launch_bounds__(kNT) void k_h3a_conv(H3AConv p) {
  constexpr int ROWS = BM / TM, COLS = kNT / ROWS, BN = COLS * TN;
  constexpr int GM = TM / 4, GN = TN / 4;
  constexpr int A4 = BM * BK / 4;  // float4 loads of the weight tile
  constexpr int AL = (A4 + kNT - 1) / kNT;
  constexpr int BL = BK * BN / kNT;  // scalar loads of the input tile
  static_assert(TM % 4 == 0 && TN % 4 == 0 && ROWS * COLS == kNT && (BK * BN) % kNT == 0, "tile");
  __shared__ __align__(16) float As[BK][BM + 4];
  __shared__ __align__(16) float Bs[BK][BN + 4];
  const int tid = threadIdx.x, tx = tid % COLS, ty = tid / COLS;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int Cin = p.Cin, K = Cin * p.taps;
  const float* x = p.x + (int64_t)blockIdx.z * p.xbs;
  float4 ra[AL];
  float rb[BL];
  auto gload = [&](int k0) {
    const int j = k0 / Cin, ci0 = k0 - j * Cin;
#pragma unroll
    for (int s = 0; s < AL; s++) {
      const int i = tid + s * kNT;
      ra[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (i < A4) {
        const int r = i / (BK / 4), kq = (i % (BK / 4)) * 4;
        if (m0 + r < p.Cout) ra[s] = *(const float4*)(p.w + (int64_t)(m0 + r) * K + k0 + kq);
      }
    }
    const int shift = n0 + p.in_off + j * p.dil;
    const float* xr = x + (int64_t)ci0 * p.Lin;
#pragma unroll
    for (int s = 0; s < BL; s++) {
      const int i = tid + s * kNT, r = i / BN, c = i % BN;
      const int pos = shift + c;
      rb[s] = (pos >= 0 && pos < p.Lin) ? xr[(int64_t)r * p.Lin + pos] : 0.f;
    }
  };
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = 0.f;
  gload(0);
  for (int k0 = 0; k0 < K; k0 += BK) {
    __syncthreads();
#pragma unroll
    for (int s = 0; s < AL; s++) {
      const int i = tid + s * kNT;
      if (i < A4) {
        const int r = i / (BK / 4), kq = (i % (BK / 4)) * 4;
        As[kq + 0][r] = ra[s].x;
        As[kq + 1][r] = ra[s].y;
        As[kq + 2][r] = ra[s].z;
        As[kq + 3][r] = ra[s].w;
      }
    }
#pragma unroll
    for (int s = 0; s < BL; s++) {
      const int i = tid + s * kNT;
      Bs[i / BN][i % BN] = rb[s];
    }
    __syncthreads();
    if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk++) {
      float a[TM], b[TN];
#pragma unroll
      for (int g = 0; g < GM; g++) {
        const float4 v = *(const float4*)&As[kk][g * 4 * ROWS + ty * 4];
        a[g * 4 + 0] = v.x; a[g * 4 + 1] = v.y; a[g * 4 + 2] = v.z; a[g * 4 + 3] = v.w;
      }
#pragma unroll
      for (int g = 0; g < GN; g++) {
        const float4 v = *(const float4*)&Bs[kk][g * 4 * COLS + tx * 4];
        b[g * 4 + 0] = v.x; b[g * 4 + 1] = v.y; b[g * 4 + 2] = v.z; b[g * 4 + 3] = v.w;
      }
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
  }
  float* y = p.y + (int64_t)blockIdx.z * p.ybs;
  const float* rs = p.resid ? p.resid + (int64_t)blockIdx.z * p.ybs : nullptr;
#pragma unroll
  for (int g = 0; g < GM; g++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int co = m0 + g * 4 * ROWS + ty * 4 + e;
      if (co >= p.Cout) continue;
      const float bias = p.bias ? p.bias[co] : 0.f;
      float* yr = y + (int64_t)co * p.ldy + p.out_off;
      const float* rr = rs ? rs + (int64_t)co * p.ldy + p.out_off : nullptr;
#pragma unroll
      for (int h = 0; h < GN; h++)
#pragma unroll
        for (int f = 0; f < 4; f++) {
          const int n = n0 + h * 4 * COLS + tx * 4 + f;
          if (n >= p.N) continue;
          const int64_t o = (int64_t)n * p.ostride;
          float v = acc[g * 4 + e][h * 4 + f] + bias;
          if (rr) v = v + rr[o];
          yr[o] = v;
        }
    }
}

template <int BM, int TM, int TN, int BK>
void launch_conv(const H3AConv& p, hipStream_t st) {
  constexpr int BN = kNT / (BM / TM) * TN;
  dim3 grid((p.N + BN - 1) / BN, (p.Cout + BM - 1) / BM, p.B);
  hipLaunchKernelGGL((k_h3a_conv<BM, TM, TN, BK>), grid, dim3(kNT), 0, st, p);
}

template <int BK>
void conv_bk(const H3AConv& p, hipStream_t st) {
  if (p.Cout >= 128) launch_conv<128, 8, 8, BK>(p, st);
  else if (p.Cout >= 64) launch_conv<64, 4, 8, BK>(p, st);
  else if (p.Cout >= 32) launch_conv<32, 4, 8, BK>(p, st);
  else if (p.Cout >= 16) launch_conv<16, 4, 8, BK>(p, st);
  else launch_conv<8, 4, 4, BK>(p, st);
}

// Activation1d over one (batch, channel) row segment of TJ outputs. Indices follow torch exactly:
//   u[2i]   = 2 * sum_{d=-3..2} fu[5-2d] x[clamp(i+d)],   u[2i+1] = 2 * sum_{d=-2..3} fu[6-2d] x[clamp(i+d)]
//   v[m]    = u[m] + rb * sin(a * u[m])^2
//   y[j]    = sum_{k<12} fd[k] v[clamp(2j+k-5, 0, 2L-1)]
constexpr int kTJ = 512;
__global__ __launch_bounds__(kNT) void k_h3a_act(const float* __restrict__ x, float* __restrict__ y, int C, int L,
                                                  const float* __restrict__ ab, H3AFilter f) {
  __shared__ float xs[kTJ + 10];      // x[clamp(j0 - 5 + s)]
  __shared__ float vs[2 * kTJ + 10];  // v[clamp(2 j0 - 5 + s)]
  const int c = blockIdx.y, j0 = blockIdx.x * kTJ;
  const int64_t row = ((int64_t)blockIdx.z * C + c) * L;
  const float* xr = x + row;
  for (int s = threadIdx.x; s < kTJ + 10; s += kNT) xs[s] = xr[min(max(j0 - 5 + s, 0), L - 1)];
  __syncthreads();
  const float a = ab[c], rb = ab[C + c];
  const int L2 = 2 * L;
  for (int s = threadIdx.x; s < 2 * kTJ + 10; s += kNT) {
    const int m = min(max(2 * j0 - 5 + s, 0), L2 - 1);
    const int base = (m >> 1) - j0 + 5;  // xs index of x[m / 2]
    float u = 0.f;
    if (m & 1) {
#pragma unroll
      for (int d = -2; d <= 3; d++) u = fmaf(f.up[6 - 2 * d], xs[base + d], u);
    } else {
#pragma unroll
      for (int d = -3; d <= 2; d++) u = fmaf(f.up[5 - 2 * d], xs[base + d], u);
    }
    u *= 2.f;
    const float sn = __ocml_sin_f32(a * u);  // accurate sin (fast-math would otherwise allow the native one)
    vs[s] = u + rb * (sn * sn);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < kTJ; t += kNT) {
    const int j = j0 + t;
    if (j >= L) break;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 12; k++) acc = fmaf(f.down[k], vs[2 * t + k], acc);
    y[row + j] = acc;
  }
}

__global__ void k_h3a_acc(float* s, const float* r, int64_t n, float div) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) s[i] = (s[i] + r[i]) / div;
}

// conv_post: Cout 1, no bias, zero 'same' padding, then clamp; one thread per output sample (all batch items)
__global__ void k_h3a_post(const float* __restrict__ x, int B, int C, int L, const float* __restrict__ w, int k,
                           float* __restrict__ out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= L) return;
  const int pad = (k - 1) / 2;
  for (int b = 0; b < B; b++) {
    float acc = 0.f;
    for (int ci = 0; ci < C; ci++) {
      const float* xr = x + ((int64_t)b * C + ci) * L;
      for (int j = 0; j < k; j++) {
        const int pos = t + j - pad;
        if (pos >= 0 && pos < L) acc = fmaf(w[ci * k + j], xr[pos], acc);
      }
    }
    out[(int64_t)t * B + b] = fminf(1.f, fmaxf(-1.f, acc));
  }
}

}  // namespace

void h3a_conv(const H3AConv& p, hipStream_t st) {
  if (p.N <= 0 || p.Cout <= 0 || p.B <= 0) return;
  if (p.Cin % 16 == 0) conv_bk<16>(p, st);
  else if (p.Cin % 8 == 0) conv_bk<8>(p, st);
  else { fprintf(stderr, "h3a_conv: Cin %d not a multiple of 8\n", p.Cin); abort(); }
}

void h3a_act(const float* x, float* y, int B, int C, int L, const float* ab, const H3AFilter& f, hipStream_t st) {
  dim3 grid((L + kTJ - 1) / kTJ, C, B);
  hipLaunchKernelGGL(k_h3a_act, grid, dim3(kNT), 0, st, x, y, C, L, ab, f);
}

void h3a_acc(float* s, const float* r, int64_t n, float div, hipStream_t st) {
  hipLaunchKernelGGL(k_h3a_acc, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, s, r, n, div);
}

void h3a_post(const float* x, int B, int C, int L, const float* w, int k, float* out, hipStream_t st) {
  hipLaunchKernelGGL(k_h3a_post, dim3((L + 255) / 256), dim3(256), 0, st, x, B, C, L, w, k, out);
}

}  // namespace kern
