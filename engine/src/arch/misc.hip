// Normalisation, RoPE, VAE helpers and small elementwise kernels.
#include "kcommon.h"
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace kern {
namespace {

// ---------------- per-head RMSNorm + RoPE, split q/k/v ----------------
// One wave per head; lane handles pair indices p = lane, lane + 32 (D/2 <= 64).
__global__ void __launch_bounds__(256) k_qkv(QKVArgs a) {
  const int m = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int D = a.D, P = D / 2;
  const bf16_t* row = a.qkv + (int64_t)m * a.ld;
  const int nh = a.Hq + a.Hk;
  for (int h = wave; h < nh; h += 8) {
    const bool isq = h < a.Hq;
    const bf16_t* x = row + (int64_t)h * D;
    const float* w = isq ? a.qw : a.kw;
    bf16_t* y = isq ? a.q + (int64_t)m * a.ldq + (int64_t)h * D : a.k + (int64_t)m * a.ldk + (int64_t)(h - a.Hq) * D;
    float x0[2], x1[2];
    int i0[2], i1[2];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int p = lane + 32 * r;
      i0[r] = a.rope_half ? p : 2 * p;
      i1[r] = a.rope_half ? p + P : 2 * p + 1;
      if (p < P) {
        x0[r] = bf2f(x[i0[r]]);
        x1[r] = bf2f(x[i1[r]]);
      } else {
        x0[r] = x1[r] = 0.f;
      }
      ss += x0[r] * x0[r] + x1[r] * x1[r];
    }
    if (w) {
      ss = wave_sum(ss);
      const float rs = rsqrtf(ss / D + a.eps);
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const int p = lane + 32 * r;
        if (p < P) { x0[r] *= rs * w[i0[r]]; x1[r] *= rs * w[i1[r]]; }
      }
    }
    float o0[2], o1[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int p = lane + 32 * r;
      o0[r] = x0[r]; o1[r] = x1[r];
      if (p < P && a.cs) {
        const float2 cs = ((const float2*)a.cs)[(int64_t)m * P + p];
        o0[r] = x0[r] * cs.x - x1[r] * cs.y;
        o1[r] = x1[r] * cs.x + x0[r] * cs.y;
      }
    }
    int8_t* y8 = isq ? a.q8 : a.k8;
    if (y8) {  // int8 with one scale per head
      float am = 0.f;
#pragma unroll
      for (int r = 0; r < 2; r++)
        if (lane + 32 * r < P) am = fmaxf(am, fmaxf(fabsf(o0[r]), fabsf(o1[r])));
      am = wave_max(am);
      const float sc = fmaxf(am / 127.f, 1e-30f), inv = 1.f / sc;
      int8_t* yr = isq ? y8 + (int64_t)m * a.ldq + (int64_t)h * D : y8 + (int64_t)m * a.ldk + (int64_t)(h - a.Hq) * D;
      if (lane == 0) {
        if (isq) a.sq[(int64_t)m * a.Hq + h] = sc;
        else a.sk[(int64_t)m * a.Hk + (h - a.Hq)] = sc;
      }
#pragma unroll
      for (int r = 0; r < 2; r++) {
        if (lane + 32 * r >= P) continue;
        yr[i0[r]] = (int8_t)max(-127, min(127, (int)rintf(o0[r] * inv)));
        yr[i1[r]] = (int8_t)max(-127, min(127, (int)rintf(o1[r] * inv)));
      }
      continue;
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int p = lane + 32 * r;
      if (p >= P) continue;
      y[i0[r]] = f2bf(o0[r]);
      y[i1[r]] = f2bf(o1[r]);
    }
  }
  if (a.v) {
    const bf16_t* xv = row + (int64_t)nh * D;
    bf16_t* yv = a.v + (int64_t)m * a.ldv;
    const int n = a.Hk * D;
    for (int i = threadIdx.x * 8; i < n; i += 256 * 8) *(uint4*)(yv + i) = *(const uint4*)(xv + i);
  }
}

// ---------------- LayerNorm with affine (fp32 or bf16 in, bf16 out) ----------------
template <bool BF16IN>
__global__ void __launch_bounds__(256) k_layernorm(const void* xp, int64_t ldx, int K, const float* w, const float* b,
                                                    float eps, bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const int m = blockIdx.x;
  float s1 = 0.f;
  auto ld = [&](int k) -> float {
    if constexpr (BF16IN) return bf2f(((const bf16_t*)xp)[(int64_t)m * ldx + k]);
    else return ((const float*)xp)[(int64_t)m * ldx + k];
  };
  for (int k = threadIdx.x; k < K; k += 256) s1 += ld(k);
  const float mean = block_sum<8>(s1, red) / K;
  float s2 = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) { const float d = ld(k) - mean; s2 += d * d; }
  const float rstd = rsqrtf(block_sum<8>(s2, red) / K + eps);
  for (int k = threadIdx.x; k < K; k += 256) {
    float v = (ld(k) - mean) * rstd;
    if (w) v *= w[k];
    if (b) v += b[k];
    y[(int64_t)m * ldy + k] = f2bf(v);
  }
}

// ---------------- VAE channel RMS norm (+SiLU), NHWC bf16 ----------------
// y = x / max(||x||_2, 1e-12) * sqrt(C) * gamma ; one wave per pixel
__global__ void __launch_bounds__(256) k_vae_norm(const bf16_t* x, int P, int C, int Cp, const float* g, int act,
                                                   bf16_t* y) {
  const int pix = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pix >= P) return;
  const bf16_t* xr = x + (int64_t)pix * Cp;
  bf16_t* yr = y + (int64_t)pix * Cp;
  float ss = 0.f;
  for (int c = lane * 8; c < C; c += 256) {
    float v[8];
    load8_bf(xr + c, v);
#pragma unroll
    for (int i = 0; i < 8; i++) ss += (c + i < C) ? v[i] * v[i] : 0.f;
  }
  ss = wave_sum(ss);
  const float sc = sqrtf((float)C) / fmaxf(sqrtf(ss), 1e-12f);
  for (int c = lane * 8; c < Cp; c += 256) {
    float v[8];
    load8_bf(xr + c, v);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float o = (c + i < C) ? v[i] * sc * g[c + i] : 0.f;
      if (act) o = silu(o);
      v[i] = o;
    }
    store8_bf(yr + c, v);
  }
}

// AvgDown3D for a single frame. Input [H, W, Cin] (stride Cinp), output [H/fs, W/fs, Cout] (stride Coutp).
// Channel layout after the view/permute: c' = c * F + (it * fs*fs + iy * fs + ix), F = ft*fs*fs, then
// out[o] = mean_{g < G} c'[o * G + g], G = Cin * F / Cout. With ft = 2 the real frame is it = 1, it = 0 is zero.
__global__ void k_vae_avgdown(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs,
                              bf16_t* y) {
  const int Ho = H / fs, Wo = W / fs;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)Ho * Wo * Coutp) return;
  const int o = idx % Coutp;
  const int64_t pix = idx / Coutp;
  const int oy = pix / Wo, ox = pix % Wo;
  if (o >= Cout) { y[idx] = 0; return; }
  const int F = ft * fs * fs;
  const int G = Cin * F / Cout;
  float s = 0.f;
  for (int g = 0; g < G; g++) {
    const int cp = o * G + g;
    const int c = cp / F, r = cp % F;
    const int it = r / (fs * fs), iy = (r / fs) % fs, ix = r % fs;
    if (ft == 2 && it == 0) continue;  // zero-padded frame
    s += bf2f(x[((int64_t)(oy * fs + iy) * W + (ox * fs + ix)) * Cinp + c]);
  }
  y[idx] = f2bf(s / G);
}

// DupUp3D, first chunk. out[o] at (2y+iy, 2x+ix) = in[c] with c = (o * F + it * fs*fs + iy * fs + ix) / R,
// R = Cout * F / Cin and it = ft - 1 (the kept temporal slot).
__global__ void k_vae_dupup(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs,
                            bf16_t* y) {
  const int Ho = H * fs, Wo = W * fs;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)Ho * Wo * Coutp) return;
  const int o = idx % Coutp;
  const int64_t pix = idx / Coutp;
  const int oy = pix / Wo, ox = pix % Wo;
  if (o >= Cout) { y[idx] = 0; return; }
  const int F = ft * fs * fs;
  const int R = Cout * F / Cin;
  const int it = ft - 1, iy = oy % fs, ix = ox % fs;
  const int c = (o * F + it * fs * fs + iy * fs + ix) / R;
  y[idx] = x[((int64_t)(oy / fs) * W + (ox / fs)) * Cinp + c];
}

__global__ void k_add_bf16(const bf16_t* a, const bf16_t* b, bf16_t* y, int64_t n) {
  const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= n) return;
  float x[8], z[8];
  load8_bf(a + i, x);
  load8_bf(b + i, z);
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] += z[k];
  store8_bf(y + i, x);
}

// softmax over rows of fp32 scores, output bf16
__global__ void __launch_bounds__(256) k_softmax(const float* x, int N, int64_t ld, float scale, bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const float* r = x + (int64_t)blockIdx.x * ld;
  float mx = -INFINITY;
  for (int i = threadIdx.x; i < N; i += 256) mx = fmaxf(mx, r[i] * scale);
  mx = block_max<8>(mx, red);
  float s = 0.f;
  for (int i = threadIdx.x; i < N; i += 256) s += __expf(r[i] * scale - mx);
  s = block_sum<8>(s, red);
  const float inv = 1.f / s;
  for (int i = threadIdx.x; i < N; i += 256) y[(int64_t)blockIdx.x * ldy + i] = f2bf(__expf(r[i] * scale - mx) * inv);
}

// k_softmax with the row read once (N <= 256 * NPT): each thread keeps the same elements (t + 256 j) in registers and
// runs the same arithmetic in the same order, so the output is bit-identical; k_softmax reads the row three times.
// The exp argument is spelled as the fma k_softmax compiles to (fma(x, scale, -max)): with x * scale already computed
// for the max, the compiler would otherwise reuse that product and subtract (other rounding)
template <int NPT>
__global__ void __launch_bounds__(256) k_softmax_reg(const float* x, int N, int64_t ld, float scale, bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const float* r = x + (int64_t)blockIdx.x * ld;
  const int t = threadIdx.x;
  float v[NPT];
#pragma unroll
  for (int j = 0; j < NPT; j++) v[j] = t + 256 * j < N ? r[t + 256 * j] : 0.f;
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) mx = fmaxf(mx, v[j] * scale);
  mx = block_max<8>(mx, red);
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) {
      v[j] = __expf(__builtin_fmaf(v[j], scale, -mx));
      s += v[j];
    }
  s = block_sum<8>(s, red);
  const float inv = 1.f / s;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) y[(int64_t)blockIdx.x * ldy + t + 256 * j] = f2bf(v[j] * inv);
}

__global__ void k_transpose(const bf16_t* x, int R, int C, int64_t ldx, bf16_t* y, int64_t ldy) {
  __shared__ bf16_t t[32][33];
  const int bx = blockIdx.x * 32, by = blockIdx.y * 32;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int r = by + j, c = bx + threadIdx.x;
    if (r < R && c < C) t[j][threadIdx.x] = x[(int64_t)r * ldx + c];
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int c = bx + j, r = by + threadIdx.x;
    if (r < R && c < C) y[(int64_t)c * ldy + r] = t[threadIdx.x][j];
  }
}

__global__ void k_f32_to_bf16(const float* x, bf16_t* y, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f2bf(x[i]);
}
__global__ void k_bf16_to_f16(const bf16_t* x, uint16_t* y, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const _Float16 h = (_Float16)fminf(65504.f, fmaxf(-65504.f, bf2f(x[i])));
    __builtin_memcpy(&y[i], &h, 2);
  }
}
__global__ void k_bf16_to_f32(const bf16_t* x, float* y, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = bf2f(x[i]);
}

// y[idx[r], :] += x[r, :]  (fp32)
__global__ void k_scatter_add(const float* x, int64_t ldx, const int* idx, float* y, int64_t ldy, int K) {
  const int r = blockIdx.x;
  float* yr = y + (int64_t)idx[r] * ldy;
  const float* xr = x + (int64_t)r * ldx;
  for (int k = threadIdx.x; k < K; k += blockDim.x) yr[k] += xr[k];
}

// y[idx[r], :] = x[r, :]  (fp32)
__global__ void k_scatter_rows(const float* x, int64_t ldx, const int* idx, float* y, int64_t ldy, int K) {
  const int r = blockIdx.x;
  float* yr = y + (int64_t)idx[r] * ldy;
  const float* xr = x + (int64_t)r * ldx;
  for (int k = threadIdx.x; k < K; k += blockDim.x) yr[k] = xr[k];
}

// low-rank LoRA activations lx [M, R] (bf16): lx[m, r] *= seg_scale[row_seg[row0 + m] * nslots + rank_slot[r]]
// (rank_slot -1 = padding column: 0)
__global__ void k_lora_scale(bf16_t* lx, int M, int R, int64_t row0, const int* row_seg, const int* rank_slot,
                             const float* seg_scale, int nslots) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * R) return;
  const int m = (int)(i / R), r = (int)(i % R);
  const int s = rank_slot[r];
  const float f = s < 0 ? 0.f : seg_scale[(int64_t)row_seg[row0 + m] * nslots + s];
  lx[i] = f2bf(bf2f(lx[i]) * f);
}

// step cache: r = x - r (r holds x at block 0 on entry: the front residual afterwards) and per-block partial sums
// of |r - prev| (part[b]) and |prev| (part[nb + b]); prev (bf16) may be null (sums 0). Fixed grid: deterministic.
__global__ void __launch_bounds__(256) k_cache_diff(const float* x, float* r, const bf16_t* prev, int64_t n, float* part) {
  __shared__ float s0[256], s1[256];
  float a = 0.f, b = 0.f;
  for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t)gridDim.x * 256) {
    const float v = x[i] - r[i];
    r[i] = v;
    if (prev) {
      const float p = bf2f(prev[i]);
      a += fabsf(v - p);
      b += fabsf(p);
    }
  }
  s0[threadIdx.x] = a;
  s1[threadIdx.x] = b;
  __syncthreads();
  for (int o = 128; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) {
      s0[threadIdx.x] += s0[threadIdx.x + o];
      s1[threadIdx.x] += s1[threadIdx.x + o];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part[blockIdx.x] = s0[0];
    part[gridDim.x + blockIdx.x] = s1[0];
  }
}

// y = a * x + b * y (fp32), optional clamp
__global__ void k_axpby(const float* x, float a, float* y, float b, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + b * y[i];
}

// x rows: [16 gate | 16 up] groups (2F wide) -> y [F] = silu(gate) * up
__global__ void k_swiglu_il(const bf16_t* x, int F, bf16_t* y) {
  const int m = blockIdx.y;
  const int f = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (f >= F) return;
  const bf16_t* xr = x + (int64_t)m * 2 * F;
  const int g = f / 16, o = f % 16;
  float gv[8], uv[8], r[8];
  load8_bf(xr + g * 32 + o, gv);
  load8_bf(xr + g * 32 + 16 + o, uv);
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = silu(gv[i]) * uv[i];
  store8_bf(y + (int64_t)m * F + f, r);
}

}  // namespace

void swiglu_interleaved(const bf16_t* x, int M, int F, bf16_t* y, hipStream_t st) {
  dim3 g((F / 8 + 255) / 256, M);
  hipLaunchKernelGGL(k_swiglu_il, g, dim3(256), 0, st, x, F, y);
}

void qkv_norm_rope(const QKVArgs& a, hipStream_t st) {
  if (a.M <= 0) return;
  if (a.D % 2 || a.D > 128) { fprintf(stderr, "qkv_norm_rope: bad D %d\n", a.D); abort(); }
  hipLaunchKernelGGL(k_qkv, dim3(a.M), dim3(256), 0, st, a);
}

void layernorm(const void* x, bool x_bf16, int64_t ldx, int M, int K, const float* w, const float* b, float eps,
               bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M <= 0) return;
  if (x_bf16) hipLaunchKernelGGL(k_layernorm<true>, dim3(M), dim3(256), 0, st, x, ldx, K, w, b, eps, y, ldy);
  else hipLaunchKernelGGL(k_layernorm<false>, dim3(M), dim3(256), 0, st, x, ldx, K, w, b, eps, y, ldy);
}

void vae_norm(const bf16_t* x, int P, int C, int Cp, const float* gamma, bool silu_act, bf16_t* y, hipStream_t st) {
  hipLaunchKernelGGL(k_vae_norm, dim3((P + 7) / 8), dim3(256), 0, st, x, P, C, Cp, gamma, silu_act ? 1 : 0, y);
}

void vae_avgdown(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                 hipStream_t st) {
  const int64_t n = (int64_t)(H / fs) * (W / fs) * Coutp;
  hipLaunchKernelGGL(k_vae_avgdown, dim3((n + 255) / 256), dim3(256), 0, st, x, H, W, Cin, Cinp, Cout, Coutp, ft, fs, y);
}

void vae_dupup(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
               hipStream_t st) {
  const int64_t n = (int64_t)(H * fs) * (W * fs) * Coutp;
  hipLaunchKernelGGL(k_vae_dupup, dim3((n + 255) / 256), dim3(256), 0, st, x, H, W, Cin, Cinp, Cout, Coutp, ft, fs, y);
}

void add_bf16(const bf16_t* a, const bf16_t* b, bf16_t* y, int64_t n, hipStream_t st) {
  if (n % 8) { fprintf(stderr, "add_bf16: n %% 8 != 0\n"); abort(); }
  hipLaunchKernelGGL(k_add_bf16, dim3((n / 8 + 255) / 256), dim3(256), 0, st, a, b, y, n);
}

void softmax_rows(const float* x, int M, int N, int64_t ld, float scale, bf16_t* y, int64_t ldy, hipStream_t st) {
  if (M <= 0) return;
  static const bool reg = !getenv("KORAT_SOFTMAX_3PASS");  // A/B switch (same bits either way)
  if (reg && N <= 256 * 16) hipLaunchKernelGGL(k_softmax_reg<16>, dim3(M), dim3(256), 0, st, x, N, ld, scale, y, ldy);
  else if (reg && N <= 256 * 64) hipLaunchKernelGGL(k_softmax_reg<64>, dim3(M), dim3(256), 0, st, x, N, ld, scale, y, ldy);
  else hipLaunchKernelGGL(k_softmax, dim3(M), dim3(256), 0, st, x, N, ld, scale, y, ldy);
}

void transpose_bf16(const bf16_t* x, int R, int C, int64_t ldx, bf16_t* y, int64_t ldy, hipStream_t st) {
  dim3 g((C + 31) / 32, (R + 31) / 32);
  hipLaunchKernelGGL(k_transpose, g, dim3(32, 8), 0, st, x, R, C, ldx, y, ldy);
}

void f32_to_bf16(const float* x, bf16_t* y, int64_t n, hipStream_t st) {
  hipLaunchKernelGGL(k_f32_to_bf16, dim3((n + 255) / 256), dim3(256), 0, st, x, y, n);
}
void bf16_to_f16(const bf16_t* x, uint16_t* y, int64_t n, hipStream_t st) {
  hipLaunchKernelGGL(k_bf16_to_f16, dim3((n + 255) / 256), dim3(256), 0, st, x, y, n);
}
void bf16_to_f32(const bf16_t* x, float* y, int64_t n, hipStream_t st) {
  hipLaunchKernelGGL(k_bf16_to_f32, dim3((n + 255) / 256), dim3(256), 0, st, x, y, n);
}

void scatter_add_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st) {
  if (rows <= 0) return;
  hipLaunchKernelGGL(k_scatter_add, dim3(rows), dim3(256), 0, st, x, ldx, idx, y, ldy, K);
}
void scatter_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st) {
  if (rows <= 0) return;
  hipLaunchKernelGGL(k_scatter_rows, dim3(rows), dim3(256), 0, st, x, ldx, idx, y, ldy, K);
}

void cache_diff(const float* x, float* r, const bf16_t* prev, int64_t n, float* part, int nb, hipStream_t st) {
  hipLaunchKernelGGL(k_cache_diff, dim3(nb), dim3(256), 0, st, x, r, prev, n, part);
}

void axpby(const float* x, float a, float* y, float b, int64_t n, hipStream_t st) {
  hipLaunchKernelGGL(k_axpby, dim3((n + 255) / 256), dim3(256), 0, st, x, a, y, b, n);
}

void lora_scale(bf16_t* lx, int M, int R, int64_t row0, const int* row_seg, const int* rank_slot, const float* seg_scale,
                int nslots, hipStream_t st) {
  const int64_t n = (int64_t)M * R;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_lora_scale, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, lx, M, R, row0, row_seg, rank_slot,
                     seg_scale, nslots);
}

// ---------------- WGPs that run work (device_init under KORAT_EMU_GPU checks that its CU mask took effect) ----------------
// HW_ID1 (hwreg 23 on gfx11 / gfx12): WGP [13:10], SA [16], SE [20:18] [kforge hwdb hwid1-simd-bits]. Each workgroup
// holds its slot ~20 us so the dispatcher spreads the grid over every WGP it may use.
__global__ void k_hwid(unsigned* out) {
  if (threadIdx.x) return;
  unsigned v;
  asm volatile("s_getreg_b32 %0, hwreg(23, 0, 32)" : "=s"(v));
  out[blockIdx.x] = v;
  const unsigned long long t0 = wall_clock64();
  while (wall_clock64() - t0 < 2000) {}  // 100 MHz
}

int active_wgps(hipStream_t st) {
  constexpr int n = 4096;
  unsigned* d = nullptr;
  if (hipMalloc(&d, n * sizeof(unsigned)) != hipSuccess) return -1;
  hipLaunchKernelGGL(k_hwid, dim3(n), dim3(64), 0, st, d);
  std::vector<unsigned> h(n);
  const bool ok = hipMemcpyAsync(h.data(), d, n * sizeof(unsigned), hipMemcpyDeviceToHost, st) == hipSuccess &&
                  hipStreamSynchronize(st) == hipSuccess;
  (void)hipFree(d);
  if (!ok) return -1;
  std::set<unsigned> wgp;
  for (unsigned v : h) wgp.insert(v & (0x7u << 18 | 1u << 16 | 0xfu << 10));
  return (int)wgp.size();
}

}  // namespace kern
