// Kernels for the Qwen3.5 hybrid text model (Gated DeltaNet, gated attention), the MOSS-Image DiT
// (situ gated activation) and the FLUX.2 VAE (GroupNorm).
#include "kcommon.h"
#include "kernels.h"
#include <cstdio>
#include <cstdlib>

namespace kern {
namespace {

__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(__expf(x)); }
__device__ __forceinline__ float situf(float h, float g) { return situ(g, h); }

// ---------------- Gated DeltaNet: causal depthwise conv + SiLU, split, L2 norm, gates ----------------
// Channels of `mixed`: [q (nk*dk) | k (nk*dk) | v (nv*dv)]. Block (token row m, b), 256 threads (dk = 128):
//   b < nk: key head b: its q channels (threads 0..127) and k channels (128..255) through the conv into LDS, then one
//     wave L2-normalises both (q scaled by dk^-0.5) and takes q.k;
//   else: value channels [256 (b - nk), + 256) and the gates of value heads b - nk, b - nk + (gridDim.y - nk), ...
// The arithmetic and its order are those of the former one-block-per-row kernel (bit-identical outputs); at decode
// that kernel ran 10240 channels on a single workgroup (23 us), this one spreads them over nk + nv dv / 256 blocks.
constexpr int kPrepV = 256;  // value channels per block
constexpr int kPrepxMinM = 32;  // k_delta_prepx from 32 rows: M 16 0.012 vs 0.010 ms, 32 equal, 2048 0.155 vs 0.449 ms (gfx1201)
__global__ void __launch_bounds__(256) k_delta_prep(DeltaArgs a) {
  const int m = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
  const int KD = a.nk * a.dk, VD = a.nv * a.dv, C = 2 * KD + VD;
  auto conv = [&](int c) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int r = m - 3 + i;
      const float x = r >= 0 ? bf2f(a.mixed[(int64_t)r * a.ldm + c]) : a.conv_state[(int64_t)(3 + r) * C + c];
      acc += a.conv_w[c * 4 + i] * x;
    }
    return silu(acc);
  };
  if (b < a.nk) {
    __shared__ float qk_s[2][128];  // conv outputs: q, k of this head
    const int w = t >> 7, d0 = t & 127;
    qk_s[w][d0] = conv(w * KD + b * a.dk + d0);
    __syncthreads();
    if (t >= 32) return;
    const int lane = t;
    const float* qp = qk_s[0];
    const float* kp = qk_s[1];
    float* qo = a.q + (int64_t)m * KD + b * a.dk;
    float* ko = a.k + (int64_t)m * KD + b * a.dk;
    float sq = 0.f, sk = 0.f;
    for (int d = lane; d < a.dk; d += 32) { sq += qp[d] * qp[d]; sk += kp[d] * kp[d]; }
    sq = wave_sum(sq);
    sk = wave_sum(sk);
    const float iq = rsqrtf((float)a.dk) / fmaxf(sqrtf(sq), 1e-12f), ik = 1.f / fmaxf(sqrtf(sk), 1e-12f);
    float dot = 0.f;
    for (int d = lane; d < a.dk; d += 32) {
      const float qv = qp[d] * iq, kv = kp[d] * ik;
      qo[d] = qv;
      ko[d] = kv;
      dot += qv * kv;
    }
    dot = wave_sum(dot);
    if (lane == 0) a.qk[(int64_t)m * a.nk + b] = dot;
    return;
  }
  const int vb = b - a.nk, nvb = gridDim.y - a.nk;
  const int cv = vb * kPrepV + t;  // value channel
  if (cv < VD) a.v[(int64_t)m * VD + cv] = conv(2 * KD + cv);
  // gates per value head: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
  const int h = vb + t * nvb;
  if (h < a.nv) {
    const float av = bf2f(a.ab[(int64_t)m * a.ldab + h]), bv = bf2f(a.ab[(int64_t)m * a.ldab + a.nv + h]);
    a.gates[((int64_t)m * a.nv + h) * 2] = (a.A ? a.A[h] : -__expf(a.A_log[h])) * softplusf_(av + a.dt_bias[h]);
    a.gates[((int64_t)m * a.nv + h) * 2 + 1] = sigmoidf_(bv);
  }
}

// new conv state = last 3 input rows (or a shift of the old state when M < 3)
__global__ void k_delta_conv_state(DeltaArgs a, float* tmp) {
  const int KD = a.nk * a.dk, C = 2 * KD + a.nv * a.dv;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x) {
    float v[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const int r = a.M - 3 + i;
      v[i] = r >= 0 ? bf2f(a.mixed[(int64_t)r * a.ldm + c]) : a.conv_state[(int64_t)(3 + r) * C + c];
    }
#pragma unroll
    for (int i = 0; i < 3; i++) a.conv_state[(int64_t)i * C + c] = v[i];
  }
  (void)tmp;
}

// Recurrence, token by token:
//   a = S.k, b = S.q ; u = beta (v - e^g a) ; o = e^g b + (q.k) u ; S = e^g S + k u^T
// Block (value head h, 32 value columns); wave g holds rows [DR g, DR g + DR) of those columns of the state S [dk][dv]
// in registers (lane = column: every state row is one 128-byte load), and the NG row-group partials of a and b meet in
// LDS. (One thread per column with all 128 rows in registers spilled to scratch and ran 48 blocks: 35 us at decode.)
template <int DK>
__global__ void __launch_bounds__(128) k_delta_scan(DeltaArgs a) {
  constexpr int TB = 8, NG = 4, DR = DK / NG;  // tokens staged per barrier, row groups (waves), rows per thread
  const int h = blockIdx.x, lane = threadIdx.x & 31, g = threadIdx.x >> 5, tid = threadIdx.x;
  const int j0 = blockIdx.y * 32, j = j0 + lane;
  const int kh = a.v_tiled ? h % a.nk : h / (a.nv / a.nk);
  const int KD = a.nk * a.dk, VD = a.nv * a.dv;
  __shared__ float kq[TB][2][DK];
  __shared__ float vs[TB][32];
  __shared__ float sc[TB][4];          // e^g, beta, q.k
  __shared__ float part[TB][2][NG][32];  // per token: row-group partials of a and b
  float S[DR];
  float* st = a.state + (int64_t)h * DK * a.dv + (int64_t)g * DR * a.dv + j;
#pragma unroll
  for (int r = 0; r < DR; r++) S[r] = st[(int64_t)r * a.dv];
  for (int t0 = 0; t0 < a.M; t0 += TB) {
    const int nt = min(TB, a.M - t0);
    __syncthreads();
    for (int e = tid; e < TB * 2 * DK; e += 128) {
      const int tt = e / (2 * DK), w = (e / DK) & 1, d = e % DK;
      if (tt < nt) kq[tt][w][d] = (w ? a.q : a.k)[(int64_t)(t0 + tt) * KD + kh * DK + d];
    }
    for (int e = tid; e < TB * 32; e += 128) {
      const int tt = e >> 5;
      if (tt < nt) vs[tt][e & 31] = a.v[(int64_t)(t0 + tt) * VD + h * a.dv + j0 + (e & 31)];
    }
    if (tid < TB && tid < nt) {
      const int64_t gi = ((int64_t)(t0 + tid) * a.nv + h) * 2;
      sc[tid][0] = __expf(a.gates[gi]);
      sc[tid][1] = a.gates[gi + 1];
      sc[tid][2] = a.qk[(int64_t)(t0 + tid) * a.nk + kh];
    }
    __syncthreads();
    for (int tt = 0; tt < nt; tt++) {
      const int tok = t0 + tt;
      const float* kr = &kq[tt][0][g * DR];
      const float* qr = &kq[tt][1][g * DR];
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int r = 0; r < DR; r += 4) {
        const float4 kk = *(const float4*)&kr[r];
        const float4 qq = *(const float4*)&qr[r];
        sa += S[r] * kk.x + S[r + 1] * kk.y + S[r + 2] * kk.z + S[r + 3] * kk.w;
        sb += S[r] * qq.x + S[r + 1] * qq.y + S[r + 2] * qq.z + S[r + 3] * qq.w;
      }
      part[tt][0][g][lane] = sa;
      part[tt][1][g][lane] = sb;
      __syncthreads();
      sa = part[tt][0][0][lane];
#pragma unroll
      for (int q = 1; q < NG; q++) sa += part[tt][0][q][lane];
      const float eg = sc[tt][0], beta = sc[tt][1], qk = sc[tt][2];
      const float u = beta * (vs[tt][lane] - eg * sa);
      if (g == 0) {
        sb = part[tt][1][0][lane];
#pragma unroll
        for (int q = 1; q < NG; q++) sb += part[tt][1][q][lane];
        a.o[(int64_t)tok * VD + h * a.dv + j] = eg * sb + qk * u;
      }
#pragma unroll
      for (int r = 0; r < DR; r += 4) {
        const float4 kk = *(const float4*)&kr[r];
        S[r] = eg * S[r] + kk.x * u;
        S[r + 1] = eg * S[r + 1] + kk.y * u;
        S[r + 2] = eg * S[r + 2] + kk.z * u;
        S[r + 3] = eg * S[r + 3] + kk.w * u;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < DR; r++) st[(int64_t)r * a.dv] = S[r];
}

// Chunked gated delta rule (the WY / UT form of torch_chunk_gated_delta_rule), fp32 on the VALU. One block of 256
// threads per value head walks the chunks in order; thread (j, g) holds rows [64 g, 64 g + 64) of column j of the
// state S [dk][dv] in registers. Per chunk of C tokens (G = inclusive cumsum of g within the chunk):
//   A[i][l] = -beta_i (k_i . k_l) e^(G_i - G_l) (l < i), T = (I - A_strict)^-1 by forward substitution
//   U = T (beta v), W = T (beta e^G k), v_new = U - W S, o = e^G (q S) + P v_new with P = (q k^T) e^(G_i - G_l) (l <= i)
//   S = e^G_last S + (e^(G_last - G) k)^T v_new
template <int C>
__global__ void __launch_bounds__(256) k_delta_chunk(DeltaArgs a) {
  constexpr int DK = 128, DH = 64, NJ = 128;  // state rows per thread, value columns per block
  const int h = blockIdx.x, t = threadIdx.x, jl = t & (NJ - 1), j = jl, g = t >> 7;
  const int kh = a.v_tiled ? h % a.nk : h / (a.nv / a.nk);
  const int KD = a.nk * DK, VD = a.nv * a.dv;
  __shared__ float ks[C][DK + 1];  // +1: rows in different LDS banks (A / P dot products read rows i and l)
  __shared__ float qs[C][DK + 1];
  __shared__ float ws[C][DK];
  __shared__ float us[C][NJ];      // U, then v_new (this block's value columns)
  __shared__ float pt[2][C][NJ];   // partial products of the upper state half
  __shared__ float Am[C][C];
  __shared__ float Tm[C][C];  // T = (I - L)^-1 (unit lower)
  __shared__ float Pm[C][C];
  __shared__ float Gs[C], Bs[C];
  float S[DH];
  float* st = a.state + (int64_t)h * DK * a.dv + (int64_t)g * DH * a.dv;
#pragma unroll
  for (int i = 0; i < DH; i++) S[i] = st[(int64_t)i * a.dv + j];
  for (int c0 = 0; c0 < a.M; c0 += C) {
    const int n = min(C, a.M - c0);
    __syncthreads();
    for (int e = t; e < C * DK; e += 256) {
      const int l = e / DK, d = e % DK;
      ks[l][d] = l < n ? a.k[(int64_t)(c0 + l) * KD + kh * DK + d] : 0.f;
      qs[l][d] = l < n ? a.q[(int64_t)(c0 + l) * KD + kh * DK + d] : 0.f;
    }
    if (t < C) {
      Gs[t] = t < n ? a.gates[((int64_t)(c0 + t) * a.nv + h) * 2] : 0.f;
      Bs[t] = t < n ? a.gates[((int64_t)(c0 + t) * a.nv + h) * 2 + 1] : 0.f;
    }
    __syncthreads();
    if (t == 0)
      for (int l = 1; l < C; l++) Gs[l] += Gs[l - 1];
    __syncthreads();
    // A (strictly lower) and P (lower incl. diagonal)
    for (int p = t; p < C * C; p += 256) {
      const int i = p / C, l = p % C;
      float da = 0.f, dp = 0.f;
      if (l <= i && i < n)
        for (int d = 0; d < DK; d++) {
          da += ks[i][d] * ks[l][d];
          dp += qs[i][d] * ks[l][d];
        }
      const float dec = l <= i && i < n ? __expf(Gs[i] - Gs[l]) : 0.f;
      Am[i][l] = l < i ? -Bs[i] * da * dec : 0.f;
      Pm[i][l] = dp * dec;
    }
    __syncthreads();
    // T = (I - L)^-1 for the strictly lower L in Am: L is nilpotent (L^16 = 0), so T = (I + L)(I + L^2)(I + L^4)(I + L^8):
    // three squarings and three products of 16 x 16 matrices instead of a row-serial forward substitution
    static_assert(C == 16, "nilpotent product form assumes C = 16");
    {
      const int ti = t >> 4, tj = t & 15;  // one element per thread (256 = 16 x 16)
      Tm[ti][tj] = (ti == tj ? 1.f : 0.f) + Am[ti][tj];
      __syncthreads();
#pragma unroll 1
      for (int step = 0; step < 3; step++) {
        float x2 = 0.f;  // X^2 (strictly lower)
        for (int k = tj + 1; k < ti; k++) x2 += Am[ti][k] * Am[k][tj];
        __syncthreads();
        Am[ti][tj] = x2;
        __syncthreads();
        float tv = Tm[ti][tj];  // T += T X
        for (int k = tj + 1; k <= ti; k++) tv += Tm[ti][k] * Am[k][tj];
        __syncthreads();
        Tm[ti][tj] = tv;
        __syncthreads();
      }
    }
    // U (g = 0: value column j) and W (g = 1: key column d = jl), T = A + I
    if (g == 0) {
      float acc[C];
#pragma unroll
      for (int i = 0; i < C; i++) acc[i] = 0.f;
      const float* vg = a.v + (int64_t)c0 * VD + h * a.dv + j;
#pragma unroll
      for (int l = 0; l < C; l++) {
        if (l < n) {
          const float x = Bs[l] * vg[(int64_t)l * VD];
#pragma unroll
          for (int i = l; i < C; i++) acc[i] += Tm[i][l] * x;
        }
      }
#pragma unroll
      for (int i = 0; i < C; i++) us[i][jl] = acc[i];
    } else {
      {
        const int d = jl;
        float acc[C];
#pragma unroll
        for (int i = 0; i < C; i++) acc[i] = 0.f;
#pragma unroll
        for (int l = 0; l < C; l++) {
          if (l < n) {
            const float x = Bs[l] * __expf(Gs[l]) * ks[l][d];
#pragma unroll
            for (int i = l; i < C; i++) acc[i] += Tm[i][l] * x;
          }
        }
#pragma unroll
        for (int i = 0; i < C; i++) ws[i][d] = acc[i];
      }
    }
    __syncthreads();
    // partial W S and q S over this thread's state half
    float p1[C], p2[C];
#pragma unroll
    for (int i = 0; i < C; i++) {
      float s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int d = 0; d < DH; d++) {
        s1 += ws[i][g * DH + d] * S[d];
        s2 += qs[i][g * DH + d] * S[d];
      }
      p1[i] = s1;
      p2[i] = s2;
    }
    if (g == 1) {
#pragma unroll
      for (int i = 0; i < C; i++) {
        pt[0][i][jl] = p1[i];
        pt[1][i][jl] = p2[i];
      }
    }
    __syncthreads();
    if (g == 0) {
      // v_new and the outputs
#pragma unroll
      for (int i = 0; i < C; i++) {
        if (i < n) {
          const float vn = us[i][jl] - (p1[i] + pt[0][i][jl]);
          us[i][jl] = vn;
          float o = __expf(Gs[i]) * (p2[i] + pt[1][i][jl]);
#pragma unroll
          for (int l = 0; l <= i; l++) o += Pm[i][l] * us[l][jl];
          a.o[(int64_t)(c0 + i) * VD + h * a.dv + j] = o;
        }
      }
    }
    __syncthreads();
    // state: S = e^G_last S + (e^(G_last - G) k)^T v_new
    const float GL = Gs[n - 1], eL = __expf(GL);
    float vn[C];
#pragma unroll
    for (int l = 0; l < C; l++) vn[l] = l < n ? __expf(GL - Gs[l]) * us[l][jl] : 0.f;
#pragma unroll
    for (int d = 0; d < DH; d++) {
      float acc = S[d] * eL;
#pragma unroll
      for (int l = 0; l < C; l++) acc += ks[l][g * DH + d] * vn[l];
      S[d] = acc;
    }
  }
#pragma unroll
  for (int i = 0; i < DH; i++) st[(int64_t)i * a.dv + j] = S[i];
}

// ---------------- chunked gated delta rule, same arithmetic as k_delta_chunk<16>, operands through DPP ----------------
// k_delta_chunkx computes, bit for bit, what k_delta_chunk<16> computes on full 16-token chunks (the launch site sends
// a trailing partial chunk to k_delta_chunk<16>). Every fp32 operation below is one instruction, in the order the
// reference kernel executes it (as compiled with -ffast-math: products associate as noted at each site), so nothing
// here may be re-associated, contracted or folded: the arithmetic helpers are single-instruction asm statements.
// What differs is how operands reach the multiply-adds. The three big products of a chunk (W S, q S and the state
// update, 786k fused multiply-adds per head) multiply a per-thread state value by a scalar that is the same for all
// threads. v_fmac_f32 with a DPP quad_perm source takes that scalar from one lane of each lane quad at no extra issue
// cost (row_share / dpp8 sources cost a second cycle), so a 16-byte load in which every quad reads the same four
// words ("quad-replicated") feeds 16 multiply-adds, where a same-address load of the reference kernel feeds one to
// four. An LDS load inside such a VALU stream costs its wave about 24 cycles, and an fma whose source registers share a
// VGPR bank (register number mod 4; the accumulator counts) issues more slowly; the allocator does not avoid that.
__device__ __forceinline__ float xmul(float a, float b) { float r; asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
__device__ __forceinline__ float xadd(float a, float b) { float r; asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
__device__ __forceinline__ float xsub(float a, float b) { float r; asm("v_sub_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
// e^x exactly as -ffast-math lowers __expf in the reference kernel: exp2(fl(x * log2 e))
__device__ __forceinline__ float xexp(float x) {
  float r;
  asm("v_mul_f32 %0, 0x3fb8aa3b, %1\n\tv_exp_f32 %0, %0" : "=&v"(r) : "v"(x));
  return r;
}
// acc = fma(m, s, acc) with m = the value of lane e of each lane quad of mq (fused, one issue cycle)
__device__ __forceinline__ void fmacq(float& acc, float mq, float s, int e) {
  switch (e) {
    case 0: asm volatile("v_fmac_f32_dpp %0, %1, %2 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(mq), "v"(s)); break;
    case 1: asm volatile("v_fmac_f32_dpp %0, %1, %2 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(mq), "v"(s)); break;
    case 2: asm volatile("v_fmac_f32_dpp %0, %1, %2 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(mq), "v"(s)); break;
    default: asm volatile("v_fmac_f32_dpp %0, %1, %2 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(mq), "v"(s)); break;
  }
}
// fl(m * s), m from lane e of each quad of mq
__device__ __forceinline__ float xmulq(float mq, float s, int e) {
  float r;
  switch (e) {
    case 0: asm("v_mul_f32_dpp %0, %1, %2 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(mq), "v"(s)); break;
    case 1: asm("v_mul_f32_dpp %0, %1, %2 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(mq), "v"(s)); break;
    case 2: asm("v_mul_f32_dpp %0, %1, %2 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(mq), "v"(s)); break;
    default: asm("v_mul_f32_dpp %0, %1, %2 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(mq), "v"(s)); break;
  }
  return r;
}
// scalar idx (0..15) of a quad-replicated 16-byte load: word c of lane e of a quad is scalar 4 e + c
__device__ __forceinline__ float f4c(const float4& m, int c) { return c == 0 ? m.x : c == 1 ? m.y : c == 2 ? m.z : m.w; }
__device__ __forceinline__ void fmacq16(float& acc, const float4& m, float s, int idx) { fmacq(acc, f4c(m, idx & 3), s, idx >> 2); }
// acc = fma(m@lane k of the 16-lane row, s, acc): two issue cycles, no load (16 x 16 matrices held one column per lane)
__device__ __forceinline__ void fmac_row(float& acc, float m, float s, int k) {
  switch (k) {
    case 0: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 1: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 2: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 3: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 4: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 5: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 6: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 7: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 8: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 9: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 10: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 11: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 12: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 13: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 14: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
    case 15: asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(acc) : "v"(m), "v"(s)); break;
  }
}
// acc = fma(acc@lane k of the row, s, acc) under a partial EXEC mask: fi:1 reads the multiplier from a lane that is
// masked off (without it a lane whose source lane is inactive is not written correctly, probes/probe_dppfi)
__device__ __forceinline__ void fmac_row_self_fi(float& acc, float s, int k) {
  switch (k) {
    case 0: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:0 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 1: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 2: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 3: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:3 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 4: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 5: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:5 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 6: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:6 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 7: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:7 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 8: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:8 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 9: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:9 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 10: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:10 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 11: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:11 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 12: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:12 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 13: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:13 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 14: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:14 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
    case 15: asm volatile("v_fmac_f32_dpp %0, %0, %1 row_share:15 row_mask:0xf bank_mask:0xf fi:1" : "+v"(acc) : "v"(s)); break;
  }
}
// opt-in WMMA products (DeltaArgs::chunk_impl 2): fp16 operands, fp32 accumulation
typedef _Float16 v8h_gdn __attribute__((ext_vector_type(8)));
typedef _Float16 v4h_gdn __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v8f wmma_f16(v8h_gdn a, v8h_gdn b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
// workgroup barrier that waits for this wave's LDS traffic only (no global-load drain, no cache invalidation)
__device__ __forceinline__ void lds_barrier() { asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); }
// a few idle cycles per unit (OPT 1: waves that leave a barrier together issue their operand loads in the same cycles)
__device__ __forceinline__ void stagger(int n) {
#pragma unroll 1
  for (int z = 0; z < n; z++) asm volatile("s_nop 3");
}

// ---------------- prep without a global round trip, same arithmetic as k_delta_prep ----------------
// k_delta_prep writes conv + SiLU to q / k / v, then reads q and k back per key head to normalise them. Here a thread
// holds 8 consecutive channels of a 2048-channel block (16-byte loads; a key head is one 16-lane row), the q and k
// values of a head stay in registers through the norm, and each row of `mixed` is read with wide loads. Per channel:
//   acc = w0 x0, then fma over taps 1..3;  y = acc * rcp(1 + exp2(acc * -log2 e))        (SiLU as the reference compiles it)
// The reference sums y^2 over a head as: lane l = d mod 32 adds d = l, l + 32, l + 64, l + 96 in that order (fma chain
// from +0), then the 32 lane sums go through a xor-1 / 2 / 4 / 8 / 16 tree. With 8 channels per lane, channel
// d = 8 p + e sits in lane p of the row and register e: the chain over d + 32 k runs over lanes p, p + 4, p + 8,
// p + 12 (three shifted fma steps, as the gate prefix sum of the chunk kernel), and the tree is
// ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) over the registers, then lane ^ 1 and lane ^ 2 of lanes 12-15.
__device__ __forceinline__ void xfmac(float& acc, float a, float b) { asm("v_fmac_f32 %0, %1, %2" : "+v"(acc) : "v"(a), "v"(b)); }
__device__ __forceinline__ float xsilu(float acc) {
  float r;
  asm("v_mul_f32 %0, 0xbfb8aa3b, %1\n\tv_exp_f32 %0, %0\n\tv_add_f32 %0, 1.0, %0\n\tv_rcp_f32 %0, %0\n\tv_mul_f32 %0, %1, %0" : "=&v"(r) : "v"(acc));
  return r;
}
// 1 / max(sqrt(x), 1e-12) as the reference compiles it
__device__ __forceinline__ float xinvnorm(float x) {
  float r;
  asm("v_sqrt_f32 %0, %1\n\tv_max_num_f32 %0, 0x2b8cbccc, %0\n\tv_rcp_f32 %0, %0" : "=&v"(r) : "v"(x));
  return r;
}
// s[p] = fma(y[p], y2[p], s[p - 4]) for lanes p >= 4 of each 16-lane row (lanes 0-3 keep s)
__device__ __forceinline__ void chain4(float& s, float y, float y2) {
  asm volatile("v_mov_b32_dpp %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf\n\tv_fmac_f32_dpp %0, %1, %2 quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xe"
               : "+v"(s) : "v"(y), "v"(y2));
}
// per head (16-lane row): sum over 128 channels of y[e] * y2[e] in the reference's order; the result is in every lane
__device__ __forceinline__ float head_sum(const float* y, const float* y2) {
  float s[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    s[e] = 0.f;
    xfmac(s[e], y[e], y2[e]);
  }
#pragma unroll
  for (int k = 1; k < 4; k++) {
#pragma unroll
    for (int e = 0; e < 8; e++) chain4(s[e], y[e], y2[e]);
  }
  float r = xadd(xadd(xadd(s[0], s[1]), xadd(s[2], s[3])), xadd(xadd(s[4], s[5]), xadd(s[6], s[7])));
  asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf" : "=&v"(s[0]) : "v"(r));
  asm volatile("v_add_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf" : "=&v"(r) : "v"(s[0]));
  asm volatile("v_mov_b32_dpp %0, %1 row_share:12 row_mask:0xf bank_mask:0xf" : "=&v"(s[0]) : "v"(r));
  return s[0];
}
// conv + SiLU of the 8 channels c0 .. c0 + 7 of token row m
__device__ __forceinline__ void conv8(const DeltaArgs& a, int m, int C, int c0, float* y) {
  float x[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = m - 3 + i;
    if (r >= 0) {
      load8_bf(a.mixed + (int64_t)r * a.ldm + c0, x[i]);
    } else {
      const float4 lo = *(const float4*)(a.conv_state + (int64_t)(3 + r) * C + c0), hi = *(const float4*)(a.conv_state + (int64_t)(3 + r) * C + c0 + 4);
      x[i][0] = lo.x; x[i][1] = lo.y; x[i][2] = lo.z; x[i][3] = lo.w;
      x[i][4] = hi.x; x[i][5] = hi.y; x[i][6] = hi.z; x[i][7] = hi.w;
    }
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float4 w = *(const float4*)(a.conv_w + (int64_t)(c0 + e) * 4);
    float acc = xmul(w.x, x[0][e]);
    xfmac(acc, w.y, x[1][e]);
    xfmac(acc, w.z, x[2][e]);
    xfmac(acc, w.w, x[3][e]);
    y[e] = xsilu(acc);
  }
}
// One block per token row; requires dk = 128 and key / value widths that are multiples of 2048 channels.
__global__ void __launch_bounds__(256) k_delta_prepx(DeltaArgs a) {
  const int m = blockIdx.x, t = threadIdx.x, lane = t & 31;
  const int KD = a.nk * a.dk, VD = a.nv * a.dv, C = 2 * KD + VD;
  const float qs = rsqrtf((float)a.dk);
#pragma unroll 1
  for (int hb = 0; hb < KD / 2048; hb++) {   // 16 key heads: q and k
    float q[8], k[8];
    conv8(a, m, C, hb * 2048 + 8 * t, q);
    conv8(a, m, C, KD + hb * 2048 + 8 * t, k);
    const float iq = xmul(qs, xinvnorm(head_sum(q, q))), ik = xinvnorm(head_sum(k, k));
#pragma unroll
    for (int e = 0; e < 8; e++) {
      q[e] = xmul(iq, q[e]);
      k[e] = xmul(k[e], ik);
    }
    const float dot = head_sum(q, k);
    float* qo = a.q + (int64_t)m * KD + hb * 2048 + 8 * t;
    float* ko = a.k + (int64_t)m * KD + hb * 2048 + 8 * t;
    *(float4*)qo = float4{q[0], q[1], q[2], q[3]};
    *(float4*)(qo + 4) = float4{q[4], q[5], q[6], q[7]};
    *(float4*)ko = float4{k[0], k[1], k[2], k[3]};
    *(float4*)(ko + 4) = float4{k[4], k[5], k[6], k[7]};
    if ((lane & 15) == 12) a.qk[(int64_t)m * a.nk + hb * 16 + (t >> 4)] = dot;
  }
#pragma unroll 1
  for (int vb = 0; vb < VD / 2048; vb++) {
    float v[8];
    conv8(a, m, C, 2 * KD + vb * 2048 + 8 * t, v);
    float* vo = a.v + (int64_t)m * VD + vb * 2048 + 8 * t;
    *(float4*)vo = float4{v[0], v[1], v[2], v[3]};
    *(float4*)(vo + 4) = float4{v[4], v[5], v[6], v[7]};
  }
  // gates per value head, the reference's statements: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
  for (int h = t; h < a.nv; h += 256) {
    const float av = bf2f(a.ab[(int64_t)m * a.ldab + h]), bv = bf2f(a.ab[(int64_t)m * a.ldab + a.nv + h]);
    a.gates[((int64_t)m * a.nv + h) * 2] = (a.A ? a.A[h] : -__expf(a.A_log[h])) * softplusf_(av + a.dt_bias[h]);
    a.gates[((int64_t)m * a.nv + h) * 2 + 1] = sigmoidf_(bv);
  }
}

// One block of 256 threads per value head; thread (jl = t & 127, g = t >> 7) holds rows [64 g, 64 g + 64) of column jl
// of the state. Phases of a chunk (LDS-only barriers between them):
//   0 stage   the 16 k rows (waves 4-7) and q rows (waves 0-3) of the chunk, loaded by key channel (lane = d), go to
//             LDS row-major; wave 0 lanes 0-15 turn the gates into G (prefix sum through 15 lane
//             shifts: the reference's order), beta, e^G, e^(GL - G)
//   1 dots    waves 0-3, lane (m, i), wave = four l: 128-step chains of k_i.k_l (m = 0) and q_i.k_l (m = 1): k_i / q_i
//             from the lane's own row, k_l[d] quad-replicated -> A and P (row-major);  waves 4-7: x_l = (k_l e^G_l) beta_l
//   2 T       wave 4, lanes 0-15 (lane = column tj of the 16 x 16 matrices, held in registers):
//             T = (I+L)(I+L^2)(I+L^4)(I+L^8) in three rounds with the reference's term ranges;  waves 0-3: x_l = v_l beta_l
//   3 U / W   every wave: acc_i = sum_{l <= i} x_l T[i][l]  (U for waves 0-3 -> us, W for waves 4-7 -> wl)
//   4 products four groups of four tokens i: 64-step chains of W[i] S and q[i] S per thread; waves 4-7 hand their
//             half sums over (pt), waves 0-3 finish v_new (-> us) and o (-> global)
//   5 state   S = e^GL S + sum_l k_l (e^(GL - G_l) v_new_l)
// OPT (compile-time variants for ablation; 0 is the kernel the library launches, the fastest measured):
//   1 waves start phases 4 and 5 a few cycles apart   2 operand loads spread between the multiply-adds instead of in
//   a burst per 16 rows   4 / 16 q operands of phase 4 / k operands of phase 5 from the global rows instead of LDS
//   8 rows requested one chunk ahead and held in registers until the chunk starts
//   32 rows requested one chunk ahead and staged in a second LDS generation after the first product group
//   64 no operand loads inside the product / state loops (timing only, wrong results)
//   256 phase profile (shader cycles per phase and wave into the qk scratch)
//   512 OPT-IN, CHANGES ROUNDING (DeltaArgs::chunk_impl 2, KORAT_GDN_CHUNK=2; never the default): phases 4 and 5 on the
//       WMMA. Wave w owns state columns 16 w .. 16 w + 15 for all 128 rows as 8 fp32 tiles in the WMMA C layout
//       (lane & 15 = column, rows (lane >> 4) * 8 + r), which is also the B layout of the next product, so the state
//       never leaves the wave. Per chunk and wave: W S and q S = 2 x 8 chained WMMAs (A = W / q rows, fp16 copies
//       written in phases 0 and 3), o = e^G (q S) + P v_new = 1 WMMA (C = e^G q S), S = e^GL S + k^T v_new' =
//       8 WMMAs (A = k^T, fp16 copy written in phase 0). Rounded to fp16 (round to nearest even): S, W, q, k, P,
//       v_new and e^(GL - G) v_new as operands; accumulation, the state itself and phases 0-3 stay fp32.
//       No barriers after phase 3 (every wave owns its columns). Not combinable with the ablation bits 1-64.
//   1024 / 2048 / 4096 / 8192 (with 512 only; register-pressure ablations of the WMMA instance, each brings back a spill
//       or more VGPRs): 1024 the lane index of the T inverse not hidden from loop-invariant hoisting (16 identity
//       entries hoisted and spilled), 2048 the final state-store addresses not hidden (64 initial-load addresses kept),
//       4096 both halves of T loaded together in phase 3, 8192 the v rows requested in phase 1 instead of phase 2
//   16384 the next chunk's k / q rows and gates requested at the start of phase 5 (exact path), held in registers only
//       across phase 5 (where the state update keeps ~110 live), so phase 0 stores rows that have arrived; unlike 8 they
//       are not live across the products (the register peak). Data movement only: same bits
//   65536 pre-pass (grid nk x chunks): one chunk and key head per block, phases 0-2 only, the same statements; the dot
//       products once, then A / P / T and the gate vectors of each value head of that key head (up to 2, with 131072
//       up to 4) go to DeltaArgs::pre (kDeltaPreF floats per chunk and value head) instead of the chunk loop
//   32768 the chunk loop of a pre-pass: phases 1-2 replaced by a copy of the chunk's T, P and gates from pre (bits as
//       computed in the loop: the pre-pass runs the same statements); two barriers less per chunk
template <int OPT>
__global__ void __launch_bounds__(256) k_delta_chunkx(DeltaArgs a) {
  constexpr int DK = 128, DV = 128, DH = 64, C = 16;
  constexpr int RS = 528, R8 = 80;   // LDS row strides: 128 floats + 16 B and 16 floats + 16 B (both conflict-free for 16-byte accesses 8 lanes apart)
  constexpr int STG = 2 * C * RS;    // staged k and q rows of one chunk; two generations (chunk parity) with OPT 32
  constexpr bool WM = (OPT & 512) != 0;   // opt-in WMMA products (see above)
  constexpr bool PP = (OPT & 65536) != 0, PRE = (OPT & 32768) != 0;   // pre-pass / chunk loop after it (see above)
  constexpr int RMAX = PP ? ((OPT & 131072) ? 4 : 2) : 1;               // pre-pass: value heads per key head (LDS sets)
  static_assert(!(PP || PRE) || (!WM && !(OPT & (8 | 32 | 64))), "pre-pass bits combine with 16384 and 256 only");
  static_assert(!(PP && PRE), "pre-pass and its chunk loop are separate instances");
  static_assert(!WM || (OPT & 127) == 0, "OPT 512 does not combine with the ablation bits");
  static_assert(WM || (OPT & (1024 | 2048 | 4096 | 8192)) == 0, "bits 1024-8192 are ablations of OPT 512");
  constexpr int HRS = 272, KRS = 48;  // WMMA path: fp16 row strides of W / q [16][128] and k^T [128][16], P [16][16] (conflict-free fragment loads)
  constexpr int KS = 0, QS = KS + C * RS, WL = ((OPT & 32) ? 2 : 1) * STG, US = WL + (WM || PP ? 0 : C * 512), PT = US + (PP ? 0 : 128 * R8);
  constexpr int AR = PT + (WM || PP ? 0 : 4 * 2048), TC = AR + C * R8, PR = TC + C * R8, GS = PR + C * R8;
  constexpr int QH = GS + 256, WH = QH + C * HRS, KTH = WH + C * HRS, PH = KTH + DK * KRS;   // WMMA path only
  constexpr int HSTR = GS + 256 - AR;   // pre-pass: AR / TC / PR / gates of value head ev at + ev * HSTR
  constexpr int LDS_BYTES = WM ? PH + C * KRS : GS + 256 + (RMAX - 1) * HSTR;
  constexpr int GB = GS + 64, GE = GS + 128, GD = GS + 192;   // Gs | beta | e^G | e^(GL - G)
  __shared__ float lds_f[LDS_BYTES / 4];
  char* const lds = (char*)lds_f;
#define LF(off) (*(const float*)(lds + (off)))
#define LF4(off) (*(const float4*)(lds + (off)))
#define LS(off, v) (*(float*)(lds + (off)) = (v))
#define LS4(off, v) (*(float4*)(lds + (off)) = (v))
#define FENCE __builtin_amdgcn_sched_barrier(0)
  const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = __builtin_amdgcn_readfirstlane(t >> 5);
  const int g = w >> 2, jl = t & 127, q4 = (lane & 3) * 4, q16 = (lane & 3) * 16;
  const int kh = PP ? h : a.v_tiled ? h % a.nk : h / (a.nv / a.nk);   // (PP: block x is the key head)
  const int NR = PP ? a.nv / a.nk : 1;                                    // value heads of this block (launcher: <= RMAX)
#define HV(ev) (PP ? (a.v_tiled ? kh + (ev) * a.nk : kh * NR + (ev)) : h)   // value head of set ev
  // global rows are addressed as kernel-argument pointer + 32-bit byte offset (uniform part + lane part): the launch
  // site keeps M below 2^17 rows, so every offset fits and no per-lane 64-bit pointer has to stay in registers
  const unsigned KDB = (unsigned)a.nk * DK * 4, VDB = (unsigned)a.nv * DV * 4, GAB = (unsigned)a.nv * 8;   // bytes per token row
#define GF(base, off) (*(const float*)((const char*)(base) + (unsigned)(off)))
#define GF4(base, off) (*(const float4*)((const char*)(base) + (unsigned)(off)))
#define GS_(base, off, v) (*(float*)((char*)(base) + (unsigned)(off)) = (v))
  float S[DH];
  const unsigned so = ((unsigned)h * DK + g * DH) * DV * 4 + jl * 4;              // state column of this thread
  v8f Sv[8];                                     // WMMA path: tile db = state rows 16 db + hr + r of column jc
  const int jc = (w << 4) + (lane & 15), hr = (lane >> 4) * 8;
  if constexpr (WM) {
#pragma unroll
    for (int db = 0; db < 8; db++) {
#pragma unroll
      for (int r = 0; r < 8; r++) Sv[db][r] = GF(a.state, (((unsigned)h * DK + db * 16 + hr + r) * DV + jc) * 4);
    }
  } else if constexpr (!PP) {
#pragma unroll
    for (int i = 0; i < DH; i++) S[i] = GF(a.state, so + i * (DV * 4));
  }
  uint32_t pc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, tp = (OPT & 256) ? __builtin_amdgcn_s_getreg((31 << 11) | 29) : 0;
#define PROF_T(k)                                                                                                     \
  if (OPT & 256) {                                                                                                    \
    const uint32_t now_ = __builtin_amdgcn_s_getreg((31 << 11) | 29);                                                 \
    pc[k] += now_ - tp;                                                                                               \
    tp = now_;                                                                                                        \
  }
  const int nchunks = a.M / C;
  // rows of a chunk by key channel: 16 k (waves 4-7) or q (waves 0-3) values per thread, the gates on wave 0
  float R16[16];
  float2 GBn = float2{0.f, 0.f};
  float4 PV4 = float4{0.f, 0.f, 0.f, 0.f};   // PRE: this thread's 16 bytes of the chunk's pre-pass record (threads 0-143)
  // PRE / PP: LDS home of 16-byte piece t of a pre-pass record: T by column (TC), P by row (PR), then G, beta, e^G, e^(GL - G)
#define PRE_LO(t_) ((t_) < 64 ? TC + ((t_) >> 2) * R8 + 16 * ((t_) & 3) : (t_) < 128 ? PR + (((t_) - 64) >> 2) * R8 + 16 * ((t_) & 3) : GS + 16 * ((t_) - 128))
  const int pre_lo = PRE_LO(t);
#define ROWS_REQ(chn)                                                                                                 \
  {                                                                                                                   \
    const unsigned kbn = (unsigned)(chn) * C * KDB + (unsigned)kh * DK * 4 + jl * 4;                                  \
    _Pragma("unroll") for (int l = 0; l < C; l++) R16[l] = GF(g ? a.k : a.q, kbn + l * KDB);                          \
    if (!PRE && w < NR && lane < 16) GBn = *(const float2*)((const char*)a.gates + (unsigned)((unsigned)(chn) * C * GAB + lane * GAB + HV(w) * 8)); \
    if (PRE && t < 144) PV4 = GF4(a.pre, ((unsigned)(chn) * a.nv + h) * (kDeltaPreF * 4u) + 16 * t);                 \
    FENCE;                                                                                                            \
  }
  if (OPT & (8 | 32 | 16384)) ROWS_REQ(0);
#pragma unroll 1
  for (int ch = PP ? (int)blockIdx.y : 0; ch < (PP ? (int)blockIdx.y + 1 : nchunks); ch++) {
    const unsigned kb = (unsigned)ch * C * KDB + (unsigned)kh * DK * 4;          // k / q: + l * KDB + 4 d
    const unsigned vb = (unsigned)ch * C * VDB + (unsigned)h * DV * 4;           // v / o: + l * VDB + 4 j
    lds_barrier();
    PROF_T(7);
    // ---- phase 0: k / q rows to LDS, gates
    float X16[16];   // x_l of phase 3 (per thread: lane = d for waves 4-7, lane = j for waves 0-3)
    const int sb = (OPT & 32) ? (ch & 1) * STG : 0;      // this chunk's generation of the staged rows
    if (!(OPT & (8 | 32 | 16384))) ROWS_REQ(ch);
    if (!(OPT & 32) || ch == 0) {
      const int o = sb + (g ? KS : QS) + 4 * jl;
#pragma unroll
      for (int l = 0; l < C; l++) {
        LS(o + l * RS, R16[l]);
        X16[l] = R16[l];
      }
      if constexpr (WM) {   // fp16 copies: q rows (row-major, A operand of q S), k^T (A operand of the state update)
        if (g == 0) {
#pragma unroll
          for (int l = 0; l < C; l++) *(_Float16*)(lds + QH + l * HRS + 2 * jl) = (_Float16)R16[l];
        } else {
          v8h_gdn k0, k1;
#pragma unroll
          for (int l = 0; l < 8; l++) { k0[l] = (_Float16)R16[l]; k1[l] = (_Float16)R16[l + 8]; }
          *(v8h_gdn*)(lds + KTH + jl * KRS) = k0;
          *(v8h_gdn*)(lds + KTH + jl * KRS + 16) = k1;
        }
      }
    } else if (g) {   // staged during the previous chunk: the k values of this thread's key channel
#pragma unroll
      for (int l = 0; l < C; l++) X16[l] = LF(sb + KS + l * RS + 4 * jl);
    }
    if (PRE && t < 144) LS4(pre_lo, PV4);
    if (!PRE && w < NR && lane < 16) {   // lane = token l of the chunk (PP: wave w = value head set w)
      const int hs = PP ? w * HSTR : 0;
      float G = GBn.x;           // G_l = ((g_0 + g_1) + ...) + g_l: lane l takes lane l - 1's sum and adds its own gate
#pragma unroll
      for (int s = 0; s < C - 1; s++) asm volatile("v_add_f32_dpp %0, %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf" : "+v"(G) : "v"(GBn.x));
      const float GL = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(G), C - 1));
      LS(hs + GS + 4 * lane, G);
      LS(hs + GB + 4 * lane, GBn.y);
      LS(hs + GE + 4 * lane, xexp(G));
      LS(hs + GD + 4 * lane, xexp(xsub(GL, G)));
    }
    lds_barrier();
    PROF_T(0);
    // ---- phase 1: dots (waves 0-3), x_l for W (waves 4-7)
    float V16[16];   // v rows of the chunk (waves 0-3), requested here and used in phase 2
    if (g == 0) {
      if constexpr (!PP && (!WM || (OPT & 8192))) {   // (the WMMA instance requests them in phase 2, behind the T inverse: fewer live registers here)
#pragma unroll
        for (int l = 0; l < C; l++) V16[l] = GF(a.v, vb + l * VDB + jl * 4);
      }
      FENCE;
      if constexpr (!PRE) {   // (PRE: A and P came with the pre-pass record)
      const int m = lane >> 4, i = lane & 15;
      const int xo = sb + (m ? QS : KS) + i * RS;       // the lane's own row: k_i or q_i, 16 B = 4 key channels
      const int lo = sb + KS + (4 * w) * RS + q16;      // k_l quad-replicated, l = 4 w + e: + e * RS + 64 * block
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      float4 xa[4], la[4], xb[4], lb[4];
#define DOT_LOAD(X, L, blk)                                                                                           \
  {                                                                                                                   \
    _Pragma("unroll") for (int u = 0; u < 4; u++) {                                                                   \
      X[u] = LF4(xo + 64 * (blk) + 16 * u);                                                                           \
      L[u] = LF4(lo + u * RS + 64 * (blk));                                                                           \
    }                                                                                                                 \
    FENCE;                                                                                                            \
  }
#define DOT_FMA(X, L)                                                                                                 \
  {                                                                                                                   \
    _Pragma("unroll") for (int dd = 0; dd < 16; dd++) {                                                               \
      _Pragma("unroll") for (int e = 0; e < 4; e++) fmacq16(acc[e], L[e], f4c(X[dd >> 2], dd & 3), dd);               \
    }                                                                                                                 \
    FENCE;                                                                                                            \
  }
      DOT_LOAD(xa, la, 0);
#pragma unroll 1
      for (int blk = 0; blk < 8; blk += 2) {   // 16 key channels per block, the next block's operands loaded ahead
        DOT_LOAD(xb, lb, blk + 1);
        DOT_FMA(xa, la);
        DOT_LOAD(xa, la, (blk + 2) & 7);       // the last one reloads block 0 and is not used
        DOT_FMA(xb, lb);
      }
#undef DOT_LOAD
#undef DOT_FMA
#pragma unroll 1
      for (int ev = 0; ev < NR; ev++) {   // (PP: the same dot products for each value head of the key head)
      const int hs = PP ? ev * HSTR : 0;
      const float gi = LF(hs + GS + 4 * i), bi = LF(hs + GB + 4 * i);
      const float4 gl = LF4(hs + GS + 16 * w);          // G_l, l = 4 w + e (same address in every lane)
      float r[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int l = 4 * w + e;
        const float dec = xexp(xsub(gi, f4c(gl, e)));
        // A[i][l] = (dec * -da) * beta_i for l < i, else +0;  P[i][l] = dec * dp (read for l <= i only)
        const float am = l < i ? xmul(xmul(dec, -acc[e]), bi) : 0.f;
        const float pm = xmul(dec, acc[e]);
        r[e] = m ? pm : am;
      }
      LS4(hs + (m ? PR : AR) + i * R8 + 16 * w, (float4{r[0], r[1], r[2], r[3]}));
      if constexpr (WM) {   // fp16 P with zeros above the diagonal (A operand of P v_new)
        if (m) {
          v4h_gdn ph;
#pragma unroll
          for (int e = 0; e < 4; e++) ph[e] = 4 * w + e <= i ? (_Float16)r[e] : (_Float16)0.f;
          *(v4h_gdn*)(lds + PH + i * KRS + 8 * w) = ph;
        }
      }
      }   // ev
      }   // !PRE
    } else if constexpr (!PP) {
      float eq[4], bq[4];
#pragma unroll
      for (int c = 0; c < 4; c++) {
        eq[c] = LF(GE + 16 * c + q4);
        bq[c] = LF(GB + 16 * c + q4);
      }
#pragma unroll
      for (int l = 0; l < C; l++) X16[l] = xmulq(bq[l >> 2], xmulq(eq[l >> 2], X16[l], l & 3), l & 3);
    }
    if constexpr (!PRE) lds_barrier();   // (PRE: phase 2 reads nothing phase 1 writes)
    PROF_T(1);
    // ---- phase 2: T (wave 4, lanes 0-15), x_l for U (waves 0-3)
    if (g == 0) {
      if constexpr (!PP) {   // (the pre-pass needs only T)
      if constexpr (WM && !(OPT & 8192)) {
#pragma unroll
        for (int l = 0; l < C; l++) V16[l] = GF(a.v, vb + l * VDB + jl * 4);
      }
      float bq[4];
#pragma unroll
      for (int c = 0; c < 4; c++) bq[c] = LF(GB + 16 * c + q4);
#pragma unroll
      for (int l = 0; l < C; l++) X16[l] = xmulq(bq[l >> 2], V16[l], l & 3);
      }
    } else if (!PRE && w >= 4 && w < 4 + NR && lane < 16) {   // (PP: wave 4 + ev for value head set ev)
      const int tj = lane, hs = PP ? (w - 4) * HSTR : 0;
      float A[C], T[C];
#pragma unroll
      for (int k = 0; k < C; k++) A[k] = LF(hs + AR + k * R8 + 4 * tj);       // own column: A[k][tj]
      int tjx = tj;   // the WMMA instance hides tj from loop-invariant hoisting: 16 identity entries were hoisted and spilled
      if constexpr (WM && !(OPT & 1024)) asm volatile("" : "+v"(tjx));
#pragma unroll
      for (int k = 0; k < C; k++) T[k] = xadd(A[k], k == tjx ? 1.f : 0.f);
#pragma unroll 1
      for (int round = 0; round < 3; round++) {
        float X[C];
#pragma unroll
        for (int k = 0; k < C; k++) X[k] = 0.f;
        // X[ti][tj] = sum_{tj < k < ti} A[ti][k] A[k][tj], ascending k from +0; A[ti][k] is lane k of the register of
        // row ti. No lane mask: for k <= tj the own column entry A[k][tj] is exactly +0 and those terms come before
        // every term of the range, when the sum is still +0 (+0 + (+-0) = +0); all entries are finite (|A| <= 1).
#pragma unroll
        for (int k = 1; k < C - 1; k++) {
#pragma unroll
          for (int ti = k + 1; ti < C; ti++) fmac_row(X[ti], A[ti], A[k], k);
        }
        // T[ti][tj] += sum_{tj < k <= ti} T[ti][k] X[k][tj] with the previous round's T on the right: lane k of the
        // register of row ti still holds it at step k (lane k only changes in steps > k). The sum starts from a T
        // that may be -0, so lanes outside the range are masked off.
#pragma unroll
        for (int k = 1; k < C; k++) {
          if (tj < k) {
#pragma unroll
            for (int ti = k; ti < C; ti++) fmac_row_self_fi(T[ti], X[k], k);
          }
        }
#pragma unroll
        for (int k = 0; k < C; k++) A[k] = X[k];
      }
#pragma unroll
      for (int b = 0; b < 4; b++) LS4(hs + TC + tj * R8 + 16 * b, (float4{T[4 * b], T[4 * b + 1], T[4 * b + 2], T[4 * b + 3]}));   // column tj
    }
    if constexpr (!PRE) lds_barrier();   // (PRE: T came with the record in phase 0)
    PROF_T(2);
    if constexpr (PP) {   // pre-pass: the chunk's record (T by column, P by row, G / beta / e^G / e^(GL - G)) -> pre
      for (int x = t; x < 144 * NR; x += 256) {
        const int ev = x / 144, tt = x - 144 * ev;
        *(float4*)((char*)a.pre + ((unsigned)ch * a.nv + HV(ev)) * (kDeltaPreF * 4u) + 16 * tt) = LF4(ev * HSTR + PRE_LO(tt));
      }
      return;
    }
    // ---- phase 3: U (waves 0-3) / W (waves 4-7): acc_i = x_0 T[i][0], then fma over l = 1..i (T[i][i] = 1)
    {
      float acc[C];
#pragma unroll
      for (int i = 0; i < C; i++) acc[i] = -0.f;      // fma onto -0 = the plain product of the first term
      float4 ra[8], rb[8];
#pragma unroll
      for (int l = 0; l < 8; l++) ra[l] = LF4(TC + l * R8 + q16);       // T[i][l], i = 0..15
      FENCE;
      if constexpr (!WM || (OPT & 4096)) {   // (the WMMA instance loads the second half after the first: 32 registers less at its peak)
#pragma unroll
        for (int l = 0; l < 8; l++) rb[l] = LF4(TC + (l + 8) * R8 + q16);
        FENCE;
      }
#pragma unroll
      for (int l = 0; l < 8; l++) {
#pragma unroll
        for (int i = l; i < C; i++) fmacq16(acc[i], ra[l], X16[l], i);
      }
      FENCE;
      if constexpr (WM && !(OPT & 4096)) {
#pragma unroll
        for (int l = 0; l < 8; l++) rb[l] = LF4(TC + (l + 8) * R8 + q16);
        FENCE;
      }
#pragma unroll
      for (int l = 8; l < C; l++) {
#pragma unroll
        for (int i = l; i < C; i++) fmacq16(acc[i], rb[l - 8], X16[l], i);
      }
      if (g && WM) {
#pragma unroll
        for (int i = 0; i < C; i++) *(_Float16*)(lds + WH + i * HRS + 2 * jl) = (_Float16)acc[i];
      } else if (g) {
#pragma unroll
        for (int i = 0; i < C; i++) LS(WL + i * 512 + 4 * jl, acc[i]);
      } else {
#pragma unroll
        for (int b = 0; b < 4; b++) LS4(US + jl * R8 + 16 * b, (float4{acc[4 * b], acc[4 * b + 1], acc[4 * b + 2], acc[4 * b + 3]}));
      }
    }
    lds_barrier();
    PROF_T(3);
    if constexpr (WM) {
      // ---- phases 4 + 5 on the WMMA (opt-in): every wave its own 16 state columns, no barriers. Fragments are loaded
      // two tiles ahead and the fp16 copy of a state tile is made right before its WMMAs (register pressure).
      const int ar = lane & 15, ak = (lane >> 4) * 16;   // A fragment: row, byte offset of the K half
      v8h_gdn fw[8], fq[8], fk[8];
#define WM_LDWQ(db_) { fw[db_] = *(const v8h_gdn*)(lds + WH + ar * HRS + (db_) * 32 + ak); fq[db_] = *(const v8h_gdn*)(lds + QH + ar * HRS + (db_) * 32 + ak); }
#define WM_LDK(db_) { fk[db_] = *(const v8h_gdn*)(lds + KTH + ((db_) * 16 + ar) * KRS + ak); }
      WM_LDWQ(0);
      WM_LDWQ(1);
      FENCE;
      v8f ws = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, qsv = ws;
#pragma unroll
      for (int db = 0; db < 8; db++) {
        v8h_gdn sh;
#pragma unroll
        for (int r = 0; r < 8; r++) sh[r] = (_Float16)Sv[db][r];
        if (db + 2 < 8) WM_LDWQ(db + 2);
        ws = wmma_f16(fw[db], sh, ws);
        qsv = wmma_f16(fq[db], sh, qsv);
        FENCE;
      }
      PROF_T(4);
      const float4 u0 = LF4(US + jc * R8 + 4 * hr), u1 = LF4(US + jc * R8 + 4 * hr + 16);
      const float4 e0 = LF4(GE + 4 * hr), e1 = LF4(GE + 4 * hr + 16), d0 = LF4(GD + 4 * hr), d1 = LF4(GD + 4 * hr + 16);
      const v8h_gdn fp = *(const v8h_gdn*)(lds + PH + ar * KRS + ak);
      WM_LDK(0);
      WM_LDK(1);
      FENCE;
      const float uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      const float ee[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
      const float dd[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      v8f oc;
      v8h_gdn vh, vph;
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const float vn = uu[r] - ws[r];   // v_new of token hr + r, column jc
        oc[r] = ee[r] * qsv[r];
        vh[r] = (_Float16)vn;
        vph[r] = (_Float16)(dd[r] * vn);
      }
      const v8f ov = wmma_f16(fp, vh, oc);
      FENCE;
#pragma unroll
      for (int r = 0; r < 8; r++) GS_(a.o, vb + (hr + r) * VDB + jc * 4, ov[r]);
      PROF_T(5);
      const float eL = LF(GE + 4 * (C - 1));
#pragma unroll
      for (int db = 0; db < 8; db++) {
        if (db + 2 < 8) WM_LDK(db + 2);
        Sv[db] = wmma_f16(fk[db], vph, Sv[db] * eL);
        FENCE;
      }
#undef WM_LDWQ
#undef WM_LDK
    } else {
    // ---- phase 4: W S and q S in four groups of four tokens; v_new and o by waves 0-3
    // Operands of 16 state rows at a time, quad-replicated 16-byte loads, issued while the previous 16 rows are
    // multiplied (sets A / B alternate; A is carried into the next group).
    float4 wa[4], qa[4], wb[4], qb[4];
    const int wo0 = WL + g * 256 + q16;                                          // + i * 512 + 64 * b
    const int ql0 = sb + QS + g * 256 + q16;                                     // + i * RS + 64 * b
    const unsigned qo0 = kb + g * 256 + q16;                                     // + i * KDB + 64 * b
#define PR_LD1(WR, QR, i0_, b, j)                                                                                     \
  {                                                                                                                   \
    const int x_ = (j) >> 1;                                                                                          \
    if (((j) & 1) == 0) WR[x_] = LF4(wo0 + ((i0_) + x_) * 512 + 64 * (b));                                            \
    else if (OPT & 4) QR[x_] = GF4(a.q, qo0 + ((i0_) + x_) * KDB + 64 * (b));                                         \
    else QR[x_] = LF4(ql0 + ((i0_) + x_) * RS + 64 * (b));                                                            \
    FENCE;                                                                                                            \
  }
#define PR_BLK(WR, QR, b, WN, QN, in_, bn)                                                                            \
  {                                                                                                                   \
    if (!(OPT & 66)) { _Pragma("unroll") for (int j = 0; j < 8; j++) PR_LD1(WN, QN, in_, bn, j); }                    \
    _Pragma("unroll") for (int s = 0; s < 16; s++) {                                                                  \
      if ((OPT & 2) && !(OPT & 64) && s < 8) PR_LD1(WN, QN, in_, bn, s);                                              \
      _Pragma("unroll") for (int x = 0; x < 4; x++) {                                                                 \
        fmacq16(pw[x], WR[x], S[16 * (b) + s], s);                                                                    \
        fmacq16(pq[x], QR[x], S[16 * (b) + s], s);                                                                    \
      }                                                                                                               \
      FENCE;                                                                                                          \
    }                                                                                                                 \
  }
#pragma unroll
    for (int j = 0; j < 8; j++) PR_LD1(wa, qa, 0, 0, j);
    if (OPT & 64) {   // timing-only ablation (wrong results): no operand loads inside the product and state loops
#pragma unroll
      for (int x = 0; x < 4; x++) { wb[x] = wa[x]; qb[x] = qa[x]; }
    }
#pragma unroll 1
    for (int it = 0; it < 4; it++) {
      const int i0 = 4 * it, i1 = (i0 + 4) & 15;
      float pw[4], pq[4];
#pragma unroll
      for (int x = 0; x < 4; x++) pw[x] = pq[x] = -0.f;
      if (OPT & 1) stagger(w);
      if (it == 0 && (OPT & 8)) ROWS_REQ(ch + 1 < nchunks ? ch + 1 : ch);        // next chunk's rows (last chunk: again its own)
      if (it == 0 && (OPT & 32) && ch + 1 < nchunks) ROWS_REQ(ch + 1);           // requested here, stored to LDS after this group
      PR_BLK(wa, qa, 0, wb, qb, i0, 1);
      PR_BLK(wb, qb, 1, wa, qa, i0, 2);
      PR_BLK(wa, qa, 2, wb, qb, i0, 3);
      PR_BLK(wb, qb, 3, wa, qa, i1, 0);      // next group's first rows (the last group reloads tokens 0-3, unused)
      if (it == 0 && (OPT & 32) && ch + 1 < nchunks) {   // the next chunk's rows have had 512 multiply-adds to arrive
        const int o = (((ch + 1) & 1) * STG) + (g ? KS : QS) + 4 * jl;
#pragma unroll
        for (int l = 0; l < C; l++) LS(o + l * RS, R16[l]);
      }
      const int po = PT + (it & 1) * 4096 + 16 * jl;                             // p1[4] of the thread, p2[4] at + 2048
      if (g == 1) {
        LS4(po, (float4{pw[0], pw[1], pw[2], pw[3]}));
        LS4(po + 2048, (float4{pq[0], pq[1], pq[2], pq[3]}));
      }
      PROF_T(4);
      lds_barrier();
      if (g == 0) {   // (these waves run ahead of waves 4-7 on their SIMDs: loads are issued where they are needed)
        const int uo = US + jl * R8;
        float vn[4], o[4];
        {
          const float4 p0 = LF4(po), p1 = LF4(po + 2048), uu = LF4(uo + 16 * it);
          const float egq = LF(GE + 4 * i0 + q4);                                // e^G_i, i = i0 + quad lane
#pragma unroll
          for (int x = 0; x < 4; x++) {
            vn[x] = xsub(f4c(uu, x), xadd(pw[x], f4c(p0, x)));
            o[x] = xmulq(egq, xadd(f4c(p1, x), pq[x]), x);
          }
        }
        LS4(uo + 16 * it, (float4{vn[0], vn[1], vn[2], vn[3]}));
        // o_i += sum_{l <= i} P[i][l] v_new_l, ascending l: earlier groups (blocks of four l), then this group
        if (it > 0) {
          float4 prow[4];
#pragma unroll
          for (int x = 0; x < 4; x++) prow[x] = LF4(PR + (i0 + x) * R8 + q16);   // P[i0 + x][l], l = 0..15 (quad-replicated)
#pragma unroll
          for (int lb = 0; lb < 3; lb++) {
            if (lb < it) {
              const float4 vl = LF4(uo + 16 * lb);                               // v_new of an earlier group
#pragma unroll
              for (int u = 0; u < 4; u++) {
#pragma unroll
                for (int x = 0; x < 4; x++) fmacq16(o[x], prow[x], f4c(vl, u), 4 * lb + u);
              }
            }
          }
        }
        {
          float4 ptail[4];
#pragma unroll
          for (int x = 0; x < 4; x++) ptail[x] = LF4(PR + (i0 + x) * R8 + 16 * it);   // P[i0 + x][i0 + u], u = 0..3 (same in every lane)
#pragma unroll
          for (int u = 0; u < 4; u++) {
#pragma unroll
            for (int x = u; x < 4; x++) fmacq(o[x], f4c(ptail[x], u), vn[u], 0);
          }
        }
#pragma unroll
        for (int x = 0; x < 4; x++) GS_(a.o, vb + (i0 + x) * VDB + jl * 4, o[x]);
      }
      PROF_T(5);
    }
#undef PR_LD1
#undef PR_BLK
    lds_barrier();
    // ---- phase 5: S = e^GL S + sum_l k_l (e^(GL - G_l) v_new_l), l ascending per element
    if (OPT & 16384) ROWS_REQ(ch + 1 < nchunks ? ch + 1 : ch);   // the next chunk's rows (last chunk: again its own, unused)
    {
      const float eL = LF(GE + 4 * (C - 1));
#pragma unroll
      for (int d = 0; d < DH; d++) S[d] = xmul(S[d], eL);
      const unsigned ko = kb + g * 256 + q16;                                    // global: + l * KDB + 64 * b
      const int kl0 = sb + KS + g * 256 + q16;                                   // LDS: + l * RS + 64 * b
      const int uo = US + jl * R8;
      float4 ka[4], kc[4];
      float va, vc, ua, uc, da, dc;
#define ST_LD1(KQ, U, D, l, j)                                                                                        \
  {                                                                                                                   \
    if ((j) < 4 && (OPT & 16)) KQ[(j) & 3] = GF4(a.k, ko + (l) * KDB + 64 * (j));                                     \
    else if ((j) < 4) KQ[(j) & 3] = LF4(kl0 + (l) * RS + 64 * (j));                                                   \
    else { U = LF(uo + 4 * (l)); D = LF(GD + 4 * (l)); }                                                              \
    FENCE;                                                                                                            \
  }
#define ST_BLK(KQ, V, KN, UN, DN, VN, ln)                                                                             \
  {                                                                                                                   \
    if (!(OPT & 66)) { _Pragma("unroll") for (int j = 0; j < 5; j++) ST_LD1(KN, UN, DN, ln, j); }                     \
    _Pragma("unroll") for (int b = 0; b < 4; b++) {                                                                   \
      _Pragma("unroll") for (int s = 0; s < 16; s++) {                                                                \
        if ((OPT & 2) && !(OPT & 64) && b < 2 && (s & 7) == 0) ST_LD1(KN, UN, DN, ln, 2 * b + (s >> 3));              \
        if ((OPT & 2) && !(OPT & 64) && b == 2 && s == 0) ST_LD1(KN, UN, DN, ln, 4);                                  \
        fmacq16(S[16 * b + s], KQ[b], V, s);                                                                          \
      }                                                                                                               \
      FENCE;                                                                                                          \
    }                                                                                                                 \
    if (!(OPT & 64)) VN = xmul(DN, UN);                                                                               \
  }
#pragma unroll
      for (int j = 0; j < 5; j++) ST_LD1(ka, ua, da, 0, j);
      va = xmul(da, ua);
      if (OPT & 64) {
        vc = va;
#pragma unroll
        for (int b = 0; b < 4; b++) kc[b] = ka[b];
      }
      if (OPT & 1) stagger(w);
#pragma unroll 1
      for (int l = 0; l < C; l += 2) {
        ST_BLK(ka, va, kc, uc, dc, vc, l + 1);
        ST_BLK(kc, vc, ka, ua, da, va, (l + 2) & (C - 1));       // the last one reloads token 0 and is not used
      }
#undef ST_LD1
#undef ST_BLK
    }
    }   // exact phases 4 / 5
    PROF_T(6);
  }
  if constexpr (WM) {
    int jcx = jc, hrx = hr;   // opaque: otherwise the 64 addresses of the initial loads are kept (spilled) for these stores
    if constexpr (!(OPT & 2048)) asm volatile("" : "+v"(jcx), "+v"(hrx));
#pragma unroll
    for (int db = 0; db < 8; db++) {
#pragma unroll
      for (int r = 0; r < 8; r++) GS_(a.state, (((unsigned)h * DK + db * 16 + hrx + r) * DV + jcx) * 4, Sv[db][r]);
    }
  } else if constexpr (!PP) {
#pragma unroll
    for (int i = 0; i < DH; i++) GS_(a.state, so + i * (DV * 4), S[i]);
  }
  if ((OPT & 256) && lane == 0) {   // profile build: shader cycles per phase of this wave into the (unused) qk scratch
#pragma unroll
    for (int k = 0; k < 8; k++) ((uint32_t*)a.qk)[h * 64 + w * 8 + k] = pc[k];
  }
#undef PROF_T
#undef ROWS_REQ
#undef HV
#undef PRE_LO
#undef GF
#undef GF4
#undef GS_
#undef LF
#undef LF4
#undef LS
#undef LS4
#undef FENCE
}

// ---------------- chunk loop after the pre-pass, hand-allocated (gen_gdn_chunk.py -> gdn_chunk.inc) ----------------
// The sequential part of k_delta_chunkx<32768 | 16384> (stage, U / W, products, v_new / o, state update; T, P and the
// gates from the pre-pass record) as two inline-asm programs (waves 0-3 / 4-7) with the same fp32 operations in the
// same order per value: same bits. Shapes: nk * dk = 2048 with dk = dv = 128, nv * dv 4096 or 6144 (delta_chunka_ok).
// LDS is dynamic (GDN_ASM_LDS_BYTES at launch): the kernel's only LDS, so it starts at address 0 as the asm assumes.
// 2026-12-10: ~11.3k shader cycles per 16-token chunk (compiled loop ~18.7k); pre-pass + this = 0.68-0.73 of
// k_delta_chunkx<16384> at M 512-4096; 9B / 35B logits byte-identical. KORAT_GDN_NOASM=1: the compiled loop.
#include "gdn_chunk.inc"
template <int KD, int VD, bool PROF = false>   // PROF: shader cycles per phase and wave into the (unused) qk scratch
__global__ void __launch_bounds__(256) k_delta_chunka(DeltaArgs a) {
  const int h = blockIdx.x, t = threadIdx.x, g = __builtin_amdgcn_readfirstlane(t >> 7);
  const int kh = a.v_tiled ? h % a.nk : h / (a.nv / a.nk);
  const float* kq = g ? a.k : a.q;
  const unsigned khoff = (unsigned)kh * 512u, hoff = (unsigned)h * 512u, stoff = ((unsigned)h * 128u + (unsigned)g * 64u) * 512u;
  const float* pre = a.pre + (int64_t)h * kDeltaPreF;
  const int nch = a.M / 16;
  float* const pprof = a.qk + h * 64 + __builtin_amdgcn_readfirstlane(t >> 5) * 8;
#define GDN_ASM_IN [pkq] "s"(kq), [pv] "s"(a.v), [po] "s"(a.o), [pst] "s"(a.state), [ppre] "s"(pre), [nch] "s"(nch), \
    [khoff] "s"(khoff), [hoff] "s"(hoff), [stoff] "s"(stoff), [pprof] "s"(pprof), "{v0}"(t)
  if constexpr (PROF) {
    static_assert(KD == 2048 && VD == 4096, "profile build: one shape");
    if (g == 0) asm volatile(GDN_ASM_G0P_2048_4096 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
    else asm volatile(GDN_ASM_G1P_2048_4096 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
  } else if constexpr (KD == 2048 && VD == 4096) {
    if (g == 0) asm volatile(GDN_ASM_G0_2048_4096 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
    else asm volatile(GDN_ASM_G1_2048_4096 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
  } else {
    static_assert(KD == 2048 && VD == 6144, "gen_gdn_chunk.py VARIANTS");
    if (g == 0) asm volatile(GDN_ASM_G0_2048_6144 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
    else asm volatile(GDN_ASM_G1_2048_6144 : : GDN_ASM_IN : GDN_ASM_CLOBBERS);
  }
#undef GDN_ASM_IN
}
static bool delta_chunka_ok(const DeltaArgs& a) {
  return a.dk == 128 && a.dv == 128 && a.nk * a.dk == 2048 && (a.nv * a.dv == 4096 || a.nv * a.dv == 6144);
}
static void delta_chunka(const DeltaArgs& f, hipStream_t st) {
  if (f.nv * f.dv == 4096) hipLaunchKernelGGL((k_delta_chunka<2048, 4096>), dim3(f.nv), dim3(256), GDN_ASM_LDS_BYTES, st, f);
  else hipLaunchKernelGGL((k_delta_chunka<2048, 6144>), dim3(f.nv), dim3(256), GDN_ASM_LDS_BYTES, st, f);
}

// gated RMSNorm per (token, value head): rms(o) * w * silu(z) -> bf16. One wave per (token, head).
__global__ void __launch_bounds__(256) k_delta_norm(DeltaArgs a) {
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= a.M * a.nv) return;
  const int m = wid / a.nv, h = wid % a.nv;
  const float* o = a.o + (int64_t)m * a.nv * a.dv + h * a.dv;
  float ss = 0.f;
  for (int d = lane; d < a.dv; d += 32) ss += o[d] * o[d];
  ss = wave_sum(ss);
  const float rs = rsqrtf(ss / a.dv + a.eps);
  for (int d = lane; d < a.dv; d += 32) {
    const float z = bf2f(a.z[(int64_t)m * a.ldz + h * a.dv + d]);
    a.out[(int64_t)m * a.ldo + h * a.dv + d] = f2bf(o[d] * rs * a.norm_w[d] * (a.gate_sigmoid ? sigmoidf_(z) : silu(z)));
  }
}

// ---------------- per-head RMSNorm + partial RoPE (head dim <= 256), optional q/gate interleave ----------------
// One wave per (row, head); lane holds EPL = D / 32 consecutive elements. Rotation pairs (i, i + rot/2), i < rot/2.
__global__ void __launch_bounds__(256) k_qk_norm_rope(QKNormArgs a) {
  const int nh = a.Hq + a.Hk;
  const int64_t wid = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid >= (int64_t)a.M * nh) return;
  const int m = (int)(wid / nh), h = (int)(wid % nh);
  const bool isq = h < a.Hq;
  const int D = a.D, EPL = D / 32;
  const bf16_t* x = isq ? a.q_in + (int64_t)m * a.ldq_in + (int64_t)h * a.q_hs_in
                        : a.k_in + (int64_t)m * a.ldk_in + (int64_t)(h - a.Hq) * D;
  bf16_t* y = isq ? a.q + (int64_t)m * a.ldq + (int64_t)h * D : a.k + (int64_t)m * a.ldk + (int64_t)(h - a.Hq) * D;
  const float* w = isq ? a.qw : a.kw;
  float v[8];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    v[e] = e < EPL ? bf2f(x[lane * EPL + e]) : 0.f;
    ss += v[e] * v[e];
  }
  if (w) {
    ss = wave_sum(ss);
    const float rs = rsqrtf(ss / D + a.eps);
#pragma unroll
    for (int e = 0; e < 8; e++)
      if (e < EPL) v[e] *= rs * w[lane * EPL + e];
  }
  if (a.cs && a.rot > 0) {
    const int half = a.rot / 2, hl = half / EPL;  // lanes per half
    const bool inrot = lane * EPL < a.rot;
    const int src = lane < hl ? lane + hl : lane - hl;
    float p[8];
#pragma unroll
    for (int e = 0; e < 8; e++) p[e] = __shfl(v[e], inrot ? src : lane, 32);
    if (inrot) {
      const bool first = lane < hl;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        if (e >= EPL) continue;
        const int i = (first ? lane : lane - hl) * EPL + e;  // frequency index
        const float2 cs = ((const float2*)a.cs)[(int64_t)m * half + i];
        v[e] = first ? v[e] * cs.x - p[e] * cs.y : v[e] * cs.x + p[e] * cs.y;
      }
    }
  }
  if (!isq && a.k_tiles) {  // D 256 (EPL 8): the lane's 16-byte chunk at its place in the ring's tiled copy
    bf16_t* yt = (bf16_t*)(a.k_tiles + ((int64_t)(h - a.Hq) * a.k_nt + m / RING256_BK) * RING256_TBT +
                           ring256_k_off(m % RING256_BK, lane));
#pragma unroll
    for (int e = 0; e < 8; e++) yt[e] = f2bf(v[e]);
    return;
  }
#pragma unroll
  for (int e = 0; e < 8; e++)
    if (e < EPL) y[lane * EPL + e] = f2bf(v[e]);
}

// o[m, h*D + d] *= sigmoid(gate[m, h*gs + d])
__global__ void k_sigmoid_gate(bf16_t* o, int64_t ldo, const bf16_t* g, int64_t ldg, int64_t ghs, int M, int H, int D) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * H * D) return;
  const int m = (int)(i / (H * D)), r = (int)(i % (H * D)), h = r / D, d = r % D;
  bf16_t* p = o + (int64_t)m * ldo + r;
  *p = f2bf(bf2f(*p) * sigmoidf_(bf2f(g[(int64_t)m * ldg + h * ghs + d])));
}

// ---------------- GLU activations on separate or interleaved inputs ----------------
__global__ void k_glu_split(const bf16_t* hid, int64_t ldh, const bf16_t* gate, int64_t ldg, bf16_t* y, int64_t ldy, int M, int F,
                            int kind) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * F) return;
  const int m = (int)(i / F), f = (int)(i % F);
  const float hv = bf2f(hid[(int64_t)m * ldh + f]), gv = bf2f(gate[(int64_t)m * ldg + f]);
  y[(int64_t)m * ldy + f] = f2bf(kind == 1 ? situf(hv, gv) : silu(gv) * hv);
}

// rows of [16 gate | 16 up(hidden)] groups -> act  [M, F]
__global__ void k_glu_il(const bf16_t* x, int F, bf16_t* y, int kind) {
  const int m = blockIdx.y;
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= F) return;
  const bf16_t* r = x + (int64_t)m * 2 * F;
  const int g = (f / 16) * 32 + f % 16;
  const float gv = bf2f(r[g]), uv = bf2f(r[g + 16]);
  y[(int64_t)m * F + f] = f2bf(kind == 1 ? situf(uv, gv) : silu(gv) * uv);
}

// ---------------- GroupNorm over NHWC bf16 (channels padded to Cp) ----------------
// partial sums per chunk of pixels: per channel (sum (x - s_c), sum (x - s_c)^2), s_c = x[0, c].
// Block (chunk, channel pass); every thread sums its pixels in order, eight loads in flight (the arithmetic and its
// order are those of the original one-block-per-chunk loop, so the sums are bit-identical; at 128^2 / 256^2 the old
// launch had 16 / 64 blocks walking 1024 pixels one dependent load at a time).
constexpr int GN_CHUNK = 1024;
__global__ void __launch_bounds__(256) k_gn_partial(const bf16_t* x, int64_t P, int C, int Cp, float* part) {
  __shared__ float red[256][2];
  const int t = threadIdx.x;
  const int64_t p0 = (int64_t)blockIdx.x * GN_CHUNK, p1 = min(P, p0 + GN_CHUNK);
  // thread layout: channel c = c0 + t % cpr (cpr = min(256, C) channels per pass), rows of pixels split
  const int cpr = min(256, C), rows = 256 / cpr;
  const int c0 = blockIdx.y * cpr;
  const int c = c0 + t % cpr, r = t / cpr;
  float s = 0.f, q = 0.f;
  if (c < C && r < rows) {
    const float sh = bf2f(x[c]);
    int64_t p = p0 + r;
    for (; p + int64_t(7) * rows < p1; p += int64_t(8) * rows) {
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = bf2f(x[(p + (int64_t)j * rows) * Cp + c]);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float d = v[j] - sh;
        s += d;
        q += d * d;
      }
    }
    for (; p < p1; p += rows) {
      const float d = bf2f(x[p * Cp + c]) - sh;
      s += d;
      q += d * d;
    }
  }
  red[t][0] = s;
  red[t][1] = q;
  __syncthreads();
  if (r == 0 && c < C) {
    for (int k = 1; k < rows; k++) { s += red[t + k * cpr][0]; q += red[t + k * cpr][1]; }
    part[((int64_t)blockIdx.x * C + c) * 2] = s;
    part[((int64_t)blockIdx.x * C + c) * 2 + 1] = q;
  }
}

// per group: combine the chunks (double, per channel in chunk order on its own thread, then the channels in order on
// thread 0: the operations of the original single-thread loop), then per-channel affine y = x * sc[c] + sh[c]
constexpr int GN_FT = 64;  // threads per group block (channels per group <= 64)
__global__ void __launch_bounds__(GN_FT) k_gn_final(const bf16_t* x, int64_t P, int C, int G, int nchunks, const float* part,
                                                    const float* w, const float* b, float eps, float* sc, float* shv) {
  __shared__ double rS[GN_FT], rQ[GN_FT];
  const int g = blockIdx.x, t = threadIdx.x, cg = C / G;
  if (t < cg) {
    const int c = g * cg + t;
    double Sc = 0, Qc = 0;
    int ch = 0;
    for (; ch + 8 <= nchunks; ch += 8) {
      float a[8], aq[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        a[j] = part[((int64_t)(ch + j) * C + c) * 2];
        aq[j] = part[((int64_t)(ch + j) * C + c) * 2 + 1];
      }
#pragma unroll
      for (int j = 0; j < 8; j++) { Sc += a[j]; Qc += aq[j]; }
    }
    for (; ch < nchunks; ch++) { Sc += part[((int64_t)ch * C + c) * 2]; Qc += part[((int64_t)ch * C + c) * 2 + 1]; }
    rS[t] = Sc;
    rQ[t] = Qc;
  }
  __syncthreads();
  if (t == 0) {
    // the shifts differ per channel: sum x = S_c + n s_c, sum x^2 = Q_c + 2 s_c S_c + n s_c^2
    double sx = 0, sxx = 0;
    for (int k = 0; k < cg; k++) {
      const int c = g * cg + k;
      const double Sc = rS[k], Qc = rQ[k];
      const double shc = bf2f(x[c]);
      sx += Sc + (double)P * shc;
      sxx += Qc + 2 * shc * Sc + (double)P * shc * shc;
    }
    const double n = (double)P * cg;
    const double mean = sx / n;
    const double var = fmax(sxx / n - mean * mean, 0.0);
    const float r = (float)(1.0 / sqrt(var + eps));
    for (int k = 0; k < cg; k++) {
      const int c = g * cg + k;
      sc[c] = r * w[c];
      shv[c] = b[c] - (float)mean * r * w[c];
    }
  }
}

__global__ void k_gn_apply(const bf16_t* x, int64_t P, int C, int Cp, const float* sc, const float* sh, int act, bf16_t* y) {
  const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= P * Cp) return;
  const int c0 = (int)(i % Cp);
  float v[8];
  load8_bf(x + i, v);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int c = c0 + e;
    float r = 0.f;
    if (c < C) {
      r = v[e] * sc[c] + sh[c];
      if (act) r = silu(r);
    }
    v[e] = r;
  }
  store8_bf(y + i, v);
}

// additive per-key bias rows -> masked softmax helper: y = softmax(scale * x + bias) (fp32 in, bf16 out)
__global__ void __launch_bounds__(256) k_softmax_bias(const float* x, int N, int64_t ld, float scale, const float* bias,
                                                      bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const int r = blockIdx.x, t = threadIdx.x;
  const float* xr = x + (int64_t)r * ld;
  float mx = -INFINITY;
  for (int i = t; i < N; i += 256) mx = fmaxf(mx, xr[i] * scale + (bias ? bias[i] : 0.f));
  mx = block_max<8>(mx, red);
  float s = 0.f;
  for (int i = t; i < N; i += 256) s += __expf(xr[i] * scale + (bias ? bias[i] : 0.f) - mx);
  s = block_sum<8>(s, red);
  const float inv = 1.f / s;
  for (int i = t; i < N; i += 256) y[(int64_t)r * ldy + i] = f2bf(__expf(xr[i] * scale + (bias ? bias[i] : 0.f) - mx) * inv);
}

// k_softmax_bias with the row read once (N <= 256 * NPT); same elements per thread, same arithmetic and order. The fmas
// spell what k_softmax_bias compiles to: max over fma(x, scale, b), exp of fma(x, scale, -max) + b
template <int NPT>
__global__ void __launch_bounds__(256) k_softmax_bias_reg(const float* x, int N, int64_t ld, float scale, const float* bias,
                                                          bf16_t* y, int64_t ldy) {
  __shared__ float red[8];
  const int r = blockIdx.x, t = threadIdx.x;
  const float* xr = x + (int64_t)r * ld;
  float v[NPT];
#pragma unroll
  for (int j = 0; j < NPT; j++) v[j] = t + 256 * j < N ? xr[t + 256 * j] : 0.f;
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) mx = fmaxf(mx, __builtin_fmaf(v[j], scale, bias ? bias[t + 256 * j] : 0.f));
  mx = block_max<8>(mx, red);
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) {
      v[j] = __expf(__builtin_fmaf(v[j], scale, -mx) + (bias ? bias[t + 256 * j] : 0.f));
      s += v[j];
    }
  s = block_sum<8>(s, red);
  const float inv = 1.f / s;
#pragma unroll
  for (int j = 0; j < NPT; j++)
    if (t + 256 * j < N) y[(int64_t)r * ldy + t + 256 * j] = f2bf(v[j] * inv);
}

}  // namespace

void delta_rule(const DeltaArgs& a, hipStream_t st) {
  if (a.M <= 0) return;
  if (a.dk != 128 || a.nv % a.nk) {
    fprintf(stderr, "delta_rule: unsupported dims dk=%d nk=%d nv=%d\n", a.dk, a.nk, a.nv);
    abort();
  }
  if (a.dv != 128) {
    fprintf(stderr, "delta_rule: value head dim %d unsupported\n", a.dv);
    abort();
  }
  static const bool prof = getenv("KORAT_PROFILE_GDN") != nullptr;
  hipEvent_t ev[5];
  if (prof) for (auto& e : ev) { hipEventCreate(&e); }
  if (prof) hipEventRecord(ev[0], st);
  // k_delta_prepx (one block per token row, blocks of 2048 channels) and k_delta_prep (row x head blocks) write the
  // same bits; the row kernel wins on long segments, the split one at decode, where one row is one workgroup.
  // prep_impl: -1 by M, 0 k_delta_prep, 1 k_delta_prepx
  const bool px_ok = (a.nk * a.dk) % 2048 == 0 && (a.nv * a.dv) % 2048 == 0;
  const bool px = px_ok && (a.prep_impl == 1 || (a.prep_impl < 0 && a.M >= kPrepxMinM));
  if (px) hipLaunchKernelGGL(k_delta_prepx, dim3(a.M), dim3(256), 0, st, a);
  else hipLaunchKernelGGL(k_delta_prep, dim3(a.M, a.nk + (a.nv * a.dv + kPrepV - 1) / kPrepV), dim3(256), 0, st, a);
  if (prof) hipEventRecord(ev[1], st);
  hipLaunchKernelGGL(k_delta_conv_state, dim3(32), dim3(256), 0, st, a, (float*)nullptr);
  if (prof) hipEventRecord(ev[2], st);
  // k_delta_chunkx addresses rows through 32-bit byte offsets: segments beyond that range take the reference kernel
  if (a.chunked && a.M >= 16 && (a.chunk_impl == 0 || (int64_t)a.M * a.nv * a.dv * 4 >= (int64_t(1) << 32))) {
    hipLaunchKernelGGL((k_delta_chunk<16>), dim3(a.nv), dim3(256), 0, st, a);
  } else if (a.chunked && a.M >= 16) {
    // full 16-token chunks through the DPP kernel, a trailing partial chunk through the reference kernel (same bits)
    DeltaArgs f = a;
    f.M = a.M & ~15;
    if (a.chunk_impl == 2) {
      hipLaunchKernelGGL((k_delta_chunkx<512>), dim3(a.nv), dim3(256), 0, st, f);  // opt-in WMMA products
    } else if (a.pre && a.nv % a.nk == 0 && a.nv / a.nk <= 4) {
      // T, P and gates of every chunk in parallel (one block per chunk and key head), then the sequential loop without
      // phases 1-2 (same bits)
      if (a.nv / a.nk <= 2) hipLaunchKernelGGL((k_delta_chunkx<65536>), dim3(a.nk, f.M / 16), dim3(256), 0, st, f);
      else hipLaunchKernelGGL((k_delta_chunkx<65536 | 131072>), dim3(a.nk, f.M / 16), dim3(256), 0, st, f);
      static const bool noasm = getenv("KORAT_GDN_NOASM") != nullptr;   // the compiled chunk loop instead (same bits)
      if (!noasm && delta_chunka_ok(f)) delta_chunka(f, st);
      else hipLaunchKernelGGL((k_delta_chunkx<32768 | 16384>), dim3(a.nv), dim3(256), 0, st, f);
    } else {
      hipLaunchKernelGGL((k_delta_chunkx<16384>), dim3(a.nv), dim3(256), 0, st, f);
    }
    if (a.M & 15) {
      DeltaArgs r = a;
      const int64_t KD = (int64_t)a.nk * a.dk, VD = (int64_t)a.nv * a.dv;
      r.M = a.M & 15;
      r.q += f.M * KD; r.k += f.M * KD; r.v += f.M * VD; r.gates += (int64_t)f.M * a.nv * 2; r.o += f.M * VD;
      hipLaunchKernelGGL((k_delta_chunk<16>), dim3(a.nv), dim3(256), 0, st, r);
    }
  } else hipLaunchKernelGGL((k_delta_scan<128>), dim3(a.nv, a.dv / 32), dim3(128), 0, st, a);
  if (prof) hipEventRecord(ev[3], st);
  hipLaunchKernelGGL(k_delta_norm, dim3((a.M * a.nv + 7) / 8), dim3(256), 0, st, a);
  if (prof) {
    hipEventRecord(ev[4], st);
    hipEventSynchronize(ev[4]);
    float t[4];
    for (int i = 0; i < 4; i++) hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
    fprintf(stderr, "delta_rule M=%d: prep %.3f conv_state %.3f recurrence %.3f norm %.3f ms\n", a.M, t[0], t[1], t[2], t[3]);
    for (auto& e : ev) hipEventDestroy(e);
  }
}

void qk_norm_rope(const QKNormArgs& a, hipStream_t st) {
  if (a.M <= 0) return;
  if (a.D % 32 || a.D > 256 || (a.rot && (a.rot > a.D || (a.rot / 2) % (a.D / 32))) || (a.k_tiles && a.D != 256)) {
    fprintf(stderr, "qk_norm_rope: unsupported D=%d rot=%d\n", a.D, a.rot);
    abort();
  }
  const int64_t waves = (int64_t)a.M * (a.Hq + a.Hk);
  hipLaunchKernelGGL(k_qk_norm_rope, dim3((unsigned)((waves + 7) / 8)), dim3(256), 0, st, a);
}

void sigmoid_gate(bf16_t* o, int64_t ldo, const bf16_t* g, int64_t ldg, int64_t ghs, int M, int H, int D, hipStream_t st) {
  const int64_t n = (int64_t)M * H * D;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_sigmoid_gate, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, o, ldo, g, ldg, ghs, M, H, D);
}

void glu_split(const bf16_t* hid, int64_t ldh, const bf16_t* gate, int64_t ldg, bf16_t* y, int64_t ldy, int M, int F, Glu kind,
               hipStream_t st) {
  const int64_t n = (int64_t)M * F;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_glu_split, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, hid, ldh, gate, ldg, y, ldy, M, F,
                     (int)kind);
}

void glu_interleaved(const bf16_t* x, int M, int F, bf16_t* y, Glu kind, hipStream_t st) {
  if (M <= 0) return;
  hipLaunchKernelGGL(k_glu_il, dim3((F + 255) / 256, M), dim3(256), 0, st, x, F, y, (int)kind);
}

void group_norm(const bf16_t* x, int64_t P, int C, int Cp, int G, const float* w, const float* b, float eps, bool silu_act,
                bf16_t* y, float* scratch, hipStream_t st) {
  if (P <= 0) return;
  if (C % G || Cp % 8 || Cp < C || C / G > GN_FT) {
    fprintf(stderr, "group_norm: unsupported C=%d Cp=%d G=%d\n", C, Cp, G);
    abort();
  }
  const int nch = (int)((P + GN_CHUNK - 1) / GN_CHUNK);
  float* part = scratch;                       // [nch][C][2]
  float* sc = scratch + (size_t)nch * C * 2;   // [C]
  float* sh = sc + C;                          // [C]
  const int cpr = C < 256 ? C : 256;
  hipLaunchKernelGGL(k_gn_partial, dim3(nch, (C + cpr - 1) / cpr), dim3(256), 0, st, x, P, C, Cp, part);
  hipLaunchKernelGGL(k_gn_final, dim3(G), dim3(GN_FT), 0, st, x, P, C, G, nch, part, w, b, eps, sc, sh);
  const int64_t n8 = P * Cp / 8;
  hipLaunchKernelGGL(k_gn_apply, dim3((unsigned)((n8 + 255) / 256)), dim3(256), 0, st, x, P, C, Cp, sc, sh,
                     silu_act ? 1 : 0, y);
}
size_t group_norm_scratch(int64_t P, int C) {
  const int64_t nch = (P + GN_CHUNK - 1) / GN_CHUNK;
  return (size_t)(nch * C * 2 + 2 * C) * sizeof(float);
}

void softmax_bias_rows(const float* x, int M, int N, int64_t ld, float scale, const float* bias, bf16_t* y, int64_t ldy,
                       hipStream_t st) {
  if (M <= 0) return;
  static const bool reg = !getenv("KORAT_SOFTMAX_3PASS");  // A/B switch (same bits either way)
  if (reg && N <= 256 * 16)
    hipLaunchKernelGGL(k_softmax_bias_reg<16>, dim3(M), dim3(256), 0, st, x, N, ld, scale, bias, y, ldy);
  else if (reg && N <= 256 * 64)
    hipLaunchKernelGGL(k_softmax_bias_reg<64>, dim3(M), dim3(256), 0, st, x, N, ld, scale, bias, y, ldy);
  else hipLaunchKernelGGL(k_softmax_bias, dim3(M), dim3(256), 0, st, x, N, ld, scale, bias, y, ldy);
}

}  // namespace kern
