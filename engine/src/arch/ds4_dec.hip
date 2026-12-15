// DeepSeek-V4.1 one-token decode: fused launches (see the decode section of ds4_kernels.h). Compiled like ds4.hip
// (no fast-math); every rounding point is the one of the separate kernels in ds4.hip.
#include "kcommon.h"
#include "ds4_kernels.h"
#include "ds4_common.h"
#include <cmath>

namespace kern::ds4 {

__device__ void hc_finish1(const HcFin& f, float* mix);  // (hyper-connections section)

// ---------------------------------------------------------------------------------------------- grouped GEMV
template <WF F>
struct GF;
template <>
struct GF<WF::FP8B> { static constexpr int EPC = 16; };
template <>
struct GF<WF::FP4> { static constexpr int EPC = 32; };
template <>
struct GF<WF::BF16> { static constexpr int EPC = 8; };

typedef unsigned int u4v __attribute__((ext_vector_type(4)));
template <bool NT>
__device__ __forceinline__ uint4 ld16(const uint8_t* p) {
  if constexpr (NT) {
    const u4v v = __builtin_nontemporal_load((const u4v*)p);
    return make_uint4(v.x, v.y, v.z, v.w);
  } else {
    return *(const uint4*)p;
  }
}

// act_quant(x[0, K)) into LDS once per workgroup: 4 threads per 32-block, 8 elements each (the values of act_quant)
__device__ __forceinline__ void stage_qx(const bf16_t* xb, int K, bf16_t* xs) {
  for (int c = threadIdx.x; c < K / 8; c += 256) {  // K / 8 and 256 are multiples of 4: a block's lanes stay together
    float v[8];
    load8_bf(xb + c * 8, v);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(v[i]));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    float sc, inv;
    aq_scale(am, sc, inv);
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = aq_val(v[i], sc, inv);
    store8_bf(xs + c * 8, v);
  }
}

// one wave's rows of one segment (wv = wave index inside the segment). A qx segment's x is act-quantised into xs
// (LDS, K bf16) by the whole workgroup right after the first weight loads are issued.
template <WF F, int RPW, int U, bool NT, bool QX>
__device__ __forceinline__ void gg_rows(const GSeg& sg, int wv, int lane, bf16_t* xs) {
  constexpr int EPC = GF<F>::EPC;
  constexpr int HP = RPW / 2 > 0 ? RPW / 2 : 1;  // SwiGLU pairs per wave
  const int K = sg.w.K, N = sg.w.N;
  const bool sw = sg.epi == GE_SWIGLU;
  const int F2 = N >> 1;
  int nr[RPW];
  bool ok[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) {
    if (sw) {
      const int p = wv * HP + (r < HP ? r : r - HP);
      ok[r] = RPW >= 2 && p < F2;
      nr[r] = r < HP ? p : F2 + p;
    } else {
      const int n = wv * RPW + r;
      ok[r] = n < N;
      nr[r] = n;
    }
  }
  const bool stage = QX && sg.qx;  // uniform over the workgroup (one segment per workgroup)
  if (!ok[0] && !stage) return;    // a staging workgroup's idle waves still stage and meet the barrier
  const int64_t ldw = sg.w.ldw ? sg.w.ldw : (F == WF::FP4 ? K / 2 : F == WF::FP8B ? (int64_t)K : int64_t(2) * K);
  const int64_t lds = sg.w.lds ? sg.w.lds : (int64_t)(K / 32);
  const int nch = K / EPC, iters = (nch + 31) / 32;
  // x group of the workgroup's first row (a workgroup's rows never straddle a group: checked by gemv_group)
  const int64_t xoff = sg.xgrp ? (int64_t)(((wv - (int)(threadIdx.x >> 5)) * RPW) / sg.xgrp) * K : 0;
  const bf16_t* xb = sg.x + xoff;
  const uint8_t* wrow[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) wrow[r] = sg.w.w + (int64_t)nr[r] * ldw + lane * 16;
  float acc[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) acc[r] = 0.f;
  for (int it0 = 0; it0 < iters; it0 += U) {
    uint4 wv4[U][RPW];
    float sc[U][F == WF::BF16 ? 1 : RPW];
#pragma unroll
    for (int u = 0; u < U; u++) {  // every load of U iterations first (weights, scales)
      const int c = (it0 + u) * 32 + lane;
      const bool on = it0 + u < iters && c < nch;
      const int k0 = (on ? c : 0) * EPC;
#pragma unroll
      for (int r = 0; r < RPW; r++) {
        wv4[u][r] = make_uint4(0, 0, 0, 0);
        if (on && ok[r]) wv4[u][r] = ld16<NT>(wrow[r] + (int64_t)(it0 + u) * 512);
        if constexpr (F == WF::FP8B) sc[u][r] = ok[r] ? e8m0f(sg.w.s[(int64_t)(nr[r] >> 5) * lds + (k0 >> 5)]) : 0.f;
        if constexpr (F == WF::FP4) sc[u][r] = ok[r] ? e8m0f(sg.w.s[(int64_t)nr[r] * lds + (k0 >> 5)]) : 0.f;
      }
    }
    if constexpr (QX) {
      if (stage && it0 == 0) {
        stage_qx(xb, K, xs);
        __syncthreads();
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (it0 + u >= iters) break;  // uniform
      const int c = (it0 + u) * 32 + lane;
      const bool on = c < nch;
      const int k0 = (on ? c : 0) * EPC;
      float xv[EPC];
      if (QX && stage) {
#pragma unroll
        for (int i = 0; i < EPC; i += 8) load8_bf(xs + k0 + i, xv + i);
      } else {
#pragma unroll
        for (int i = 0; i < EPC; i += 8) load8_bf(xb + k0 + i, xv + i);
      }
      if (!on) continue;
#pragma unroll
      for (int r = 0; r < RPW; r++) {
        if (!ok[r]) continue;
        const uint32_t ww[4] = {wv4[u][r].x, wv4[u][r].y, wv4[u][r].z, wv4[u][r].w};
        float p = 0.f;
        if constexpr (F == WF::FP8B) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float f[4];
            fp8x4(ww[i], f);
#pragma unroll
            for (int j = 0; j < 4; j++) p = fmaf(f[j], xv[4 * i + j], p);
          }
          acc[r] = fmaf(p, sc[u][r], acc[r]);
        } else if constexpr (F == WF::FP4) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float f[8];
            fp4x8(ww[i], f);
#pragma unroll
            for (int j = 0; j < 8; j++) p = fmaf(f[j], xv[8 * i + j], p);
          }
          acc[r] = fmaf(p, sc[u][r], acc[r]);
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            p = fmaf(__uint_as_float(ww[i] << 16), xv[2 * i], p);
            p = fmaf(__uint_as_float(ww[i] & 0xffff0000u), xv[2 * i + 1], p);
          }
          acc[r] += p;
        }
      }
    }
  }
  if (!ok[0]) return;
  float res[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) res[r] = wave_sum(acc[r]);
  if (lane != 0) return;
  if (sw) {
#pragma unroll
    for (int j = 0; j < HP; j++) {
      if (!ok[j] || RPW < 2) continue;
      const float lim = sg.lim;
      const float uu = fminf(fmaxf(bfround(res[HP + j]), -lim), lim);
      const float gg = fminf(bfround(res[j]), lim);
      float hv = silu_acc(gg) * uu;
      hv = sg.wt * hv;
      sg.ob[nr[j]] = f2bf(hv);
    }
  } else if (sg.epi == GE_ROPE) {
#pragma unroll
    for (int r = 0; r + 1 < RPW; r += 2) {
      if (!ok[r]) continue;
      const int n = nr[r], dd = n & 511;
      if (dd >= 448) rope_pair(bfround(res[r]), bfround(res[r + 1]), sg.pos, sg.freq[(dd - 448) >> 1], false, sg.ob + n, sg.ob + n + 1);
      else {
        sg.ob[n] = f2bf(res[r]);
        sg.ob[n + 1] = f2bf(res[r + 1]);
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      if (!ok[r]) continue;
      if (sg.of) sg.of[nr[r]] = res[r];
      else sg.ob[nr[r]] = f2bf(res[r]);
    }
  }
}

// GT_ATTN_IN (the separate rmsnorm / rope / act_quant / ring_write kernels, step by step)
__device__ void tail_attn_in(const TailAttnIn& t, float* red, float* kvs) {
  const int tid = threadIdx.x;
  float ss = 0.f;
  for (int i = tid; i < t.qdim; i += 256) {
    const float v = bf2f(t.qa[i]);
    ss = fmaf(v, v, ss);
  }
  ss = block_sum<8>(ss, red);
  float rs = rsqrtf(ss / (float)t.qdim + t.eps);
  for (int i = tid; i < t.qdim; i += 256) t.qr[i] = f2bf(t.qnorm[i] * (bf2f(t.qa[i]) * rs));
  ss = 0.f;
  for (int i = tid; i < t.kvdim; i += 256) {
    const float v = bf2f(t.kv[i]);
    ss = fmaf(v, v, ss);
  }
  ss = block_sum<8>(ss, red);
  rs = rsqrtf(ss / (float)t.kvdim + t.eps);
  for (int i = tid; i < t.kvdim; i += 256) kvs[i] = bfround(t.kvnorm[i] * (bf2f(t.kv[i]) * rs));
  __syncthreads();
  if (tid < 32) {
    const int d = t.kvdim - 64 + 2 * tid;
    bf16_t e0, e1;
    rope_pair(kvs[d], kvs[d + 1], t.pos, t.freq[tid], false, &e0, &e1);
    kvs[d] = bf2f(e0);
    kvs[d + 1] = bf2f(e1);
  }
  __syncthreads();
  if (tid < t.kvdim / 32) {
    float* v = kvs + tid * 32;
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    float s, inv;
    aq_scale(am, s, inv);
    float q[32];
#pragma unroll
    for (int i = 0; i < 32; i++) q[i] = aq_val(v[i], s, inv);
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      store8_bf(t.kv + tid * 32 + i, q + i);
      store8_bf(t.ring_row + tid * 32 + i, q + i);
    }
  }
}

// GT_ROUTE (k_moe_route per router; the selection and the weights do not depend on the thread count)
__device__ void tail_route(const TailRoute& t, float* sc, float* bs, float* rv, int* ri) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  for (int r = 0; r < t.n; r++) {
    const float* lg = t.logits + (int64_t)r * t.E;
    for (int e = tid; e < t.E; e += 256) {
      const float l = lg[e];
      const float sp = l > 20.f ? l : log1pf(expf(l));
      const float s = sqrtf(sp);
      sc[e] = s;
      bs[e] = s + t.bias[r][e];
    }
    __syncthreads();
    float wsum = 0.f;
    int sel[16];
    for (int j = 0; j < t.k; j++) {
      float best = -INFINITY;
      int bi = 0x7fffffff;
      for (int e = tid; e < t.E; e += 256) {
        const float v = bs[e];
        if (v > best || (v == best && e < bi)) { best = v; bi = e; }
      }
      for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_xor(best, off, 32);
        const int oi = __shfl_xor(bi, off, 32);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
      }
      if (lane == 0) { rv[wave] = best; ri[wave] = bi; }
      __syncthreads();
      if (tid == 0) {
        float b = rv[0];
        int i = ri[0];
        for (int q = 1; q < 8; q++)
          if (rv[q] > b || (rv[q] == b && ri[q] < i)) { b = rv[q]; i = ri[q]; }
        ri[0] = i;
        bs[i] = -INFINITY;
      }
      __syncthreads();
      sel[j] = ri[0];
      wsum += sc[sel[j]];
      __syncthreads();
    }
    if (tid == 0) {
      for (int j = 0; j < t.k; j++) {
        t.idx[r][j] = sel[j];
        t.w[r][j] = __fdiv_rn(sc[sel[j]], wsum + 1e-20f) * t.scale;
      }
    }
    __syncthreads();
  }
}

// every thread fences its own stores, then one atomic per workgroup: true in the last workgroup to finish
__device__ __forceinline__ bool last_block(unsigned* counter, unsigned total, bool* flag) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) *flag = atomicAdd(counter, 1u) == total - 1;
  __syncthreads();
  const bool last = *flag;
  if (last) __threadfence();
  return last;
}

template <WF F, int RPW, int U, bool NT, bool QX>
__global__ void __launch_bounds__(256) k_gg(GGemv g) {
  __shared__ float red[8];
  __shared__ float lds_a[512], lds_b[512];
  __shared__ float rv[8];
  __shared__ int ri[8];
  __shared__ bool flag;
  extern __shared__ bf16_t xs[];  // qx staging (dynamic: the group's longest qx K)
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int bx = (int)blockIdx.x - (g.fin.mix ? 1 : 0);
  if (bx < 0) {  // the previous hc step's sinkhorn finish
    if (threadIdx.x == 0) {
      float mix[25];
#pragma unroll
      for (int j = 0; j < 25; j++) mix[j] = g.fin.mix[j];
      hc_finish1(g.fin, mix);
    }
    return;
  }
  int si = 0;
  for (int i = 1; i < g.n; i++)
    if (bx >= g.s[i].wg0) si = i;
  const int wv = (bx - g.s[si].wg0) * 8 + wave;
  if constexpr (F == WF::FP8B) {  // bf16 segments (the compressor's) ride along in an FP8 group, same row mapping
    if (g.s[si].w.f == WF::BF16) gg_rows<WF::BF16, RPW, 1, NT, false>(g.s[si], wv, lane, xs);
    else gg_rows<F, RPW, U, NT, QX>(g.s[si], wv, lane, xs);
  } else {
    gg_rows<F, RPW, U, NT, QX>(g.s[si], wv, lane, xs);
  }
  if (g.tail == GT_NONE) return;
  if (g.tail == GT_QUANT) {  // per segment: its last workgroup quantises its output (the segments' tails overlap)
    const GSeg& s = g.s[si];
    if (s.epi != GE_SWIGLU) return;
    const int nwg = (si + 1 < g.n ? g.s[si + 1].wg0 : g.nwg) - s.wg0;
    if (!last_block(g.counter + si, (unsigned)nwg, &flag)) return;
    stage_qx(s.ob, s.w.N / 2, s.ob);
    if (threadIdx.x == 0) g.counter[si] = 0;
    return;
  }
  if (!last_block(g.counter, (unsigned)g.nwg, &flag)) return;
  if (g.tail == GT_ATTN_IN) tail_attn_in(g.ta, red, lds_a);
  else tail_route(g.tr, lds_a, lds_b, rv, ri);
  if (threadIdx.x == 0) *g.counter = 0;
}

template <WF F, int RPW, int U, bool NT>
static void gg_launch(const GGemv& g, bool qx, hipStream_t st) {
  const int nb = g.nwg + (g.fin.mix ? 1 : 0);
  if (qx) hipLaunchKernelGGL((k_gg<F, RPW, U, NT, true>), dim3(nb), dim3(256), (size_t)g.kqx * 2, st, g);
  else hipLaunchKernelGGL((k_gg<F, RPW, U, NT, false>), dim3(nb), dim3(256), 0, st, g);
  DS4_LAUNCH_CHECK();
}

GemvShape gemv_group_shape(const GGemv& g) {
  if (g.n <= 0 || g.n > 8) { fprintf(stderr, "ds4::gemv_group: %d segments\n", g.n); abort(); }
  const WF f = g.s[0].w.f;
  GemvShape sh;
  sh.fmt = (int)f;
  for (int i = 0; i < g.n; i++) {
    const GSeg& s = g.s[i];
    const bool mixed = f == WF::FP8B && s.w.f == WF::BF16 && !s.qx && s.epi == GE_STORE;
    if ((s.w.f != f && !mixed) || s.w.K % 32 || (s.qx && f == WF::BF16) || (s.epi == GE_SWIGLU && s.w.N % 2) ||
        (s.epi == GE_ROPE && (s.w.N % 512 || !s.freq)) || (!s.ob && !s.of) || (s.epi != GE_STORE && !s.ob)) {
      fprintf(stderr, "ds4::gemv_group: segment %d unsupported\n", i);
      abort();
    }
    sh.pairs |= s.epi != GE_STORE;
    sh.rows += s.w.N;
    sh.kmax = std::max(sh.kmax, s.w.K);
  }
  if (g.tail != GT_NONE && !g.counter) { fprintf(stderr, "ds4::gemv_group: tail without counter\n"); abort(); }
  if (g.tail == GT_QUANT)
    for (int i = 0; i < g.n; i++)
      if (g.s[i].epi == GE_SWIGLU && (g.s[i].w.N / 2) % 32) { fprintf(stderr, "ds4::gemv_group: quant tail\n"); abort(); }
  return sh;
}

void gemv_group(GGemv& g, const GemvPlan& pl, hipStream_t st) {
  const GemvShape sh = gemv_group_shape(g);
  const WF f = (WF)sh.fmt;
  const bool pairs = sh.pairs;
  bool qx = false;
  g.kqx = 0;
  for (int i = 0; i < g.n; i++) {
    qx |= g.s[i].qx;
    if (g.s[i].qx) g.kqx = std::max(g.kqx, g.s[i].w.K);
  }
  // the instantiated variants (bit-identical to each other); unknown choices fall back to 2 x 2
  int rpw = pl.rpw, u = pl.unroll;
  const bool nt = pl.nt;
  auto has = [&](int r, int uu) {
    if (f == WF::FP8B) return (r == 8 && uu == 1) || (r == 4 && uu == 2) || (r == 2 && uu == 2) || (r == 1 && uu == 2);
    if (f == WF::FP4) return (r == 1 && uu == 4) || (r == 2 && uu == 2) || (r == 2 && uu == 4);
    return (r == 1 && uu == 2) || (r == 2 && uu == 2);
  };
  if (!has(rpw, u) || (pairs && rpw < 2)) { rpw = 2; u = 2; }
  int wg = 0;
  for (int i = 0; i < g.n; i++) {
    GSeg& s = g.s[i];
    const int64_t waves = s.epi == GE_SWIGLU ? (s.w.N / 2 + rpw / 2 - 1) / (rpw / 2) : (s.w.N + rpw - 1) / rpw;
    if (s.xgrp && (s.epi == GE_SWIGLU || s.xgrp % (8 * rpw))) {  // a workgroup's rows share one x group
      fprintf(stderr, "ds4::gemv_group: x groups of %d rows with %d rows per workgroup\n", s.xgrp, 8 * rpw);
      abort();
    }
    s.wg0 = wg;
    wg += (int)((waves + 7) / 8);
  }
  g.nwg = wg;
#define GG(FF, R, UU)                                         \
  if (rpw == R && u == UU) {                                  \
    if (nt) gg_launch<FF, R, UU, true>(g, qx, st);            \
    else gg_launch<FF, R, UU, false>(g, qx, st);              \
    return;                                                   \
  }
  if (f == WF::FP8B) { GG(WF::FP8B, 8, 1) GG(WF::FP8B, 4, 2) GG(WF::FP8B, 2, 2) GG(WF::FP8B, 1, 2) }
  else if (f == WF::FP4) { GG(WF::FP4, 1, 4) GG(WF::FP4, 2, 2) GG(WF::FP4, 2, 4) }
  else { GG(WF::BF16, 1, 2) GG(WF::BF16, 2, 2) }
#undef GG
  fprintf(stderr, "ds4::gemv_group: no variant\n");
  abort();
}

// ---------------------------------------------------------------------------------------------- hyper-connections
constexpr int HC = 4, HCM = (2 + HC) * HC;

size_t hc_dec_scratch_floats(int D, int slices) { return (size_t)slices * (HCM + 1) + D; }

// h'[k] at one d (hc_post's expression)
__device__ __forceinline__ float hc_post1(const HcDecA& a, int k, float r0, float r1, float r2, float r3, float yv) {
  const float* c = a.comb_prev;
  const float s = c[k] * r0 + c[HC + k] * r1 + c[2 * HC + k] * r2 + c[3 * HC + k] * r3;
  return bfround(a.post_prev[k] * yv + s);
}

// E consecutive bf16 / floats (aligned) -> floats
template <int E>
__device__ __forceinline__ void ldbf(const bf16_t* p, float* o) {
  if constexpr (E == 4) {
    const uint2 v = *(const uint2*)p;
    bf8x(v.x, o);
    bf8x(v.y, o + 2);
  } else if constexpr (E == 2) {
    bf8x(*(const uint32_t*)p, o);
  } else {
    o[0] = bf2f(*p);
  }
}
template <int E>
__device__ __forceinline__ void ldf(const float* p, float* o) {
  if constexpr (E == 4) {
    const float4 v = *(const float4*)p;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
  } else if constexpr (E == 2) {
    const float2 v = *(const float2*)p;
    o[0] = v.x; o[1] = v.y;
  } else {
    o[0] = *p;
  }
}

// hc_finish for one row from the summed mixes
__device__ void hc_finish1(const HcFin& a, float* mix) {
  const float rs = rsqrtf(mix[HCM] / (float)(HC * a.D) + a.eps);
#pragma unroll
  for (int j = 0; j < HCM; j++) mix[j] *= rs;
  const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
  const float* base = a.base;
#pragma unroll
  for (int j = 0; j < HC; j++) {
    a.pre[j] = __fdiv_rn(1.f, 1.f + expf(-(mix[j] * s0 + base[j]))) + a.hc_eps;
    a.post[j] = 2.f * __fdiv_rn(1.f, 1.f + expf(-(mix[j + HC] * s1 + base[j + HC])));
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
    for (int k = 0; k < HC; k++) c[j][k] = __fdiv_rn(c[j][k], sum) + a.hc_eps;
  }
  auto colnorm = [&]() {
#pragma unroll
    for (int k = 0; k < HC; k++) {
      float cs = 0.f;
#pragma unroll
      for (int j = 0; j < HC; j++) cs += c[j][k];
#pragma unroll
      for (int j = 0; j < HC; j++) c[j][k] = __fdiv_rn(c[j][k], cs + a.hc_eps);
    }
  };
  colnorm();
  for (int it = 0; it < a.iters - 1; it++) {
#pragma unroll
    for (int j = 0; j < HC; j++) {
      float rsum = 0.f;
#pragma unroll
      for (int k = 0; k < HC; k++) rsum += c[j][k];
#pragma unroll
      for (int k = 0; k < HC; k++) c[j][k] = __fdiv_rn(c[j][k], rsum + a.hc_eps);
    }
    colnorm();
  }
#pragma unroll
  for (int j = 0; j < HC; j++)
#pragma unroll
    for (int k = 0; k < HC; k++) a.comb[j * HC + k] = c[j][k];
}

// workgroup s = slice s of the flattened [4][D] h' (copy c = s / (slices / 4)); thread t its E elements t * E ..
// Every load is issued up front (the mixes' weights first); the arithmetic is the separate kernels' expressions.
template <int E>
__global__ void __launch_bounds__(256) k_hc_dec(HcDecA a) {
  __shared__ float red[8][HCM + 1];
  __shared__ float red1[8];
  __shared__ bool flag;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int s = blockIdx.x, spc = gridDim.x / HC, D = a.D;
  const int c = s / spc, d0 = (s % spc) * (256 * E) + tid * E;
  const bool lead = c == 0 && a.x && !a.post_only;  // the c == 0 workgroups also make v = pre_x . h' (all copies)
  const bool mixes = a.fn && !a.post_only;
  const int64_t k0 = (int64_t)c * D + d0;
  float fw[HCM][E];
  if (mixes) {
#pragma unroll
    for (int j = 0; j < HCM; j++) ldf<E>(a.fn + (int64_t)j * HC * D + k0, fw[j]);
  }
  float hv[HC][E], yv[E];
#pragma unroll
  for (int k = 0; k < HC; k++) ldbf<E>(a.h + (int64_t)k * D + d0, hv[k]);
  if (a.post == 1) {
    ldbf<E>(a.y + d0, yv);
  } else if (a.post == 2) {  // moe_combine onto the zeroed sum, then the shared expert, then the bf16 rounding
    float t[E];
#pragma unroll
    for (int e = 0; e < E; e++) yv[e] = 0.f;
    for (int j = 0; j < a.neo; j++) {
      ldbf<E>(a.eo[j] + d0, t);
#pragma unroll
      for (int e = 0; e < E; e++) yv[e] += t[e];
    }
    ldbf<E>(a.so + d0, t);
#pragma unroll
    for (int e = 0; e < E; e++) yv[e] = bfround(yv[e] + t[e]);
  }
  float own[E], vv[E];
#pragma unroll
  for (int e = 0; e < E; e++) {
    const float r0 = hv[0][e], r1 = hv[1][e], r2 = hv[2][e], r3 = hv[3][e];
    if (lead) {  // c == 0
      float h4[HC] = {r0, r1, r2, r3};
      if (a.post) {
#pragma unroll
        for (int k = 0; k < HC; k++) h4[k] = hc_post1(a, k, r0, r1, r2, r3, yv[e]);
      }
      own[e] = h4[0];
      const float* p = a.pre_x;
      vv[e] = bfround(p[0] * h4[0] + p[1] * h4[1] + p[2] * h4[2] + p[3] * h4[3]);
    } else {
      own[e] = a.post ? hc_post1(a, c, r0, r1, r2, r3, yv[e]) : (c == 0 ? r0 : c == 1 ? r1 : c == 2 ? r2 : r3);
    }
  }
  if (a.post) {
    bf16_t ob[E];
#pragma unroll
    for (int e = 0; e < E; e++) ob[e] = f2bf(own[e]);
    if constexpr (E == 4) *(uint2*)(a.h_out + k0) = *(const uint2*)ob;
    else if constexpr (E == 2) *(uint32_t*)(a.h_out + k0) = *(const uint32_t*)ob;
    else a.h_out[k0] = ob[0];
  }
  if (lead) {
    if constexpr (E == 4) *(float4*)(a.v + d0) = make_float4(vv[0], vv[1], vv[2], vv[3]);
    else if constexpr (E == 2) *(float2*)(a.v + d0) = make_float2(vv[0], vv[1]);
    else a.v[d0] = vv[0];
  }
  if (a.post_only) return;
  if (mixes) {  // the mixes' partial sums of this slice (E = 4: hc_mix_partial's expressions and order)
    float acc[HCM + 1];
    const float* xv = own;
    if constexpr (E == 4) {
      acc[HCM] = xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2] + xv[3] * xv[3];
#pragma unroll
      for (int j = 0; j < HCM; j++) acc[j] = xv[0] * fw[j][0] + xv[1] * fw[j][1] + xv[2] * fw[j][2] + xv[3] * fw[j][3];
    } else if constexpr (E == 2) {
      acc[HCM] = xv[0] * xv[0] + xv[1] * xv[1];
#pragma unroll
      for (int j = 0; j < HCM; j++) acc[j] = xv[0] * fw[j][0] + xv[1] * fw[j][1];
    } else {
      acc[HCM] = xv[0] * xv[0];
#pragma unroll
      for (int j = 0; j < HCM; j++) acc[j] = xv[0] * fw[j][0];
    }
#pragma unroll
    for (int j = 0; j <= HCM; j++) {
      const float v = wave_sum(acc[j]);
      if (lane == 0) red[wave][j] = v;
    }
    __syncthreads();
    if (tid <= HCM) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) t += red[w][tid];
      a.part[(int64_t)s * (HCM + 1) + tid] = t;
    }
  }
  if (!last_block(a.counter, gridDim.x, &flag)) return;
  // the mixes: thread j sums column j of the partials in slice order (the order of one thread summing them all)
  __shared__ float mixs[HCM + 1];
  if (a.fn) {
    if (tid <= HCM) {
      float m = 0.f;
      for (int q0 = 0; q0 < (int)gridDim.x; q0 += 16) {  // 16 loads in flight, the adds in slice order
        float t[16];
#pragma unroll
        for (int i = 0; i < 16; i++) t[i] = q0 + i < (int)gridDim.x ? a.part[(int64_t)(q0 + i) * (HCM + 1) + tid] : 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++)
          if (q0 + i < (int)gridDim.x) m += t[i];
      }
      mixs[tid] = m;
    }
    __syncthreads();
  }
  float rs = 0.f;
  if (a.x) {  // hc_pre_norm's reduction (same thread striding) over v
    float ss = 0.f;
    for (int d0 = tid; d0 < D; d0 += 256 * 8) {  // 8 loads in flight, the same chain per thread
      float t[8];
#pragma unroll
      for (int i = 0; i < 8; i++) t[i] = d0 + i * 256 < D ? a.v[d0 + i * 256] : 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++)
        if (d0 + i * 256 < D) ss = fmaf(t[i], t[i], ss);
    }
    ss = block_sum<8>(ss, red1);
    rs = rsqrtf(ss / (float)D + a.eps);
  }
  if (wave == 0) {  // wave 0: the sinkhorn finish (one thread) while waves 1..7 make x
    if (a.fn && a.mix_out) {  // left to the next GEMV group
      if (tid <= HCM) a.mix_out[tid] = mixs[tid];
    } else if (a.fn && tid == 0) {
      float mix[HCM + 1];
#pragma unroll
      for (int j = 0; j <= HCM; j++) mix[j] = mixs[j];
      HcFin f;
      f.scale = a.scale; f.base = a.base; f.eps = a.eps; f.hc_eps = a.hc_eps; f.iters = a.iters; f.D = a.D;
      f.pre = a.pre; f.post = a.post_o; f.comb = a.comb;
      hc_finish1(f, mix);
    }
  } else if (a.x) {  // x = bf16(w * (v * rs)), act_quant per 32-block: 8 elements per thread, 4 threads per block
    for (int c = tid - 32; c < D / 8; c += 224) {
      const float4 v0 = *(const float4*)(a.v + c * 8), v1 = *(const float4*)(a.v + c * 8 + 4);
      const float4 w0 = *(const float4*)(a.w + c * 8), w1 = *(const float4*)(a.w + c * 8 + 4);
      const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      float xv[8];
#pragma unroll
      for (int i = 0; i < 8; i++) xv[i] = bfround(ww[i] * (vv[i] * rs));
      store8_bf(a.x + c * 8, xv);
      if (a.xq) {
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(xv[i]));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        float sc, inv;
        aq_scale(am, sc, inv);
#pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = aq_val(xv[i], sc, inv);
        store8_bf(a.xq + c * 8, xv);
      }
    }
  }
  if (tid == 0) *a.counter = 0;
}

// ---------------------------------------------------------------------------------------------- decode attention
constexpr int QD = 512;        // head dim
constexpr int KSTR = QD + 2;   // LDS row stride (bf16), as sparse_attn's
constexpr int MAXE = 640;      // entries per query (window 128 + top-512) the PV kernel holds (60 KB LDS)

struct AttnGeom {
  int p, wlo, nwin, ntot, wc, wcol0;
  __device__ AttnGeom(const AttnA& a) {
    p = a.pos0;
    wlo = p - a.win + 1 > 0 ? p - a.win + 1 : 0;
    nwin = p - wlo + 1;
    ntot = nwin + a.nc;
    const bool pre = p < a.pf_len;
    wc = pre ? min(a.pf_len, a.win) : a.win;
    wcol0 = pre ? 0 : a.win - nwin;
  }
  __device__ int col_of(int e) const { return e < nwin ? wcol0 + e : wc + (e - nwin); }
  __device__ int entries_below(int c) const { return min(nwin, max(0, c - wcol0)) + min(ntot - nwin, max(0, c - wc)); }
};
// entry e's row: ring row, 0x40000000 | compressed row, or -1
__device__ __forceinline__ int entry_src(const AttnA& a, const AttnGeom& g, int e) {
  if (e < g.nwin) return (g.wlo + e) % a.R;
  const int ci = a.cidx[e - g.nwin];
  return ci >= 0 ? (int)(0x40000000u | (uint32_t)ci) : -1;
}
__device__ __forceinline__ const bf16_t* src_row(const AttnA& a, int src) {
  return (src & 0x40000000) ? a.comp + (int64_t)(src & 0x3fffffff) * QD : a.ring + (int64_t)src * QD;
}

size_t attn_dec_scratch(int H, int win, int64_t ldc) { return (size_t)H * (win + ldc); }

// scores: workgroup (16 heads, 32 entries); wave w = heads 2w, 2w + 1, lane = entry (sparse_attn's chain per score)
__global__ void __launch_bounds__(256) k_attn_dec_score(AttnA a) {
  __shared__ uint32_t qb[16][QD / 2];  // q as bf16 pairs (the values sparse_attn widens to fp32)
  __shared__ bf16_t kvs[32 * KSTR];
  __shared__ int rowsrc[32];
  const AttnGeom g(a);
  const int hg = blockIdx.x, e0 = blockIdx.y * 32;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if (tid < 32) rowsrc[tid] = e0 + tid < g.ntot ? entry_src(a, g, e0 + tid) : -1;
  for (int i = tid; i < 16 * QD / 8; i += 256) {
    const int h = i / (QD / 8), c = i % (QD / 8);
    const uint4 v = *(const uint4*)(a.q + (int64_t)(hg * 16 + h) * QD + c * 8);
    *(uint4*)&qb[h][c * 4] = v;
  }
  __syncthreads();
  for (int i = tid; i < 32 * (QD / 8); i += 256) {
    const int r = i / (QD / 8), c = i % (QD / 8);
    const int src = rowsrc[r];
    uint4 v = make_uint4(0, 0, 0, 0);
    if (src >= 0) v = *(const uint4*)(src_row(a, src) + c * 8);
    uint32_t* d = (uint32_t*)(kvs + r * KSTR + c * 8);
    d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
  }
  __syncthreads();
  if (e0 + lane >= g.ntot) return;
  float s0 = -INFINITY, s1 = -INFINITY;
  if (rowsrc[lane] >= 0) {
    const uint32_t* kr = (const uint32_t*)(kvs + lane * KSTR);
    const uint32_t* q0 = qb[2 * wave];
    const uint32_t* q1 = qb[2 * wave + 1];
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 8
    for (int d2 = 0; d2 < QD / 2; d2++) {
      const uint32_t kk = kr[d2], u0 = q0[d2], u1 = q1[d2];
      const float klo = __uint_as_float(kk << 16), khi = __uint_as_float(kk & 0xffff0000u);
      acc0 = fmaf(__uint_as_float(u0 << 16), klo, acc0);
      acc0 = fmaf(__uint_as_float(u0 & 0xffff0000u), khi, acc0);
      acc1 = fmaf(__uint_as_float(u1 << 16), klo, acc1);
      acc1 = fmaf(__uint_as_float(u1 & 0xffff0000u), khi, acc1);
    }
    s0 = acc0 * a.scale;
    s1 = acc1 * a.scale;
  }
  const int64_t lds = a.win + a.ldc;
  a.scratch[(int64_t)(hg * 16 + 2 * wave) * lds + e0 + lane] = s0;
  a.scratch[(int64_t)(hg * 16 + 2 * wave + 1) * lds + e0 + lane] = s1;
}

// softmax + P.V: workgroup (16 heads, 32 dims), wave = head, lane = dim ds + lane. Every row of the slice is loaded
// into LDS at the start and every score into registers, so the block loop never waits on memory.
constexpr int MAXB = 16;  // 64-slot blocks per query (MAXE / 64 + 1 partial)
__global__ void __launch_bounds__(512) k_attn_dec_pv(AttnA a) {
  __shared__ bf16_t vsl[MAXE][32];
  __shared__ bf16_t pb[16][MAXE];
  const AttnGeom g(a);
  const int hg = blockIdx.x, ds = blockIdx.y * 32;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = hg * 16 + wave;
  const int64_t lds = a.win + a.ldc;
  // rows (4 x 16 bytes of this slice per entry)
  for (int i = tid; i < g.ntot * 4; i += 512) {
    const int e = i >> 2, c = i & 3;
    const int src = entry_src(a, g, e);
    *(uint4*)&vsl[e][c * 8] = src >= 0 ? *(const uint4*)(src_row(a, src) + ds + c * 8) : make_uint4(0, 0, 0, 0);
  }
  // the blocks (sparse_attn's loop) and this head's scores for them
  int blo[MAXB], bna[MAXB], bnb[MAXB];
  float sa[MAXB], sb[MAXB];
  int nblk = 0;
  {
    int e_lo = 0;
#pragma unroll
    for (int bi = 0; bi < MAXB; bi++) {
      blo[bi] = e_lo; bna[bi] = 0; bnb[bi] = 0; sa[bi] = -INFINITY; sb[bi] = -INFINITY;
      if (e_lo < g.ntot) {
        const int blk = g.col_of(e_lo) >> 6;
        const int e_hi = g.entries_below(64 * (blk + 1));
        bna[bi] = min(32, e_hi - e_lo);
        bnb[bi] = e_hi - e_lo - bna[bi];
        const float* sr = a.scratch + (int64_t)h * lds + e_lo;
        if (lane < bna[bi]) sa[bi] = sr[lane];
        if (lane < bnb[bi]) sb[bi] = sr[32 + lane];
        e_lo = e_hi;
        nblk = bi + 1;
      }
    }
  }
  // online softmax (sparse_attn's lanes and wave reductions)
  float mrun = -1e30f, lrun = 0.f, al[MAXB];
#pragma unroll
  for (int bi = 0; bi < MAXB; bi++) {
    al[bi] = 1.f;
    if (bi < nblk) {
      const float mnew = fmaxf(mrun, wave_max(fmaxf(sa[bi], sb[bi])));
      const float pa = sa[bi] == -INFINITY ? 0.f : expf(sa[bi] - mnew);
      const float pq = sb[bi] == -INFINITY ? 0.f : expf(sb[bi] - mnew);
      al[bi] = expf(mrun - mnew);
      lrun = lrun * al[bi] + wave_sum(pa + pq);
      mrun = mnew;
      if (lane < bna[bi]) pb[wave][blo[bi] + lane] = f2bf(pa);
      if (lane < bnb[bi]) pb[wave][blo[bi] + 32 + lane] = f2bf(pq);
    }
  }
  const float den = lrun + expf(a.sink[h] - mrun);
  __syncthreads();
  // P.V: o *= alpha, the second half's rows, then the first half's (sparse_attn's order; p == 0 rows add exact zeros)
  float o = 0.f;
#pragma unroll
  for (int bi = 0; bi < MAXB; bi++) {
    if (bi < nblk) {
      o *= al[bi];
      const int e_lo = blo[bi];
#pragma unroll 8
      for (int r = 0; r < bnb[bi]; r++) o = fmaf(bf2f(pb[wave][e_lo + 32 + r]), bf2f(vsl[e_lo + 32 + r][lane]), o);
#pragma unroll 8
      for (int r = 0; r < bna[bi]; r++) o = fmaf(bf2f(pb[wave][e_lo + r]), bf2f(vsl[e_lo + r][lane]), o);
    }
  }
  const int d = ds + lane;
  bf16_t* out = a.out + (int64_t)h * QD + d;
  if (a.rope_inv && ds >= QD - 64) {  // pair (d, d + 1) on lanes (2j, 2j + 1)
    const float oe = __shfl_xor(o, 1, 32);
    const float lo = lane & 1 ? oe : o, hi = lane & 1 ? o : oe;
    bf16_t e0, e1;
    rope_pair(bfround(__fdiv_rn(lo, den)), bfround(__fdiv_rn(hi, den)), g.p, a.rope_inv[(d - (QD - 64)) >> 1], true,
              &e0, &e1);
    *out = lane & 1 ? e1 : e0;
  } else {
    *out = f2bf(__fdiv_rn(o, den));
  }
}

void sparse_attn_dec(const AttnA& a, hipStream_t st) {
  const int ntot_max = a.win + a.nc;
  if (a.M != 1 || a.D != QD || a.H % 16 || !a.scratch || ntot_max > MAXE || a.nc > a.ldc) {
    fprintf(stderr, "ds4::sparse_attn_dec: unsupported arguments\n");
    abort();
  }
  // entries: at most win + nc (the grid covers that; workgroups past ntot write nothing)
  hipLaunchKernelGGL(k_attn_dec_score, dim3(a.H / 16, cdiv(ntot_max, 32)), dim3(256), 0, st, a);
  DS4_LAUNCH_CHECK();
  hipLaunchKernelGGL(k_attn_dec_pv, dim3(a.H / 16, QD / 32), dim3(512), 0, st, a);
  DS4_LAUNCH_CHECK();
}

void hc_dec(const HcDecA& a, hipStream_t st) {
  const int sl = a.slices;
  if (sl % HC || (HC * a.D) % sl || ((HC * a.D) / sl) % 256 || (a.post && !a.h_out) || (a.post == 2 && (!a.so || a.neo > 8)) ||
      (!a.post_only && !a.counter) || (a.x && (!a.pre_x || a.D % 32 || (uintptr_t)a.v % 16 || (uintptr_t)a.w % 16)) || (a.fn && (!a.pre || !a.post_o || !a.comb))) {
    fprintf(stderr, "ds4::hc_dec: unsupported arguments\n");
    abort();
  }
  const int E = (HC * a.D) / sl / 256;
  if (E == 4) hipLaunchKernelGGL(k_hc_dec<4>, dim3(sl), dim3(256), 0, st, a);
  else if (E == 2) hipLaunchKernelGGL(k_hc_dec<2>, dim3(sl), dim3(256), 0, st, a);
  else if (E == 1) hipLaunchKernelGGL(k_hc_dec<1>, dim3(sl), dim3(256), 0, st, a);
  else { fprintf(stderr, "ds4::hc_dec: %d elements per thread\n", E); abort(); }
  DS4_LAUNCH_CHECK();
}

}  // namespace kern::ds4
