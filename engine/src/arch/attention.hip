// Flash attention forward for gfx12 (bf16 WMMA, fp32 softmax).
//
// Each wave owns 16 queries. We compute S^T = K * Q^T so that in the C layout every lane holds one
// query (lane & 15) and 8 keys; that is exactly the B-operand layout of P^T for O^T = V^T * P^T,
// so P never leaves registers. O^T accumulators again hold one query per lane, so the softmax
// rescale is per-lane. V is stored transposed in LDS to feed the A operand.
//
// Masking: each query has an allowed key interval [lo, hi). This covers causal (hi = q + 1),
// Qwen-Image 2.1 block-causal prefixes (hi = end of own image block / q + 1 for text) and packed
// block-diagonal vision attention (lo = segment start).
#include "kcommon.h"
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace kern {
namespace {

constexpr int QW = 16;   // queries per wave

template <int D, int NW, int BK>
__global__ void __launch_bounds__(NW * 32) k_attn(AttnArgs a) {
  constexpr int BQ = QW * NW;
  constexpr int NT = NW * 32;
  constexpr int KS = D + 8;    // K tile row stride (bf16)
  constexpr int VS = BK + 8;   // V^T tile row stride (bf16)
  constexpr int ND = D / 16;
  constexpr int NKT = BK / 16;
  constexpr int KCH = BK * D / 8;          // 16B chunks in a K tile
  constexpr int VCH = (BK / 2) * (D / 8);  // key-pair x 8-dim ops in a V tile
  constexpr int KPT = (KCH + NT - 1) / NT;
  constexpr int VPT = (VCH + NT - 1) / NT;
  __shared__ __attribute__((aligned(16))) bf16_t Ks[BK * KS];
  __shared__ __attribute__((aligned(16))) bf16_t Vt[D * VS];
  __shared__ int rng[2];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int h = blockIdx.y;
  const int kvh = h / a.heads_per_kv;
  const int q = blockIdx.x * BQ + wave * QW + (lane & 15);
  const int ntot = a.lenA + a.lenB;
  const bool qok = q < a.Mq;

  int lo = 0, hi = ntot;
  if (!qok) { lo = ntot; hi = 0; }
  else {
    if (a.kv_lo) lo = a.kv_lo[q];
    if (a.kv_hi) hi = a.kv_hi[q];
  }

  if (tid == 0) { rng[0] = ntot; rng[1] = 0; }
  __syncthreads();
  if (qok) { atomicMin(&rng[0], lo); atomicMax(&rng[1], hi); }
  __syncthreads();
  const int blo = (rng[0] / BK) * BK, bhi = rng[1];

  uint4 qf[ND];
  {
    const bf16_t* qp = a.q + (int64_t)(qok ? q : 0) * a.q_ts + (int64_t)h * a.q_hs;
#pragma unroll
    for (int c = 0; c < ND; c++) {
      const int d = c * 16 + (lane >> 4) * 8;
      qf[c] = (qok && d < a.d) ? *(const uint4*)(qp + d) : uint4{0, 0, 0, 0};
    }
  }

  v8f o[ND];
#pragma unroll
  for (int c = 0; c < ND; c++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[c][i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.scale * 1.4426950408889634f;

#define KVPTR(isv, j)                                                                                    \
  ((j) < a.lenA ? ((isv) ? a.va : a.ka) + (int64_t)(j) * a.a_ts + (int64_t)kvh * a.a_hs                        \
                : ((isv) ? a.vb : a.kb) + (int64_t)((j) - a.lenA) * a.b_ts + (int64_t)kvh * a.b_hs)
#define GLOAD(J0)                                                                                        \
  {                                                                                                      \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      const int kr = c / (D / 8), d = (c % (D / 8)) * 8, j = (J0) + kr;                                  \
      const bool ok = c < KCH && j < ntot && d < a.d;                                                    \
      ks[i] = ok ? *(const uint4*)(KVPTR(false, ok ? j : 0) + d) : uint4{0, 0, 0, 0};                    \
    }                                                                                                    \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      const int kp = c % (BK / 2), d = (c / (BK / 2)) * 8, j = (J0) + 2 * kp;                              \
      const bool ok0 = c < VCH && j < ntot && d < a.d, ok1 = c < VCH && j + 1 < ntot && d < a.d;         \
      vs0[i] = ok0 ? *(const uint4*)(KVPTR(true, ok0 ? j : 0) + d) : uint4{0, 0, 0, 0};                  \
      vs1[i] = ok1 ? *(const uint4*)(KVPTR(true, ok1 ? j + 1 : 0) + d) : uint4{0, 0, 0, 0};              \
    }                                                                                                    \
  }
#define SSTORE()                                                                                         \
  {                                                                                                      \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      if (KCH % NT == 0 || c < KCH) {                                                                    \
        const int kr = c / (D / 8), d = (c % (D / 8)) * 8;                                               \
        *(uint4*)&Ks[kr * KS + d] = ks[i];                                                               \
      }                                                                                                  \
    }                                                                                                    \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      if (VCH % NT == 0 || c < VCH) {                                                                    \
        const int kp = c % (BK / 2), d = (c / (BK / 2)) * 8;                                               \
        const uint4 x0 = vs0[i], x1 = vs1[i];                                                            \
        *(uint32_t*)&Vt[(d + 0) * VS + 2 * kp] = (x0.x & 0xffffu) | (x1.x << 16);                        \
        *(uint32_t*)&Vt[(d + 1) * VS + 2 * kp] = (x0.x >> 16) | (x1.x & 0xffff0000u);                    \
        *(uint32_t*)&Vt[(d + 2) * VS + 2 * kp] = (x0.y & 0xffffu) | (x1.y << 16);                        \
        *(uint32_t*)&Vt[(d + 3) * VS + 2 * kp] = (x0.y >> 16) | (x1.y & 0xffff0000u);                    \
        *(uint32_t*)&Vt[(d + 4) * VS + 2 * kp] = (x0.z & 0xffffu) | (x1.z << 16);                        \
        *(uint32_t*)&Vt[(d + 5) * VS + 2 * kp] = (x0.z >> 16) | (x1.z & 0xffff0000u);                    \
        *(uint32_t*)&Vt[(d + 6) * VS + 2 * kp] = (x0.w & 0xffffu) | (x1.w << 16);                        \
        *(uint32_t*)&Vt[(d + 7) * VS + 2 * kp] = (x0.w >> 16) | (x1.w & 0xffff0000u);                    \
      }                                                                                                  \
    }                                                                                                    \
  }
  uint4 ks[KPT], vs0[VPT], vs1[VPT];

  if (blo < bhi) GLOAD(blo);
  for (int j0 = blo; j0 < bhi; j0 += BK) {
    __syncthreads();
    SSTORE();
    __syncthreads();
    if (j0 + BK < bhi) GLOAD(j0 + BK);  // prefetch next tile while computing this one

    v8f s[NKT];
#pragma unroll
    for (int kt = 0; kt < NKT; kt++) {
#pragma unroll
      for (int i = 0; i < 8; i++) s[kt][i] = 0.f;
#pragma unroll
      for (int c = 0; c < ND; c++) {
        const uint4 kf = *(const uint4*)&Ks[(kt * 16 + (lane & 15)) * KS + c * 16 + (lane >> 4) * 8];
        v8s av, bv;
        __builtin_memcpy(&av, &kf, 16);
        __builtin_memcpy(&bv, &qf[c], 16);
        s[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[kt]);
      }
    }
    const bool full = (j0 >= lo) && (j0 + BK <= hi);
    float mloc = -INFINITY;
#pragma unroll
    for (int kt = 0; kt < NKT; kt++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int j = j0 + kt * 16 + (lane >> 4) * 8 + i;
        const float v = (full || (j >= lo && j < hi)) ? s[kt][i] * sl2 : -INFINITY;
        s[kt][i] = v;
        mloc = fmaxf(mloc, v);
      }
    mloc = fmaxf(mloc, xor_half(mloc));
    // lazy rescale: keep a stale running max until the new one exceeds it by 2^8 (P stays <= 256)
    if (mloc > mrun + 8.f) {
      const float alpha = exp2f(mrun - mloc);  // 0 when mrun = -inf
      lrun *= alpha;
#pragma unroll
      for (int c = 0; c < ND; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[c][i] *= alpha;
      mrun = mloc;
    }
    const bool dead = mrun == -INFINITY;
    float lsum = 0.f;
    uint4 pb[NKT];
#pragma unroll
    for (int kt = 0; kt < NKT; kt++) {
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        p[i] = dead ? 0.f : exp2f(s[kt][i] - mrun);
        lsum += p[i];
      }
      pb[kt] = uint4{pack_bf2(p[0], p[1]), pack_bf2(p[2], p[3]), pack_bf2(p[4], p[5]), pack_bf2(p[6], p[7])};
    }
    lsum += xor_half(lsum);
    lrun += lsum;
#pragma unroll
    for (int c = 0; c < ND; c++) {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++) {
        const uint4 vf = *(const uint4*)&Vt[(c * 16 + (lane & 15)) * VS + kt * 16 + (lane >> 4) * 8];
        v8s av, bv;
        __builtin_memcpy(&av, &vf, 16);
        __builtin_memcpy(&bv, &pb[kt], 16);
        o[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, o[c]);
      }
    }
  }

  if (!qok) return;
  const float inv = lrun > 0.f ? 1.f / lrun : 0.f;
  bf16_t* op = a.o + (int64_t)q * a.o_ts + (int64_t)h * a.o_hs;
#pragma unroll
  for (int c = 0; c < ND; c++) {
    const int d = c * 16 + (lane >> 4) * 8;
    if (d < a.d) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = o[c][i] * inv;
      store8_bf(op + d, v);
    }
  }
}

#undef KVPTR
#undef GLOAD
#undef SSTORE

// ---------------- transposed-V kernel (DiT) ----------------
// Same math as k_attn, but V arrives as V^T rows (keys contiguous) so tiles are copied to LDS verbatim,
// loads are branch-free buffer loads (out-of-range keys read as zero), the two key segments are walked
// as separate tile ranges (a tile never straddles them), barriers only order LDS, and each wave can own
// QT query tiles so every K / V^T fragment read from LDS feeds QT WMMAs.
typedef unsigned int v4u_t __attribute__((ext_vector_type(4)));
constexpr int RSRC = 0x31004000;
constexpr uint32_t OOBV = 0x80000000u;
__device__ __forceinline__ uint4 bld(__amdgpu_buffer_rsrc_t r, uint32_t off) {
  const v4u_t v = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
  return uint4{v.x, v.y, v.z, v.w};
}
// lane i <- lane i ^ 16 with v_permlanex16 (a VALU op; __shfl_xor goes through ds_bpermute)
__device__ __forceinline__ float xhalf(float v) {
  return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
}
typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
constexpr int RK = 4;  // depth of the LDS fragment ring of the one-query-tile waves (fragments in flight ahead of their WMMA)
__device__ __forceinline__ void lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// GATE: output gate (AttnArgs::gate) in the epilogue; its own instantiations (head dim 128), since the extra epilogue
// code alone cost the ungated kernel ~1% (more registers). The gated bf16 8 x 32 x 1 shape is held to 8 waves per
// SIMD (<= 192 VGPRs): left alone it took 203 and ran at 6 waves, +5.6% cycles over the ungated kernel.
template <int D, int NW, int BK, int QT, bool Q8, bool GATE>
constexpr int attn_vt_min_waves() { return GATE && !Q8 && NW == 8 && BK == 32 && QT == 1 ? 8 : 1; }
template <int D, int NW, int BK, int QT, bool Q8, bool GATE = false>
__global__ void __launch_bounds__(NW * 32, (attn_vt_min_waves<D, NW, BK, QT, Q8, GATE>())) k_attn_vt(AttnArgs a) {
  constexpr int BQ = QW * QT * NW;
  constexpr int NT = NW * 32;
  constexpr int KS = Q8 ? (D + 16) / 2 : D + 8;  // K tile row stride (bf16 units; int8 rows: D + 16 bytes)
  constexpr int KSB = KS * 2;                      // ... in bytes
  constexpr int NQ = Q8 ? D / 32 : D / 16;         // 16-byte Q fragments per query tile
  constexpr int VS = BK + 8;   // V^T tile row stride (bf16)
  constexpr int ND = D / 16;
  constexpr int NKT = BK / 16;
  constexpr int KCH = Q8 ? BK * D / 16 : BK * D / 8;  // 16B chunks in a K tile
  constexpr int KEL = Q8 ? 16 : 8;                      // K elements per chunk
  constexpr int VCH = D * BK / 8;  // 16B chunks in a V^T tile
  constexpr int KPT = (KCH + NT - 1) / NT;
  constexpr int VPT = (VCH + NT - 1) / NT;
  __shared__ __attribute__((aligned(16))) bf16_t Ks[BK * KS];
  __shared__ __attribute__((aligned(16))) bf16_t Vt[D * VS];
  __shared__ float skt[Q8 ? BK : 1];  // per-key K scales of the tile (int8 K)
  __shared__ int rng[2];
  uint8_t* const Kb = (uint8_t*)Ks;

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int h = blockIdx.y;
  const int kvh = h / a.heads_per_kv;
  const int ntot = a.lenA + a.lenB;

  int lo[QT], hi[QT];
  bool qok[QT];
  int wlo = 0, whi = ntot;  // keys valid for every query of this wave
  if (tid == 0) { rng[0] = ntot; rng[1] = 0; }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < QT; t++) {
    const int q = blockIdx.x * BQ + (wave * QT + t) * QW + (lane & 15);
    qok[t] = q < a.Mq;
    lo[t] = 0; hi[t] = ntot;
    if (!qok[t]) { lo[t] = ntot; hi[t] = 0; }
    else {
      if (a.kv_lo) lo[t] = a.kv_lo[q];
      if (a.kv_hi) hi[t] = a.kv_hi[q];
      atomicMin(&rng[0], lo[t]);
      atomicMax(&rng[1], hi[t]);
    }
    wlo = max(wlo, lo[t]);
    whi = min(whi, hi[t]);
  }
  wlo = (int)wave_max((float)wlo);  // exact for |x| < 2^24
  whi = (int)-wave_max((float)-whi);
  __syncthreads();
  const int r0 = rng[0], r1 = rng[1];

  const float sl2 = a.scale * 1.4426950408889634f;
  uint4 qf[QT][NQ];
  float smul[QT];  // logit multiplier per query (scale * log2 e, times the int8 Q scale)
#pragma unroll
  for (int t = 0; t < QT; t++) {
    const int q = blockIdx.x * BQ + (wave * QT + t) * QW + (lane & 15);
    const int64_t qo = (int64_t)(qok[t] ? q : 0) * a.q_ts + (int64_t)h * a.q_hs;
    smul[t] = sl2;
    if constexpr (Q8) {
      if (qok[t]) smul[t] *= a.sq[(int64_t)q * a.heads + h];
#pragma unroll
      for (int c = 0; c < NQ; c++) {
        const int d = c * 32 + (lane >> 4) * 16;
        qf[t][c] = (qok[t] && d < a.d) ? *(const uint4*)(a.q8 + qo + d) : uint4{0, 0, 0, 0};
      }
    } else {
#pragma unroll
      for (int c = 0; c < NQ; c++) {
        const int d = c * 16 + (lane >> 4) * 8;
        qf[t][c] = (qok[t] && d < a.d) ? *(const uint4*)(a.q + qo + d) : uint4{0, 0, 0, 0};
      }
    }
  }

  v8f o[QT][ND];
#pragma unroll
  for (int t = 0; t < QT; t++)
#pragma unroll
    for (int c = 0; c < ND; c++)
#pragma unroll
      for (int i = 0; i < 8; i++) o[t][c][i] = 0.f;
  float mrun[QT], lrun[QT];
#pragma unroll
  for (int t = 0; t < QT; t++) { mrun[t] = -INFINITY; lrun[t] = 0.f; }

  // tiles: A segment [0, nta), B segment [nta, nta + ntb)
  const int nta = (a.lenA + BK - 1) / BK, ntb = (a.lenB + BK - 1) / BK;
  int vt0, vt1;
  if (r0 >= r1) { vt0 = vt1 = 0; }
  else {
    vt0 = r0 < a.lenA ? r0 / BK : nta + (r0 - a.lenA) / BK;
    vt1 = r1 <= a.lenA ? (r1 + BK - 1) / BK : nta + (r1 - a.lenA + BK - 1) / BK;
    vt1 = min(vt1, nta + ntb);
  }
  constexpr int KE = Q8 ? 1 : 2;  // bytes per K element
  const __amdgpu_buffer_rsrc_t rka = __builtin_amdgcn_make_buffer_rsrc(Q8 ? (void*)a.ka8 : (void*)a.ka, 0, (int)min((int64_t)a.lenA * a.a_ts * KE, int64_t(0x7fffffff)), RSRC);
  const __amdgpu_buffer_rsrc_t rkb = __builtin_amdgcn_make_buffer_rsrc(Q8 ? (void*)a.kb8 : (void*)a.kb, 0, (int)min((int64_t)a.lenB * a.b_ts * KE, int64_t(0x7fffffff)), RSRC);
  const __amdgpu_buffer_rsrc_t rva = __builtin_amdgcn_make_buffer_rsrc((void*)a.va, 0, (int)min((int64_t)a.heads * a.a_vhs * 2, int64_t(0x7fffffff)), RSRC);
  const __amdgpu_buffer_rsrc_t rvb = __builtin_amdgcn_make_buffer_rsrc((void*)a.vb, 0, (int)min((int64_t)a.heads * a.b_vhs * 2, int64_t(0x7fffffff)), RSRC);

  uint4 ks[KPT], vs[VPT];
  float kss = 0.f;  // this thread's key scale (tid < BK, int8 K)
#define GLOAD(VT_)                                                                                       \
  {                                                                                                      \
    const bool sb = (VT_) >= nta;                                                                        \
    const int j0s = sb ? ((VT_) - nta) * BK : (VT_) * BK;                                                \
    const int slen = sb ? a.lenB : a.lenA;                                                               \
    const int64_t ts = sb ? a.b_ts : a.a_ts, hs = sb ? a.b_hs : a.a_hs;                                     \
    const int64_t vhs = sb ? a.b_vhs : a.a_vhs, vds = sb ? a.b_vds : a.a_vds;                               \
    /* 32-bit offsets: the tile part is scalar, the row / column part per thread; keys past the segment */ \
    /* read 0 through the buffer range (num_records = len * ts * KE), as OOBV did */                     \
    const uint32_t ts2 = (uint32_t)(ts * KE), tb = (uint32_t)(((int64_t)j0s * ts + kvh * hs) * KE);         \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      const int kr = c / (D / KEL), d = (c % (D / KEL)) * KEL;                                           \
      const bool ok = (KCH % NT == 0 || c < KCH) && (D <= a.d || d < a.d);                               \
      ks[i] = bld(sb ? rkb : rka, ok ? tb + (uint32_t)kr * ts2 + (uint32_t)(d * KE) : OOBV);             \
    }                                                                                                    \
    if constexpr (Q8) {                                                                                  \
      const int j = j0s + tid;                                                                           \
      if (tid < BK) kss = j < slen ? (sb ? a.skb : a.ska)[(int64_t)j * a.kv_heads + kvh] : 0.f;             \
    }                                                                                                    \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      const int d = c / (BK / 8), kc = (c % (BK / 8)) * 8;                                               \
      const uint32_t off = (c < VCH && d < a.d) ? (uint32_t)((kvh * vhs + d * vds + j0s + kc) * 2) : OOBV; \
      vs[i] = bld(sb ? rvb : rva, off);                                                                  \
    }                                                                                                    \
  }
#define SSTORE()                                                                                         \
  {                                                                                                      \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      if (KCH % NT == 0 || c < KCH) *(uint4*)&Kb[(c / (D / KEL)) * KSB + (c % (D / KEL)) * KEL * KE] = ks[i]; \
    }                                                                                                    \
    if constexpr (Q8) { if (tid < BK) skt[tid] = kss; }                                                  \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                    \
      const int c = tid + i * NT;                                                                        \
      if (VCH % NT == 0 || c < VCH) *(uint4*)&Vt[(c / (BK / 8)) * VS + (c % (BK / 8)) * 8] = vs[i];       \
    }                                                                                                    \
  }

  if (vt0 < vt1) GLOAD(vt0);
  for (int vt = vt0; vt < vt1; vt++) {
    lds_bar();
    SSTORE();
    lds_bar();
    if (vt + 1 < vt1) GLOAD(vt + 1);  // prefetch next tile while computing this one
    const bool sb = vt >= nta;
    const int j0s = sb ? (vt - nta) * BK : vt * BK;
    const int slen = sb ? a.lenB : a.lenA;
    const int rk0 = sb ? a.lenA + j0s : j0s;  // real index of the tile's first key

    // On gfx12 a WMMA holds its SIMD's issue for its whole duration (16 cycles bf16) and VALU work only fills the
    // gaps, so the loop is arranged to keep WMMAs fed: LDS fragments stream through a ring of registers ahead of
    // their WMMA (the compiler otherwise reads each one right before its use and exposes the LDS latency), the
    // first V^T fragments are read before the softmax, and the softmax itself is kept short.
    v8f s[QT][NKT];
    if constexpr (!Q8 && QT == 1) {
      // fragment i: dims c = i / NKT, keys kt = i % NKT (the NKT independent accumulators alternate). The K
      // fragments come in bursts of 4 (two groups of 4 registers): each burst is one hand-over from the WMMAs to
      // the LDS reads instead of one per WMMA (-1.5% cycles, kforge exp/cyc/dit_attn)
      constexpr int NF = NQ * NKT;
      auto kfrag = [&](int i) __attribute__((always_inline)) {
        return *(const uint4*)&Ks[((i % NKT) * 16 + (lane & 15)) * KS + (i / NKT) * 16 + (lane >> 4) * 8];
      };
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) s[0][kt][i] = 0.f;
      if constexpr (NF % 4 != 0) {  // ring of RK, one read after each WMMA
        uint4 kr[RK];
#pragma unroll
        for (int i = 0; i < RK; i++) kr[i] = kfrag(i);
#pragma unroll
        for (int i = 0; i < NF; i++) {
          v8s av, bv;
          __builtin_memcpy(&av, &kr[i % RK], 16);
          __builtin_memcpy(&bv, &qf[0][i / NKT], 16);
          s[0][i % NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[0][i % NKT]);
          if (i + RK < NF) kr[i % RK] = kfrag(i + RK);
          __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);                    // the WMMA,
          if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);  // then the read refilling its slot
        }
      } else {
      uint4 kr[8];
#pragma unroll
      for (int i = 0; i < 4; i++) kr[i] = kfrag(i);
#pragma unroll
      for (int g = 0; g < NF / 4; g++) {
        if (g + 1 < NF / 4) {
#pragma unroll
          for (int i = 0; i < 4; i++) kr[((g + 1) & 1) * 4 + i] = kfrag((g + 1) * 4 + i);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int f = g * 4 + i;
          v8s av, bv;
          __builtin_memcpy(&av, &kr[(g & 1) * 4 + i], 16);
          __builtin_memcpy(&bv, &qf[0][f / NKT], 16);
          s[0][f % NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[0][f % NKT]);
        }
        if (g + 1 < NF / 4) __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);  // the next burst's reads,
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);                      // then this burst's WMMAs
      }
      }
    } else {
#pragma unroll
    for (int kt = 0; kt < NKT; kt++) {
      if constexpr (Q8) {
        v8i si[QT];
#pragma unroll
        for (int t = 0; t < QT; t++)
#pragma unroll
          for (int i = 0; i < 8; i++) si[t][i] = 0;
#pragma unroll
        for (int c = 0; c < NQ; c++) {
          const uint4 kf = *(const uint4*)&Kb[(kt * 16 + (lane & 15)) * KSB + c * 32 + (lane >> 4) * 16];
          const v2i k0 = {(int)kf.x, (int)kf.y}, k1 = {(int)kf.z, (int)kf.w};
#pragma unroll
          for (int t = 0; t < QT; t++) {
            const v2i q0 = {(int)qf[t][c].x, (int)qf[t][c].y}, q1 = {(int)qf[t][c].z, (int)qf[t][c].w};
            si[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, k0, true, q0, si[t], false);
            si[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, k1, true, q1, si[t], false);
          }
        }
        const float4 ka = *(const float4*)&skt[kt * 16 + (lane >> 4) * 8];
        const float4 kb = *(const float4*)&skt[kt * 16 + (lane >> 4) * 8 + 4];
        const float ksc[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
        for (int t = 0; t < QT; t++)
#pragma unroll
          for (int i = 0; i < 8; i++) s[t][kt][i] = (float)si[t][i] * ksc[i];
      } else {
#pragma unroll
        for (int t = 0; t < QT; t++)
#pragma unroll
          for (int i = 0; i < 8; i++) s[t][kt][i] = 0.f;
#pragma unroll
        for (int c = 0; c < NQ; c++) {
          const uint4 kf = *(const uint4*)&Ks[(kt * 16 + (lane & 15)) * KS + c * 16 + (lane >> 4) * 8];
          v8s av;
          __builtin_memcpy(&av, &kf, 16);
#pragma unroll
          for (int t = 0; t < QT; t++) {
            v8s bv;
            __builtin_memcpy(&bv, &qf[t][c], 16);
            s[t][kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[t][kt]);
          }
        }
      }
    }
    }
    const bool full = !a.kbias && (j0s + BK <= slen) && rk0 >= wlo && rk0 + BK <= whi;
    // V^T fragment i: dims c = i / NKT, keys kt = i % NKT
    auto vfrag = [&](int i) __attribute__((always_inline)) {
      return *(const uint4*)&Vt[((i / NKT) * 16 + (lane & 15)) * VS + (i % NKT) * 16 + (lane >> 4) * 8];
    };
    uint4 vr[RK];
    if constexpr (QT == 1) {
#pragma unroll
      for (int i = 0; i < RK; i++) vr[i] = vfrag(i);
    }
    __builtin_amdgcn_sched_barrier(0);  // keep those reads ahead of the softmax
    uint4 pb[QT][NKT];
#pragma unroll
    for (int t = 0; t < QT; t++) {
      // full tiles: the max is taken on the raw logits (smul >= 0) and the scale goes into the exp argument (m1);
      // other tiles are masked / scaled / biased first (m1 = 1)
      float mloc = -INFINITY, m1 = 1.f;
      if (full) {
#pragma unroll
        for (int kt = 0; kt < NKT; kt++)
#pragma unroll
          for (int i = 0; i < 8; i++) mloc = fmaxf(mloc, s[t][kt][i]);
        mloc = fmaxf(mloc, xhalf(mloc)) * smul[t];
        m1 = smul[t];
      } else {
#pragma unroll
        for (int kt = 0; kt < NKT; kt++)
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int jo = kt * 16 + (lane >> 4) * 8 + i;
            const int j = rk0 + jo;
            const bool ok = j0s + jo < slen && j >= lo[t] && j < hi[t];
            float v = ok ? s[t][kt][i] * smul[t] : -INFINITY;
            if (ok && a.kbias) v += a.kbias[j] * 1.4426950408889634f;
            s[t][kt][i] = v;
            mloc = fmaxf(mloc, v);
          }
        mloc = fmaxf(mloc, xhalf(mloc));
      }
      // lazy rescale: keep a stale running max until the new one exceeds it by 2^8 (P stays <= 256)
      if (mloc > mrun[t] + 8.f) {
        const float alpha = exp2f(mrun[t] - mloc);  // 0 when mrun = -inf
        lrun[t] *= alpha;
#pragma unroll
        for (int c = 0; c < ND; c++)
#pragma unroll
          for (int i = 0; i < 8; i++) o[t][c][i] *= alpha;
        mrun[t] = mloc;
      }
      // P = 2^(s m1 - m) in [0, 256] (finite): bf16 by round-half-up (+0x8000, keep the high half), two per v_perm.
      // The row sum adds exactly these bf16 values (v_dot2 with (1, 1): one op per pair, and the normalisation
      // matches the weights the WMMAs use); it stays a per-lane partial sum (both halves see the same rescales)
      // until the end.
      const float mr = mrun[t] == -INFINITY ? 0.f : mrun[t];  // all-masked rows: exp2(-inf) = 0
      const v2bf one2 = {(__bf16)1.f, (__bf16)1.f};
      float lsum = lrun[t];
#pragma unroll
      for (int kt = 0; kt < NKT; kt++) {
        uint32_t u[8], w[4];
#pragma unroll
        for (int i = 0; i < 8; i++) u[i] = __float_as_uint(__builtin_amdgcn_exp2f(fmaf(s[t][kt][i], m1, -mr))) + 0x8000u;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          w[i] = __builtin_amdgcn_perm(u[2 * i + 1], u[2 * i], 0x07060302u);
          lsum = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, w[i]), one2, lsum, false);
        }
        pb[t][kt] = uint4{w[0], w[1], w[2], w[3]};
      }
      lrun[t] = lsum;
    }
    if constexpr (QT == 1) {
      constexpr int NF = ND * NKT;
#pragma unroll
      for (int i = 0; i < NF; i++) {
        v8s av, bv;
        __builtin_memcpy(&av, &vr[i % RK], 16);
        __builtin_memcpy(&bv, &pb[0][i % NKT], 16);
        o[0][i / NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, o[0][i / NKT]);
        if (i + RK < NF) vr[i % RK] = vfrag(i + RK);
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
      }
    } else {
#pragma unroll
    for (int c = 0; c < ND; c++) {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++) {
        const uint4 vf = *(const uint4*)&Vt[(c * 16 + (lane & 15)) * VS + kt * 16 + (lane >> 4) * 8];
        v8s av;
        __builtin_memcpy(&av, &vf, 16);
#pragma unroll
        for (int t = 0; t < QT; t++) {
          v8s bv;
          __builtin_memcpy(&bv, &pb[t][kt], 16);
          o[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, o[t][c]);
        }
      }
    }
    }
  }
#undef GLOAD
#undef SSTORE

#pragma unroll
  for (int t = 0; t < QT; t++) {
    if (!qok[t]) continue;
    const int q = blockIdx.x * BQ + (wave * QT + t) * QW + (lane & 15);
    const float lt = lrun[t] + xhalf(lrun[t]);  // the two halves' partial row sums
    const float inv = lt > 0.f ? 1.f / lt : 0.f;
    bf16_t* op = a.o + (int64_t)q * a.o_ts + (int64_t)h * a.o_hs;
#pragma unroll
    for (int c = 0; c < ND; c++) {
      const int d = c * 16 + (lane >> 4) * 8;
      if (d < a.d) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = o[t][c][i] * inv;
        if constexpr (GATE) {  // the separate gate pass's arithmetic on the stored bf16 output
          float gv[8];
          load8_bf(a.gate + (int64_t)q * a.g_ts + (int64_t)h * a.g_hs + d, gv);
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = bf2f(f2bf(v[i])) * sigmoidf_(gv[i]);
        }
        store8_bf(op + d, v);
      }
    }
  }
}

// ---------------- hand-allocated ring kernel (DiT, head dim 128, transposed V) ----------------
// k_attn_vt<128, *, 32, 1, false> (bf16 Q.K) / <128, *, 64, 1, true> (int8 Q.K) with the tile loop written in asm
// (gen_dit_ring.py -> dit_attn_ring.inc; the file header has the register map and the stream). Same instructions on the
// same values, so the outputs are bit-identical; the K / V^T fragments come from a fragment-tiled copy made by
// k_dit_tile (no LDS: each wave streams its own tiles through a ring of registers, so it also walks only the key tiles
// its own queries see; a tile it skips that k_attn_vt walks is masked for all its queries and adds exact zeros).
// kforge exp/cyc/dit_attn (k_tf3), ledger 2026-12-10-dit-attn-asm-ring.
namespace dring {
#include "dit_attn_ring.inc"
typedef float v32f __attribute__((ext_vector_type(32)));
typedef unsigned v32u __attribute__((ext_vector_type(32)));
typedef unsigned v16u __attribute__((ext_vector_type(16)));
constexpr int D = 128, ND = 8, NW = 4;  // waves per workgroup: they share nothing, the shape only orders the work
template <bool Q8>
struct Geo {
  static constexpr int BK = Q8 ? 64 : 32, NKT = BK / 16, NQ = Q8 ? 4 : 8;
  static constexpr int KB = NKT * NQ * 512, VB = NKT * ND * 512, TBT = KB + VB + (Q8 ? BK * 4 : 0);
};
static_assert(Geo<false>::TBT == DRING_BF_R8_B1_TBT && Geo<true>::TBT == DRING_I8_R8_B1_TBT, "dit_attn_ring.inc");

// The tiled copy: per kv head, the key tiles of segment A then B, each [K blocks | V^T blocks | int8: key scales].
// Every 16-byte chunk is read as k_attn_vt's GLOAD reads it (same buffer ranges and offsets: K past the segment reads 0,
// V^T rows as far as the tile reaches), so the fragments are the ones its LDS tiles hold. A workgroup takes TP tiles
// (V^T rows of 128 bytes) of one kv head and reads whole rows, each chunk stored to its slot in the tiled layout.
template <bool Q8>
__global__ void __launch_bounds__(256) k_dit_tile(AttnArgs a, uint8_t* out, int nta, int nt) {
  using G = Geo<Q8>;
  constexpr int KE = Q8 ? 1 : 2, TP = Q8 ? 1 : 2;
  constexpr int RC = D * KE / 16;           // 16-byte chunks per K row
  constexpr int KC = G::BK * RC;            // ... per tile's K
  constexpr int VR = G::BK * 2 / 16;        // ... per V^T row of a tile
  constexpr int VC = D * VR;                // ... per tile's V^T
  const int kvh = blockIdx.y, tid = threadIdx.x;
#pragma unroll
  for (int tp = 0; tp < TP; tp++) {
    const int t = blockIdx.x * TP + tp;
    if (t >= nt) break;
    const bool sb = t >= nta;
    const int j0s = sb ? (t - nta) * G::BK : t * G::BK;
    const int slen = sb ? a.lenB : a.lenA;
    uint8_t* tb_out = out + ((int64_t)kvh * nt + t) * G::TBT;
    {  // K: chunk i = key kr, dims d .. d + 16 / KE
      const int64_t ts = sb ? a.b_ts : a.a_ts, hs = sb ? a.b_hs : a.a_hs;
      const void* kp = Q8 ? (sb ? (const void*)a.kb8 : (const void*)a.ka8) : (sb ? (const void*)a.kb : (const void*)a.ka);
      const __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)kp, 0, (int)min((int64_t)slen * ts * KE, int64_t(0x7fffffff)), RSRC);
      const uint32_t ts2 = (uint32_t)(ts * KE), tb = (uint32_t)(((int64_t)j0s * ts + kvh * hs) * KE);
#pragma unroll
      for (int i0 = 0; i0 < KC; i0 += 256) {
        const int i = i0 + tid, kr = i / RC, d = (i % RC) * 16 / KE;
        const uint4 v = bld(r, tb + (uint32_t)kr * ts2 + (uint32_t)(d * KE));
        const int kt = kr / 16, c = Q8 ? d / 32 : d / 16, l = (kr & 15) + (Q8 ? (d & 31) / 16 : (d & 15) / 8) * 16;
        *(uint4*)(tb_out + (kt * G::NQ + c) * 512 + l * 16) = v;
      }
    }
    {  // V^T: chunk i = dim d, keys kc .. kc + 8
      const int64_t vhs = sb ? a.b_vhs : a.a_vhs, vds = sb ? a.b_vds : a.a_vds;
      const __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)(sb ? a.vb : a.va), 0, (int)min((int64_t)a.heads * vhs * 2, int64_t(0x7fffffff)), RSRC);
#pragma unroll
      for (int i0 = 0; i0 < VC; i0 += 256) {
        const int i = i0 + tid, d = i / VR, kc = (i % VR) * 8;
        const uint4 v = bld(r, (uint32_t)((kvh * vhs + d * vds + j0s + kc) * 2));
        const int kt = kc / 16, c = d / 16, l = (d & 15) + ((kc & 15) / 8) * 16;
        *(uint4*)(tb_out + G::KB + (kt * ND + c) * 512 + l * 16) = v;
      }
    }
    if constexpr (Q8) {
      if (tid < G::BK) {
        const int j = j0s + tid;
        ((float*)(tb_out + G::KB + G::VB))[tid] = j < slen ? (sb ? a.skb : a.ska)[(int64_t)j * a.kv_heads + kvh] : 0.f;
      }
    }
  }
}

// VAR: the ring variant (gen_dit_ring.py VARIANTS, numbered per Q.K type)
template <bool Q8, bool GATE, int VAR>
__global__ void __launch_bounds__(NW * 32) k_dit_ring(AttnArgs a, const uint8_t* tiles, int nta, int nt, int64_t tbytes) {
  using G = Geo<Q8>;
  constexpr int BK = G::BK;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int h = blockIdx.y, kvh = h / a.heads_per_kv;
  const int ntot = a.lenA + a.lenB;
  const int q = (blockIdx.x * NW + wave) * QW + (lane & 15);
  const bool qok = q < a.Mq;
  int lo = 0, hi = ntot;
  if (!qok) { lo = ntot; hi = 0; }
  else {
    if (a.kv_lo) lo = a.kv_lo[q];
    if (a.kv_hi) hi = a.kv_hi[q];
  }
  // keys valid for every query of the wave (k_attn_vt's wlo / whi: they pick the unmasked softmax path), and the key
  // range of its valid queries (its tiles)
  const int wlo = __builtin_amdgcn_readfirstlane((int)wave_max((float)max(0, lo)));
  const int whi = __builtin_amdgcn_readfirstlane((int)-wave_max((float)-min(ntot, hi)));
  const int r0 = __builtin_amdgcn_readfirstlane((int)-wave_max((float)-(qok ? lo : ntot)));
  const int r1 = __builtin_amdgcn_readfirstlane((int)wave_max((float)(qok ? hi : 0)));
  int vt0 = 0, vt1 = 0;
  if (r0 < r1) {
    vt0 = r0 < a.lenA ? r0 / BK : nta + (r0 - a.lenA) / BK;
    vt1 = r1 <= a.lenA ? (r1 + BK - 1) / BK : nta + (r1 - a.lenA + BK - 1) / BK;
    vt1 = min(vt1, nt);
  }

  const float sl2 = a.scale * 1.4426950408889634f;
  float smul = sl2;  // logit multiplier (scale * log2 e, times the int8 Q scale)
  const int64_t qo = (int64_t)(qok ? q : 0) * a.q_ts + (int64_t)h * a.q_hs;
  using QV = typename std::conditional<Q8, v16u, v32u>::type;
  QV qv;  // Q^T fragment c in [4c, 4c + 3]
  if constexpr (Q8) {
    if (qok) smul *= a.sq[(int64_t)q * a.heads + h];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const uint4 v = qok ? *(const uint4*)(a.q8 + qo + c * 32 + (lane >> 4) * 16) : uint4{0, 0, 0, 0};
      qv[4 * c] = v.x; qv[4 * c + 1] = v.y; qv[4 * c + 2] = v.z; qv[4 * c + 3] = v.w;
    }
  } else {
#pragma unroll
    for (int c = 0; c < 8; c++) {
      const uint4 v = qok ? *(const uint4*)(a.q + qo + c * 16 + (lane >> 4) * 8) : uint4{0, 0, 0, 0};
      qv[4 * c] = v.x; qv[4 * c + 1] = v.y; qv[4 * c + 2] = v.z; qv[4 * c + 3] = v.w;
    }
  }
  v32f o0, o1;  // O^T: chunk c in [c % 4 * 8, + 7] of o(c / 4)
#pragma unroll
  for (int i = 0; i < 32; i++) o0[i] = o1[i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const int lh8 = (lane >> 4) * 8, lov = lo - lh8, hiv = hi - lh8;
  const uint32_t vo = (uint32_t)lane * 16, sco = (uint32_t)(lane >> 4) * 32;
  (void)sco;
  const int64_t hoff = (int64_t)kvh * nt * G::TBT;
  const uint64_t base = (uint64_t)(tiles + hoff);
  const uint32_t base_lo = (uint32_t)base, base_hi = (uint32_t)(base >> 32);
  const uint32_t nrec = (uint32_t)min(tbytes - hoff, int64_t(0x7fffffff));
  const int lena = a.lenA, lenb = a.lenB;
  if (vt0 < vt1) {
    if constexpr (Q8) { DRING_STMT_I8(VAR) }
    else { DRING_STMT_BF(VAR) }
  }

  if (!qok) return;
  const float lt = lrun + xhalf(lrun);  // the two halves' partial row sums
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  bf16_t* op = a.o + (int64_t)q * a.o_ts + (int64_t)h * a.o_hs;
#pragma unroll
  for (int c = 0; c < ND; c++) {
    const int d = c * 16 + (lane >> 4) * 8;
    const v32f& s = c < 4 ? o0 : o1;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = s[(c % 4) * 8 + i] * inv;
    if constexpr (GATE) {  // the separate gate pass's arithmetic on the stored bf16 output
      float gv[8];
      load8_bf(a.gate + (int64_t)q * a.g_ts + (int64_t)h * a.g_hs + d, gv);
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = bf2f(f2bf(v[i])) * sigmoidf_(gv[i]);
    }
    store8_bf(op + d, v);
  }
}

template <bool Q8>
int ring_nt(const AttnArgs& a, int* nta) {
  constexpr int BK = Geo<Q8>::BK;
  *nta = (a.lenA + BK - 1) / BK;
  return *nta + (a.lenB + BK - 1) / BK;
}
int ring_kv_heads(const AttnArgs& a) { return a.heads / a.heads_per_kv; }

template <bool Q8>
void ring_launch(const AttnArgs& a, void* scratch, int var, bool tile, hipStream_t st) {
  using G = Geo<Q8>;
  int nta;
  const int nt = ring_nt<Q8>(a, &nta), nkv = ring_kv_heads(a);
  if (nt == 0) return;
  uint8_t* tiles = (uint8_t*)scratch;
  if (tile) hipLaunchKernelGGL((k_dit_tile<Q8>), dim3((nt + (Q8 ? 0 : 1)) / (Q8 ? 1 : 2), nkv), dim3(256), 0, st, a, tiles, nta, nt);
  if (var < 0) return;  // the tiled copy only (tests)
  const int64_t tbytes = (int64_t)nkv * nt * G::TBT;
  const dim3 g((a.Mq + QW * NW - 1) / (QW * NW), a.heads);
#define RL_(GT, V) hipLaunchKernelGGL((k_dit_ring<Q8, GT, V>), g, dim3(NW * 32), 0, st, a, tiles, nta, nt, tbytes)
#define CB_(V) case V: if constexpr (!Q8) RL_(GT_, V); break;
#define CI_(V) case V: if constexpr (Q8) RL_(GT_, V); break;
#define RV_                                                                      \
  if constexpr (Q8) { switch (min(var, DRING_NV_I8 - 1)) { DRING_CASES_I8(CI_) } } \
  else { switch (min(var, DRING_NV_BF - 1)) { DRING_CASES_BF(CB_) } }
  if (a.gate) {
    constexpr bool GT_ = true;
    RV_
  } else {
    constexpr bool GT_ = false;
    RV_
  }
#undef CB_
#undef CI_
#undef RV_
#undef RL_
}
}  // namespace dring

// ---------------- hand-allocated ring kernel, head dim 256 (Ideogram 4.6) ----------------
// The plain head-dim-256 path (k_attn<256, 4, 16>: V not transposed, one segment, no mask) with the tile loop written in
// asm (gen_dit_ring256.py -> dit_attn_ring256.inc; its header has the register map, the stream and the softmax). The
// softmax replays k_attn<256, 4, 16>'s compiled instructions per 16-key half, so the outputs are bit-identical; the K /
// V^T fragments stream from a fragment-tiled copy (k_ring256_tile, or the producer: QKNormArgs::k_tiles) through a
// ring of registers, no LDS. Layout per kv head: tiles of 32 keys, RING256_TBT bytes each, [K blocks | V^T blocks].
namespace dring256 {
#include "dit_attn_ring256.inc"
typedef float v32f __attribute__((ext_vector_type(32)));
typedef unsigned v32u __attribute__((ext_vector_type(32)));
constexpr int D = 256, ND = 16, NW = 4, BK = RING256_BK, TBT = RING256_TBT, KB = TBT / 2;
static_assert(DRING256_R10_B2_TBT == TBT, "dit_attn_ring256.inc");

int ntiles(const AttnArgs& a) { return (a.lenA + BK - 1) / BK; }
int kv_heads(const AttnArgs& a) { return a.heads / a.heads_per_kv; }

// The tiled copy of K and / or V^T: one workgroup per (tile, kv head). Keys past the sequence are 0 (V^T must be: the
// ring masks those keys' logits, P = 0 times V). V is read as rows into LDS and written transposed.
template <bool DOK, bool DOV>
__global__ void __launch_bounds__(256) k_ring256_tile(AttnArgs a, uint8_t* out, int nt) {
  __shared__ __attribute__((aligned(16))) uint16_t vs[DOV ? BK : 1][D + 8];
  const int t = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
  const int n = a.lenA, j0 = t * BK;
  uint8_t* tb = out + ((int64_t)kvh * nt + t) * TBT;
  constexpr int NCH = BK * D / 8;  // 16-byte chunks of K (and of V^T) per tile
  if constexpr (DOK) {
#pragma unroll
    for (int i = tid; i < NCH; i += 256) {
      const int kr = i / (D / 8), d = (i % (D / 8)) * 8, j = j0 + kr;
      const uint4 v = j < n ? *(const uint4*)(a.ka + (int64_t)j * a.a_ts + (int64_t)kvh * a.a_hs + d) : uint4{0, 0, 0, 0};
      *(uint4*)(tb + ring256_k_off(kr, d / 8)) = v;
    }
  }
  if constexpr (DOV) {
#pragma unroll
    for (int i = tid; i < NCH; i += 256) {
      const int kr = i / (D / 8), d = (i % (D / 8)) * 8, j = j0 + kr;
      *(uint4*)&vs[kr][d] = j < n ? *(const uint4*)(a.va + (int64_t)j * a.a_ts + (int64_t)kvh * a.a_hs + d) : uint4{0, 0, 0, 0};
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < NCH; i += 256) {  // V^T block f = kt * 16 + c, lane l: dim c * 16 + (l & 15), keys kt * 16 + (l >> 4) * 8
      const int f = i / 32, l = i % 32, d = (f % 16) * 16 + (l & 15), k0 = (f / 16) * 16 + (l >> 4) * 8;
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; e++) w[e] = (uint32_t)vs[k0 + 2 * e][d] | ((uint32_t)vs[k0 + 2 * e + 1][d] << 16);
      *(uint4*)(tb + KB + f * 512 + l * 16) = uint4{w[0], w[1], w[2], w[3]};
    }
  }
}

// VAR: the ring variant (gen_dit_ring256.py VARIANTS). 256 VGPRs: Q^T 64, O^T 128, the ring, S^T and the softmax state.
template <int VAR>
__global__ void __launch_bounds__(NW * 32) __attribute__((amdgpu_waves_per_eu(1, 5)))
k_dit_ring256(AttnArgs a, const uint8_t* tiles, int nt, int64_t tbytes) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int h = blockIdx.y, kvh = h / a.heads_per_kv;
  const int q = (blockIdx.x * NW + wave) * QW + (lane & 15);
  const bool qok = q < a.Mq;
  const int n = a.lenA;
  v32u q0, q1;  // Q^T fragments: chunk c in [c % 8 * 4, + 3] of q0 (c < 8) / q1, k_attn's qf
  {
    const bf16_t* qp = a.q + (int64_t)(qok ? q : 0) * a.q_ts + (int64_t)h * a.q_hs;
#pragma unroll
    for (int c = 0; c < ND; c++) {
      const uint4 v = qok ? *(const uint4*)(qp + c * 16 + (lane >> 4) * 8) : uint4{0, 0, 0, 0};
      v32u& d = c < 8 ? q0 : q1;
      const int b = (c % 8) * 4;
      d[b] = v.x; d[b + 1] = v.y; d[b + 2] = v.z; d[b + 3] = v.w;
    }
  }
  v32f o0, o1, o2, o3;  // O^T: chunk c in [c % 4 * 8, + 7] of o(c / 4)
#pragma unroll
  for (int i = 0; i < 32; i++) o0[i] = o1[i] = o2[i] = o3[i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.scale * 1.4426950408889634f;
  const int64_t hoff = (int64_t)kvh * nt * TBT;
  const uint64_t base = (uint64_t)(tiles + hoff);
  const uint32_t base_lo = (uint32_t)base, base_hi = (uint32_t)(base >> 32);
  const uint32_t nrec = (uint32_t)min(tbytes - hoff, int64_t(0x7fffffff));
  const int tfull = n / BK, nval = n - (nt - 1) * BK;  // tiles t < tfull have no key past the sequence
  const uint32_t vo = (uint32_t)lane * 16;
  if (nt > 0) { DRING256_STMT(VAR) }

  if (!qok) return;
  const float inv = lrun > 0.f ? 1.f / lrun : 0.f;  // as k_attn: each half of the wave its own row sum
  bf16_t* op = a.o + (int64_t)q * a.o_ts + (int64_t)h * a.o_hs;
#pragma unroll
  for (int c = 0; c < ND; c++) {
    const v32f& s = c < 4 ? o0 : c < 8 ? o1 : c < 12 ? o2 : o3;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = s[(c % 4) * 8 + i] * inv;
    store8_bf(op + c * 16 + (lane >> 4) * 8, v);
  }
}

void tile(const AttnArgs& a, void* scratch, bool k, bool v, hipStream_t st) {
  const int nt = ntiles(a);
  if (nt == 0 || !(k || v)) return;
  const dim3 g(nt, kv_heads(a));
  uint8_t* out = (uint8_t*)scratch;
  if (k && v) hipLaunchKernelGGL((k_ring256_tile<true, true>), g, dim3(256), 0, st, a, out, nt);
  else if (k) hipLaunchKernelGGL((k_ring256_tile<true, false>), g, dim3(256), 0, st, a, out, nt);
  else hipLaunchKernelGGL((k_ring256_tile<false, true>), g, dim3(256), 0, st, a, out, nt);
}

void launch(const AttnArgs& a, const void* scratch, int var, hipStream_t st) {
  const int nt = ntiles(a);
  const int64_t tbytes = (int64_t)kv_heads(a) * nt * TBT;
  const dim3 g((a.Mq + QW * NW - 1) / (QW * NW), a.heads);
#define C_(V) case V: hipLaunchKernelGGL((k_dit_ring256<V>), g, dim3(NW * 32), 0, st, a, (const uint8_t*)scratch, nt, tbytes); break;
  switch (min(var, DRING256_NV - 1)) { DRING256_CASES(C_) }
#undef C_
}
}  // namespace dring256

template <int D>
void launch_vt(const AttnArgs& a, int cfg, hipStream_t st) {
#define L_(NW, BK, QT)                                                                                     \
  {                                                                                                         \
    const dim3 g((a.Mq + QW * QT * NW - 1) / (QW * QT * NW), a.heads);                                     \
    if constexpr (D == 128) {                                                                               \
      if (a.gate) {                                                                                         \
        if (a.qk8) hipLaunchKernelGGL((k_attn_vt<D, NW, BK, QT, true, true>), g, dim3(NW * 32), 0, st, a); \
        else hipLaunchKernelGGL((k_attn_vt<D, NW, BK, QT, false, true>), g, dim3(NW * 32), 0, st, a);      \
        return;                                                                                             \
      }                                                                                                     \
    }                                                                                                       \
    if (a.qk8) hipLaunchKernelGGL((k_attn_vt<D, NW, BK, QT, true>), g, dim3(NW * 32), 0, st, a);           \
    else hipLaunchKernelGGL((k_attn_vt<D, NW, BK, QT, false>), g, dim3(NW * 32), 0, st, a);                \
  }
  switch (cfg) {
    case 0: L_(4, 32, 1) break;
    case 2: L_(8, 64, 1) break;
    case 3: L_(8, 16, 2) break;
    case 5: L_(8, 32, 2) break;
    default: L_(8, 32, 1) break;
  }
#undef L_
}

template <int D>
void launch_d(const AttnArgs& a, int cfg, hipStream_t st) {
  if (a.v_trans) return launch_vt<D>(a, cfg, st);
  if (cfg == 0) {
    dim3 g((a.Mq + 63) / 64, a.heads);
    hipLaunchKernelGGL((k_attn<D, 4, 32>), g, dim3(128), 0, st, a);
  } else if (cfg == 1) {
    dim3 g((a.Mq + 127) / 128, a.heads);
    hipLaunchKernelGGL((k_attn<D, 8, 32>), g, dim3(256), 0, st, a);
  } else if (cfg == 2) {
    dim3 g((a.Mq + 127) / 128, a.heads);
    hipLaunchKernelGGL((k_attn<D, 8, 64>), g, dim3(256), 0, st, a);
  } else {
    dim3 g((a.Mq + 63) / 64, a.heads);
    hipLaunchKernelGGL((k_attn<D, 4, 64>), g, dim3(128), 0, st, a);
  }
}

}  // namespace

// the waves x key-tile configuration is the plan's (runtime/sched dit_attn_cfg; it changes rounding, see kernels.h)
void attention(const AttnArgs& a, int cfg, hipStream_t st) {
  if (a.Mq <= 0) return;
  if (a.d % 8 != 0) {
    fprintf(stderr, "attention: head dim %d not a multiple of 8\n", a.d);
    abort();
  }
  if ((a.qk8 || a.v_trans) && !a.v_trans) {
    fprintf(stderr, "attention: int8 Q/K needs transposed V\n");
    abort();
  }
  if (a.qk8 && a.d % 32 != 0) {
    fprintf(stderr, "attention: int8 Q/K needs head dim %% 32 == 0 (got %d)\n", a.d);
    abort();
  }
  if (a.gate && (!a.v_trans || a.d > 128 || a.d <= 80)) {
    fprintf(stderr, "attention: the output gate needs the v_trans kernels and head dim 128\n");
    abort();
  }
  if (a.kbias && !a.v_trans) {
    fprintf(stderr, "attention: key bias needs transposed V\n");
    abort();
  }
  if (a.d <= 64) launch_d<64>(a, cfg, st);
  else if (a.d <= 80) launch_d<80>(a, cfg, st);
  else if (a.d <= 128) launch_d<128>(a, cfg, st);
  else if (a.d <= 256 && !a.v_trans) {
    // wide heads (Qwen3.5 gated attention): 4 waves, 16-key tiles to bound registers
    dim3 g((a.Mq + 63) / 64, a.heads);
    hipLaunchKernelGGL((k_attn<256, 4, 16>), g, dim3(128), 0, st, a);
  } else {
    fprintf(stderr, "attention: head dim %d unsupported\n", a.d);
    abort();
  }
}

bool attention_ring_ok(const AttnArgs& a) {
  if (a.heads_per_kv <= 0 || a.heads % a.heads_per_kv) return false;
  if (a.d == 256)  // the plain path's cases (k_attn<256, 4, 16>) without masks
    return !a.v_trans && !a.qk8 && !a.kbias && !a.gate && !a.kv_lo && !a.kv_hi && a.lenB == 0;
  return a.v_trans && a.d == 128 && !a.kbias;
}

int attention_ring_variants(bool qk8, int d) { return d == 256 ? DRING256_NV : qk8 ? DRING_NV_I8 : DRING_NV_BF; }

size_t attention_ring_scratch(const AttnArgs& a) {
  if (a.d == 256) return (size_t)dring256::kv_heads(a) * dring256::ntiles(a) * RING256_TBT;
  int nta;
  return a.qk8 ? (size_t)dring::ring_kv_heads(a) * dring::ring_nt<true>(a, &nta) * dring::Geo<true>::TBT
               : (size_t)dring::ring_kv_heads(a) * dring::ring_nt<false>(a, &nta) * dring::Geo<false>::TBT;
}

static void ring_check(const AttnArgs& a) {
  if (!attention_ring_ok(a)) {
    fprintf(stderr, "attention_ring: needs head dim 128 with transposed V and no key bias, or head dim 256 with plain V, "
                    "one segment, no mask / key bias / gate / int8\n");
    abort();
  }
}

void attention_ring(const AttnArgs& a, void* scratch, int variant, hipStream_t st, bool tile) {
  if (a.Mq <= 0) return;
  ring_check(a);
  if (a.d == 256) {
    if (tile) dring256::tile(a, scratch, true, true, st);
    if (variant >= 0) dring256::launch(a, scratch, variant, st);
    return;
  }
  if (a.qk8) dring::ring_launch<true>(a, scratch, variant, tile, st);
  else dring::ring_launch<false>(a, scratch, variant, tile, st);
}

void attention_ring_tile(const AttnArgs& a, void* scratch, bool k, bool v, hipStream_t st) {
  ring_check(a);
  if (a.d != 256) {
    fprintf(stderr, "attention_ring_tile: head dim 256 only\n");
    abort();
  }
  dring256::tile(a, scratch, k, v, st);
}

}  // namespace kern
