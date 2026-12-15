// LLM attention over the paged cache (llm_kernels.h KvPages): causal GQA prefill, head dim 256, and decode.
//
// Prefill ring (ring::k_attn_ring, the default): pre3's per-wave work and bits with K and V^T streamed from the
// fragment-tiled pages through a hand-allocated VMEM register ring (one inline-asm tile loop, no LDS, no barriers);
// see the comment above it. 0.77-0.87x pre3's cycles (kforge exp/attn2, ledger 2026-12-10).
//
// Prefill v3 (pre3::k_attn_pre3, KORAT_ATTN_PRE=3 for A/B): one wave per 16 queries of one head over the whole head
// dim, K shared through LDS, V^T straight from memory, optional phase shift; see the comment above it. 1.5-2.0x v1 on
// the 9070 XT, 97-110 TF (kforge exp/attn2, ledger 2026-12-09).
//
// Prefill v1 (k_attn_pre, KORAT_ATTN_PRE=1 or KORAT_ATTN_PRE_OLD=1 for A/B): a block owns 16 queries (chunk rows) of HB query heads that
// share one kv head; every head is handled by a pair of waves, each owning one half (128) of the head dim. Per 32-key
// tile (half a cache page, staged in LDS and shared by all heads of the block) each wave computes the partial logits
// S^T = K Q^T over its half of the dims (bf16 WMMA, S^T in the C layout = the B layout of P^T, so P never leaves
// registers), the pair exchanges the partials through LDS (both then hold the same full logits and run the same
// softmax), and each wave accumulates O^T += V^T P^T for its half of the output dims. V pages hold V^T operand
// fragments (llm_kernels.h), the A layout V^T needs.
//
// Softmax as the DiT flash kernel (attention.hip k_attn_vt): base-2 exponent, lazy rescale (threshold 2^8), P rounded
// to bf16 and summed as the WMMAs use it.
#include "kcommon.h"
#include "llm_kernels.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace kern {
namespace {

constexpr int HD = 256;   // head dim
constexpr int HH = 128;   // dims per wave
constexpr int BK = 32;    // keys per tile
constexpr int KS = HD + 8;  // K tile row stride (bf16)
constexpr int VS = BK + 8;  // V^T tile row stride (bf16)
constexpr int RK = 4;       // LDS fragment ring depth

typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
// staging registers as a native vector type: copies of the uint4 class from global memory become memcpys that SROA
// leaves in scratch memory
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float xhalf(float v) {  // the value of lane ^ 16
  return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ void lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// occupancy is bounded by LDS (2 blocks per WGP), so the registers may grow to that: without the attribute the
// compiler budgets for 8 waves per SIMD and spills the next tile's staging registers, serialising its global loads
template <int HB>
__global__ void __launch_bounds__(HB * 64) __attribute__((amdgpu_waves_per_eu(1, HB == 4 ? 4 : 6))) k_attn_pre(AttnPreA a) {
  constexpr int NW = 2 * HB;
  constexpr int NT = NW * 32;
  constexpr int KCH = BK * HD / 8;  // 16-byte chunks of a K tile
  constexpr int VCH = HD * BK / 8;  // ... of a V^T tile
  constexpr int KPT = (KCH + NT - 1) / NT, VPT = (VCH + NT - 1) / NT;
  __shared__ __attribute__((aligned(16))) bf16_t Ks[BK * KS];
  __shared__ __attribute__((aligned(16))) bf16_t Vt[HD * VS];
  __shared__ __attribute__((aligned(16))) float xs[NW][32 * 16];  // partial logits per wave

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int half = wave & 1;
  const int kvh = blockIdx.y;
  const int G = a.heads / a.kv.kv_heads;
  const int h = kvh * G + blockIdx.z * HB + (wave >> 1);
  const int q0 = blockIdx.x * 16;
  const int qi = q0 + (lane & 15);
  const bool qok = qi < a.n;
  const int qpos = a.start + qi;                            // keys j <= qpos
  const int kend = a.start + min(q0 + 16, a.n);             // keys the block needs: [0, kend)
  const int ntile = (kend + BK - 1) / BK;
  const int64_t PE = (int64_t)KV_PAGE * HD, pstride = (int64_t)a.kv.kv_heads * PE;
  const int* pt = a.kv.ptab + (int64_t)a.slot * a.kv.maxp;

  uint4 qf[HH / 16];
#pragma unroll
  for (int c = 0; c < HH / 16; c++)
    qf[c] = qok ? *(const uint4*)(a.q + (int64_t)qi * a.ldq + (int64_t)h * HD + half * HH + c * 16 + (lane >> 4) * 8)
                : uint4{0, 0, 0, 0};
  v8f o[HH / 16];
#pragma unroll
  for (int c = 0; c < HH / 16; c++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[c][i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.scale * 1.4426950408889634f;

  u32x4 ks[KPT], vs[VPT];
  // page of tile t (BK divides KV_PAGE); read one tile ahead of its use so its latency hides behind a tile
  auto page_of = [&](int t) __attribute__((always_inline)) { return t < ntile ? pt[t * BK / KV_PAGE] : 0; };
  // (macros, not lambdas: arrays captured by reference stay in scratch memory)
#define GLOAD(T_, PG_)                                                                                    \
  {                                                                                                       \
    const int j0_ = (T_) * BK;                                                                            \
    const int64_t pg_ = (PG_);                                                                               \
    const bf16_t* kb_ = a.kv.k + pg_ * pstride + kvh * PE;                                                 \
    const bf16_t* vb_ = a.kv.v + pg_ * pstride + kvh * PE;                                                 \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                     \
      const int c = tid + i * NT;                                                                         \
      if (KCH % NT == 0 || c < KCH)                                                                       \
        ks[i] = *(const u32x4*)(kb_ + kv_k_at(j0_ % KV_PAGE + c / (HD / 8), (c % (HD / 8)) * 8));         \
    }                                                                                                     \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                     \
      const int c = tid + i * NT;                                                                         \
      if (VCH % NT == 0 || c < VCH)                                                                       \
        vs[i] = *(const u32x4*)(vb_ + kv_v_at(j0_ % KV_PAGE + (c % (BK / 8)) * 8, c / (BK / 8)));         \
    }                                                                                                     \
  }
#define SSTORE()                                                                                          \
  {                                                                                                       \
    _Pragma("unroll") for (int i = 0; i < KPT; i++) {                                                     \
      const int c = tid + i * NT;                                                                         \
      if (KCH % NT == 0 || c < KCH) *(u32x4*)&Ks[(c / (HD / 8)) * KS + (c % (HD / 8)) * 8] = ks[i];       \
    }                                                                                                     \
    _Pragma("unroll") for (int i = 0; i < VPT; i++) {                                                     \
      const int c = tid + i * NT;                                                                         \
      if (VCH % NT == 0 || c < VCH) *(u32x4*)&Vt[(c / (BK / 8)) * VS + (c % (BK / 8)) * 8] = vs[i];       \
    }                                                                                                     \
  }
  constexpr int NKT = BK / 16;
  // K fragment i: dims c = i / NKT (of this half), keys kt = i % NKT;  V^T fragment i: dims c = i / NKT, keys i % NKT
  auto kfrag = [&](int i) __attribute__((always_inline)) {
    return *(const uint4*)&Ks[((i % NKT) * 16 + (lane & 15)) * KS + half * HH + (i / NKT) * 16 + (lane >> 4) * 8];
  };
  auto vfrag = [&](int i) __attribute__((always_inline)) {
    return *(const uint4*)&Vt[(half * HH + (i / NKT) * 16 + (lane & 15)) * VS + (i % NKT) * 16 + (lane >> 4) * 8];
  };

  int pgn = page_of(1);
  if (ntile > 0) GLOAD(0, page_of(0));
  for (int t = 0; t < ntile; t++) {
    lds_bar();
    SSTORE();
    lds_bar();
    if (t + 1 < ntile) GLOAD(t + 1, pgn);
    pgn = page_of(t + 2);
    const int j0 = t * BK;
    v8f s[NKT];
    {
      constexpr int NF = (HH / 16) * NKT;
      uint4 kr[RK];
#pragma unroll
      for (int i = 0; i < RK; i++) kr[i] = kfrag(i);
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) s[kt][i] = 0.f;
#pragma unroll
      for (int i = 0; i < NF; i++) {
        v8s av, bv;
        __builtin_memcpy(&av, &kr[i % RK], 16);
        __builtin_memcpy(&bv, &qf[i / NKT], 16);
        s[i % NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[i % NKT]);
        if (i + RK < NF) kr[i % RK] = kfrag(i + RK);
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
      }
    }
    // pair exchange: full logits = lower-half partial + upper-half partial (the same sum in both waves)
    {
      float4* mine = (float4*)&xs[wave][lane * 16];
#pragma unroll
      for (int kt = 0; kt < NKT; kt++) {
        mine[kt * 2] = float4{s[kt][0], s[kt][1], s[kt][2], s[kt][3]};
        mine[kt * 2 + 1] = float4{s[kt][4], s[kt][5], s[kt][6], s[kt][7]};
      }
      lds_bar();
      const float4* oth = (const float4*)&xs[wave ^ 1][lane * 16];
#pragma unroll
      for (int kt = 0; kt < NKT; kt++) {
        const float4 x0 = oth[kt * 2], x1 = oth[kt * 2 + 1];
        const float p[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 8; i++) s[kt][i] = half ? p[i] + s[kt][i] : s[kt][i] + p[i];
      }
    }
    uint4 vr[RK];
#pragma unroll
    for (int i = 0; i < RK; i++) vr[i] = vfrag(i);
    __builtin_amdgcn_sched_barrier(0);
    // keys j0 .. j0 + BK - 1 are all visible to every query of the block when j0 + BK - 1 <= start + q0
    const bool full = j0 + BK - 1 <= a.start + q0;
    float mloc = -INFINITY, m1 = 1.f;
    if (full) {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) mloc = fmaxf(mloc, s[kt][i]);
      mloc = fmaxf(mloc, xhalf(mloc)) * sl2;
      m1 = sl2;
    } else {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int j = j0 + kt * 16 + (lane >> 4) * 8 + i;
          const float v = (qok && j <= qpos) ? s[kt][i] * sl2 : -INFINITY;
          s[kt][i] = v;
          mloc = fmaxf(mloc, v);
        }
      mloc = fmaxf(mloc, xhalf(mloc));
    }
    if (mloc > mrun + 8.f) {
      const float alpha = exp2f(mrun - mloc);
      lrun *= alpha;
#pragma unroll
      for (int c = 0; c < HH / 16; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[c][i] *= alpha;
      mrun = mloc;
    }
    const float mr = mrun == -INFINITY ? 0.f : mrun;
    const v2bf one2 = {(__bf16)1.f, (__bf16)1.f};
    uint4 pb[NKT];
    float lsum = lrun;
#pragma unroll
    for (int kt = 0; kt < NKT; kt++) {
      uint32_t u[8], w[4];
#pragma unroll
      for (int i = 0; i < 8; i++) u[i] = __float_as_uint(__builtin_amdgcn_exp2f(fmaf(s[kt][i], m1, -mr))) + 0x8000u;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        w[i] = __builtin_amdgcn_perm(u[2 * i + 1], u[2 * i], 0x07060302u);
        lsum = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, w[i]), one2, lsum, false);
      }
      pb[kt] = uint4{w[0], w[1], w[2], w[3]};
    }
    lrun = lsum;
    {
      constexpr int NF = (HH / 16) * NKT;
#pragma unroll
      for (int i = 0; i < NF; i++) {
        v8s av, bv;
        __builtin_memcpy(&av, &vr[i % RK], 16);
        __builtin_memcpy(&bv, &pb[i % NKT], 16);
        o[i / NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, o[i / NKT]);
        if (i + RK < NF) vr[i % RK] = vfrag(i + RK);
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
      }
    }
  }
#undef GLOAD
#undef SSTORE
  if (!qok) return;
  const float lt = lrun + xhalf(lrun);
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  bf16_t* op = a.out + (int64_t)qi * a.ldo + (int64_t)h * HD + half * HH;
  const bf16_t* gp = a.gate ? a.gate + (int64_t)qi * a.ldg + (int64_t)h * a.ghs + half * HH : nullptr;
#pragma unroll
  for (int c = 0; c < HH / 16; c++) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = o[c][i] * inv;
    if (gp) gate8_bf(v, gp + c * 16 + (lane >> 4) * 8);
    store8_bf(op + c * 16 + (lane >> 4) * 8, v);
  }
}


// ---------------- prefill v3: one wave per 16 queries x the whole head dim ----------------
// Q stays in registers as the WMMA B operand (64 VGPRs), O^T accumulates in 128 VGPRs. A workgroup holds HB heads of
// one kv head x QB query groups; they share each K tile through LDS (staged one tile ahead in registers, two barriers
// per tile), while the V^T fragments come straight from the tiled V pages into a ring of RK registers.
// Why: with head dim 256 every WMMA needs one fresh 512-byte operand fragment (Q and O fill the registers, so no
// fragment is reused), which is the whole LDS bandwidth of a WGP at full WMMA rate (128 B/clk = 4 SIMDs x 512 B /
// 16 clk); K through LDS and V^T through the vector memory path halve the load on each (kforge exp/attn2: VMODE 0,
// both through LDS, was 1.3x slower).
// SHIFT 1: on every SIMD half the waves (wave bit 2) run O += V^T P^T of tile t-1 at the start of iteration t, before
// S = K Q^T of tile t, so while one half streams K fragments from LDS the other streams V^T from memory. The per-wave
// arithmetic is unchanged: HB / QB / RK / SHIFT never change the bits (runtime/sched/attn.cpp pre3_shape picks them).
// Numerics as v1 (same BK, lazy rescale, bf16 P summed as used); v1 and v3 differ by the fp32 summation order of
// S over the head dim (<= 1 bf16 ulp in 0.1-0.2% of outputs).
namespace pre3 {
constexpr int NKT = BK / 16;
constexpr int ND = HD / 16;
template <int HB, int QB, int RK, int SHIFT>
__global__ void __launch_bounds__(HB * QB * 32) k_attn_pre3(AttnPreA a, int nqb, int ngrp) {
  constexpr int NW = HB * QB;
  constexpr int NT = NW * 32;
  constexpr int KCH = BK * HD / 8;  // 16-byte chunks of a K tile
  constexpr int KPT = (KCH + NT - 1) / NT;
  __shared__ __attribute__((aligned(16))) bf16_t Ks[BK * KS];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int kvh = blockIdx.x / ngrp, grp = blockIdx.x % ngrp;
  const int qb = nqb - 1 - (int)blockIdx.y;  // heaviest (last) query blocks first
  const int G = a.heads / a.kv.kv_heads;
  const int hh = wave % HB, qg = wave / HB;
  const int h = kvh * G + grp * HB + hh;
  const int qw0 = qb * (QB * 16) + qg * 16;  // the wave's first query row of the chunk
  const int qi = qw0 + (lane & 15);
  const bool qok = qi < a.n;
  const int qpos = a.start + qi;  // keys j <= qpos
  const int qblk_end = min(qb * QB * 16 + QB * 16, a.n);
  const int ntile = (a.start + qblk_end + BK - 1) / BK;                        // tiles the block loads
  const int ntw = qw0 < a.n ? (a.start + min(qw0 + 16, a.n) + BK - 1) / BK : 0;  // tiles this wave uses
  const int tfull = (a.start + qw0 + 1) / BK;                                  // tiles t < tfull: no mask
  const int64_t PE = (int64_t)KV_PAGE * HD, pstride = (int64_t)a.kv.kv_heads * PE;
  const int* pt = a.kv.ptab + (int64_t)a.slot * a.kv.maxp;
  const bool late = SHIFT && ((wave >> 2) & 1);  // this wave runs P V of a tile one iteration later

  uint4 qf[ND];
#pragma unroll
  for (int c = 0; c < ND; c++)
    qf[c] = qok ? *(const uint4*)(a.q + (int64_t)qi * a.ldq + (int64_t)h * HD + c * 16 + (lane >> 4) * 8) : uint4{0, 0, 0, 0};
  v8f o[ND];
#pragma unroll
  for (int c = 0; c < ND; c++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[c][i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.scale * 1.4426950408889634f;

  u32x4 ks[KPT];
  auto page_of = [&](int t) __attribute__((always_inline)) { return t < ntile ? pt[t * BK / KV_PAGE] : 0; };
  auto gload = [&](int t, int64_t pg) __attribute__((always_inline)) {
    const bf16_t* kb = a.kv.k + pg * pstride + kvh * PE;
#pragma unroll
    for (int i = 0; i < KPT; i++) {
      const int c = tid + i * NT;
      if (KCH % NT == 0 || c < KCH) ks[i] = *(const u32x4*)(kb + kv_k_at((t * BK) % KV_PAGE + c / (HD / 8), (c % (HD / 8)) * 8));
    }
  };
  auto sstore = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < KPT; i++) {
      const int c = tid + i * NT;
      if (KCH % NT == 0 || c < KCH) *(u32x4*)&Ks[(c / (HD / 8)) * KS + (c % (HD / 8)) * 8] = ks[i];
    }
  };
  // K fragment i: keys kt = i % NKT, dims ds = i / NKT;  V^T fragment i: dims c = i % ND, keys kt = i / ND, which is
  // fragment i of the tile's half of the tiled V page (ND = 16)
  static_assert(ND == 16, "V^T fragment i of a tile = tiled page fragment i");
  auto kfrag = [&](int i) __attribute__((always_inline)) {
    return *(const uint4*)&Ks[((i % NKT) * 16 + (lane & 15)) * KS + (i / NKT) * 16 + (lane >> 4) * 8];
  };
  auto vbase = [&](int t, int64_t pg) __attribute__((always_inline)) {
    return a.kv.v + pg * pstride + kvh * PE + ((t * BK) % KV_PAGE) * HD + lane * 8;
  };
  auto vfrag = [&](const bf16_t* vg, int i) __attribute__((always_inline)) { return *(const uint4*)(vg + i * 256); };

  // S^T = K Q^T of tile t and the online softmax: P^T (bf16) into pb, running max / sum updated, O rescaled; the
  // first RK V^T fragments of the tile (vg) are read between the WMMAs and the softmax, which hides their latency
  auto qk_softmax = [&](int t, uint4* pb, const bf16_t* vg, uint4* vr) __attribute__((always_inline)) {
    const int j0 = t * BK;
    v8f s[NKT];
#pragma unroll
    for (int kt = 0; kt < NKT; kt++)
#pragma unroll
      for (int i = 0; i < 8; i++) s[kt][i] = 0.f;
    {
      constexpr int NF = ND * NKT;
      uint4 kr[RK];
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int i = 0; i < RK; i++) kr[i] = kfrag(i);
      // anchor the ring: RK reads first, then (WMMA, refill) pairs -- without it the scheduler keeps one fragment in
      // flight (a wait for LDS before every WMMA) at this register pressure
      __builtin_amdgcn_sched_group_barrier(0x100, RK, 0);
#pragma unroll
      for (int i = 0; i < NF; i++) {
        v8s av, bv;
        __builtin_memcpy(&av, &kr[i % RK], 16);
        __builtin_memcpy(&bv, &qf[i / NKT], 16);
        s[i % NKT] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[i % NKT]);
        if (i + RK < NF) kr[i % RK] = kfrag(i + RK);
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < RK; i++) vr[i] = vfrag(vg, i);
    __builtin_amdgcn_sched_barrier(0);
    const bool full = t < tfull;
    float mloc = -INFINITY, m1 = 1.f;
    if (full) {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) mloc = fmaxf(mloc, s[kt][i]);
      mloc = fmaxf(mloc, xhalf(mloc)) * sl2;
      m1 = sl2;
    } else {
#pragma unroll
      for (int kt = 0; kt < NKT; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int j = j0 + kt * 16 + (lane >> 4) * 8 + i;
          const float v = (qok && j <= qpos) ? s[kt][i] * sl2 : -INFINITY;
          s[kt][i] = v;
          mloc = fmaxf(mloc, v);
        }
      mloc = fmaxf(mloc, xhalf(mloc));
    }
    if (mloc > mrun + 8.f) {  // lazy rescale: P stays below 2^8
      const float alpha = exp2f(mrun - mloc);
      lrun *= alpha;
#pragma unroll
      for (int c = 0; c < ND; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[c][i] *= alpha;
      mrun = mloc;
    }
    const float mr = mrun == -INFINITY ? 0.f : mrun;
    const v2bf one2 = {(__bf16)1.f, (__bf16)1.f};
    float lsum = lrun;
#pragma unroll
    for (int kt = 0; kt < NKT; kt++) {
      uint32_t u[8], w[4];
#pragma unroll
      for (int i = 0; i < 8; i++) u[i] = __float_as_uint(__builtin_amdgcn_exp2f(fmaf(s[kt][i], m1, -mr))) + 0x8000u;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        w[i] = __builtin_amdgcn_perm(u[2 * i + 1], u[2 * i], 0x07060302u);
        lsum = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2bf, w[i]), one2, lsum, false);
      }
      pb[kt] = uint4{w[0], w[1], w[2], w[3]};
    }
    lrun = lsum;
  };
  // O^T += V^T P^T, the first RK V^T fragments already in vr
  auto pv = [&](const bf16_t* vg, const uint4* pb, uint4* vr) __attribute__((always_inline)) {
    constexpr int NF = ND * NKT;
#pragma unroll
    for (int i = 0; i < NF; i++) {
      v8s av, bv;
      __builtin_memcpy(&av, &vr[i % RK], 16);
      __builtin_memcpy(&bv, &pb[i / ND], 16);
      o[i % ND] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, o[i % ND]);
      if (i + RK < NF) vr[i % RK] = vfrag(vg, i + RK);
      __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
      if (i + RK < NF) __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
    }
  };

  uint4 pb[NKT], vr[RK];
  const bf16_t* vgl = nullptr;  // (late waves) V^T of the tile whose P V is pending
  int pending = -1;
  int pgn = page_of(1);
  if (ntile > 0) gload(0, page_of(0));
  for (int t = 0; t < ntile; t++) {
    lds_bar();
    sstore();
    lds_bar();
    const int64_t pgc = page_of(t);
    if (t + 1 < ntile) gload(t + 1, pgn);
    pgn = page_of(t + 2);
    if (late && pending >= 0) {
      pv(vgl, pb, vr);
      pending = -1;
    }
    if (t >= ntw) continue;  // keys past the wave's last query (the block's later queries still need them)
    const bf16_t* vg = vbase(t, pgc);
    qk_softmax(t, pb, vg, vr);
    if (!late) {
      pv(vg, pb, vr);
    } else {
      vgl = vg;
      pending = t;
    }
  }
  if (late && pending >= 0) pv(vgl, pb, vr);
  if (!qok) return;
  const float lt = lrun + xhalf(lrun);
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  bf16_t* op = a.out + (int64_t)qi * a.ldo + (int64_t)h * HD;
  const bf16_t* gp = a.gate ? a.gate + (int64_t)qi * a.ldg + (int64_t)h * a.ghs : nullptr;
#pragma unroll
  for (int c = 0; c < ND; c++) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = o[c][i] * inv;
    if (gp) gate8_bf(v, gp + c * 16 + (lane >> 4) * 8);
    store8_bf(op + c * 16 + (lane >> 4) * 8, v);
  }
}
}  // namespace pre3

// ---------------- prefill ring (default): pre3's arithmetic, K and V^T straight from the tiled pages ----------------
// One wave per 16 queries x one head x the whole head dim, as pre3, but no LDS and no barriers: every WMMA operand
// fragment (512 B, one contiguous read in the tiled page layout, llm_kernels.h) streams from memory through a ring of
// R = 10 VGPR slots with exact "s_wait_loadcnt R - B" (loads in bursts of B = 2 per wait; position p + R of the
// per-tile stream of 32 K then 32 V^T fragments goes into the slot p was read from, the last positions of a tile load
// the next tile's first K fragments). The whole tile loop is one inline-asm block with every register assigned by hand
// (gen_attn_ring.py -> llm_attn_ring.inc; the register map is there): Q v0-63 and O^T v64-191 are bound to it as
// physical-register operands, the ring, S^T / P^T and the softmax state are clobbered registers.
// Why: Q (64 VGPRs) + O^T (128) + the ring (40) + S^T (16) fill the 256 registers of a wave at 5 waves / SIMD; with
// compiler-allocated registers the same loop spills 48-112 B/lane, and each spill reload ("s_wait_loadcnt 0") drains
// the ring. The softmax is pre3's instruction sequence, so the output bits are pre3's (any shape / start / n).
// kforge exp/attn2 (pa5) + ledger 2026-12-10-llm-prefill-attn-asm-ring: 0.77-0.87x pre3's cycles at pinned clocks
// (9B S 2048 0.83, S 8192 at start 7680 0.87; 35B 0.84 / 0.87; 27B 0.83 / 0.77).
namespace ring {
#include "llm_attn_ring.inc"
constexpr int ND = HD / 16;
typedef float v32f __attribute__((ext_vector_type(32)));
typedef unsigned v32u __attribute__((ext_vector_type(32)));

// HB heads of one kv head x QB query groups per workgroup (runtime/sched/attn.cpp ring_shape; no data is shared, the
// shape only orders the work)
template <int HB, int QB>
__global__ void __launch_bounds__(HB * QB * 32) __attribute__((amdgpu_waves_per_eu(1, 5))) k_attn_ring(AttnPreA a, int nqb, int ngrp) {
  // the wave index must be uniform (readfirstlane): else the page table reads become vector loads, whose
  // "s_wait_loadcnt 0" would drain the ring
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
  const int kvh = blockIdx.x / ngrp, grp = blockIdx.x % ngrp;
  const int qb = nqb - 1 - (int)blockIdx.y;  // heaviest (last) query blocks first
  const int G = a.heads / a.kv.kv_heads;
  const int hh = wave % HB, qg = wave / HB;
  const int h = kvh * G + grp * HB + hh;
  const int qw0 = qb * (QB * 16) + qg * 16;  // the wave's first query row of the chunk
  if (qw0 >= a.n) return;
  const int qi = qw0 + (lane & 15);
  const bool qok = qi < a.n;
  const int qpos = a.start + qi;  // keys j <= qpos
  const int ntw = (a.start + min(qw0 + 16, a.n) + BK - 1) / BK;  // tiles this wave uses
  const int tfull = (a.start + qw0 + 1) / BK;                    // tiles t < tfull: no mask
  const int64_t PE = (int64_t)KV_PAGE * HD, pstride = (int64_t)a.kv.kv_heads * PE;

  v32u q0, q1;  // Q^T fragments: chunk c in [c % 8 * 4, + 3] of q0 (c < 8) / q1
#pragma unroll
  for (int c = 0; c < ND; c++) {
    const uint4 v = qok ? *(const uint4*)(a.q + (int64_t)qi * a.ldq + (int64_t)h * HD + c * 16 + (lane >> 4) * 8) : uint4{0, 0, 0, 0};
    v32u& d = c < 8 ? q0 : q1;
    const int b = (c % 8) * 4;
    d[b] = v.x; d[b + 1] = v.y; d[b + 2] = v.z; d[b + 3] = v.w;
  }
  v32f o0, o1, o2, o3;  // O^T: chunk c in [c % 4 * 8, + 7] of o(c / 4)
#pragma unroll
  for (int i = 0; i < 32; i++) o0[i] = o1[i] = o2[i] = o3[i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.scale * 1.4426950408889634f;
  const int jrel = qok ? qpos - (lane >> 4) * 8 : -(1 << 30);  // mask base: key j0 + k kept where k <= jrel - j0
  const uint64_t kp = (uint64_t)(a.kv.k + (int64_t)kvh * PE), vp = (uint64_t)(a.kv.v + (int64_t)kvh * PE);
  const int* pt = a.kv.ptab + (int64_t)a.slot * a.kv.maxp;
  const uint32_t vo = (uint32_t)lane * 16, pst = (uint32_t)(pstride * 2);
  asm volatile(RING_ASM_R10_B2
               : "+{v[64:95]}"(o0), "+{v[96:127]}"(o1), "+{v[128:159]}"(o2), "+{v[160:191]}"(o3), "+{v249}"(mrun),
                 "+{v250}"(lrun)
               : "{v[0:31]}"(q0), "{v[32:63]}"(q1), "{v248}"(vo), "{v251}"(jrel), [kp] "s"(kp), [vp] "s"(vp),
                 [pt] "s"(pt), [pst] "s"(pst), [ntw] "s"(ntw), [tfull] "s"(tfull), [sl2] "s"(sl2)
               : RING_CLOBBERS);

  if (!qok) return;
  const float lt = lrun + xhalf(lrun);
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  bf16_t* op = a.out + (int64_t)qi * a.ldo + (int64_t)h * HD;
  const bf16_t* gp = a.gate ? a.gate + (int64_t)qi * a.ldg + (int64_t)h * a.ghs : nullptr;
#pragma unroll
  for (int c = 0; c < ND; c++) {
    const v32f& s = c < 4 ? o0 : c < 8 ? o1 : c < 12 ? o2 : o3;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = s[(c % 4) * 8 + i] * inv;
    if (gp) gate8_bf(v, gp + c * 16 + (lane >> 4) * 8);
    store8_bf(op + c * 16 + (lane >> 4) * 8, v);
  }
}
}  // namespace ring

// ---------------- decode: one wave per (item, kv head, run of cache pages) ----------------
// The G query heads of a kv head are the 16 columns of the WMMAs (columns >= G are zero): per 64-key page
// S^T = K Q^T (4 key tiles x 16 dim steps; A = K fragments straight from the page, B = q from LDS) and O^T += V^T P^T
// (16 dim tiles x 4 key steps; A = the page's V^T fragments, B = P^T, which is S^T's C layout, split hi + lo). Every lane's output values
// belong to one head (its column), so the online-softmax rescale is a per-lane scalar. Each wave writes an unnormalised
// partial (o, max, sum) per head; with AttnDecA::sync the last workgroup of an (item, kv head) merges them in-kernel,
// else k_attn_dec_comb (llm.hip) does (second launch). Same arithmetic, same bits.
constexpr int DW = 4;        // waves per block (they share the block's q rows in LDS)
constexpr int QS = HD + 8;   // q row stride in LDS (bf16): rows 528 B apart spread a fragment read over the banks
#ifndef DEC_KB
#define DEC_KB 8
#endif
#ifndef DEC_VB
#define DEC_VB 8
#endif
constexpr int KB = DEC_KB;   // K fragments per load batch
constexpr int VB = DEC_VB;   // V^T fragments per load batch

__device__ __forceinline__ void dec_w_body(const AttnDecA& a, int ns, int ppw, const bf16_t* Qs, int it, int kvh, int sp,
                                           int G);

__global__ void __launch_bounds__(DW * 32) k_attn_dec_w(AttnDecA a, int ns, int ppw) {
  __shared__ __attribute__((aligned(16))) bf16_t Qs[16 * QS];
  const int it = blockIdx.x, kvh = blockIdx.y, wave = threadIdx.x >> 5;
  const int sp = blockIdx.z * DW + wave;
  const int G = a.heads / a.kv.kv_heads;
  const int64_t qr = a.qrow ? a.qrow[it] : it;
  for (int c = threadIdx.x; c < 16 * (HD / 8); c += DW * 32) {
    const int r = c / (HD / 8), d = (c % (HD / 8)) * 8;
    u32x4 v = {0u, 0u, 0u, 0u};
    if (r < G) v = *(const u32x4*)(a.q + qr * a.ldq + (int64_t)(kvh * G + r) * HD + d);
    *(u32x4*)&Qs[r * QS + d] = v;
  }
  __syncthreads();
  if (sp < ns) dec_w_body(a, ns, ppw, Qs, it, kvh, sp, G);
  if (!a.sync) return;
  // merge (one launch): the last workgroup of this (item, kv head) to finish combines every split of its G heads in
  // k_attn_dec_comb's order and arithmetic. Partials are released at agent scope before the count; the counter is
  // put back to zero for the next launch (stream order makes that safe).
  __shared__ int last;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (threadIdx.x == 0) {
    int* cnt = a.sync + (int64_t)it * a.kv.kv_heads + kvh;
    last = __hip_atomic_fetch_add(cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (int)gridDim.z - 1;
    if (last) __hip_atomic_store(cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  // One wave per head (HD / 8 = 32 lanes of 8 dims each); wave w takes heads w, w + DW, ... The tail is latency-bound,
  // so loads go in few wide rounds: every split's (max, sum) in one round, the exact wave max M, each split's weight
  // f = exp(m - M) once into the wave's slice of the (now free) Q tile, then the rows 8 splits per batch. The sums keep
  // k_attn_dec_comb's split order and expressions (same bits). 2026-12-09, pinned 2390 MHz, 35B b1 ctx 4096: merge
  // 8.6 -> 4.1 us of a 29.8 us launch (one split per lane-load round, no per-split LDS -> scalar chain, rows at
  // constant offsets).
  static_assert(HD / 8 == 32, "one lane per 8 dims of a head");
  static_assert(DW * 2 * 256 * 4 <= (int)sizeof(Qs), "per-wave f / l slices of the Q tile");
  constexpr int MAXS = 256;  // AttnDecPlan: ns <= 256 (runtime/sched attn_dec_plan caps it)
  float* const Fs = reinterpret_cast<float*>(Qs) + wave * 2 * MAXS;  // 16-byte aligned (Qs is), MAXS % 4 == 0
  float* const Ls = Fs + MAXS;
  const int lane = threadIdx.x & 31, d0 = lane * 8, nk = (ns + 31) / 32;
  for (int hh = wave; hh < G; hh += DW) {
    const int h = kvh * G + hh;
    const float* part = a.scratch + ((int64_t)it * a.heads + h) * ns * (HD + 2);
    float mv[MAXS / 32], lv[MAXS / 32];
#pragma unroll
    for (int k = 0; k < MAXS / 32; k++)
      if (k < nk) {
        const int s2 = min(k * 32 + lane, ns - 1);
        mv[k] = part[s2 * (HD + 2) + HD];
        lv[k] = part[s2 * (HD + 2) + HD + 1];
      }
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < MAXS / 32; k++)
      if (k < nk) M = fmaxf(M, mv[k]);  // clamped duplicates of the last split do not change the max
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor(M, o, 32));
#pragma unroll
    for (int k = 0; k < MAXS / 32; k++)
      if (k < nk && k * 32 + lane < ns) {
        Fs[k * 32 + lane] = lv[k] <= 0.f ? 0.f : __expf(mv[k] - M);  // the skip test of k_attn_dec_comb (NaN kept)
        Ls[k * 32 + lane] = lv[k];
      }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    float num[8], den = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) num[i] = 0.f;
    // Batches of MB splits in two register sets: one batch's rows load while the other's are summed (a batch's rows
    // come from L2 after the acquire, ~one round trip each). Constant trip counts, no early exit: the arrays stay in
    // registers (a 16-split batch with a break went to scratch). The skip rule of k_attn_dec_comb (`l <= 0`, and here
    // past ns) is one ballot per batch, lane j < MB testing split s0 + j; a split then costs a scalar bit test plus
    // its FMAs (a per-split LDS read -> readfirstlane -> compare chain cost ~100 cycles per split at one wave per SIMD).
    constexpr int MB = 8;
    float4 xa0[MB], xa1[MB], xb0[MB], xb1[MB];
    // rows at constant offsets from one wave-uniform base per batch (one load instruction each; a clamped index per
    // row cost ~6 address instructions per load). Past ns they read the next head's rows or the scratch's 8-row pad
    // (attn_decode_scratch): skipped.
    auto load = [&](float4* y0, float4* y1, int s0) {
      const float* pb = part + (int64_t)s0 * (HD + 2) + d0;
#pragma unroll
      for (int j = 0; j < MB; j++) {
        y0[j] = *(const float4*)(pb + j * (HD + 2));
        y1[j] = *(const float4*)(pb + j * (HD + 2) + 4);
      }
    };
    auto sum = [&](const float4* y0, const float4* y1, int s0) {
      const int sl = s0 + (lane & (MB - 1));
      const uint32_t skip = __builtin_amdgcn_ballot_w32(sl >= ns || Ls[min(sl, ns - 1)] <= 0.f);
      const float4 f0 = *(const float4*)&Fs[s0], f1 = *(const float4*)&Fs[s0 + 4];  // past ns: stale, skipped
      const float4 l0 = *(const float4*)&Ls[s0], l1 = *(const float4*)&Ls[s0 + 4];
      const float fb[MB] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
      const float lb[MB] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
#pragma unroll
      for (int j = 0; j < MB; j++) {
        if (skip >> j & 1u) continue;
        const float f = fb[j];
        const float x[8] = {y0[j].x, y0[j].y, y0[j].z, y0[j].w, y1[j].x, y1[j].y, y1[j].z, y1[j].w};
#pragma unroll
        for (int i = 0; i < 8; i++) num[i] += x[i] * f;
        den += lb[j] * f;
      }
    };
    load(xa0, xa1, 0);
    for (int s0 = 0; s0 < ns; s0 += 2 * MB) {
      if (s0 + MB < ns) load(xb0, xb1, s0 + MB);
      sum(xa0, xa1, s0);
      if (s0 + 2 * MB < ns) load(xa0, xa1, s0 + 2 * MB);
      if (s0 + MB < ns) sum(xb0, xb1, s0 + MB);
    }
    bf16_t* op = a.out + (int64_t)qr * a.ldo + (int64_t)h * HD + d0;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = den > 0.f ? num[i] / den : 0.f;
    if (a.gate) gate8_bf(v, a.gate + qr * a.ldg + (int64_t)h * a.ghs + d0);
#pragma unroll
    for (int i = 0; i < 8; i++) op[i] = f2bf(v[i]);
  }
}

// per-wave part of k_attn_dec_w: the wave's run of pages, partial (o, max, sum) per head to the scratch
__device__ __forceinline__ void dec_w_body(const AttnDecA& a, int ns, int ppw, const bf16_t* Qs, int it, int kvh, int sp,
                                           int G) {
  const int lane = threadIdx.x & 31;
  const int len = a.len[it];
  const int np = (len + KV_PAGE - 1) / KV_PAGE;
  const int p0 = sp * ppw, p1 = min(np, p0 + ppw);
  const int64_t PE = (int64_t)KV_PAGE * HD, pstride = (int64_t)a.kv.kv_heads * PE;
  const int* pt = a.kv.ptab + (int64_t)a.slot[it] * a.kv.maxp;
  const float sl2 = a.scale * 1.4426950408889634f;
  const int col = lane & 15, hi8 = (lane >> 4) * 8;
  const bf16_t* qrow = &Qs[col * QS + hi8];

  v8f o[HD / 16];
#pragma unroll
  for (int c = 0; c < HD / 16; c++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[c][i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;
  for (int p = p0; p < p1; p++) {
    const int64_t pg = pt[p];
    const bf16_t* kb = a.kv.k + pg * pstride + kvh * PE + lane * 8;  // lane's 16 bytes of fragment 0 (tiled page)
    const bf16_t* vb = a.kv.v + pg * pstride + kvh * PE + lane * 8;
    v8f s[4];
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int i = 0; i < 8; i++) s[kt][i] = 0.f;
    // K fragments in batches of KB (the output tile holds 128 VGPRs: a whole key tile of K at once spills)
#pragma unroll
    for (int b = 0; b < 4 * (HD / 16) / KB; b++) {
      u32x4 kr[KB];
#pragma unroll
      for (int i = 0; i < KB; i++) {
        const int f = b * KB + i;  // keys f / 16, dims f % 16: tiled fragment f
        kr[i] = *(const u32x4*)(kb + f * 256);
      }
#pragma unroll
      for (int i = 0; i < KB; i++) {
        const int f = b * KB + i, kt = f / (HD / 16), ds = f % (HD / 16);
        v8s av, bv;
        __builtin_memcpy(&av, &kr[i], 16);
        const u32x4 qv = *(const u32x4*)(qrow + ds * 16);
        __builtin_memcpy(&bv, &qv, 16);
        s[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, s[kt]);
      }
      __builtin_amdgcn_sched_barrier(0);  // keep the next batch's loads behind these WMMAs (hoisted, they spill)
    }
    // logits in base-2 units; keys past the end of the sequence (last page) masked
    const int k0 = p * KV_PAGE;
    float mloc = -INFINITY;
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float v = k0 + kt * 16 + hi8 + i < len ? s[kt][i] * sl2 : -INFINITY;
        s[kt][i] = v;
        mloc = fmaxf(mloc, v);
      }
    mloc = fmaxf(mloc, xhalf(mloc));
    if (mloc > mrun + 8.f) {  // lazy rescale (P stays below 2^8)
      const float alpha = exp2f(mrun - mloc);
      lrun *= alpha;
#pragma unroll
      for (int c = 0; c < HD / 16; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) o[c][i] *= alpha;
      mrun = mloc;
    }
    // P = hi + lo, both bf16 (hi rounded to nearest, lo = the rest): two WMMAs per product keep P to ~16 bits, as
    // close to the per-key kernel's fp32 weights as the sums allow; the extra WMMAs hide under the page loads
    uint4 ph[4], pl[4];
    float lsum = lrun;
#pragma unroll
    for (int kt = 0; kt < 4; kt++) {
      uint32_t hw[4], lw[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float p0 = __builtin_amdgcn_exp2f(s[kt][2 * i] - mrun), p1 = __builtin_amdgcn_exp2f(s[kt][2 * i + 1] - mrun);
        lsum += p0 + p1;
        const uint32_t h0 = (__float_as_uint(p0) + 0x8000u) & 0xffff0000u, h1 = (__float_as_uint(p1) + 0x8000u) & 0xffff0000u;
        const uint32_t l0 = __float_as_uint(p0 - __uint_as_float(h0)) + 0x8000u;
        const uint32_t l1 = __float_as_uint(p1 - __uint_as_float(h1)) + 0x8000u;
        hw[i] = __builtin_amdgcn_perm(h1, h0, 0x07060302u);
        lw[i] = __builtin_amdgcn_perm(l1, l0, 0x07060302u);
      }
      ph[kt] = uint4{hw[0], hw[1], hw[2], hw[3]};
      pl[kt] = uint4{lw[0], lw[1], lw[2], lw[3]};
    }
    lrun = lsum;
#pragma unroll
    for (int b = 0; b < 4 * (HD / 16) / VB; b++) {
      u32x4 vr[VB];
#pragma unroll
      for (int i = 0; i < VB; i++) {
        const int f = b * VB + i;  // dims f / 4, keys f % 4: tiled fragment (f % 4) * 16 + f / 4
        vr[i] = *(const u32x4*)(vb + ((f % 4) * 16 + f / 4) * 256);
      }
#pragma unroll
      for (int i = 0; i < VB; i++) {
        const int f = b * VB + i;
        v8s av, bh, bl;
        __builtin_memcpy(&av, &vr[i], 16);
        __builtin_memcpy(&bh, &ph[f % 4], 16);
        __builtin_memcpy(&bl, &pl[f % 4], 16);
        o[f / 4] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bh, o[f / 4]);
        o[f / 4] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bl, o[f / 4]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  const float lt = lrun + xhalf(lrun);
  if (col >= G) return;
  float* part = a.scratch + (((int64_t)it * a.heads + kvh * G + col) * ns + sp) * (HD + 2);
#pragma unroll
  for (int c = 0; c < HD / 16; c++) {
    *(float4*)&part[c * 16 + hi8] = float4{o[c][0], o[c][1], o[c][2], o[c][3]};
    *(float4*)&part[c * 16 + hi8 + 4] = float4{o[c][4], o[c][5], o[c][6], o[c][7]};
  }
  if (lane < 16) {
    part[HD] = mrun * 0.6931471805599453f;  // natural-log units, as k_attn_dec_comb expects
    part[HD + 1] = lt;
  }
}

}  // namespace

// the split count and pages per split are the plan's (runtime/sched attn_dec_plan)
void attn_decode_w(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st) {
  if (!attn_decode_w_ok(a) || p.ns < 1 || p.ns > 256 || p.ppw < 1) {
    fprintf(stderr, "attn_decode_w: plan %d x %d pages does not apply\n", p.ns, p.ppw);
    abort();
  }
  hipLaunchKernelGGL(k_attn_dec_w, dim3(a.items, a.kv.kv_heads, (p.ns + DW - 1) / DW), dim3(DW * 32), 0, st, a, p.ns,
                     p.ppw);
}

bool attn_prefill_supported(int heads, int kv_heads, int head_dim) {
  if (head_dim != HD || kv_heads <= 0 || heads % kv_heads) return false;
  const int G = heads / kv_heads;
  return G % 4 == 0 || G % 3 == 0 || G % 2 == 0;
}

void attn_prefill(const AttnPreA& a, const AttnPrePlan& p, hipStream_t st) {
  if (a.n <= 0) return;
  if (!attn_prefill_supported(a.heads, a.kv.kv_heads, HD)) {
    fprintf(stderr, "attn_prefill: %d heads / %d kv heads unsupported\n", a.heads, a.kv.kv_heads);
    abort();
  }
  const int G = a.heads / a.kv.kv_heads;
  // the kernel and its workgroup shape are the plan's (runtime/sched attn_pre_plan)
  if (p.kernel == 4) {
    const int nqb = (a.n + p.qb * 16 - 1) / (p.qb * 16), ngrp = G / p.hb;
    const dim3 grid(a.kv.kv_heads * ngrp, nqb);
#define RING(HB_, QB_)                                                                                       \
  if (G % HB_ == 0 && p.hb == HB_ && p.qb == QB_) {                                                         \
    hipLaunchKernelGGL((ring::k_attn_ring<HB_, QB_>), grid, dim3(HB_ * QB_ * 32), 0, st, a, nqb, ngrp);      \
    return;                                                                                                  \
  }
    RING(2, 1) RING(1, 1) RING(4, 1)
#undef RING
    fprintf(stderr, "attn_prefill: no ring kernel for %d x %d (g %d)\n", p.hb, p.qb, G);
    abort();
  }
  if (p.kernel == 1) {
    const int HB = p.hb;
    if (HB < 2 || HB > 4 || G % HB) {
      fprintf(stderr, "attn_prefill: no v1 kernel for %d heads per group (g %d)\n", HB, G);
      abort();
    }
    const dim3 grid((a.n + 15) / 16, a.kv.kv_heads, G / HB);
    switch (HB) {
      case 4: hipLaunchKernelGGL(k_attn_pre<4>, grid, dim3(256), 0, st, a); break;
      case 3: hipLaunchKernelGGL(k_attn_pre<3>, grid, dim3(192), 0, st, a); break;
      default: hipLaunchKernelGGL(k_attn_pre<2>, grid, dim3(128), 0, st, a); break;
    }
    return;
  }
  if (p.hb < 1 || G % p.hb) {
    fprintf(stderr, "attn_prefill: pre3 with %d heads per group (g %d)\n", p.hb, G);
    abort();
  }
  const int nqb = (a.n + p.qb * 16 - 1) / (p.qb * 16), ngrp = G / p.hb;
  const dim3 grid(a.kv.kv_heads * ngrp, nqb);
#define PRE3(HB_, QB_, S_)                                                                                    \
  if (p.hb == HB_ && p.qb == QB_ && p.shift == S_) {                                                         \
    hipLaunchKernelGGL((pre3::k_attn_pre3<HB_, QB_, 4, S_>), grid, dim3(HB_ * QB_ * 32), 0, st, a, nqb, ngrp); \
    return;                                                                                                   \
  }
  PRE3(8, 2, 0) PRE3(8, 2, 1) PRE3(4, 4, 0) PRE3(4, 4, 1) PRE3(2, 8, 0) PRE3(2, 8, 1) PRE3(3, 4, 0)
#undef PRE3
  fprintf(stderr, "attn_prefill: no kernel for %d x %d shift %d\n", p.hb, p.qb, (int)p.shift);
  abort();
}

}  // namespace kern
