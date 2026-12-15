// Flash attention for the VAE mid-block (opt-in, KORAT_VAE_FLASH=1): one head whose dimension is the channel count
// (D = 384 for the Qwen-Image / Wan2.1 VAE, 512 for the FLUX VAEs), every pixel attends to every pixel. The default
// path (scores GEMM -> fp32 [rows, P] -> softmax -> bf16 P -> P V GEMM) moves ~3 GiB through DRAM at 1024^2; this
// keeps the scores on chip. Online softmax with bf16 P (un-normalised, divided at the end) rounds differently from
// the default path, so it is never on by default.
//
// A workgroup owns NQB * 16 queries (NQB = 8 for D = 384, 4 for D = 512; see vae_flash_attn), 4 * NQB waves. In the
// score phase wave (qb, kb) computes the S^T block keys kb*16.. x queries qb*16.. (A = K from LDS, B = Q^T held in
// registers for the whole kernel, all D), so its C layout gives every lane one query; per-query max / sum over the four
// key blocks go through LDS. In the output phase the same wave owns O^T dims kb*D/4.. x queries qb*16.. (A = V^T from
// LDS, B = P^T from LDS), so the online rescale is per lane as well. Head dims > 256 do not fit the
// one-wave-per-query-block kernels (Q^T plus all of O^T would need ~0.75 D VGPRs).
//
// Shared Q (SQ, the plan's default): the four waves of a query block hold Q^T only once between them. Wave (kh, dh) =
// (kb >> 1, kb & 1) keeps the dh-th half of every K chunk's dims (D/2 dims: 64 VGPRs at D = 512 instead of 128) and
// computes partial S^T for the 32 keys kh*32.. (two blocks, each Q fragment used twice, same WMMA and LDS read count
// as before). After the last K chunk each wave hands the partner (dh ^ 1) the block it owns (kb = 2 kh + dh) through
// LDS, one extra barrier, and adds the partner's half; from there on everything is as above. D = 512 then fits 128
// queries per workgroup (191 VGPRs, no spill), which also halves the K / V^T passes through L2 / MALL. The exchange
// (1 KiB per wave) uses logical ring slot 0 + P^T, both free from the barrier ending item 2 until the softmax barrier
// of item 3, so LDS stays at 56 KiB (physical order [slot 1][slot 0][P^T]). S = (partial over half the dims) + (the
// other half) rounds differently from one accumulation chain, so the plan picks it by shape (it is on for all).
//
// K and V^T stream through a two-slot LDS ring: per 64-key tile, four K chunks (64 keys x D/4 dims) then four V^T
// chunks (D dims x 16 keys). Each item is loaded into registers two items ahead and stored to LDS one item ahead (an
// item is ~900-1000 clocks of WMMA per SIMD at 128 queries, short of the L2 / MALL latency at two). V comes
// pre-transposed (V^T rows, keys contiguous); keys >= P are masked, rows past the buffers read as zero. Loads are
// unconditional (out-of-range lanes get an offset past the buffer): a branch around them makes the compiler wait for
// every load at the join.
//
// 2026-12-11, P = 16384 (1024^2 images), pinned 2370 MHz: D = 384 4.81 ms vs 10.7 for the default path, D = 512 7.6 vs
// 13.5; end to end at auto clocks the decode is 4.2-4.6 ms faster (Qwen-Image 64.2 -> 59.6 ms, FLUX.1 112.0 -> 107.8)
// and as close to the reference decode (57.08 vs 57.06 dB). Under auto DPM this kernel moves almost no DRAM bytes, so
// mclk drops to 96 and fclk to 582 MHz: back-to-back calls of the D = 512 kernel alone (64 MB footprint, the MALL
// size) are then no faster than the default path; inside a VAE the clocks and MALL contents are the producers'.
// Shared Q, same pin, P = 16384: D = 512 7.62 -> 6.09 ms, D = 384 4.81 -> 4.77; D = 512 at P = 65536 (K / V^T past the
// MALL) 275 -> 127 ms.
#include "kcommon.h"
#include "kernels.h"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <utility>

#ifdef VF_PROF
extern __device__ uint64_t vf_prof[];
#endif

namespace kern {
namespace {

typedef unsigned int vf_v4u __attribute__((ext_vector_type(4)));
constexpr int VF_RSRC = 0x31004000;
template <int N, class F>
__device__ __forceinline__ void vf_static_for(F&& f) {
  [&]<int... I>(std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }(
      std::make_integer_sequence<int, N>{});
}
__device__ __forceinline__ uint4 vf_bld(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
  const vf_v4u v = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, (int)soff, 0);
  return uint4{v.x, v.y, v.z, v.w};
}
__device__ __forceinline__ float vf_xhalf(float v) {
  return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210, 0xfedcba98,
                                                     false, false));
}
// LDS-only barrier: the workgroup fences make the compiler drain loadcnt as well (s_wait_loadcnt_dscnt 0), which
// waited out the global prefetch at every ring item
__device__ __forceinline__ void vf_bar() {
  asm volatile("s_wait_dscnt 0\n s_barrier_signal -1\n s_barrier_wait -1" ::: "memory");
}

// sacc += K (16 keys, one D/4-dim chunk, A rows from LDS at ka + OFF) x Q^T (NF fragments): the LDS fragments go
// through a 2-deep register ring inside the asm, so the compiler cannot hoist them (it held all of them, spilled Q^T
// and every spill reload then waited out the global prefetch behind it on loadcnt); eight waves per SIMD cover the
// LDS latency. LDS offsets are immediates, so one address register serves every ring slot. Native vectors: HIP's
// uint4 is a struct, which inline asm takes as a memory operand.
template <int OFF>
__device__ __forceinline__ void vf_s_chunk(uint32_t ka, vf_v4u q0, vf_v4u q1, vf_v4u q2, vf_v4u q3, vf_v4u q4, vf_v4u q5, v8f& sacc) {
  vf_v4u t0, t1;
  asm volatile(
      "ds_load_b128 %1, %3 offset:%10\n"
      "ds_load_b128 %2, %3 offset:%11\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %4, %0\n"
      "ds_load_b128 %1, %3 offset:%12\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %5, %0\n"
      "ds_load_b128 %2, %3 offset:%13\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %6, %0\n"
      "ds_load_b128 %1, %3 offset:%14\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %7, %0\n"
      "ds_load_b128 %2, %3 offset:%15\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %8, %0\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %9, %0\n"
      : "+v"(sacc), "=&v"(t0), "=&v"(t1)
      : "v"(ka), "v"(q0), "v"(q1), "v"(q2), "v"(q3), "v"(q4), "v"(q5), "i"(OFF + 0), "i"(OFF + 32), "i"(OFF + 64), "i"(OFF + 96), "i"(OFF + 128), "i"(OFF + 160)
      : "memory");
}
template <int OFF>
__device__ __forceinline__ void vf_s_chunk(uint32_t ka, vf_v4u q0, vf_v4u q1, vf_v4u q2, vf_v4u q3, vf_v4u q4, vf_v4u q5, vf_v4u q6, vf_v4u q7, v8f& sacc) {
  vf_v4u t0, t1;
  asm volatile(
      "ds_load_b128 %1, %3 offset:%12\n"
      "ds_load_b128 %2, %3 offset:%13\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %4, %0\n"
      "ds_load_b128 %1, %3 offset:%14\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %5, %0\n"
      "ds_load_b128 %2, %3 offset:%15\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %6, %0\n"
      "ds_load_b128 %1, %3 offset:%16\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %7, %0\n"
      "ds_load_b128 %2, %3 offset:%17\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %8, %0\n"
      "ds_load_b128 %1, %3 offset:%18\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %9, %0\n"
      "ds_load_b128 %2, %3 offset:%19\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %1, %10, %0\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %11, %0\n"
      : "+v"(sacc), "=&v"(t0), "=&v"(t1)
      : "v"(ka), "v"(q0), "v"(q1), "v"(q2), "v"(q3), "v"(q4), "v"(q5), "v"(q6), "v"(q7), "i"(OFF + 0), "i"(OFF + 32), "i"(OFF + 64), "i"(OFF + 96), "i"(OFF + 128), "i"(OFF + 160), "i"(OFF + 192), "i"(OFF + 224)
      : "memory");
}

// shared-Q layout (SQ): s0 += K (keys kh*32.., A rows at ka + OFF + 32 f) x Q^T fragment f, s1 += the next 16 keys
// (ka + OFF + JO + 32 f) x the same fragment, f < 3 / 4: each Q fragment serves two key blocks
template <int OFF, int JO>
__device__ __forceinline__ void vf_s2_chunk(uint32_t ka, vf_v4u q0, vf_v4u q1, vf_v4u q2, v8f& s0, v8f& s1) {
  vf_v4u t0, t1;
  asm volatile(
      "ds_load_b128 %2, %4 offset:%8\n"
      "ds_load_b128 %3, %4 offset:%9\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %5, %0\n"
      "ds_load_b128 %2, %4 offset:%10\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %5, %1\n"
      "ds_load_b128 %3, %4 offset:%11\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %6, %0\n"
      "ds_load_b128 %2, %4 offset:%12\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %6, %1\n"
      "ds_load_b128 %3, %4 offset:%13\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %7, %0\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %7, %1\n"
      : "+v"(s0), "+v"(s1), "=&v"(t0), "=&v"(t1)
      : "v"(ka), "v"(q0), "v"(q1), "v"(q2), "i"(OFF), "i"(OFF + JO), "i"(OFF + 32), "i"(OFF + JO + 32), "i"(OFF + 64),
        "i"(OFF + JO + 64)
      : "memory");
}
template <int OFF, int JO>
__device__ __forceinline__ void vf_s2_chunk(uint32_t ka, vf_v4u q0, vf_v4u q1, vf_v4u q2, vf_v4u q3, v8f& s0, v8f& s1) {
  vf_v4u t0, t1;
  asm volatile(
      "ds_load_b128 %2, %4 offset:%9\n"
      "ds_load_b128 %3, %4 offset:%10\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %5, %0\n"
      "ds_load_b128 %2, %4 offset:%11\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %5, %1\n"
      "ds_load_b128 %3, %4 offset:%12\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %6, %0\n"
      "ds_load_b128 %2, %4 offset:%13\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %6, %1\n"
      "ds_load_b128 %3, %4 offset:%14\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %7, %0\n"
      "ds_load_b128 %2, %4 offset:%15\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %7, %1\n"
      "ds_load_b128 %3, %4 offset:%16\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %2, %8, %0\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %1, %3, %8, %1\n"
      : "+v"(s0), "+v"(s1), "=&v"(t0), "=&v"(t1)
      : "v"(ka), "v"(q0), "v"(q1), "v"(q2), "v"(q3), "i"(OFF), "i"(OFF + JO), "i"(OFF + 32), "i"(OFF + JO + 32),
        "i"(OFF + 64), "i"(OFF + JO + 64), "i"(OFF + 96), "i"(OFF + JO + 96)
      : "memory");
}

// o[b] += V^T (16 dims, rows b * 16.. at va + VOFF + 512 b, 16 keys) x P^T (fragment at pa + POFF), b < 6; 2-deep
// V^T ring
template <int VOFF, int POFF>
__device__ __forceinline__ void vf_o_chunk(uint32_t va, uint32_t pa, v8f (&o)[6]) {
  vf_v4u pb, v0, v1;
  asm volatile(
      "ds_load_b128 %6, %10 offset:%11\n"
      "ds_load_b128 %7, %9 offset:%12\n"
      "ds_load_b128 %8, %9 offset:%13\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %7, %6, %0\n"
      "ds_load_b128 %7, %9 offset:%14\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %8, %6, %1\n"
      "ds_load_b128 %8, %9 offset:%15\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %2, %7, %6, %2\n"
      "ds_load_b128 %7, %9 offset:%16\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %3, %8, %6, %3\n"
      "ds_load_b128 %8, %9 offset:%17\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %4, %7, %6, %4\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %5, %8, %6, %5\n"
      : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]), "+v"(o[4]), "+v"(o[5]), "=&v"(pb), "=&v"(v0), "=&v"(v1)
      : "v"(va), "v"(pa), "i"(POFF), "i"(VOFF + 0), "i"(VOFF + 512), "i"(VOFF + 1024), "i"(VOFF + 1536), "i"(VOFF + 2048), "i"(VOFF + 2560)
      : "memory");
}

// o[b] += V^T (16 dims, rows b * 16.. at va + VOFF + 512 b, 16 keys) x P^T (fragment at pa + POFF), b < 8; 2-deep
// V^T ring
template <int VOFF, int POFF>
__device__ __forceinline__ void vf_o_chunk(uint32_t va, uint32_t pa, v8f (&o)[8]) {
  vf_v4u pb, v0, v1;
  asm volatile(
      "ds_load_b128 %8, %12 offset:%13\n"
      "ds_load_b128 %9, %11 offset:%14\n"
      "ds_load_b128 %10, %11 offset:%15\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %0, %9, %8, %0\n"
      "ds_load_b128 %9, %11 offset:%16\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %1, %10, %8, %1\n"
      "ds_load_b128 %10, %11 offset:%17\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %2, %9, %8, %2\n"
      "ds_load_b128 %9, %11 offset:%18\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %3, %10, %8, %3\n"
      "ds_load_b128 %10, %11 offset:%19\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %4, %9, %8, %4\n"
      "ds_load_b128 %9, %11 offset:%20\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %5, %10, %8, %5\n"
      "ds_load_b128 %10, %11 offset:%21\n"
      "s_wait_dscnt 1\n"
      "v_wmma_f32_16x16x16_bf16 %6, %9, %8, %6\n"
      "s_wait_dscnt 0\n"
      "v_wmma_f32_16x16x16_bf16 %7, %10, %8, %7\n"
      : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]), "+v"(o[4]), "+v"(o[5]), "+v"(o[6]), "+v"(o[7]), "=&v"(pb), "=&v"(v0), "=&v"(v1)
      : "v"(va), "v"(pa), "i"(POFF), "i"(VOFF + 0), "i"(VOFF + 512), "i"(VOFF + 1024), "i"(VOFF + 1536), "i"(VOFF + 2048), "i"(VOFF + 2560), "i"(VOFF + 3072), "i"(VOFF + 3584)
      : "memory");
}

template <int D, int NQB, bool SQ>
__global__ void __launch_bounds__(NQB * 128, 1) k_vae_flash(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt,
                                                      int64_t ldv, int P, float sl2, bf16_t* o, int64_t ldo) {
#ifdef VF_PROF   // lab only: per-item timestamps of a few waves (vfa_lab), tiles 8..15
#define VF_TS(k) if (blockIdx.x % 37 == 0 && (lane == 0) && t >= 8 && t < 16 && w < 16) \
    ::vf_prof[(((blockIdx.x / 37) * 16 + w) * 8 + (t - 8)) * 32 + it * 4 + (k)] = __builtin_amdgcn_s_getreg((31 << 11) | 29);  /* SHADER_CYCLES_LO */
#else
#define VF_TS(k)
#endif
  constexpr int BQ = NQB * 16, BK = 64, NT = NQB * 128;
  constexpr int KC = D / 4;              // dims per K chunk
  constexpr int NF = KC / 16;            // WMMAs per K chunk
  constexpr int NIT = 8;                 // ring items per tile: 4 K chunks, 4 V^T chunks of 16 keys
  constexpr int KS = KC + 8;             // K chunk row stride (bf16): 208 / 272 B, conflict-free fragment reads
  constexpr int SLOT = BK * KS > D * 16 ? BK * KS : D * 16;
  constexpr int PS = BK + 8;             // P^T row stride (bf16)
  constexpr int NDB = KC / 16;           // O^T blocks per wave (dims kb * D/4 ..)
  constexpr int ND = D / 16;
  constexpr int KPC = BK * KC / 8;       // 16-byte pieces in a K chunk
  constexpr int VPC = D * 2;             // in a V^T chunk
  constexpr int NPC = ((KPC > VPC ? KPC : VPC) + NT - 1) / NT;
  static_assert(KC % 16 == 0 && (NF == 6 || NF == 8), "head dim");
  // SQ: the S^T partials of a wave pair go through X (16 x 16 fp32 per wave) = logical ring slot 0 + P^T, both free
  // from the ring barrier ending item 2 until barrier C of item 3; physical layout [slot 1][slot 0][P^T]
  constexpr int XS = SQ ? NQB * 4 * 512 : 0;   // bf16 units
  constexpr int TOT = (2 * SLOT + BQ * PS > SLOT + XS) ? 2 * SLOT + BQ * PS : SLOT + XS;
  __shared__ __attribute__((aligned(16))) bf16_t ring[SQ ? TOT : 2 * SLOT];
  // SQ: P^T lives in ring at 2 SLOT (Ps unused). Every use picks its array with a constexpr branch: a pointer select
  // between the two, constant-folded or not, reschedules the default kernels (D = 512: 28 -> 44 B spill)
  __shared__ __attribute__((aligned(16))) bf16_t Ps[SQ ? 8 : BQ * PS];
  __shared__ float red[2][4][BQ];        // [max | sum][key block][query]
  static_assert(NPC <= 2, "pieces per thread");
  auto pslot = [](int s) constexpr { return (SQ ? s ^ 1 : s) * SLOT; };  // physical offset of logical ring slot s

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int qb = w % NQB, kb = w / NQB, hl = lane >> 4;
  const int kh = kb >> 1, dh = kb & 1;   // SQ: S^T keys kh*32.. (two blocks), Q dims dh-th half of every K chunk
  const int ql = qb * 16 + (lane & 15);  // this lane's query in the tile (S^T and O^T C layouts alike)
  const int qg = blockIdx.x * BQ + ql;

  constexpr int NH = NF / 2;             // SQ: Q fragments per K chunk
  constexpr int NQF = SQ ? ND / 2 : ND;
  vf_v4u qf[NQF];
  {
    const bf16_t* qp = q + (int64_t)(qg < P ? qg : 0) * ldqk + hl * 8 + (SQ ? dh * (KC / 2) : 0);
#pragma unroll
    for (int c = 0; c < NQF; c++) {
      const int d0 = SQ ? (c / NH) * KC + (c % NH) * 16 : c * 16;
      qf[c] = qg < P ? *(const vf_v4u*)(qp + d0) : vf_v4u{0, 0, 0, 0};
    }
  }
  v8f oacc[NDB];
#pragma unroll
  for (int b = 0; b < NDB; b++)
#pragma unroll
    for (int i = 0; i < 8; i++) oacc[b][i] = 0.f;
  float mrun = -INFINITY, lrun = 0.f;

  const int64_t kbytes = (int64_t)P * ldqk * 2, vbytes = (int64_t)D * ldv * 2;
  const __amdgpu_buffer_rsrc_t kr = __builtin_amdgcn_make_buffer_rsrc((void*)k, 0, (int)(kbytes < INT_MAX ? kbytes : INT_MAX), VF_RSRC);
  const __amdgpu_buffer_rsrc_t vr = __builtin_amdgcn_make_buffer_rsrc((void*)vt, 0, (int)(vbytes < INT_MAX ? vbytes : INT_MAX), VF_RSRC);
  // two register sets: item g is loaded into set g & 1 two items ahead of its use and stored to LDS one item ahead
  uint4 pf[2][NPC];
  // per-thread piece offsets are fixed; the tile moves through the scalar offset (keys >= P and V^T past the buffer
  // read zero). Loads are unconditional (pieces past a chunk use an out-of-range offset): branches around them made
  // the compiler's wait counting fall back to loadcnt 0
  uint32_t kof[NPC], vof[NPC];
#pragma unroll
  for (int i = 0; i < NPC; i++) {
    const int p = tid + i * NT;
    kof[i] = (KPC % NT == 0 || p < KPC) ? (uint32_t)(((int64_t)(p / (KC / 8)) * ldqk + (p % (KC / 8)) * 8) * 2) : 0x80000000u;
    vof[i] = (VPC % NT == 0 || p < VPC) ? (uint32_t)(((int64_t)(p >> 1) * ldv + (p & 1) * 8) * 2) : 0x80000000u;
  }
  const uint32_t ktile = (uint32_t)(BK * ldqk * 2);
  auto gload = [&](int set, int t, int it) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < NPC; i++)
      pf[set][i] = it < 4 ? vf_bld(kr, kof[i] + it * KC * 2, (uint32_t)t * ktile)
                          : vf_bld(vr, vof[i] + (it - 4) * 32, (uint32_t)t * BK * 2);
  };
  auto sstore = [&](int set, int it) __attribute__((always_inline)) {
    bf16_t* s = ring + pslot(set);
#pragma unroll
    for (int i = 0; i < NPC; i++) {
      const int p = tid + i * NT;
      if (it < 4) {
        if (KPC % NT == 0 || p < KPC) *(uint4*)&s[(p / (KC / 8)) * KS + (p % (KC / 8)) * 8] = pf[set][i];
      } else if (VPC % NT == 0 || p < VPC) {
        // [d][16 keys], piece p = d * 2 + j; the two 8-key halves swap on rows with bit 2 set: b128 reads go in groups
        // of 8 lanes over 128 bytes of banks (hwdb lds-b128-access-groups), and 8 rows of 32 B unswizzled hit only 4
        // distinct 16-byte bank groups (2-way conflict, half speed V^T reads)
        *(uint4*)&s[(p >> 1) * 16 + (((p & 1) ^ ((p >> 3) & 1)) * 8)] = pf[set][i];
      }
    }
  };

  // per-lane LDS fragment addresses (slot and chunk offsets are immediates in the asm)
  const uint32_t ka = SQ ? (uint32_t)(uintptr_t)&ring[(kh * 32 + (lane & 15)) * KS + dh * (KC / 2) + hl * 8]
                         : (uint32_t)(uintptr_t)&ring[(kb * 16 + (lane & 15)) * KS + hl * 8];
  const uint32_t va = (uint32_t)(uintptr_t)&ring[(kb * KC + (lane & 15)) * 16 + ((hl ^ ((lane >> 2) & 1)) * 8)];
  const uint32_t pa = SQ ? (uint32_t)(uintptr_t)&ring[2 * SLOT + ql * PS + hl * 8]
                         : (uint32_t)(uintptr_t)&Ps[ql * PS + hl * 8];
  const int ntile = (P + BK - 1) / BK;
  gload(0, 0, 0);
  gload(1, 0, 1);
  sstore(0, 0);
  vf_bar();
  for (int t = 0; t < ntile; t++) {
    v8f sacc, sacc1;   // SQ: partial S^T over this wave's half of the dims, keys kh*32.. / kh*32 + 16..
#pragma unroll
    for (int i = 0; i < 8; i++) sacc[i] = sacc1[i] = 0.f;
    vf_static_for<NIT>([&](auto itc) __attribute__((always_inline)) {
      constexpr int it = decltype(itc)::value;
      const int set = it & 1;  // = ring slot (NIT is even)
      VF_TS(0)
      // item g + 2 into this item's register set (stored to LDS at the end of the previous item)
      if (it + 2 < NIT) gload(set, t, it + 2);
      else if (t + 1 < ntile) gload(set, t + 1, it + 2 - NIT);
      VF_TS(1)
      if (it < 4) {
        // S^T block: keys kb*16 + (lane & 15) as A rows, dims it*KC..
        constexpr int SO = pslot(it & 1) * 2;
        if constexpr (SQ) {
          constexpr int JO = 16 * KS * 2;
          if constexpr (NH == 3)
            vf_s2_chunk<SO, JO>(ka, qf[it * 3], qf[it * 3 + 1], qf[it * 3 + 2], sacc, sacc1);
          else
            vf_s2_chunk<SO, JO>(ka, qf[it * 4], qf[it * 4 + 1], qf[it * 4 + 2], qf[it * 4 + 3], sacc, sacc1);
        } else if constexpr (NF == 6)
          vf_s_chunk<SO>(ka, qf[it * 6], qf[it * 6 + 1], qf[it * 6 + 2], qf[it * 6 + 3], qf[it * 6 + 4], qf[it * 6 + 5],
                         sacc);
        else
          vf_s_chunk<SO>(ka, qf[it * 8], qf[it * 8 + 1], qf[it * 8 + 2], qf[it * 8 + 3], qf[it * 8 + 4], qf[it * 8 + 5],
                         qf[it * 8 + 6], qf[it * 8 + 7], sacc);
        if (it == 3) {
          if constexpr (SQ) {
            // wave (kh, dh) owns key block kb = 2 kh + dh: hand the other partial to the partner (dh ^ 1), add its
            // partial of this block (a + b in either order, fp32 add commutes)
            float* const X = (float*)(ring + SLOT);
            v8f give, keep;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              give[i] = dh ? sacc[i] : sacc1[i];
              keep[i] = dh ? sacc1[i] : sacc[i];
            }
            float* const xo = X + (qb + NQB * (kb ^ 1)) * 256 + lane * 4;
            *(float4*)xo = float4{give[0], give[1], give[2], give[3]};
            *(float4*)(xo + 128) = float4{give[4], give[5], give[6], give[7]};
            vf_bar();
            const float* const xi = X + w * 256 + lane * 4;
            const float4 a = *(const float4*)xi, b = *(const float4*)(xi + 128);
            sacc[0] = keep[0] + a.x; sacc[1] = keep[1] + a.y; sacc[2] = keep[2] + a.z; sacc[3] = keep[3] + a.w;
            sacc[4] = keep[4] + b.x; sacc[5] = keep[5] + b.y; sacc[6] = keep[6] + b.z; sacc[7] = keep[7] + b.w;
          }
          // online softmax over the 64-key tile; all four key-block waves of a query block see the same max / sum
          float mloc = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int key = t * BK + kb * 16 + hl * 8 + i;
            const float v = key < P ? sacc[i] * sl2 : -INFINITY;
            sacc[i] = v;
            mloc = fmaxf(mloc, v);
          }
          mloc = fmaxf(mloc, vf_xhalf(mloc));
          if (hl == 0) red[0][kb][ql] = mloc;
          vf_bar();
          const float mt = fmaxf(fmaxf(red[0][0][ql], red[0][1][ql]), fmaxf(red[0][2][ql], red[0][3][ql]));
          // lazy rescale: keep a stale running max until the tile's exceeds it by 2^8 (P stays <= 256)
          if (mt > mrun + 8.f) {
            const float alpha = exp2f(mrun - mt);  // 0 when mrun = -inf
            lrun *= alpha;
#pragma unroll
            for (int b = 0; b < NDB; b++)
#pragma unroll
              for (int i = 0; i < 8; i++) oacc[b][i] *= alpha;
            mrun = mt;
          }
          float p[8], lsum = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            p[i] = exp2f(sacc[i] - mrun);
            lsum += p[i];
          }
          const uint4 pv{pack_bf2(p[0], p[1]), pack_bf2(p[2], p[3]), pack_bf2(p[4], p[5]), pack_bf2(p[6], p[7])};
          if constexpr (SQ) *(uint4*)&ring[2 * SLOT + ql * PS + kb * 16 + hl * 8] = pv;
          else *(uint4*)&Ps[ql * PS + kb * 16 + hl * 8] = pv;
          lsum += vf_xhalf(lsum);
          if (hl == 0) red[1][kb][ql] = lsum;   // published (with P^T) by the ring barrier ending this item
        }
      } else {
        if (it == 4) lrun += (red[1][0][ql] + red[1][1][ql]) + (red[1][2][ql] + red[1][3][ql]);
        // O^T += V^T (dims kb*D/4.., this chunk's 16 keys) x P^T (16 keys x queries qb*16..)
        vf_o_chunk<pslot(it & 1) * 2, (it - 4) * 32>(va, pa, oacc);
      }
      VF_TS(2)
      if (it + 1 < NIT || t + 1 < ntile) sstore(set ^ 1, (it + 1) % NIT);
      VF_TS(3)
      vf_bar();
    });
  }

  if (qg >= P) return;
  const float inv = lrun > 0.f ? 1.f / lrun : 0.f;
  bf16_t* op = o + (int64_t)qg * ldo + kb * KC + hl * 8;
#pragma unroll
  for (int b = 0; b < NDB; b++) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = oacc[b][i] * inv;
    store8_bf(op + b * 16, v);
  }
}

}  // namespace

bool vae_flash_ok(int D) { return D == 384 || D == 512; }
bool vae_flash_plan_ok(int D, const VaeFlashPlan& p) {
  return vae_flash_ok(D) && (p.sq ? (p.nqb == 4 || p.nqb == 8) : p.nqb == (D == 384 ? 8 : 4));
}

// queries per workgroup, sq = false: 128 (32 waves, 8 per SIMD, <= 192 VGPRs) for D = 384. For D = 512 Q^T plus O^T
// alone are 192 VGPRs: 64 (16 waves); 96 (24 waves, <= 240 VGPRs) spills and is 1.4x slower. More queries per workgroup
// = more WMMA work per ring item for the same per-item cost (barrier, LDS stores, load issue) and fewer K / V^T passes
// through L2: 2026-12-11, pinned 2370 MHz, P = 16384: D = 384 4.81 ms at 128 (8.6 at 64 before the V^T swizzle fix),
// D = 512 7.59 ms at 64. sq = true holds half the Q (D 384: 162 VGPRs, D 512 at 128 queries: 191, no spill).
void vae_flash_attn(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt, int64_t ldv, int P, int D, float scale,
                    bf16_t* o, int64_t ldo, const VaeFlashPlan& plan, hipStream_t st) {
  if (P <= 0) return;
  if (ldqk % 8 || ldv % 8 || ldo % 8 || ((uintptr_t)q | (uintptr_t)k | (uintptr_t)vt | (uintptr_t)o) % 16) {
    fprintf(stderr, "vae_flash_attn: strides / pointers must be 16-byte aligned\n");
    abort();
  }
  if (!vae_flash_plan_ok(D, plan)) {
    fprintf(stderr, "vae_flash_attn: no kernel for D %d sq %d nqb %d\n", D, (int)plan.sq, plan.nqb);
    abort();
  }
  const float sl2 = scale * 1.4426950408889634f;
  auto launch = [&](auto kern, int nqb) {
    hipLaunchKernelGGL(kern, dim3((P + nqb * 16 - 1) / (nqb * 16)), dim3(nqb * 128), 0, st, q, k, ldqk, vt, ldv, P, sl2, o,
                       ldo);
  };
  if (!plan.sq) {
    if (D == 384) launch(k_vae_flash<384, 8, false>, 8);
    else launch(k_vae_flash<512, 4, false>, 4);
  } else if (D == 384) {
    if (plan.nqb == 8) launch(k_vae_flash<384, 8, true>, 8);
    else launch(k_vae_flash<384, 4, true>, 4);
  } else {
    if (plan.nqb == 8) launch(k_vae_flash<512, 8, true>, 8);
    else launch(k_vae_flash<512, 4, true>, 4);
  }
}

}  // namespace kern
