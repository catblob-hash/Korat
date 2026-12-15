// ggz GPU decoder (see ggz_gpu.h, format in ggz.h).
//
// One wave decodes one chunk, 32 blocks (one per lane) at a time:
//   A. the group's raw bytes (in registers, loaded during the previous group) -> the wave's LDS block image, scattered
//      by the raw position table
//   B. the coded positions, one rANS step per position and lane; renormalisation words come from a per-wave LDS ring
//      that is refilled from a register prefetch (one 512-byte unit ahead), so no global load sits in the rANS chain
//   C. payload bytes from the final states (last group of a full chunk)
//   D. the image -> global memory with dword stores
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include <stdexcept>
#include <type_traits>

namespace korat::ggz {
namespace {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
// global-address-space pointers: generic (flat) loads would also count on the LDS counter, so every LDS wait in the
// rANS chain would wait for the outstanding prefetches too
#define GLOB __attribute__((address_space(1)))
// constant address space: wave-uniform reads of the tensor / job tables become scalar loads
#define CONST __attribute__((address_space(4)))
#ifdef GGZ_PROF
__device__ unsigned long long g_prof[10];  // wall-clock ticks summed over waves: init, A, B, C+D, total, groups
#define PT(v) const unsigned long long v = wall_clock64()
#define PADD(i, d) atomicAdd(&g_prof[i], (unsigned long long)(d))
#else
#define PT(v)
#define PADD(i, d)
#endif
constexpr int kRing = 512;       // u16 words per wave
constexpr int kUnit = 128;       // words per refill (one u32x2 per lane)
constexpr int lut_bytes(int pb) { return 4 << pb; }  // per model: u32 [1 << pb]

__device__ __forceinline__ void wave_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// A group's raw bytes (layout: ggz.h): lane l holds dword j of its block (ranks 4j..4j+3) in v[j] and the m % 4 tail
// bytes in tl. Loaded one group ahead, so the loads overlap the previous group's rANS steps.
template <int MQ>
struct Raw {
  uint32_t v[MQ];
  uint32_t tl;
};
template <int MQ>
__device__ __forceinline__ void raw_load(Raw<MQ>& R, const GLOB uint8_t* rb, uint32_t n, uint32_t m, int lane) {
  const uint32_t q = m >> 2, rem = m & 3;
  const GLOB uint32_t* r = (const GLOB uint32_t*)rb + lane;
  // every register is loaded (index clamped to the region; an empty region reads the chunk's next bytes)
  const uint32_t qm = q ? q - 1 : 0;
#pragma unroll
  for (int j = 0; j < MQ; j++) R.v[j] = r[n * min((uint32_t)j, qm)];
  const GLOB uint8_t* t8 = rb + 4 * n * q + lane;
  const uint32_t rm = rem ? rem - 1 : 0;
  uint32_t b[3];
#pragma unroll
  for (uint32_t t = 0; t < 3; t++) b[t] = t8[n * min(t, rm)];
  R.tl = b[0] | (rem > 1 ? b[1] << 8 : 0u) | (rem > 2 ? b[2] << 16 : 0u);
}
// Lanes past the group's last block store too (into their own unused block slots): no lane mask, so the position
// words can be loaded 16 at a time with one scalar wait instead of one per dword.
// unaligned dword store to LDS (the driver runs LDS in unaligned mode)
__device__ __forceinline__ void lds_st32u(uint8_t* p, uint32_t v) {
  asm volatile("ds_store_b32 %0, %1" ::"v"((uint32_t)(uintptr_t)p), "v"(v) : "memory");
}
template <int MQ>
__device__ __forceinline__ void raw_store(const Raw<MQ>& R, uint8_t* my, const CONST uint32_t* rp4, uint32_t m,
                                          uint64_t cons) {
  const uint32_t q = m >> 2, rem = m & 3;
  // consume every register unconditionally first: the stores below are conditional, and a register the waitcnt pass
  // still counts as pending would get a full wait before each of the next group's loads, serialising them
#pragma unroll
  for (int j = 0; j < MQ; j++) asm volatile("" ::"v"(R.v[j]));
  asm volatile("" ::"v"(R.tl));
#pragma unroll
  for (int j0 = 0; j0 < MQ; j0 += 16) {
    if ((uint32_t)j0 >= q) break;
    uint32_t P4[16];
#pragma unroll
    for (int jj = 0; jj < 16; jj++) P4[jj] = rp4[j0 + jj];  // rpos4 has 64 words
#pragma unroll
    for (int jj = 0; jj < 16; jj++) asm volatile("" ::"s"(P4[jj]));  // materialise here: no per-dword s_wait
#pragma unroll
    for (int jj = 0; jj < 16; jj++) {
      const int j = j0 + jj;
      if (j < MQ && (uint32_t)j < q) {
        const uint32_t pp = P4[jj], v = R.v[j];
        if ((cons >> j) & 1) {
          lds_st32u(my + (pp & 255), v);
        } else {
          my[pp & 255] = (uint8_t)v;
          my[(pp >> 8) & 255] = (uint8_t)(v >> 8);
          my[(pp >> 16) & 255] = (uint8_t)(v >> 16);
          my[pp >> 24] = (uint8_t)(v >> 24);
        }
      }
    }
  }
  if (rem) {
    const uint32_t pp = rp4[q];
#pragma unroll
    for (uint32_t t = 0; t < 3; t++)
      if (t < rem) my[(pp >> (8 * t)) & 255] = (uint8_t)(R.tl >> (8 * t));
  }
}

template <int MQ, int PB>
__global__ void __launch_bounds__(256) k_ggz(const GJob* __restrict__ jobs, const GTensor* __restrict__ tens,
                                             uint32_t* err, int waves, int img_stride) {
  extern __shared__ __align__(16) uint8_t lds[];
  PT(t_start);
#ifdef GGZ_PROF
  const unsigned long long c_start = clock64();
#endif
  const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  const CONST GJob* J = (const CONST GJob*)jobs + blockIdx.x * waves;
  const CONST GTensor* T = (const CONST GTensor*)tens + J->tensor;
  const uint32_t nm = T->nmodels, bsz = T->bsz, nraw = T->nraw, ncoded = T->ncoded;
  const uint64_t cons = T->cons;
  constexpr uint32_t kPS = 1u << PB, kLutBytes = lut_bytes(PB);
  const uint32_t* lut = (const uint32_t*)lds;              // [nm][1 << PB]: sym | freq << 8 | (slot - cum) << 20
  uint8_t* img = lds + nm * kLutBytes + (size_t)w * (img_stride + 2 * kRing);
  uint16_t* ring = (uint16_t*)(img + img_stride);
  {
    const GLOB u32x4* s = (const GLOB u32x4*)T->luts;
    u32x4* d = (u32x4*)lds;
    for (uint32_t i = threadIdx.x; i < nm * kLutBytes / 16; i += blockDim.x) d[i] = s[i];
  }
  __syncthreads();
  const uint32_t nblk = J[w].nblk;
  if (!nblk) return;
  const GLOB uint8_t* src = (const GLOB uint8_t*)J[w].src;
  GLOB uint8_t* dst = (GLOB uint8_t*)J[w].dst;
  const uint32_t G = (nblk + kLanes - 1) / kLanes;
  const bool fullc = nblk % kLanes == 0;
  const uint32_t kc = fullc ? T->kc : 0u, kr = fullc ? T->kr : 0u, k = kc + kr;
  const uint32_t rawtot = nblk * nraw - kLanes * kr;
  const GLOB u32x2* wsrc = (const GLOB u32x2*)(src + ((4 * kLanes * kStates + rawtot + 15) & ~15u));
  uint32_t x[kStates];
#pragma unroll
  for (int t = 0; t < kStates; t++) x[t] = ((const GLOB uint32_t*)src)[t * kLanes + lane];
  // word ring: units 0..3 now, unit 4 in P
  for (int u = 0; u < kRing / kUnit; u++) ((u32x2*)ring)[u * 32 + lane] = wsrc[u * 32 + lane];
  u32x2 P = wsrc[(kRing / kUnit) * 32 + lane];
  uint32_t fill = kRing, nld = kRing / kUnit + 1, p = 0;
  wave_sync();
  const uint32_t below = (1u << lane) - 1;
  uint8_t* my = img + lane * bsz;
  const GLOB uint8_t* rbase = src + 4 * kLanes * kStates;
  Raw<MQ> R;
  raw_load(R, rbase, min(nblk, (uint32_t)kLanes), nraw - (G == 1 ? kr : 0u), lane);
  PT(t_init);
  unsigned long long sa = 0, sb = 0, sd = 0, sl = 0;
  for (uint32_t g = 0; g < G; g++) {
    PT(t0);
    const uint32_t nbg = min(nblk - g * kLanes, (uint32_t)kLanes);
    const bool act = (uint32_t)lane < nbg;
    const bool last = g == G - 1;
    // A. raw bytes into the block image, then the next group's loads
    raw_store(R, my, T->rpos4, nraw - (last ? kr : 0u), cons);
    PT(tm);
    if (!last)
      raw_load(R, rbase + (size_t)(g + 1) * kLanes * nraw, min(nblk - (g + 1) * kLanes, (uint32_t)kLanes),
               nraw - (g + 1 == G - 1 ? kr : 0u), lane);
    // (B reads only its own lane's bytes: no wave sync needed)
    PT(t1);
    // B. coded positions, kStates at a time (step s uses state s % kStates: independent rANS chains). All contexts
    // of a batch are read, then all table entries, then the symbols written (make_gtensor checks that no context
    // comes from the same batch), so the kStates chains overlap.
    const uint32_t nc = ncoded - (last ? kc : 0u);
    uint32_t nxt[kStates];
#pragma unroll
    for (int t = 0; t < kStates; t++) nxt[t] = T->steps[t];  // steps[] is padded: reads past nc are harmless
    for (uint32_t s0 = 0; s0 < nc; s0 += kStates) {
      // straight-line: every LDS read of a batch is issued before its results are needed (one wait per kind)
      uint32_t stv[kStates], c[kStates], e[kStates], bal[kStates], idx[kStates], wd[kStates];
      bool on[kStates], need[kStates];
#pragma unroll
      for (int t = 0; t < kStates; t++) {
        stv[t] = nxt[t];
        on[t] = s0 + t < nc && act;
      }
#pragma unroll
      for (int t = 0; t < kStates; t++) nxt[t] = T->steps[(s0 + kStates + t) & (kMaxBsz - 1)];
#pragma unroll
      for (int t = 0; t < kStates; t++) c[t] = my[(stv[t] >> 18) & 255];
#pragma unroll
      for (int t = 0; t < kStates; t++) {
        const uint32_t st = stv[t];
        const uint32_t mo = ((st >> 8) & 15) + ((c[t] >> ((st >> 15) & 7)) & ((st >> 12) & 7));
        e[t] = lut[mo * kPS + (x[t] & (kPS - 1))];
      }
#pragma unroll
      for (int t = 0; t < kStates; t++) {
        const uint32_t xn = ((e[t] >> 8) & 0xfff) * (x[t] >> PB) + (e[t] >> 20);
        if (on[t]) my[stv[t] & 255] = (uint8_t)e[t];
        x[t] = on[t] ? xn : x[t];
        need[t] = on[t] && xn < kL;
      }
      uint32_t pp = p;
#pragma unroll
      for (int t = 0; t < kStates; t++) {
        bal[t] = __builtin_amdgcn_ballot_w32(need[t]);
        idx[t] = pp + __builtin_popcount(bal[t] & below);
        pp += __builtin_popcount(bal[t]);
      }
#pragma unroll
      for (int t = 0; t < kStates; t++) wd[t] = ring[idx[t] & (kRing - 1)];
#pragma unroll
      for (int t = 0; t < kStates; t++) {
        const uint32_t m = 0u - (uint32_t)need[t];
        x[t] = (x[t] << (m & 16)) | (wd[t] & m);
      }
      p = pp;
      if (fill - p <= kRing - kUnit) {
        ((u32x2*)ring)[((fill / kUnit) & (kRing / kUnit - 1)) * 32 + lane] = P;
        P = wsrc[nld * 32 + lane];
        nld++;
        fill += kUnit;
      }
    }
    PT(t2);
    // C. payload bytes from the final states
    if (last && act) {
      bool bad = false;
#pragma unroll
      for (int t = 0; t < kStates; t++) bad |= (x[t] >> 24) != 1;
      if (bad) atomicOr(err, 1u);
      for (uint32_t i = 0; i < k; i++) {
        uint32_t v = x[0];
#pragma unroll
        for (int t = 1; t < kStates; t++) v = i / 3 == (uint32_t)t ? x[t] : v;
        my[T->paypos[i]] = (uint8_t)(v >> (8 * (i % 3)));
      }
    }
    wave_sync();
    // D. write out
    const uint32_t n = nbg * bsz, n4 = n / 4;
    GLOB uint8_t* o = dst + (size_t)g * kLanes * bsz;
    for (uint32_t i = lane; i < n4; i += kLanes) ((GLOB uint32_t*)o)[i] = ((const uint32_t*)img)[i];
    for (uint32_t i = n4 * 4 + lane; i < n; i += kLanes) o[i] = img[i];
    wave_sync();
#ifdef GGZ_PROF
    PT(t3);
    sa += tm - t0;
    sl += t1 - tm;
    sb += t2 - t1;
    sd += t3 - t2;
#endif
  }
#ifdef GGZ_PROF
  PT(t_end);
  if (lane == 0) {
    PADD(0, t_init - t_start);
    PADD(1, sa);
    PADD(2, sb);
    PADD(3, sd);
    PADD(4, t_end - t_start);
    PADD(5, G);
    PADD(6, 1);
    PADD(7, sl);
    PADD(8, clock64() - c_start);
  }
#endif
}

}  // namespace

#ifdef GGZ_PROF
void prof_reset() { unsigned long long z[10] = {}; (void)hipMemcpyToSymbol(HIP_SYMBOL(g_prof), z, sizeof z); }
void prof_read(unsigned long long* o) { (void)hipMemcpyFromSymbol(o, HIP_SYMBOL(g_prof), 10 * sizeof(unsigned long long)); }
#endif

GTensor make_gtensor(const Plan& p, uint64_t luts) {
  GTensor t{};
  t.bsz = p.bsz;
  t.nraw = p.nraw;
  t.nmodels = p.nmodels;
  t.ncoded = p.ncoded;
  t.luts = luts;
  int c = 0;
  for (const Step& s : p.steps)
    if (s.coded)
      t.steps[c++] = s.pos | (uint32_t)s.model << 8 | (uint32_t)s.cmask << 12 | (uint32_t)s.cshift << 15 |
                     (uint32_t)s.csrc << 18;
  const std::vector<Run> runs = raw_runs(p);
  const Payload py = payload(p, runs, true);
  t.kc = py.kc;
  t.kr = py.kr;
  const std::vector<int> rp = raw_positions(p);
  for (size_t i = 0; i < rp.size(); i++) t.rpos4[i / 4] |= (uint32_t)rp[i] << (8 * (i % 4));
  for (size_t j = 0; 4 * j + 3 < rp.size(); j++)
    if (rp[4 * j + 1] == rp[4 * j] + 1 && rp[4 * j + 2] == rp[4 * j] + 2 && rp[4 * j + 3] == rp[4 * j] + 3)
      t.cons |= 1ull << j;
  for (size_t i = 0; i < py.pos.size(); i++) t.paypos[i] = (uint8_t)py.pos[i];
  // within a batch of kStates coded steps the decoder reads every context before it writes any symbol
  for (int s = 0; s < p.ncoded; s++) {
    const uint32_t cm = (t.steps[s] >> 12) & 7, src = (t.steps[s] >> 18) & 255;
    if (!cm) continue;
    for (int q = s - s % kStates; q < s; q++)
      if ((t.steps[q] & 255) == src) throw std::runtime_error("ggz: context source in the same step batch");
  }
  return t;
}

Launch launch_for(int max_models, int max_bsz, int pbits) {
  Launch l;
  l.pbits = pbits;
  l.img_stride = (kLanes * max_bsz + 15) & ~15;
  const int fixed = max_models * lut_bytes(pbits), per = l.img_stride + 2 * kRing;
  l.waves = 8;
  while (l.waves > 1 && fixed + l.waves * per > 64 * 1024) l.waves--;
  l.lds = fixed + l.waves * per;
  const int q = max_bsz / 4;
  l.mq = q <= 8 ? 8 : q <= 16 ? 16 : q <= 32 ? 32 : q <= 40 ? 40 : q <= 48 ? 48 : 64;
  return l;
}

hipError_t decode(const GJob* jobs, int njobs, const GTensor* tensors, const Launch& l, uint32_t* err, hipStream_t st) {
  if (njobs <= 0) return hipSuccess;
  if (njobs % l.waves) return hipErrorInvalidValue;
#define GGZ_L(Q, PB)                                                                                                \
  case Q:                                                                                                         \
    hipLaunchKernelGGL((k_ggz<Q, PB>), dim3(njobs / l.waves), dim3(l.waves * kLanes), l.lds, st, jobs, tensors,  \
                       err, l.waves, l.img_stride);                                                               \
    break;
  if (l.pbits == kProbBits) {
    switch (l.mq) {
      GGZ_L(8, kProbBits) GGZ_L(16, kProbBits) GGZ_L(32, kProbBits) GGZ_L(40, kProbBits) GGZ_L(48, kProbBits)
      GGZ_L(64, kProbBits)
      default: return hipErrorInvalidValue;
    }
  } else if (l.pbits == kProbBitsHi) {
    switch (l.mq) {
      GGZ_L(8, kProbBitsHi) GGZ_L(16, kProbBitsHi) GGZ_L(32, kProbBitsHi) GGZ_L(40, kProbBitsHi) GGZ_L(48, kProbBitsHi)
      GGZ_L(64, kProbBitsHi)
      default: return hipErrorInvalidValue;
    }
  } else {
    return hipErrorInvalidValue;
  }
#undef GGZ_L
  return hipGetLastError();
}

}  // namespace korat::ggz
