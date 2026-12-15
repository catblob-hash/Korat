// Persistent decode segments: a run of one-row decode GEMVs (16-bit activations, no split K) as ONE launch.
//
// Workgroups [0, compute) run the stages in order with a grid barrier between them; a stage whose activation row comes
// from an activation quant (norm / Hadamard rotation, the k_quant row of quant_row.h) computes that row per
// workgroup into LDS first, so no separate quant launch and no barrier sit between them (workgroup 0 also writes the
// global copies k_quant would have written, for later readers). Workgroups [compute, grid) stream the weights of the
// coming stages into L2 / MALL, 32 KB chunks, never behind the compute front (those the compute waves read
// themselves) and at most `wc` chunks ahead of the start of the compute sweep. Same per-unit GEMV code as k_gemv
// (llm_gemv.h) in the same order, same quant row code as k_quant: the bits equal the separate launches.
//
// Barrier counter bar[0] only grows (wrap-safe compares): launch arrivals start at `base` (kept by the caller).
// Progress word (bar + 32, 64-bit): seq (20 bits) | fr (22) | pr (22), in chunks of this launch. A barrier wait that
// exceeds ~2^22 polls (seconds) gives up and sets *err (host-visible), so a broken count cannot hang the GPU.
#include "kcommon.h"
#include "llm_gemv.h"
#include "llm_kernels.h"
#include "quant_row.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace kern {
namespace {

using namespace gv;
using namespace qrow;

constexpr int CHB = 32768;  // streamer chunk bytes
constexpr unsigned long long M22 = (1ull << 22) - 1;

extern __shared__ uint4 seg_lds[];  // the activation row of the current stage (bf16)

struct SegArgs {
  SegStage st[kSegMaxStages];
  int n, nc, wc;
  unsigned base, seq;
  unsigned* bar;
  int* err;
  unsigned long long* trace;  // KORAT_SEG_TRACE: per compute workgroup 1 + 3 * kSegMaxStages wall-clock stamps
};
constexpr int kTr = 1 + 3 * kSegMaxStages;

// thread 0 of the workgroup; slot: 0 start, 1 + 3 s + {0 barrier passed, 1 prologue done, 2 units done (arrival)}
__device__ __forceinline__ void stamp(unsigned long long* tr, int slot) {
  if (tr && threadIdx.x == 0) tr[blockIdx.x * kTr + slot] = wall_clock64();
}

__device__ __forceinline__ void publish(unsigned* bar, unsigned seq, unsigned long long pr, unsigned long long fr) {
  __hip_atomic_store((unsigned long long*)(bar + 32), ((unsigned long long)seq << 44) | (fr << 22) | pr, __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void grid_barrier(unsigned* bar, unsigned target, int* err, unsigned long long* tr, int s) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // every wave: its stores visible device-wide
  __syncthreads();
  stamp(tr, 3 * s);  // = 1 + 3 (s - 1) + 2: arrival after stage s - 1
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (unsigned it = 0; (int)(__hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0; it++) {
      if (it > (1u << 22)) {
        *(volatile int*)err = 1;
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    }
  }
  stamp(tr, 1 + 3 * s);
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // every wave: no stale lines of earlier stages
}

// the activation row of stage S into LDS, and on workgroup 0 to xr / xo: k_quant's code for M = 1, q = null, xr set
// (bf16), NP = MAXP as k_quant for K <= 16384. Kept verbatim (load_norm, then the passes as k_quant writes them): the
// arch layer builds with -ffast-math, so a restructured body (rolled passes) lets the compiler reassociate the
// rotation's sums differently and differs from k_quant in ~1 element per 10^4 (test-seg). Not inlined: inlined into
// k_seg, the twelve copies' rows went to scratch (256 VGPRs + 4.2 KB per lane). w0: also the global copies.
template <Pro PRO, int G>
__device__ __attribute__((noinline)) void prologue(const SegStage& S, bf16_t* xl, float* red, bool w0) {
  QuantArgs q;
  q.x = S.px; q.ldx = S.pldx; q.M = 1; q.K = S.pK; q.pro = PRO; q.vec = S.vec; q.eps = S.eps; q.group = G;
  const int t = threadIdx.x;
  const int np = (q.K + PASS - 1) / PASS;
  float v[MAXP][PER];
  load_norm<PRO, MAXP>(q, 0, t, np, v, red);
  if (w0 && S.xo) {
#pragma unroll
    for (int p = 0; p < MAXP; p++) {
      if (p >= np) break;
      const int k = p * PASS + t * PER;
      if (k < q.K) {
        store8_bf(S.xo + k, v[p]);
        store8_bf(S.xo + k + 8, v[p] + 8);
      }
    }
  }
  if constexpr (G > 0) {
#pragma unroll
    for (int p = 0; p < MAXP; p++) {
      if (p >= np) break;
      hadamard<G>(v[p]);
    }
  }
#pragma unroll
  for (int p = 0; p < MAXP; p++) {
    if (p >= np) break;
    const int k = p * PASS + t * PER;
    if (k < q.K) {
      if (w0) {
        store8_bf(S.xr + k, v[p]);
        store8_bf(S.xr + k + 8, v[p] + 8);
      }
      store8_bf(xl + k, v[p]);
      store8_bf(xl + k + 8, v[p] + 8);
    }
  }
}

template <Pro PRO>
__device__ __forceinline__ void prologue_g(const SegStage& S, bf16_t* xl, float* red, bool w0) {
  switch (S.group) {
    case 0: prologue<PRO, 0>(S, xl, red, w0); break;
    case 16: prologue<PRO, 16>(S, xl, red, w0); break;
    case 64: prologue<PRO, 64>(S, xl, red, w0); break;
    default: prologue<PRO, 256>(S, xl, red, w0); break;
  }
}

// LDS: the row is in seg_lds (ds loads); else g.x in global memory
template <DT W, int MODE, bool LDS>
__device__ __forceinline__ void units(const SegStage& S, int gw, int tw, int lane, unsigned* bar, unsigned seq) {
  for (int u = gw; u < S.units; u += tw) {
    if (gw == 0 && lane == 0) {
      const int64_t e = (int64_t)(u + tw) * S.unitb;
      publish(bar, seq, (unsigned long long)(S.c0 + (int64_t)u * S.unitb / CHB),
              (unsigned long long)(S.c0 + ((e < S.wbytes ? e : S.wbytes) + CHB - 1) / CHB));
    }
    if constexpr (LDS) gemv_unit<1, W, DT::BF16, MODE>(S.g, u, lane, (const void*)seg_lds);
    else gemv_unit<1, W, DT::BF16, MODE>(S.g, u, lane, S.g.x);
  }
}

template <DT W, bool LDS>
__device__ __forceinline__ void units_m(const SegStage& S, int gw, int tw, int lane, unsigned* bar, unsigned seq) {
  switch (S.mode) {
    case 0: units<W, 0, LDS>(S, gw, tw, lane, bar, seq); break;
    case 1: units<W, 1, LDS>(S, gw, tw, lane, bar, seq); break;
    case 2: units<W, 2, LDS>(S, gw, tw, lane, bar, seq); break;
    default: units<W, 3, LDS>(S, gw, tw, lane, bar, seq); break;
  }
}

template <bool LDS>
__device__ __forceinline__ void units_w(const SegStage& S, int gw, int tw, int lane, unsigned* bar, unsigned seq) {
  switch (S.g.wt) {
    case DT::I8: units_m<DT::I8, LDS>(S, gw, tw, lane, bar, seq); break;
    case DT::FP8: units_m<DT::FP8, LDS>(S, gw, tw, lane, bar, seq); break;
    case DT::I4: units_m<DT::I4, LDS>(S, gw, tw, lane, bar, seq); break;
    default: units_m<DT::BF16, LDS>(S, gw, tw, lane, bar, seq); break;
  }
}

typedef __attribute__((address_space(4))) const SegArgs KArgs;  // constant address space: scalar loads

// at most 144 VGPRs: 10 waves per SIMD, so 5 workgroups per WGP with the segment's LDS (144 compute + 16 streamers
// on the 9070 XT); at 148 the 24-register allocation granule leaves 9 waves, 4 workgroups
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 16))) k_seg(SegArgs args) {
  // read the stages in place (s_load from the kernel-argument segment): a by-value struct indexed with a run-time
  // stage number is copied to scratch first (5.4 KB per lane)
  (void)args;
  KArgs& A = *(KArgs*)__builtin_amdgcn_kernarg_segment_ptr();
  __shared__ float red[8];
  __shared__ int sj;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = A.n, nc = A.nc;
  if ((int)blockIdx.x >= nc) {  // weight streamer
    const int p = blockIdx.x - nc, P = gridDim.x - nc;
    const int total = A.st[n - 1].c0 + A.st[n - 1].nc;
    int s = 0;
    uint32_t f = 0;
    for (int j = p;;) {
      if (threadIdx.x == 0) {
        int jj = j;
        for (;;) {
          const unsigned long long v =
              __hip_atomic_load((unsigned long long*)(A.bar + 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          int pr = 0, fr = 0;
          if ((unsigned)(v >> 44) == (A.seq & 0xfffff)) pr = (int)(v & M22), fr = (int)((v >> 22) & M22);
          if (jj < fr) jj = fr + (((p - fr) % P) + P) % P;
          if (jj >= total || jj < pr + A.wc) break;
          __builtin_amdgcn_s_sleep(2);
        }
        sj = jj;
      }
      __syncthreads();
      j = sj;
      __syncthreads();
      if (j >= total) break;
      while (j >= A.st[s].c0 + A.st[s].nc) s++;
      const SegStage& S = *(const SegStage*)&A.st[s];
      const int64_t off = (int64_t)(j - S.c0) * CHB;
      const uint8_t* b = (const uint8_t*)S.g.w + off;
      uint4 v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int64_t o = (int64_t)(i * 8 + wave) * 512 + lane * 16;  // 8 waves x 8 x 512 B = 32 KB
        v[i] = off + o < S.wbytes ? *(const uint4*)(b + o) : uint4{0, 0, 0, 0};
      }
#pragma unroll
      for (int i = 0; i < 8; i++) f ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
      j += P;
    }
    if (f == *(volatile uint32_t*)(A.bar + 9) + 0x13572468u) A.bar[8] = f;  // keeps the loads; never true in practice
    return;
  }
  const int gw = blockIdx.x * 8 + wave, tw = nc * 8;
  bf16_t* const xl = (bf16_t*)seg_lds;
  unsigned long long* const tr = A.trace;
  stamp(tr, 0);
  stamp(tr, 1);
  unsigned nb = 0;  // grid barriers passed
  for (int s = 0; s < n; s++) {
    if (s) grid_barrier(A.bar, A.base + (++nb) * (unsigned)nc, A.err, tr, s);
    const SegStage& S = *(const SegStage*)&A.st[s];
    if (S.pro >= 0) {  // (the next stage's prologue rewrites the row only after the grid barrier's __syncthreads)
      switch ((Pro)S.pro) {
        case Pro::BF16: prologue_g<Pro::BF16>(S, xl, red, blockIdx.x == 0); break;
        case Pro::F32: prologue_g<Pro::F32>(S, xl, red, blockIdx.x == 0); break;
        default: prologue_g<Pro::RMSNormW>(S, xl, red, blockIdx.x == 0); break;
      }
      __syncthreads();
      stamp(tr, 2 + 3 * s);
      units_w<true>(S, gw, tw, lane, A.bar, A.seq);
    } else {
      stamp(tr, 2 + 3 * s);
      units_w<false>(S, gw, tw, lane, A.bar, A.seq);
    }
  }
  if (tr) {
    __syncthreads();
    stamp(tr, 3 * n);
  }
  if (gw == 0 && lane == 0) publish(A.bar, A.seq & 0xfffff, M22, M22);  // release the streamers
}

int g_vgprs = -1, g_static_lds = 0;

// test-seg: one workgroup (workgroup 0) runs the segment prologue on row 0 of a: xr, xo
template <Pro PRO, int G>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 16))) k_row_test(SegStage S) {  // (k_seg's register budget for the shared prologue)
  __shared__ float red[8];
  prologue<PRO, G>(S, (bf16_t*)seg_lds, red, true);
}
template <Pro PRO>
void row_test_g(const QuantArgs& q, hipStream_t s) {
  SegStage a;
  a.pro = (int)q.pro; a.group = q.group; a.px = q.x; a.pldx = q.ldx; a.pK = q.K; a.vec = q.vec; a.eps = q.eps;
  a.xr = q.xr; a.xo = q.xo;
  const int lds = q.K * 2;
  switch (a.group) {
    case 0: hipLaunchKernelGGL((k_row_test<PRO, 0>), dim3(1), dim3(256), lds, s, a); break;
    case 16: hipLaunchKernelGGL((k_row_test<PRO, 16>), dim3(1), dim3(256), lds, s, a); break;
    case 64: hipLaunchKernelGGL((k_row_test<PRO, 64>), dim3(1), dim3(256), lds, s, a); break;
    default: hipLaunchKernelGGL((k_row_test<PRO, 256>), dim3(1), dim3(256), lds, s, a); break;
  }
}

}  // namespace

void seg_row_test(const QuantArgs& a, hipStream_t s) {
  switch (a.pro) {
    case Pro::BF16: row_test_g<Pro::BF16>(a, s); break;
    case Pro::F32: row_test_g<Pro::F32>(a, s); break;
    default: row_test_g<Pro::RMSNormW>(a, s); break;
  }
}

bool seg_gemv_ok(const GemvA& a) {
  if (a.M != 1 || a.xt != DT::BF16 || !gemv_supported(a.xt, a.wt, a.M, a.K)) return false;
  if (a.wt != DT::BF16 && a.wt != DT::I8 && a.wt != DT::FP8 && a.wt != DT::I4) return false;
  if (!a.swiglu && a.mode != OutMode::StoreBF16 && a.mode != OutMode::StoreF32 && a.mode != OutMode::AddF32) return false;
  const int units = a.swiglu ? a.N / 2 : (a.N + 1) / 2;
  if (units <= 1024 && a.K >= 2048) return false;  // k_gemv splits K there: a different sum order
  return a.N > 0;
}

bool seg_quant_ok(const QuantArgs& q) {
  if (q.M != 1 || q.q || !q.xr || q.xr_f16 || q.qblk || q.K % 16 || q.K > kSegMaxK) return false;
  if (q.pro != Pro::BF16 && q.pro != Pro::F32 && q.pro != Pro::RMSNormW) return false;
  return q.group == 0 || q.group == 16 || q.group == 64 || q.group == 256;
}

int seg_resident(int lds_bytes, int wgps) {
  if (g_vgprs < 0) {
    hipFuncAttributes fa;
    if (hipFuncGetAttributes(&fa, (const void*)k_seg) != hipSuccess) return 0;
    g_vgprs = fa.numRegs;
    g_static_lds = (int)fa.sharedSizeBytes;
  }
  // WGP mode: 128 KB of LDS, 4 SIMDs of <= 16 waves and 1536 VGPRs per lane, allocated per wave32 in blocks of 24
  // (LLVM getVGPRAllocGranule, 1.5x-VGPR parts; hwdb lds-128k-per-wgp; the HIP occupancy query under-reports on
  // gfx1201). A count above the true residency deadlocks the grid barrier (caught by its timeout).
  const int vg = std::max(24, (g_vgprs + 23) / 24 * 24);
  const int per = std::min(131072 / std::max(1, lds_bytes + g_static_lds), 4 * std::min(16, 1536 / vg) / 8);
  return per * wgps;
}

void seg_run(SegStage* st, int n, const SegPlan& p, unsigned* bar, int* err, unsigned& base, unsigned seq, hipStream_t s) {
  if (n <= 0) return;
  if (n > kSegMaxStages) { fprintf(stderr, "seg_run: %d stages\n", n); abort(); }
  SegArgs A;
  int c = 0;
  for (int i = 0; i < n; i++) {
    SegStage& S = st[i];
    const GemvA& g = S.g;
    S.units = g.swiglu ? g.N / 2 : (g.N + 1) / 2;
    S.mode = g.swiglu ? 3 : (g.mode == OutMode::StoreBF16 ? 0 : g.mode == OutMode::StoreF32 ? 1 : 2);
    const int64_t rb = g.ldw * dt_bits(g.wt) / 8;
    S.wbytes = rb * g.N;
    S.unitb = 2 * rb;
    S.c0 = c;
    S.nc = (int)((S.wbytes + CHB - 1) / CHB);
    c += S.nc;
    A.st[i] = S;
  }
  A.n = n; A.nc = p.compute; A.wc = p.win_chunks; A.base = base; A.seq = seq & 0xfffff; A.bar = bar; A.err = err;
  A.trace = p.trace;
  hipLaunchKernelGGL(k_seg, dim3(p.compute + p.stream), dim3(256), p.lds, s, A);
  base += (unsigned)p.compute * (unsigned)(n - 1);
}

}  // namespace kern
