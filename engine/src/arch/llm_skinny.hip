// LLM batched-decode linears with few rows (M up to 64; the engine uses it from 5 rows with 16-bit activations, from
// 9 with 8-bit ones, the GEMV below that), and MoE experts with up to 64 routed rows each: weights streamed once at DRAM speed.
//
// The general GEMM's small-M tiles (16 x 64 with 2 waves, 64 x 128) put one or two waves per SIMD on a 4096-wide
// output, far too few loads in flight to stream the weights; at M 9-64 a decode step took 2-3x its weight-bandwidth
// time. Here a block owns 16 * NTW weight rows (output columns) and its KW waves split K; each wave streams 16-byte
// chunks of its rows straight from memory into WMMA A operands (weights = A, so the C layout gives every lane one
// output row m and 8 consecutive columns n: vector stores), the activation rows are the B operand (small, from L2).
// The waves' partial tiles are reduced through LDS in a fixed order (deterministic; int8 x int8 sums are exact and
// scaled exactly as the GEMV does, so that path is bit-identical to it, up to the fma contraction of the residual add).
//
// K order inside a chunk: lane half h of a 16-byte weight chunk covers K elements c * KC + h * EW + [0, EW) (EW
// weight elements per 16 bytes), WMMA step s of the chunk uses [8 s, 8 s + 8) of that range; the activation operand
// uses the same mapping, so the dot products are exact sums over all of K in a different order.
#include "kcommon.h"
#include "llm_kernels.h"
#include "llm_gemv.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace kern {
namespace {

typedef _Float16 v8h __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t pk_bf_(float lo, float hi) {
  return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

template <DT W> struct SW;  // weight elements per 16-byte chunk
template <> struct SW<DT::BF16> { static constexpr int E = 8; };
template <> struct SW<DT::F16> { static constexpr int E = 8; };
template <> struct SW<DT::I8> { static constexpr int E = 16; };
template <> struct SW<DT::FP8> { static constexpr int E = 16; };
template <> struct SW<DT::I4> { static constexpr int E = 32; };

// 16-byte weight chunk -> E / 2 words of 16-bit pairs in element order (as llm.hip unpack16; values are exact)
template <DT W>
__device__ __forceinline__ void unpack_w(const uint4& v, uint32_t* p) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  if constexpr (W == DT::BF16 || W == DT::F16) {
#pragma unroll
    for (int i = 0; i < 4; i++) p[i] = w[i];
  } else if constexpr (W == DT::I8) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int u = (int)w[i];
      p[2 * i] = pk_bf_((float)((u << 24) >> 24), (float)((u << 16) >> 24));
      p[2 * i + 1] = pk_bf_((float)((u << 8) >> 24), (float)(u >> 24));
    }
  } else if constexpr (W == DT::FP8) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], false);
      const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8((int)w[i], true);
      p[2 * i] = pk_bf_(lo[0], lo[1]);
      p[2 * i + 1] = pk_bf_(hi[0], hi[1]);
    }
  } else {  // I4: byte j = elements 2j (low nibble), 2j + 1
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int u = (int)w[i];
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int lo = (u << (28 - 8 * b)) >> 28, hi = (u << (24 - 8 * b)) >> 28;
        p[4 * i + b] = pk_bf_((float)lo, (float)hi);
      }
    }
  }
}

// MoE entries read their expert's weights as raw buffer loads with TH_LOAD_RT_NT: regular in L0 / L2 (the KW waves'
// 32-byte pieces of a row merge into whole lines there), non-temporal in MALL. Each expert weight is read once per
// pass, and as regular lines the weight stream (hundreds of MB) flushed the 64 MB MALL, so the gathered activation
// rows that every N block of an entry re-reads (4x the weight bytes at 33-64 rows) came back from DRAM.
constexpr int kRsrcFlags = 0x31004000;  // gfx12 raw buffer: 32-bit format, out-of-range reads return 0
constexpr int kThLoadRtNt = 5;          // CPol TH_LOAD_RT_NT, scope CU
typedef unsigned v4u_ __attribute__((ext_vector_type(4)));

// QX: quantised activations, WMMA on the codes (int8 / fp8 16x16x16, int4 16x16x32); weights of the activation type,
// or int4 widened to it in registers (gv::widen_i4: int8 16 n, scaled back by KS; fp8 e4m3 codes), 8 bytes per step
template <DT X, DT W>
struct SkTr {
  static constexpr bool QX = X == DT::I8 || X == DT::FP8 || X == DT::I4;
  static constexpr bool WI4 = QX && X != DT::I4 && W == DT::I4;   // int4 weights widened to 8 bits
  static constexpr int EW = SW<W>::E;
  static constexpr int S = QX ? (WI4 ? 4 : 2) : EW / 8;           // WMMA steps per chunk
  static constexpr int KC = 2 * EW;                               // K elements per chunk (both lane halves)
  static constexpr int XL = QX ? (WI4 ? 2 : 1) : EW / 8;          // 16-byte activation loads per lane per chunk
  static constexpr float KS = gv::WI4_KS<X, W>;
  static constexpr bool IA = X == DT::I8 || X == DT::I4;          // integer accumulators
  using Acc = std::conditional_t<IA, v8i, v8f>;
};

// MODE: 0 store bf16, 1 store f32, 2 add f32, 3 SwiGLU (rows [16 gate | 16 up] per 32; NTW / 2 such pairs) to bf16
// G: MoE entries, block row y = entry y (its expert's weights / scales, its rows gathered from x by row[], stored to
// out[]); a.w / a.sw / a.M unused. Else the row tiles may be split over blocks (each tile's sums depend only on KW, see
// launch_skm): block x = column group x / nyb, rows [16 MT y, 16 MT (y + 1)) with y = x % nyb, so the nyb blocks
// that read the same weight rows are neighbours in launch order (the later reads hit L2).
template <DT X, DT W, int MT, int NTW, int KW, int MODE, bool G>
__global__ void __launch_bounds__(KW * 32) k_skinny(GemvA a, const MoeSkEntry* ents) {
  using T = SkTr<X, W>;
  using Acc = typename T::Acc;
  constexpr int EW = T::EW, S = T::S, XL = T::XL;
  constexpr int L = NTW + MT * XL;                             // 16-byte loads per chunk
  constexpr int U = L >= 24 ? 1 : (24 / L > 4 ? 4 : 24 / L);  // chunks per load batch
  static_assert(MODE != 3 || NTW % 2 == 0, "SwiGLU: whole gate / up row groups per block");
  const MoeSkEntry* en = G ? ents + blockIdx.y : nullptr;
  const void* wbase = G ? en->w : a.w;
  const float* swp = G ? en->sw : a.sw;
  const int nyb = G ? 1 : (a.M + 16 * MT - 1) / (16 * MT);  // row blocks per column group
  const int bx = G ? blockIdx.x : blockIdx.x / nyb;
  const int mb = G ? 0 : (blockIdx.x - bx * nyb) * 16 * MT;  // the block's first row
  const int M = (G ? en->n : a.M) - mb;          // rows from mb on
  const int* xmap = G ? en->row : nullptr;
  const int* omap = G ? en->out : nullptr;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = lane >> 4, r = lane & 15;
  const int n0 = bx * (16 * NTW);
  const int nch = a.K / T::KC;
  const int64_t wrb = a.ldw * dt_bits(W) / 8, xrb = a.ldx * dt_bits(X) / 8;
  const uint8_t* wrow[NTW];
#pragma unroll
  for (int t = 0; t < NTW; t++) wrow[t] = (const uint8_t*)wbase + (int64_t)(n0 + t * 16 + r) * wrb + h * 16;
  const uint8_t* xrow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {  // rows past M read row M - 1; their outputs are never stored
    const int m = min(mt * 16 + r, M - 1);
    xrow[mt] = (const uint8_t*)a.x + (int64_t)(G ? xmap[m] : mb + m) * xrb + h * 16 * XL;
  }

  Acc acc[NTW][MT];
#pragma unroll
  for (int t = 0; t < NTW; t++)
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int i = 0; i < 8; i++) acc[t][mt][i] = 0;

  // G: weights through a buffer resource (RT_NT, see kThLoadRtNt)
  const __amdgpu_buffer_rsrc_t rw =
      __builtin_amdgcn_make_buffer_rsrc((void*)wbase, 0, (int)min((int64_t)a.N * wrb, int64_t(0x7fffffff)), kRsrcFlags);
  uint32_t wof[NTW];
#pragma unroll
  for (int t = 0; t < NTW; t++) wof[t] = (uint32_t)((int64_t)(n0 + t * 16 + r) * wrb + h * 16);
  auto wload = [&](int t, int c) __attribute__((always_inline)) -> uint4 {
    const v4u_ v = __builtin_amdgcn_raw_buffer_load_b128(rw, (int)(wof[t] + (uint32_t)c * 32), 0, kThLoadRtNt);
    return uint4{v.x, v.y, v.z, v.w};
  };

  for (int c0 = wave; c0 < nch; c0 += KW * U) {
    uint4 wv[U][NTW], xv[U][MT][XL];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int c = c0 + u * KW;
      const bool ok = c < nch;
#pragma unroll
      for (int t = 0; t < NTW; t++)
        if constexpr (G) wv[u][t] = ok ? wload(t, c) : uint4{0, 0, 0, 0};
        else wv[u][t] = ok ? *(const uint4*)(wrow[t] + (int64_t)c * 32) : uint4{0, 0, 0, 0};
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int q = 0; q < XL; q++)
          xv[u][mt][q] = ok ? *(const uint4*)(xrow[mt] + (int64_t)c * 32 * XL + q * 16) : uint4{0, 0, 0, 0};
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int u = 0; u < U; u++) {
#pragma unroll
      for (int t = 0; t < NTW; t++) {
        if constexpr (T::QX) {
          // step s: weight words 2s, 2s + 1 against the same 8 bytes of the activation chunk (word 2s of its loads)
          uint32_t wq[2 * S];
          if constexpr (T::WI4) {
            gv::widen_i4<X>(wv[u][t], wq);
          } else {
            const uint4 w = wv[u][t];
            wq[0] = w.x; wq[1] = w.y; wq[2] = w.z; wq[3] = w.w;
          }
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
#pragma unroll
            for (int s = 0; s < S; s++) {
              const uint4 x = xv[u][mt][s / 2];
              const v2i av = {(int)wq[2 * s], (int)wq[2 * s + 1]};
              const v2i bv = s % 2 ? v2i{(int)x.z, (int)x.w} : v2i{(int)x.x, (int)x.y};
              if constexpr (X == DT::I8)
                acc[t][mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, acc[t][mt], false);
              else if constexpr (X == DT::I4)
                acc[t][mt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, av, true, bv, acc[t][mt], false);
              else
                acc[t][mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av, bv, acc[t][mt]);
            }
          }
        } else {
          uint32_t wp[EW / 2];
          unpack_w<W>(wv[u][t], wp);
#pragma unroll
          for (int s = 0; s < S; s++) {
            const uint4 aw = {wp[4 * s], wp[4 * s + 1], wp[4 * s + 2], wp[4 * s + 3]};
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
              if constexpr (X == DT::F16) {
                v8h av, bv;
                __builtin_memcpy(&av, &aw, 16);
                __builtin_memcpy(&bv, &xv[u][mt][s], 16);
                acc[t][mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[t][mt]);
              } else {
                v8s av, bv;
                __builtin_memcpy(&av, &aw, 16);
                __builtin_memcpy(&bv, &xv[u][mt][s], 16);
                acc[t][mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc[t][mt]);
              }
            }
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }

  // partial tiles -> LDS [wave][tile][lane][8], then a fixed-order sum over the waves
  using E32 = std::conditional_t<T::IA, int, float>;
  __shared__ __attribute__((aligned(16))) E32 red[KW][NTW * MT][32 * 8];
#pragma unroll
  for (int t = 0; t < NTW; t++)
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      uint4 q[2];
      __builtin_memcpy(q, &acc[t][mt], 32);
      *(uint4*)&red[wave][t * MT + mt][lane * 8] = q[0];
      *(uint4*)&red[wave][t * MT + mt][lane * 8 + 4] = q[1];
    }
  __syncthreads();
  // the scale a value gets (as the GEMV: int sums * sx * sw, fp8 sums * sx * sw, 16-bit x quantised w: sum * sw);
  // G: the row's scale is that of its source row
  auto fin = [&](E32 v, int m, int n) __attribute__((always_inline)) -> float {
    if constexpr (T::QX) {
      float f = (float)v;
      if constexpr (T::KS != 1.f) f *= T::KS;
      return f * a.sx[G ? xmap[m] : mb + m] * swp[n];
    }
    else if constexpr (W == DT::I8 || W == DT::FP8 || W == DT::I4) return v * swp[n];
    else return v;
  };
  // item = (tile, lane, half): 4 consecutive columns of one row
  auto sum4 = [&](int tile, int l, int hf, E32* v) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = 0;
#pragma unroll
    for (int w = 0; w < KW; w++) {
      const E32* p = &red[w][tile][l * 8 + hf * 4];
#pragma unroll
      for (int i = 0; i < 4; i++) v[i] += p[i];
    }
  };
  if constexpr (MODE == 3) {
    for (int it = threadIdx.x; it < NTW / 2 * MT * 64; it += KW * 32) {
      const int pr = it / (MT * 64), mt = it / 64 % MT, l = (it / 2) % 32, hf = it % 2;  // pr: gate / up pair
      const int m = mt * 16 + (l & 15);
      if (m >= M) continue;
      const int nl = (l >> 4) * 8 + hf * 4;  // column inside the 16-row tile
      const int ng = n0 + pr * 32;           // the pair's gate rows
      E32 g[4], u[4];
      sum4((2 * pr) * MT + mt, l, hf, g);
      sum4((2 * pr + 1) * MT + mt, l, hf, u);
      float o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) o[i] = silu(fin(g[i], m, ng + nl + i)) * fin(u[i], m, ng + 16 + nl + i);
      bf16_t* op = (bf16_t*)a.out + (int64_t)(G ? omap[m] : mb + m) * a.ldo + ng / 2 + nl;
      *(uint2*)op = uint2{pack_bf2(o[0], o[1]), pack_bf2(o[2], o[3])};
    }
  } else {
    for (int it = threadIdx.x; it < NTW * MT * 64; it += KW * 32) {
      const int tile = it / 64, l = (it / 2) % 32, hf = it % 2;
      const int t = tile / MT, mt = tile % MT;
      const int m = mt * 16 + (l & 15);
      if (m >= M) continue;
      const int n = n0 + t * 16 + (l >> 4) * 8 + hf * 4;
      E32 v[4];
      sum4(tile, l, hf, v);
      float o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) o[i] = fin(v[i], m, n + i);
      const int64_t off = (int64_t)(G ? omap[m] : mb + m) * a.ldo + n;
      if constexpr (MODE == 0) {
        *(uint2*)((bf16_t*)a.out + off) = uint2{pack_bf2(o[0], o[1]), pack_bf2(o[2], o[3])};
      } else if constexpr (MODE == 1) {
        *(float4*)((float*)a.out + off) = float4{o[0], o[1], o[2], o[3]};
      } else {
        float4* q = (float4*)((float*)a.out + off);
        float4 x = *q;
        x.x += o[0]; x.y += o[1]; x.z += o[2]; x.w += o[3];
        *q = x;
      }
    }
  }
}

template <DT X, DT W, int MT, bool G, int KW = MT <= 2 ? 8 : 4, int NTW = 2>
void launch_sk(const GemvA& a, int mode, const MoeSkEntry* e, int ne, hipStream_t st) {
  const dim3 grid(a.N / (16 * NTW) * (G ? 1 : (a.M + 16 * MT - 1) / (16 * MT)), G ? ne : 1), block(KW * 32);
  switch (mode) {
    case 0: hipLaunchKernelGGL((k_skinny<X, W, MT, NTW, KW, 0, G>), grid, block, 0, st, a, e); break;
    case 1: hipLaunchKernelGGL((k_skinny<X, W, MT, NTW, KW, 1, G>), grid, block, 0, st, a, e); break;
    case 2: hipLaunchKernelGGL((k_skinny<X, W, MT, NTW, KW, 2, G>), grid, block, 0, st, a, e); break;
    default: hipLaunchKernelGGL((k_skinny<X, W, MT, NTW, KW, 3, G>), grid, block, 0, st, a, e); break;
  }
}
// M: the largest row count (MoE: of the launch's entries). The K split KW is set by the row class (8 waves up to 32
// rows, 4 above). shape (not MoE; runtime/sched/gemm.h skinny_shape): 1 / 2 = the rows as blocks of 32 / 16 rows (33-64
// rows; 17-32: 16-row blocks for either), more blocks, each reading the same weight rows as its neighbours and a part
// of the activation rows; 3 = 64 weight rows a block instead of 32 (N % 64 == 0: half the blocks, each activation row
// read half as often). Each output tile's WMMAs run in the same K order and its KW partial sums are added in the same
// order (the row class's KW throughout), so every shape gives the same bits.
template <DT X, DT W, bool G = false>
void launch_skm(const GemvA& a, int M, int mode, const MoeSkEntry* e, int ne, hipStream_t st, int shape = 0) {
  const bool w64 = !G && shape == 3 && a.N % 64 == 0;
  if (M <= 16) {
    if (w64) launch_sk<X, W, 1, G, 8, 4>(a, mode, e, ne, st);
    else launch_sk<X, W, 1, G>(a, mode, e, ne, st);
  } else if (M <= 32) {
    if (!G && (shape == 1 || shape == 2)) launch_sk<X, W, 1, G, 8>(a, mode, e, ne, st);
    else if (w64) launch_sk<X, W, 2, G, 8, 4>(a, mode, e, ne, st);
    else launch_sk<X, W, 2, G>(a, mode, e, ne, st);
  }
  else if (!G && shape == 1) launch_sk<X, W, 2, G, 4>(a, mode, e, ne, st);
  else if (!G && shape == 2) launch_sk<X, W, 1, G, 4>(a, mode, e, ne, st);
  else if (w64) launch_sk<X, W, 4, G, 4, 4>(a, mode, e, ne, st);
  else launch_sk<X, W, 4, G>(a, mode, e, ne, st);
}

int kc_of(DT wt) { return 2 * (wt == DT::I4 ? 32 : (wt == DT::I8 || wt == DT::FP8) ? 16 : 8); }

}  // namespace

bool skinny_supported(DT xt, DT wt, int M, int N, int K, bool swiglu) {
  if (M < 1 || M > kSkinnyMaxM || N % 32 || K <= 0) return false;
  bool ok;
  if (xt == DT::I8) ok = wt == DT::I8;
  else if (xt == DT::FP8) ok = wt == DT::FP8;
  else if (xt == DT::F16) ok = wt == DT::F16;
  else ok = xt == DT::BF16 && (wt == DT::BF16 || wt == DT::I8 || wt == DT::FP8 || wt == DT::I4);
  (void)swiglu;
  return ok && K % kc_of(wt) == 0;
}

void gemm_skinny(const GemvA& a, hipStream_t st, int shape) {
  if (!skinny_supported(a.xt, a.wt, a.M, a.N, a.K, a.swiglu) || (a.ldw * dt_bits(a.wt) / 8) % 16 ||
      (a.ldx * dt_bits(a.xt) / 8) % 16 || a.ldo % 4) {  // (vector stores of 4 columns)
    fprintf(stderr, "gemm_skinny: unsupported xt %d wt %d M %d N %d K %d\n", (int)a.xt, (int)a.wt, a.M, a.N, a.K);
    abort();
  }
  const int mode = a.swiglu ? 3 : (a.mode == OutMode::StoreBF16 ? 0 : a.mode == OutMode::StoreF32 ? 1 : 2);
  if (!a.swiglu && a.mode != OutMode::StoreBF16 && a.mode != OutMode::StoreF32 && a.mode != OutMode::AddF32) {
    fprintf(stderr, "gemm_skinny: unsupported out mode\n");
    abort();
  }
  const int M = a.M;
  if (a.xt == DT::I8) return launch_skm<DT::I8, DT::I8>(a, M, mode, nullptr, 0, st, shape);
  if (a.xt == DT::FP8) return launch_skm<DT::FP8, DT::FP8>(a, M, mode, nullptr, 0, st, shape);
  if (a.xt == DT::F16) return launch_skm<DT::F16, DT::F16>(a, M, mode, nullptr, 0, st, shape);
  switch (a.wt) {
    case DT::BF16: return launch_skm<DT::BF16, DT::BF16>(a, M, mode, nullptr, 0, st, shape);
    case DT::I8: return launch_skm<DT::BF16, DT::I8>(a, M, mode, nullptr, 0, st, shape);
    case DT::FP8: return launch_skm<DT::BF16, DT::FP8>(a, M, mode, nullptr, 0, st, shape);
    default: return launch_skm<DT::BF16, DT::I4>(a, M, mode, nullptr, 0, st, shape);
  }
}

bool moe_skinny_supported(DT wt, int N, int K, DT xt) {
  bool ok;
  if (xt == DT::BF16) ok = wt == DT::BF16 || wt == DT::I8 || wt == DT::FP8;
  else if (xt == DT::I8 || xt == DT::FP8) ok = wt == xt || wt == DT::I4;
  else ok = xt == DT::I4 && wt == DT::I4;
  return ok && N % 32 == 0 && K % kc_of(wt) == 0 && (K * dt_bits(wt) / 8) % 16 == 0;
}

void moe_skinny(const MoeSkEntry* e, int ne, int max_rows, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu,
                void* out, int64_t ldo, OutMode mode, hipStream_t st, DT xt, const float* sx) {
  if (ne <= 0) return;
  if (!moe_skinny_supported(wt, N, K, xt) || max_rows < 1 || max_rows > kSkinnyMaxM || (ldx * dt_bits(xt) / 8) % 16 ||
      ldo % 4 || (dt_quantized(xt) && !sx) ||
      (!swiglu && mode != OutMode::StoreBF16 && mode != OutMode::StoreF32 && mode != OutMode::AddF32)) {
    fprintf(stderr, "moe_skinny: unsupported x %d w %d N %d K %d rows %d\n", (int)xt, (int)wt, N, K, max_rows);
    abort();
  }
  GemvA a;
  a.x = x; a.ldx = ldx; a.xt = xt; a.sx = sx; a.wt = wt; a.ldw = K; a.N = N; a.K = K; a.out = out; a.ldo = ldo;
  const int md = swiglu ? 3 : (mode == OutMode::StoreBF16 ? 0 : mode == OutMode::StoreF32 ? 1 : 2);
  if (xt == DT::I8) {
    if (wt == DT::I8) return launch_skm<DT::I8, DT::I8, true>(a, max_rows, md, e, ne, st);
    return launch_skm<DT::I8, DT::I4, true>(a, max_rows, md, e, ne, st);
  }
  if (xt == DT::FP8) {
    if (wt == DT::FP8) return launch_skm<DT::FP8, DT::FP8, true>(a, max_rows, md, e, ne, st);
    return launch_skm<DT::FP8, DT::I4, true>(a, max_rows, md, e, ne, st);
  }
  if (xt == DT::I4) return launch_skm<DT::I4, DT::I4, true>(a, max_rows, md, e, ne, st);
  switch (wt) {
    case DT::BF16: return launch_skm<DT::BF16, DT::BF16, true>(a, max_rows, md, e, ne, st);
    case DT::I8: return launch_skm<DT::BF16, DT::I8, true>(a, max_rows, md, e, ne, st);
    default: return launch_skm<DT::BF16, DT::FP8, true>(a, max_rows, md, e, ne, st);
  }
}

}  // namespace kern
