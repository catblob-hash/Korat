// Grouped (MoE) GEMMs with quantised activations: int8 x int8 | int4, fp8 x fp8 | int4, int4 x int4 (k_gemm GR, 64 x
// 128 tiles of 8 waves; int4 weights are widened in the loop as in the dense GEMM). Same-type pairs run the asm K loop
// (gen_gemm_kloop.py; bit-identical to the compiled one) when the plan asks for it: deep8 from 8 K tiles, deep from 4. Each
// problem's x rows are codes written by kern::quant_rows, with per-row scales GemmProb::sx (taken from the source row
// xrow[m] when the rows are gathered). The epilogue scales integer sums as int -> fp32 * sx * sw, as the MoE GEMV and
// skinny entries do. A translation unit of its own: gemm.hip already takes 6-7 minutes to compile.
#define GEMM_KERNELS_ONLY
#include "gemm.hip"

namespace kern {
namespace {

constexpr int GQ_DEEP8 = 7, GQ_DEEP = 2;  // k_gemm AS = gen_gemm_kloop.py OPTS index + 1

template <DT C, DT W, int EPI>
void launch_gq(const GemmA& a, const EpiArgs& e, const GemmProb* dp, int np, int tiles, int group, bool as,
               hipStream_t st) {
  const int64_t ldxb = a.ldx * bits_of(C) / 8, ldwb = a.ldw * bits_of(W) / 8;
  if constexpr (C == W) {
    const int64_t kt = (int64_t)a.K * bits_of(C) / 8;  // K bytes; a K tile is RB of them
    if (as && kt % RB == 0 && kt / RB >= 4) {
      if (kt / RB >= 8)
        hipLaunchKernelGGL((k_gemm<C, W, 64, 128, 2, 4, EPI, false, false, true, false, false, GQ_DEEP8>), dim3(tiles),
                           dim3(256), 0, st, (const uint8_t*)nullptr, ldxb, (const uint8_t*)nullptr, ldwb,
                           (const uint8_t*)nullptr, a.ldsc, 0, a.N, a.K, e, group, QKVEpi{}, dp, np, ConvGeo{});
      else
        hipLaunchKernelGGL((k_gemm<C, W, 64, 128, 2, 4, EPI, false, false, true, false, false, GQ_DEEP>), dim3(tiles), dim3(256), 0,
                           st, (const uint8_t*)nullptr, ldxb, (const uint8_t*)nullptr, ldwb, (const uint8_t*)nullptr,
                           a.ldsc, 0, a.N, a.K, e, group, QKVEpi{}, dp, np, ConvGeo{});
      return;
    }
  }
  hipLaunchKernelGGL((k_gemm<C, W, 64, 128, 2, 4, EPI, false, false, true>), dim3(tiles), dim3(256), 0, st,
                     (const uint8_t*)nullptr, ldxb, (const uint8_t*)nullptr, ldwb, (const uint8_t*)nullptr, a.ldsc, 0, a.N,
                     a.K, e, group, QKVEpi{}, dp, np, ConvGeo{});
}

template <int EPI>
void dispatch_gq(const GemmA& a, const EpiArgs& e, const GemmProb* dp, int np, int tiles, int group, bool as,
                 hipStream_t st) {
#define CASE(c, w) \
  if (a.xt == DT::c && a.wt == DT::w) return launch_gq<DT::c, DT::w, EPI>(a, e, dp, np, tiles, group, as, st);
  CASE(I8, I8) CASE(I8, I4) CASE(FP8, FP8) CASE(FP8, I4) CASE(I4, I4)
#undef CASE
  fprintf(stderr, "gemm_grouped: unsupported quantised activation/weight types %d/%d\n", (int)a.xt, (int)a.wt);
  abort();
}

}  // namespace

void gemm_grouped_q(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o,
                    const GemmPlan& p, hipStream_t st) {
  // (the problems' tile offsets t0 were counted for one configuration: sched::grouped_cfg gives 0 for these types)
  if (p.cfg != 0) {
    fprintf(stderr, "gemm_grouped: quantised activations run 64 x 128 tiles (cfg 0), not cfg %d\n", p.cfg);
    abort();
  }
  if (swiglu) {
    EpiArgs e{nullptr, o.ldo, 0, (int)Glu::Silu, nullptr, nullptr, nullptr, nullptr, 0, a.N, nullptr, nullptr, 0};
    dispatch_gq<1>(a, e, dev, nprob, tiles, p.group, p.as, st);
  } else {
    EpiArgs e{nullptr, o.ldo, (int)o.mode, (int)o.act, nullptr, nullptr, nullptr, nullptr, 0, a.N, nullptr, nullptr, 0};
    dispatch_gq<0>(a, e, dev, nprob, tiles, p.group, p.as, st);
  }
}

}  // namespace kern
