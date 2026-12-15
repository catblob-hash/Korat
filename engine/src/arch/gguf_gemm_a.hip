// GGUF GEMM kernels for the legacy 32-column blocks, FP4, ternary, 1/2-bit (gguf_gemm.inc).
#include "arch/gguf_gemm.inc"

namespace kern::gg {
bool gemm_part_a(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case Q4_0: launch_gm<Q4_0>(a, st); return true;
    case Q4_1: launch_gm<Q4_1>(a, st); return true;
    case Q5_0: launch_gm<Q5_0>(a, st); return true;
    case Q5_1: launch_gm<Q5_1>(a, st); return true;
    case Q8_0: launch_gm<Q8_0>(a, st); return true;
    case IQ4_NL: launch_gm<IQ4_NL>(a, st); return true;
    case MXFP4: launch_gm<MXFP4>(a, st); return true;
    case NVFP4: launch_gm<NVFP4>(a, st); return true;
    case Q1_0: launch_gm<Q1_0>(a, st); return true;
    case Q2_0: launch_gm<Q2_0>(a, st); return true;
    case TQ1_0: launch_gm<TQ1_0>(a, st); return true;
    case TQ2_0: launch_gm<TQ2_0>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
