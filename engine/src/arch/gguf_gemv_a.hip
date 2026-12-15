// GGUF GEMV kernels for the legacy 32-column blocks, FP4, ternary, 1/2-bit (gguf_gemv.inc).
#include "arch/gguf_gemv.inc"

namespace kern::gg {
bool gemv_part_a(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case Q4_0: launch_gv<Q4_0>(a, st); return true;
    case Q4_1: launch_gv<Q4_1>(a, st); return true;
    case Q5_0: launch_gv<Q5_0>(a, st); return true;
    case Q5_1: launch_gv<Q5_1>(a, st); return true;
    case Q8_0: launch_gv<Q8_0>(a, st); return true;
    case IQ4_NL: launch_gv<IQ4_NL>(a, st); return true;
    case MXFP4: launch_gv<MXFP4>(a, st); return true;
    case NVFP4: launch_gv<NVFP4>(a, st); return true;
    case Q1_0: launch_gv<Q1_0>(a, st); return true;
    case Q2_0: launch_gv<Q2_0>(a, st); return true;
    case TQ1_0: launch_gv<TQ1_0>(a, st); return true;
    case TQ2_0: launch_gv<TQ2_0>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
