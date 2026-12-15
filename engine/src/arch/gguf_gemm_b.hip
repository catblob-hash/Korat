// GGUF GEMM kernels for the K-quants and IQ4_XS (gguf_gemm.inc).
#include "arch/gguf_gemm.inc"

namespace kern::gg {
bool gemm_part_b(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case Q2_K: launch_gm<Q2_K>(a, st); return true;
    case Q3_K: launch_gm<Q3_K>(a, st); return true;
    case Q4_K: launch_gm<Q4_K>(a, st); return true;
    case Q5_K: launch_gm<Q5_K>(a, st); return true;
    case Q6_K: launch_gm<Q6_K>(a, st); return true;
    case IQ4_XS: launch_gm<IQ4_XS>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
