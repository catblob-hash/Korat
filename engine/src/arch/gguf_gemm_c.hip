// GGUF GEMM kernels for the grid (IQ1-IQ3) types (gguf_gemm.inc).
#include "arch/gguf_gemm.inc"

namespace kern::gg {
bool gemm_part_c(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case IQ2_XXS: launch_gm<IQ2_XXS>(a, st); return true;
    case IQ2_XS: launch_gm<IQ2_XS>(a, st); return true;
    case IQ2_S: launch_gm<IQ2_S>(a, st); return true;
    case IQ3_XXS: launch_gm<IQ3_XXS>(a, st); return true;
    case IQ3_S: launch_gm<IQ3_S>(a, st); return true;
    case IQ1_S: launch_gm<IQ1_S>(a, st); return true;
    case IQ1_M: launch_gm<IQ1_M>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
