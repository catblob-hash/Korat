// GGUF GEMV kernels for the lattice (IQ1 / IQ2 / IQ3) types (gguf_gemv.inc).
#include "arch/gguf_gemv.inc"

namespace kern::gg {
bool gemv_part_c(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case IQ2_XXS: launch_gv<IQ2_XXS>(a, st); return true;
    case IQ2_XS: launch_gv<IQ2_XS>(a, st); return true;
    case IQ2_S: launch_gv<IQ2_S>(a, st); return true;
    case IQ3_XXS: launch_gv<IQ3_XXS>(a, st); return true;
    case IQ3_S: launch_gv<IQ3_S>(a, st); return true;
    case IQ1_S: launch_gv<IQ1_S>(a, st); return true;
    case IQ1_M: launch_gv<IQ1_M>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
