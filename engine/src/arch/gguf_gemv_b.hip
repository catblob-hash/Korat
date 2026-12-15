// GGUF GEMV kernels for the K-quants and IQ4_XS (gguf_gemv.inc).
#include "arch/gguf_gemv.inc"

namespace kern::gg {
bool gemv_part_b(const GmArgs& a, hipStream_t st) {
  switch (a.type) {
    case Q2_K: launch_gv<Q2_K>(a, st); return true;
    case Q3_K: launch_gv<Q3_K>(a, st); return true;
    case Q4_K: launch_gv<Q4_K>(a, st); return true;
    case Q5_K: launch_gv<Q5_K>(a, st); return true;
    case Q6_K: launch_gv<Q6_K>(a, st); return true;
    case IQ4_XS: launch_gv<IQ4_XS>(a, st); return true;
  }
  return false;
}
}  // namespace kern::gg
