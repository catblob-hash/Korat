// Fused mx4v2 decode + GEMV (arch layer): the GEMV mode of the mx4v2 decoder kernel (runtime/datapath/codec/mx4v2), which
// multiplies the decoded FP4 weights with the activations without writing the expert out. Operator fusion belongs to
// the arch layer; the kernel template it instantiates stays with the codec. Not used by the engine (decode_raw +
// the FP4 GEMV of arch/ds4.hip is faster for it); the codec's test (mx4v2_test) verifies it.
#include "runtime/datapath/codec/mx4v2/mx4v2_dec.inc"

hipError_t mx4v2_gemv(const Mx4v2GemvJob* jobs, int n, int part, int M, const Mx4v2Models& m, hipStream_t st,
                      uint32_t flags) {
  if (M < 1 || M > 8 || (part != MX4V2_W13 && part != MX4V2_W2)) return hipErrorInvalidValue;
  const int nt = M == 1 ? 1 : M == 2 ? 2 : M <= 4 ? 4 : 8;
#define MX4V2_G(NT)                                                                                       \
  if (nt == NT)                                                                                           \
    return part == MX4V2_W13 ? launch<MODE_GEMV, NT, P_W13>(jobs, n, flags, m, st)                        \
                             : launch<MODE_GEMV, NT, P_W2>(jobs, n, flags, m, st);
  MX4V2_G(1)
  MX4V2_G(2)
  MX4V2_G(4)
  MX4V2_G(8)
#undef MX4V2_G
  return hipErrorInvalidValue;
}
