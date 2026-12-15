// Runtime layer, ops: the entry points the models call for the linears, convolutions and DiT / vision attention. Each
// asks runtime/sched for the plan of its shape and runs the arch layer's kernel with it (arch launchers take their plans
// explicitly and choose nothing). Same arguments as the arch entry points minus the plan. LLM blocks: llm_ops.h;
// DeepSeek-V4.1 decode: ds4_ops.h.
#pragma once
#include "arch/kernels.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn.h"
#include "runtime/sched/gemm.h"
#include <cstring>

namespace korat::rt {

// ---- linears ----
inline void gemm(const kern::GemmA& a, const kern::GemmOut& o, hipStream_t st) {
  kern::gemm(a, o, sched::gemm_tile(a, o), st);
}
inline void gemm_glu(const kern::GemmA& a, void* out, int64_t ldo, bool out_f16, kern::Glu kind, hipStream_t st) {
  kern::gemm_glu(a, out, ldo, out_f16, kind, sched::glu_tile(a, kind), st);
}
// W rows grouped as [16 gate | 16 up] per 16 features; out[m, f] = silu(gate) * up
inline void gemm_swiglu(const kern::GemmA& a, void* out, int64_t ldo, bool out_f16, hipStream_t st) {
  gemm_glu(a, out, ldo, out_f16, kern::Glu::Silu, st);
}
inline void gemm_qkv(const kern::GemmA& a, const float* bias, const kern::QKVEpi& e, hipStream_t st) {
  kern::gemm_qkv(a, bias, e, sched::qkv_tile(), st);
}
// typed shorthands. W8A8: per-row activation scale sx[M], per-output-channel weight scale sw[N]
inline void gemm_i8(const int8_t* X, int64_t ldx, const float* sx, const int8_t* W, int64_t ldw, const float* sw, int M,
                    int N, int K, const kern::GemmOut& o, hipStream_t st) {
  gemm({X, ldx, kern::DT::I8, sx, W, ldw, kern::DT::I8, sw, M, N, K}, o, st);
}
inline void gemm_i8_swiglu(const int8_t* X, int64_t ldx, const float* sx, const int8_t* W, int64_t ldw, const float* sw,
                           int M, int N, int K, bf16_t* out, int64_t ldo, hipStream_t st) {
  gemm_swiglu({X, ldx, kern::DT::I8, sx, W, ldw, kern::DT::I8, sw, M, N, K}, out, ldo, false, st);
}
inline void gemm_bf16(const bf16_t* X, int64_t ldx, const bf16_t* W, int64_t ldw, int M, int N, int K,
                      const kern::GemmOut& o, hipStream_t st) {
  gemm({X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::BF16, nullptr, M, N, K}, o, st);
}
// W8A16: bf16 activations (already Hadamard-rotated for convrot weights) x int8 weights, scale sw[N]
inline void gemm_w8a16(const bf16_t* X, int64_t ldx, const int8_t* W, int64_t ldw, const float* sw, int M, int N, int K,
                       const kern::GemmOut& o, hipStream_t st) {
  gemm({X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::I8, sw, M, N, K}, o, st);
}
inline void gemm_w8a16_swiglu(const bf16_t* X, int64_t ldx, const int8_t* W, int64_t ldw, const float* sw, int M, int N,
                              int K, bf16_t* out, int64_t ldo, hipStream_t st) {
  gemm_swiglu({X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::I8, sw, M, N, K}, out, ldo, false, st);
}

// ---- convolution ----
inline void conv_gemm(const kern::ConvParams& p, hipStream_t st) { kern::conv_gemm(p, sched::conv_tile(p), st); }
inline void conv2d(const kern::ConvParams& p, hipStream_t st) {
  if (sched::conv_ref()) kern::conv2d_ref(p, st);
  else conv_gemm(p, st);
}

// ---- DiT / vision attention ----
inline void attention(const kern::AttnArgs& a, hipStream_t st) {
  const int cfg = sched::dit_attn_cfg(a), ring = sched::dit_attn_ring(a, cfg);
  if (ring >= 0) {  // the hand-allocated ring kernel: K / V^T through a tiled scratch copy (same bits as cfg's kernel)
    DBuf tiles(kern::attention_ring_scratch(a));
    kern::attention_ring(a, tiles.get(), ring, st);
    return;
  }
  kern::attention(a, cfg, st);
}
// Head dim 256 with the K blocks of the ring's tiled copy written by the producer (kern::QKNormArgs::k_tiles; Ideogram):
// the ring variant for a, or -1: then the producer writes K plainly and the model calls attention(). Decide before the
// producer runs.
inline int attention_ring_ktiled(const kern::AttnArgs& a) {
  return a.d == 256 ? sched::dit_attn_ring(a, sched::dit_attn_cfg(a)) : -1;
}
// ... and with that plan: the V^T blocks into `tiles` (kern::attention_ring_scratch(a) bytes, K already there), then
// the ring kernel (same bits as attention(a))
inline void attention_ktiled(const kern::AttnArgs& a, void* tiles, int ring, hipStream_t st) {
  kern::attention_ring_tile(a, tiles, false, true, st);
  kern::attention_ring(a, tiles, ring, st, false);
}

// ---- VAE mid-block attention ----
// KORAT_VAE_FLASH=1: one flash kernel (kern::vae_flash_attn, scores kept on chip) in place of GEMM + softmax + GEMM.
// Opt-in, off by default: it rounds differently (unnormalised bf16 P, one division at the end). Layout and queries per
// workgroup: sched::vae_flash_plan
inline bool vae_flash(int D) {
  static const bool on = [] { const char* e = getenv("KORAT_VAE_FLASH"); return e && *e && strcmp(e, "0"); }();
  return on && kern::vae_flash_ok(D);
}
inline void vae_flash_attn(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt, int64_t ldv, int P, int D,
                           float scale, bf16_t* o, int64_t ldo, hipStream_t st) {
  kern::vae_flash_attn(q, k, ldqk, vt, ldv, P, D, scale, o, ldo, sched::vae_flash_plan(D, P), st);
}

}  // namespace korat::rt
