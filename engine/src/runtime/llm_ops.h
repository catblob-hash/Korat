// Runtime layer, ops: entry points of the LLM blocks (paged attention, Gated DeltaNet decode, the MoE grouped GEMM,
// grid-stride helpers); as ops.h, each asks runtime/sched for its plan and launches the arch kernel with it.
#pragma once
#include "arch/llm_kernels.h"
#include "arch/mla.h"
#include "runtime/ops.h"
#include "runtime/sched/attn.h"
#include "runtime/sched/moe.h"

namespace korat::rt {

// ---- attention over the paged KV cache ----
inline void attn_prefill(const kern::AttnPreA& a, hipStream_t st) { kern::attn_prefill(a, sched::attn_pre_plan(a), st); }
inline void attn_decode(const kern::AttnDecA& a, hipStream_t st) { kern::attn_decode(a, sched::attn_dec_plan(a), st); }
// scratch bytes of attn_decode for up to `items` rows (kv_heads: the model's; 0 = assume 1, the largest)
inline size_t attn_decode_scratch(int items, int heads, int max_len, int kv_heads = 0) {
  return kern::attn_decode_scratch(items, heads, sched::attn_dec_splits_max(items, kv_heads, max_len));
}

// ---- Gated DeltaNet decode step ----
inline void gdn_decode(const kern::GdnDecA& a, hipStream_t st) {
  kern::gdn_decode(a, a.sync && sched::gdn_dec_fused(a.M, a.nv), st);
}

// ---- MoE grouped GEMM: the tile count of a problem and the launch use the same plan (xt: activation type) ----
inline int gemm_grouped_tiles(int M, int N, kern::DT xt = kern::DT::BF16) {
  return kern::gemm_grouped_tiles(M, N, sched::grouped_cfg(xt));
}
// span: sched::grouped_plan's
inline void gemm_grouped(const kern::GemmA& a, const kern::GemmProb* dev, int nprob, int tiles, bool swiglu,
                         const kern::GemmOut& o, hipStream_t st, int64_t span = 0) {
  kern::gemm_grouped(a, dev, nprob, tiles, swiglu, o, sched::grouped_plan(a, nprob, span, tiles, swiglu), st);
}

// ---- grid-stride helpers ----
inline void bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y, hipStream_t st) {
  kern::bf16_rows_to_f32(x, M, N, rep, y, sched::fill_workgroups(false), st);
}
inline void dequant_rows_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out, hipStream_t st) {
  if (!kern::dequant_g4(q, s, N, K, gs, out, sched::fill_workgroups(true), st)) kern::dequant_rows_g4(q, s, N, K, gs, out, sched::fill_workgroups(true), st);
}
// ... as fragments where the asm takes the shape (kern::dequant_g4_frag_ok)
inline void dequant_g4_frag(const uint8_t* q, const float* s, int N, int K, bf16_t* out, hipStream_t st) {
  kern::dequant_g4_frag(q, s, N, K, out, sched::fill_workgroups(true), st);
}

}  // namespace korat::rt
