// Runtime layer, sched: plans of the attention blocks - DiT / vision attention (arch/attention.hip), LLM prefill and
// decode attention over the paged KV cache (arch/llm_attn.hip, arch/llm.hip), the Gated DeltaNet decode step
// (arch/llm.hip). Kinds as in common.h.
#pragma once
#include "arch/kernels.h"
#include "arch/llm_kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

// ---- DiT / vision attention (kern::attention): kind (b) ----
// waves x key-tile configuration (numbered as kern::attention): more than 64 query rows take 8 waves (int8 Q / K:
// 64-key tiles), else 4 waves x 32 keys. By shape only, the same on every GPU.
int dit_attn_cfg(const kern::AttnArgs& a);
// testing override (test_kernels, kforge graph sweeps): -1 = the plan's
void attention_set_override(int cfg);
// the hand-allocated ring kernel (kern::attention_ring) in place of cfg's kernel, or -1: where it is bit-identical to
// cfg (head dim 128 bf16 Q.K: cfg 0 / 1; int8: cfg 2; head dim 256: any cfg), kern::attention_ring_ok, and its per-call
// tiled copy pays off (head dim 128: queries x heads per kv head, copy size; head dim 256: always; attn.cpp). Returns the
// ring variant. KORAT_DIT_RING=<variant> forces one where it is bit-identical, =-1 never.
int dit_attn_ring(const kern::AttnArgs& a, int cfg);
// testing override: -2 = the plan's, -1 = never, >= 0 that variant where it applies
void attention_ring_set_override(int v);

// ---- LLM prefill attention (kern::attn_prefill): kind (a) ----
// the ring kernel, or (A/B: KORAT_ATTN_PRE=3 / 1, KORAT_ATTN_PRE_OLD) pre3 / v1; AttnPreA::kernel overrides (tests).
// Workgroup shapes and pre3's phase shift order the work without changing a bit.
kern::AttnPrePlan attn_pre_plan(const kern::AttnPreA& a);

// ---- LLM decode attention (kern::attn_decode): kind (b) ----
// the WMMA kernel over whole cache pages where it applies (KORAT_ATTN_DEC_OLD: never), split into about 96 waves per
// launch (KORAT_ATTN_DEC_WAVES); else the per-key kernel in splits of 64 keys (at most 64)
kern::AttnDecPlan attn_dec_plan(const kern::AttnDecA& a);
// the most splits any plan of the shape takes (scratch sizing; kv_heads 0: assume 1, the most)
int attn_dec_splits_max(int items, int kv_heads, int max_len);

// ---- Gated DeltaNet decode (kern::gdn_decode): kind (a) ----
// kern::gdn_decode's path (0 prep + per-head update, 1 / 2 / 3 the fused one-launch step at 32 / 64 / 128 columns a
// block); same bits on every path. KORAT_GDN_DEC=0..3 forces it.
int gdn_dec_path(int M, int nv);

// ---- VAE mid-block attention, flash (kern::vae_flash_attn, opt-in KORAT_VAE_FLASH=1) ----
// sq (kind (b), by shape): the shared-Q layout, on every shape. nqb (kind (a)): 16-query blocks per workgroup, 8 unless
// the grid's last round would leave WGPs idle (attn.cpp). KORAT_VAE_FLASH_SQ=0 (the first layout, its own nqb) and
// KORAT_VAE_FLASH_NQB=4 / 8 force.
kern::VaeFlashPlan vae_flash_plan(int D, int P);

}  // namespace korat::sched
