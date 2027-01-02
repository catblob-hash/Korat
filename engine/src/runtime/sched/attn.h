

#pragma once
#include "arch/detr.h"
#include "arch/kernels.h"
#include "arch/llm_kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

int dit_attn_cfg(const kern::AttnArgs& a);

void attention_set_override(int cfg);

int dit_attn_ring(const kern::AttnArgs& a, int cfg);

int dit_attn_ring_produced(const kern::AttnArgs& a, int cfg);

int ring128_plan(int variant);

int enc_attn(const kern::AttnArgs& a);

bool narrow_frags();
kern::NarrowPlan narrow_plan(const kern::AttnNarrowArgs& a);

void attention_ring_set_override(int v);

kern::AttnPrePlan attn_pre_plan(const kern::AttnPreA& a);

bool attn_by_tiles(int heads, int kv_heads, int n, int len, int budget);

int attn_tile_heads(int heads, int kv_heads, int len);

bool qsa_block(int rows, bool one);

kern::AttnDecPlan attn_dec_plan(const kern::AttnDecA& a);

int attn_dec_splits_max(int items, int kv_heads, int max_len);

bool gdn_dec_fused(int M, int nv);

bool mid_ring(int D, int P);

kern::VaeFlashPlan vae_flash_plan(int D, int P);

bool vae_keys_frag(int D, bool copied);

}
