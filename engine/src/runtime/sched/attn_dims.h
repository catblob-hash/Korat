
#pragma once
#include "arch/llm_dims.h"

namespace korat::sched {

void attn_dec_d_plan(kern::AttnDecD& a);
int attn_dec_d_splits(int items, int kv_heads, int max_len, int* ppw = nullptr);

void attn_pre_d_plan(kern::AttnPreD& a);

}
