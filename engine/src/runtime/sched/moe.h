// Runtime layer, sched: plans of the MoE block (llm/moe.cpp): which kernel a routed expert's rows take and the grouped
// GEMM's tiles. Kinds as in common.h.
#pragma once
#include "arch/kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

// ---- grouped GEMM over the experts (kern::gemm_grouped): kind (a) ----
// tile configuration (numbered as kern::gemm_grouped_tiles; 0 = 64 x 128: the problems are small, MoE experts with a
// few dozen rows each); the tile counts that place the problems (t0) must use the same cfg as the launch. xt: the
// activation type (quantised activations have the 64 x 128 tiles only)
int grouped_cfg(kern::DT xt = kern::DT::BF16);
kern::GemmPlan grouped_plan(kern::DT xt = kern::DT::BF16);
// experiment knob (kforge graph KORAT_GROUPED_CFG): another cfg for every grouped GEMM
void gemm_grouped_set_cfg(int cfg);

// ---- path of an expert by its routed rows: kind (b) ----
// rows >= gemm_min: the grouped GEMM (gather / scatter); sk_min .. kern::kSkinnyMaxM: one skinny entry (weights read
// once) where the skinny kernel supports the expert; fewer: GEMV entries of up to 8 rows. KORAT_MOE_GEMM_MIN /
// KORAT_MOE_SK_MIN override.
struct MoePaths {
  int gemm_min = 0;
  int sk_min = 0;
};
MoePaths moe_paths(kern::DT wt, bool skinny, kern::DT xt = kern::DT::BF16);

}  // namespace korat::sched
