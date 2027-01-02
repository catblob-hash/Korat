

#pragma once
#include <string>
#include "arch/kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

int grouped_cfg(kern::DT xt = kern::DT::BF16);

kern::GemmPlan grouped_plan(kern::DT xt = kern::DT::BF16, int64_t span = 0, int tiles = 0, bool glu = false, kern::DT wt = kern::DT::BF16);

std::string grouped_class(const kern::GemmA& a, int problems, bool glu);
kern::GemmPlan grouped_plan(const kern::GemmA& a, int problems, int64_t span, int tiles, bool glu);

void gemm_grouped_set_cfg(int cfg);

struct MoePaths {
  int gemm_min = 0;
  int sk_min = 0;
};
MoePaths moe_paths(kern::DT wt, bool skinny, kern::DT xt = kern::DT::BF16);

bool moe_gemv_seg(int M);

bool moe_g4_seg(int M);

bool moe_sk8_seg(int M);

bool moe_sk_pre_seg(int M);

bool hc_free(int M);

int hc_free_held();

bool moe_free(kern::DT wt, int gs);
bool moe_free_rows(int M, int gs);

struct MoeLayerPlan { bool on; int ring, rows1, lag, order, follow = -1; };
MoeLayerPlan moe_layer_plan(int M, int gs);
MoeLayerPlan moe_layer_blocks(int M);

}
