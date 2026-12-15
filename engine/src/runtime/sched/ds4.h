// Runtime layer, sched: plans of the DeepSeek-V4.1 one-token decode layer (arch/ds4_dec.hip). Kind (a) (common.h).
#pragma once
#include "arch/ds4_kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

// grouped M = 1 GEMV (kern::ds4::gemv_group): rows per wave, 16-byte chunks per lane in flight, non-temporal weight
// loads. Every choice gives the same bits (each row's per-lane fp32 chains and wave sum do not depend on them).
// fmt = kern::ds4::WF (0 FP8 block-scaled, 1 MXFP4, 2 bf16); rows of the whole launch, K the longest row; pairs:
// SwiGLU / RoPE outputs need an even row count per wave
kern::ds4::GemvPlan ds4_gemv_plan(int fmt, int64_t rows, int K, bool pairs);

}  // namespace korat::sched
