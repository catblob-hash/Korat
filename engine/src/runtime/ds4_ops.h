// Runtime layer, ops: entry points of the DeepSeek-V4.1 decode layer; as ops.h, each asks runtime/sched for its plan.
#pragma once
#include "arch/ds4_kernels.h"
#include "runtime/sched/ds4.h"

namespace korat::rt::ds4 {

// grouped M = 1 GEMV: the plan follows the group's shape (kern::ds4::gemv_group_shape checks the segments)
inline void gemv_group(kern::ds4::GGemv& g, hipStream_t st) {
  const kern::ds4::GemvShape s = kern::ds4::gemv_group_shape(g);
  kern::ds4::gemv_group(g, sched::ds4_gemv_plan(s.fmt, s.rows, s.kmax, s.pairs), st);
}

}  // namespace korat::rt::ds4
