
#pragma once
#include "arch/kernels.h"

namespace korat::sched {

const char* seg_plan_free_text();

bool seg_unit(kern::DT wt, int x_bits, int M, int N, int K, bool swiglu, bool kept);
}
