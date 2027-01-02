

#pragma once
#include "arch/kernels.h"

namespace kern {

void two_angles(const QKVArgs& a, hipStream_t st);
constexpr int two_angle_slot(int j) { return j % 8 < 4 ? j / 8 * 4 + j % 8 : 32 + j / 8 * 4 + j % 8 - 4; }

void glu_gelu_erf(const float* gu, int64_t ld, int M, int F, void* out, int64_t ldo, bool f16, hipStream_t st, bool halves = false);

}
