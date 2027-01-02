
#pragma once
#include "arch/kernels.h"

namespace kern {
void ksr_prep_rows(const float* src, int Wp, int top, int left, int tile, int rows, const int* yi, const float* yw, const int* xi, const float* xw, bf16_t* out, hipStream_t st);
void ksr_blend_rows(const bf16_t* o, int Cp, int tile, int rows, const float* wy, const float* wx, int oy, int ox, int OW, float* acc, float* wsum, hipStream_t st);
namespace hip {
decltype(kern::ksr_prep_rows) ksr_prep_rows;
decltype(kern::ksr_blend_rows) ksr_blend_rows;
}
}
