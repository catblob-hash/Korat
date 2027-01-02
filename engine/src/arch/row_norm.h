

#pragma once
#include "arch/kernels.h"

namespace kern {

struct RowNorm {
  bf16_t* x = nullptr; int64_t ldx = 0;
  int M = 0, K = 0;
  float eps = 1e-6f;
  const bf16_t* y = nullptr; int64_t ldy = 0; const bf16_t* gate = nullptr;
  const bf16_t* mod = nullptr;
  int G = 0;
  bf16_t* out = nullptr; int64_t ldo = 0;
  int8_t* q = nullptr; float* s = nullptr;
  int nw = 0;
};
bool row_norm_ok(int K);
void row_norm(const RowNorm& a, hipStream_t st);

const char* row_norm_kernel(const RowNorm& a);

}
