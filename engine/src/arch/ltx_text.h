

#pragma once
#include "arch/kernels.h"

namespace kern {

struct LtxFeat {
  const float* x = nullptr;
  int n = 0, D = 0, L = 0, l = 0;
  bool by_row = true;
  float* stat = nullptr;
  bf16_t* y = nullptr;
};
void ltx_feat(const LtxFeat& a, hipStream_t st);

struct LtxTurn {
  const float* x = nullptr; int64_t ldx = 0;
  int M = 0, H = 0, hd = 128;
  const float* w = nullptr;
  const float* freq = nullptr;
  float span = 4096.f, eps = 1e-6f;
  bf16_t* y = nullptr; int64_t ldy = 0;
};
void ltx_turn(const LtxTurn& a, hipStream_t st);

}
