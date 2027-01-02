#pragma once
#include "arch/kernels.h"

namespace kern {

struct StoredRows {
  enum Kind { I8, I4, FP8, NVFP4, MXFP8 } kind = I8;
  const void* w = nullptr;
  const float* s = nullptr;
  const uint8_t* blocks = nullptr;
  int N = 0, K = 0, group = 0;
  bool plain = false;
  const float* cols = nullptr;
};
void decode_weight_rows(const StoredRows& a, bf16_t* y, hipStream_t st);

}
