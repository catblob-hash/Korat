

#pragma once
#include "arch/kernels.h"

namespace kern {

struct LiteArgs {
  bf16_t* h = nullptr;
  int64_t ldh = 0;
  const uint32_t* w = nullptr;
  const bf16_t* g = nullptr;
  const bf16_t* c = nullptr;
  const bf16_t* p = nullptr;
  const uint32_t* cr = nullptr;
  int M = 0, n = 0, np = 0;
  float s = 1.f;
};
void lite_rows(const LiteArgs& a, hipStream_t st);
namespace hip {
void lite_rows(const LiteArgs& a, hipStream_t st);
}

}
