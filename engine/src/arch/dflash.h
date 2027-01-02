

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

struct DflashConvA {
  const bf16_t* x = nullptr;
  const float* dyn = nullptr; int64_t ldd = 0;
  const float* base = nullptr;
  int M = 0, H = 0, T = 0, G = 0, B = 0;
  bool add = false;
  void* y = nullptr;
};
constexpr int kDflashTaps = 4;
constexpr int kSegDflash = kSegLow + 16 + 13;
bool seg_x_dflash_conv(SegX& x, const DflashConvA& a);
uint32_t seg_dflash_kinds();

namespace hip {
void dflash_conv(const DflashConvA& a, hipStream_t st);
}

}
