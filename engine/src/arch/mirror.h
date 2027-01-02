

#pragma once
#include "arch/kernels.h"

namespace kern {
struct MirrorArgs {
  const bf16_t* x = nullptr;
  bf16_t* y = nullptr;
  int H = 0, W = 0, Cp = 0, t = 0, b = 0, l = 0, r = 0;
};
void mirror_pad(const MirrorArgs& a, hipStream_t st);
namespace hip { void mirror_pad(const MirrorArgs& a, hipStream_t st); }
}
