

#pragma once
#include "arch/kernels.h"

namespace kern {

inline bool vae_down_ok(int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs) {
  return fs == 2 && H % 2 == 0 && W % 2 == 0 && Cin % 8 == 0 && Cin >= 16 && Cinp == Cin && Coutp == Cout && ((ft == 1 && Cout == Cin) || (ft == 2 && Cout == 2 * Cin));
}
void vae_down_add(const bf16_t* x, int H, int W, int Cin, int ft, bf16_t* y, hipStream_t st);
}
