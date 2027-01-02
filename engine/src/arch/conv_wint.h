

#pragma once
#include <cstdint>
#include "arch/kernels.h"

namespace kern {

struct ConvPair {
  ConvParams a{};
  const uint16_t* w = nullptr;
  const bf16_t* next = nullptr;
  bf16_t* out1 = nullptr;
  const bf16_t* resid1 = nullptr;
  bf16_t* raw1 = nullptr;
};
struct WintBuild { int var, tm, tn, waves; };
const WintBuild* wint_build(int var);
int wint_builds();
bool conv_wint_ok(const ConvPair& p);
bool wint_shape_ok(const ConvPair& p, const WintBuild& b, int wm, int wn);
void conv_wint(const ConvPair& p, int var, int wm, int wn, hipStream_t st);

constexpr int64_t wint_pitch(int Cin) { return (int64_t)Cin * 48; }

}
