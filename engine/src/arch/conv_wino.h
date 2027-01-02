

#pragma once
#include <cstdint>
#include "arch/kernels.h"

namespace kern {

struct WinoBuild { int var, tm, tn, waves, pro, one; };
const WinoBuild* wino_build(int var);
int wino_builds();

bool conv_wino_ok(const ConvParams& p);

bool wino_shape_ok(const ConvParams& p, const WinoBuild& b, int wm, int wn);
void conv_wino(const ConvParams& p, int var, int wm, int wn, hipStream_t st);

int wino_tiles(const ConvParams& p, int var, int wm, int wn);

void group_norm_join(const float* sums, int nt, int64_t P, int C, int G, const float* w, const float* b, float eps, float* sc, hipStream_t st);

constexpr int64_t wino_pitch(int Cin) { return (int64_t)Cin * 36; }

}
