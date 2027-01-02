

#pragma once
#include "arch/kernels.h"
#include "arch/vision.h"

namespace kern {

struct ConvLdsBuild { int var, src, tm, tn, kw, np, waves; };
const ConvLdsBuild* conv_lds_build(int var);
int conv_lds_builds();

struct ConvLdsPlan { int var = 0, wm = 1, wn = 1, tx = 0, ty = 0; };

bool conv_lds_ok(const ConvParams& p, const ResizeArgs* r, const GConvArgs* d);
bool conv_lds_fits(const ConvParams& p, const ConvLdsPlan& pl);

void conv_lds(const ConvParams& p, const ResizeArgs* r, const GConvArgs* d, const ConvLdsPlan& pl, hipStream_t st);

}
