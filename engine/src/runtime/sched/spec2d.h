#pragma once
#include "arch/spec2d.h"

namespace korat::sched {
void spec_conv_plan(kern::SpecConv& a);

bool spec_wino(int W, int Cin, int Cout, int kh, int kw);
}
