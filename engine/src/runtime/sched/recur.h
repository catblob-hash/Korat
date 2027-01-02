

#pragma once
#include "arch/chonk.h"
#include "arch/kernels.h"
#include "arch/style1d.h"

namespace korat::sched {

void recur_plan(kern::DeltaArgs& a);

void recur_plan(kern::GdpA& a, int M);

void recur_plan(kern::Lstm1d& a);

}
