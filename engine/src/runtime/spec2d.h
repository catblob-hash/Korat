// The convolutions of a spectrogram decoder (arch/spec2d.h) with the plan of their shape.
#pragma once
#include "arch/spec2d.h"
#include "runtime/sched/spec2d.h"

namespace korat::rt {
inline void spec_conv(const kern::SpecConv& a, hipStream_t st) {
  kern::SpecConv c = a;
  sched::spec_conv_plan(c);
  kern::spec_conv(c, st);
}
}  // namespace korat::rt
