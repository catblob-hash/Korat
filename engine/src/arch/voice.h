
#pragma once
#include "arch/asr_step.h"
#include "arch/kernels.h"

namespace kern {

struct ChanStep {
  const float* x = nullptr; float* y = nullptr;
  const float* k = nullptr;
  int C = 0, L = 0, N = 0, in_off = 0, dil = 1;
  int taps = 1, B = 1;
};
constexpr int kChan = 16;
void chan_step(const ChanStep& a, hipStream_t st);

struct FlowStep {
  const float* v = nullptr; int64_t ldv = 0;
  const float* b = nullptr;
  float* x = nullptr;
  bf16_t* y = nullptr; int64_t ldy = 0;
  int n = 0, P = 0, D = 0;
  float dt = 0.f, g = 1.f;
};
bool flow_step_ok(const FlowStep& a);
void flow_step(const FlowStep& a, hipStream_t st);
bool seg_x_flow_step(SegX& x, const FlowStep& a);

namespace hip {
void chan_step(const ChanStep& a, hipStream_t st);
void flow_step(const FlowStep& a, hipStream_t st);
}

}
