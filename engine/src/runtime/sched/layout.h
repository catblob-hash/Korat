

#pragma once
#include "arch/kernels.h"

namespace korat::sched {

enum class WeightUse {
  Other,
  Encoder,

  Llm,
  Expert,
  Dit,
  DitQkv,
  LlmNarrow,
};

kern::Layout weight_layout(WeightUse use, kern::DT wt, int64_t row_bytes, kern::DT xt);

bool dit_layouts_agree(kern::DT wt, kern::DT a, kern::DT b);

inline bool llm_w16_frag_rows(int N) { return N >= 8 && N % 8 == 0; }

kern::Layout act_layout(WeightUse use, kern::Layout wl, kern::DT wt, kern::DT xt, int64_t row_bytes, int rows);

bool long_pass();
struct LongPass {
  explicit LongPass(bool on);
  ~LongPass();
  LongPass(const LongPass&) = delete;
  LongPass& operator=(const LongPass&) = delete;
 private:
  bool was_;
};

bool quant_turn(const kern::QuantArgs& a);
void quant_plan(kern::QuantArgs& a);

}
