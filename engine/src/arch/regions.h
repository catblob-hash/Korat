

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "arch/layout.h"

typedef uint16_t bf16_t;

namespace kern {

struct RowsMixArgs {
  const bf16_t* x = nullptr; int64_t xr = 0, ldx = 0;
  const float* w = nullptr;
  int R = 0, M = 0, D = 0;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows; int64_t row0 = 0;
};
void rows_mix(const RowsMixArgs& a, hipStream_t st);

void ring_signs(uint8_t* tiles, int64_t hs, int heads, int n, bool q8, const uint16_t* flips, hipStream_t st);
constexpr int ring_signs_len(int n, bool q8) { return (n + (q8 ? 63 : 31)) / (q8 ? 64 : 32) * (q8 ? 64 : 32); }
namespace hip { decltype(kern::rows_mix) rows_mix; decltype(kern::ring_signs) ring_signs; }

}
