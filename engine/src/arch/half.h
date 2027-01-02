
#pragma once
#include <hip/hip_runtime.h>
#include "arch/layout.h"

namespace kern {

struct HalfRows {
  const float* v = nullptr; int64_t ldv = 0;
  int M = 0, N = 0;
  void* out = nullptr; int64_t ldo = 0;
  bool add = false;
  Layout ol = Layout::Rows; int or0 = 0;
};
namespace hip { void half_rows(const HalfRows& a, hipStream_t st); }
}
