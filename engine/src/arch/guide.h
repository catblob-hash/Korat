

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int kGuideBlock = 1024;
struct GuideRows {
  const float* lg = nullptr; int64_t ld = 0;
  int P = 0, n = 0;
  bool pairs = false;
  float s = 1.f;
  int a = 0, b = 0;
  float k = 0.f;
  float* out = nullptr; int64_t ldo = 0;

  float* stat = nullptr;
};
constexpr int guide_blocks(int n) { return (n + kGuideBlock - 1) / kGuideBlock; }
void guide_rows(const GuideRows& a, hipStream_t st);
namespace hip { void guide_rows(const GuideRows& a, hipStream_t st); }

}
