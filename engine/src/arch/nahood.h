

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int NA_WIN = 31;
constexpr int na_up8(int n) { return (n + 7) / 8 * 8; }
constexpr int64_t na_rows(int gh, int gw) { return (int64_t)na_up8(gh) * na_up8(gw); }
constexpr int64_t na_row(int y, int x, int gw) {
  return ((int64_t)(y >> 3) * (na_up8(gw) >> 3) + (x >> 3)) * 64 + ((y >> 2) & 1) * 32 + ((x >> 2) & 1) * 16 + (y & 3) * 4 + (x & 3);
}

struct NaArgs {
  const void* q = nullptr;
  const float* sq = nullptr;
  int64_t ldq = 0;
  const void* tiles = nullptr;
  int64_t hs = 0;
  int gh = 0, gw = 0, H = 0;
  float scale = 0.f;
  bool q8 = false;
  bf16_t* o = nullptr;
  int64_t ldo = 0;
  Layout ol = Layout::Rows;
  bool free = false;

  const void* k = nullptr;
  const float* sk = nullptr;
  const bf16_t* vt = nullptr;
  int64_t vds = 0;
};
void na_attention(const NaArgs& a, hipStream_t st);
namespace hip {
void na_attention(const NaArgs& a, hipStream_t st);
}

}
