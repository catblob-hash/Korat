

#pragma once
#include "arch/kernels.h"

namespace kern {

struct WideNorm {
  const float* ss = nullptr; int ldss = 0;
  int M = 0, H = 0;
  int hd = 128;
  float eps = 1e-6f;
  bool q8 = false;
  void* x = nullptr;
  int64_t ldx = 0;
  bool tiles = false;
  int nt = 0;
  int nh = 0;

  int calls = 1, S = 0; int64_t item = 0;
};
inline bool wide_norm_ok(const WideNorm& a) {
  const int64_t k4G = int64_t(1) << 32, rows = ((int64_t)a.M + 63) / 64 * 64;
  if (a.H <= 0 || a.H % 4 || a.M < 0 || a.ldss < a.H || a.nh < 0 || (a.hd != 128 && (a.hd != 64 || a.tiles))) return false;
  if (rows * a.ldss * 4 >= k4G) return false;
  if (a.calls < 1 || a.calls >= 65536 || (a.calls > 1 && (!a.tiles || a.S < a.M || a.item < (int64_t)a.nt * a.H * ring128_tbt(a.q8)))) return false;
  if (a.tiles) return a.nt >= (a.M + ring128_bk(a.q8) - 1) / ring128_bk(a.q8) && (int64_t)a.nt * a.H * ring128_tbt(a.q8) < k4G;
  return a.q8 ? rows * a.H * 4 < k4G : a.ldx >= a.H * a.hd && rows * a.ldx * 2 < k4G;
}
void wide_norm(const WideNorm& a, hipStream_t st);
namespace hip { void wide_norm(const WideNorm& a, hipStream_t st); }

}
