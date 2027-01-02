
#pragma once
#include "arch/kernels.h"
#include "arch/llm_dims.h"

namespace kern {

struct SongTiles {
  KvPages kv; int slot = 0, n = 0;
  uint8_t* t = nullptr; int64_t hs = 0;
};
void song_tiles(const SongTiles& a, hipStream_t st);

struct SongRows {
  KvPages kv; int slot = 0, n = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  bf16_t* vt = nullptr; int64_t vt_hs = 0, vt_ds = 0;
};
void song_rows(const SongRows& a, hipStream_t st);

struct SongGuide {
  const float* lg = nullptr; int64_t ld = 0;
  int P = 0, n = 0, a = 0, b = 0;
  float style = 1.f, words = 1.f;
  float* out = nullptr; int64_t ldo = 0;
};
void song_guide(const SongGuide& a, hipStream_t st);

struct SongGn { const float* x = nullptr; int C = 0, T = 0; const float* w = nullptr; const float* b = nullptr; float eps = 1e-5f; float* s = nullptr; float* y = nullptr; };
void song_gn(const SongGn& a, hipStream_t st);

constexpr double song_exp(double x) {
#pragma clang fp contract(off)
  if (!(x > -700.)) return 0.;
  const int k = (int)(x * 1.4426950408889634 - .5);
  const double r = (x - k * 0x1.62e42feep-1) - k * 1.9082149292705877e-10;
  double y = 1. / 6227020800.;
  for (double c : {1. / 479001600., 1. / 39916800., 1. / 3628800., 1. / 362880., 1. / 40320., 1. / 5040., 1. / 720., 1. / 120., 1. / 24., 1. / 6., .5, 1., 1.}) {
    const double t = y * r;
    y = t + c;
  }
  return y * __builtin_bit_cast(double, (long long)(k + 1023) << 52);
}

struct DrawBestRow {
  double u = 0.;
  float heat = 1.f, top_p = 1.f;
  int top_k = 1, keep = 1;
  int a = 0, b = 0, more = -1;
  int first = 0;
  int window = 0, at = 0;
  int pad[2] = {0, 0};
};
static_assert(sizeof(DrawBestRow) == 56);
constexpr int kDrawBestMost = 1024;
struct DrawBest {
  const float* val = nullptr; const int* idx = nullptr; int n = 0, K = 0;
  const DrawBestRow* row = nullptr;
  const float* fall = nullptr;
  int* seen = nullptr; int size = 0;
  int* out = nullptr; int ways = 1;
  int* sure = nullptr;
};
void draw_best(const DrawBest& a, hipStream_t st);

struct ScaledDotRows { const float* w = nullptr; const float* b = nullptr; const float* x = nullptr; float much = 1.f; int n = 0, h = 0, k = 0; float* y = nullptr; };
void scaled_dot_rows(const ScaledDotRows& a, hipStream_t st);

void weave(const float* x, int C, int T, float* y, hipStream_t st);

namespace hip {
void song_gn(const SongGn& a, hipStream_t st);
void song_tiles(const SongTiles& a, hipStream_t st);
void song_guide(const SongGuide& a, hipStream_t st);
}

}
