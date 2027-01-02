

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "arch/layout.h"

typedef uint16_t bf16_t;

namespace kern {

struct Window8Args {
  const bf16_t* qkv = nullptr; int64_t ld = 0;
  int T = 1, H = 0, W = 0, heads = 0;
  int sy = 0, sx = 0, edge = 0;
  const float* nw = nullptr; float eps = 1e-6f;
  const float *table = nullptr, *mask = nullptr;

  const float* rope = nullptr;
  void* o = nullptr; int64_t ldo = 0; Layout ol = Layout::Rows;
};
constexpr int64_t kWindow8Table = 4096;
constexpr int64_t window8_place(int q, int k) { return ((int64_t)(q / 16) * 4 + k / 16) * 256 + ((k % 16 / 8) * 16 + q % 16) * 8 + k % 8; }
void window8(const Window8Args& a, hipStream_t st);

struct DwGeluArgs {
  const bf16_t* x = nullptr;
  int T = 1, H = 0, W = 0, C = 0;
  const bf16_t* w = nullptr;
  const float* bias = nullptr;
  int pt = 1, Ho = 0;
  void* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows; int64_t row0 = 0;
};
void dw_gelu(const DwGeluArgs& a, hipStream_t st);

struct TimeMixArgs {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  const bf16_t* prev = nullptr;
  const float* w = nullptr; int taps = 2, first = -1;
  int T = 1, D = 0; int64_t P = 0;
  int behind = 0;
  void* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
};
void time_mix(const TimeMixArgs& a, hipStream_t st);

struct FilmLayArgs {
  const bf16_t *a = nullptr, *b = nullptr;
  const float* v = nullptr;
  float* y = nullptr;
  int T = 1, t0 = 0, D = 0; int64_t P = 0;
};
void film_lay(const FilmLayArgs& a, hipStream_t st);

struct FilmBlendArgs {
  const bf16_t *a = nullptr, *b = nullptr;
  bf16_t* pair = nullptr;
  float* y = nullptr;
  float w = 0.f;
  int D = 0; int64_t P = 0;
};
void film_blend(const FilmBlendArgs& a, hipStream_t st);

namespace hip {
decltype(kern::window8) window8;
decltype(kern::dw_gelu) dw_gelu;
decltype(kern::time_mix) time_mix;
decltype(kern::film_lay) film_lay;
decltype(kern::film_blend) film_blend;
}
}
