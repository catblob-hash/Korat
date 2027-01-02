

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "arch/layout.h"

typedef uint16_t bf16_t;

namespace kern {

struct MapHeadsArgs {
  struct Unit {
    const bf16_t *x, *x2;
    const bf16_t *w, *w2;
    const float* b;
    const bf16_t* pos;
    const float* when;
    bf16_t* y;
    uint32_t col, M, turn, pad;
  };
  const Unit* unit = nullptr;
  int n = 0;
  kern::Layout wl = kern::Layout::Rows, yl = kern::Layout::Rows;
  int64_t ld = 0;
  const float* cs = nullptr;
  int H = 0, W = 0;
};
constexpr int kMapUnits = 24;
void map_heads(const MapHeadsArgs& a, hipStream_t st);

struct MaskBankArgs {
  const float* x = nullptr;
  int n = 0, S = 0, T = 0, N = 0;
  int apart = 0;
  float scale = 2.f, bias = -1.f;
  int pad = 0;
  bf16_t* y = nullptr;
  int map[16];
  float cap[16], flag[16];
};
void mask_bank(const MaskBankArgs& a, hipStream_t st);

}
