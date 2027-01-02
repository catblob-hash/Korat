

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

struct DrawP {
  float it = 1.f;
  int top_k = 0;
  float tail = 0.f;
  float least = 0.f;
  float rep = 1.f, irep = 1.f;
  int extra = -1;
  int pad = 0;
};
static_assert(sizeof(DrawP) == 32);

struct DrawArgs {
  const float* logits = nullptr; int64_t ldl = 0;
  int n = 0, V = 0;
  const DrawP* p = nullptr;
  const float* u = nullptr; int64_t ldu = 0;
  uint32_t* seen = nullptr; int64_t lds = 0;
  int* out = nullptr; int64_t ldo = 0;
};
constexpr int kDrawMaxV = 4096;
bool draw_ok(const DrawArgs& a);
void draw_rows(const DrawArgs& a, hipStream_t st);

struct SumRows {
  const bf16_t* t = nullptr;
  const int* off = nullptr;
  const int* codes = nullptr; int64_t ldc = 0;
  int books = 0;
  const float* add = nullptr; const int* addi = nullptr;
  float* y = nullptr; int64_t ldy = 0;
  int n = 0, H = 0;
  float scale = 1.f;
};
constexpr int kSumMaxBooks = 64;
bool sum_rows_ok(const SumRows& a);
void sum_rows(const SumRows& a, hipStream_t st);

bool seg_x_draw(SegX& x, const DrawArgs& a);
bool seg_x_sum_rows(SegX& x, const SumRows& a);

namespace hip {
void draw_rows(const DrawArgs& a, hipStream_t st);
void sum_rows(const SumRows& a, hipStream_t st);
}

}
