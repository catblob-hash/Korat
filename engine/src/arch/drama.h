

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

struct DrawF {
  enum How : uint32_t { kWhole = 1, kStrict = 2 };
  float it = 1.f;
  int top_k = 0;
  float rest = 0.f;
  float eps = 0.f;
  uint32_t how = 0;
  int legal = 0;
  uint32_t extra = 0;
  int pad = 0;
};
static_assert(sizeof(DrawF) == 32);

struct DrawFrameA {
  const float* logits = nullptr; int64_t ldl = 0;
  int n = 0, V = 0;
  const DrawF* p = nullptr;

  const DrawF* again = nullptr; const int* window = nullptr; bool any = false;
  const float* u = nullptr; int64_t ldu = 0;
  int* out = nullptr; int64_t ldo = 0;
  int* code = nullptr;
  const int* follow = nullptr;
};
constexpr int kWindow = 16;
bool draw_frame_ok(const DrawFrameA& a);
void draw_frame(const DrawFrameA& a, hipStream_t st);

struct JoinA {
  const bf16_t* t = nullptr; const int* off = nullptr; const int* codes = nullptr; int64_t ldc = 0; int books = 0;
  const float* en = nullptr;
  const float* x = nullptr; int64_t ldx = 0; const float* xn = nullptr; const float* hn = nullptr;
  float eps = 0.f;
  int M = 0, H = 0;
  bf16_t* y = nullptr; int64_t ldy = 0;
};
constexpr int kJoinBooks = 16;
bool join_ok(const JoinA& a);
void join_rows(const JoinA& a, hipStream_t st);

bool seg_x_draw_frame(SegX& x, const DrawFrameA& a);
bool seg_x_join(SegX& x, const JoinA& a);

namespace hip {
void draw_frame(const DrawFrameA& a, hipStream_t st);
void join_rows(const JoinA& a, hipStream_t st);
}

}
