

#pragma once
#include <functional>
#include <vector>
#include "arch/kernels.h"

namespace kern {

constexpr float kSnakePi = 0x1.45f306p-2f, kSnakeA = 0x1.921fb6p+1f, kSnakeB = -0x1.777a5cp-24f;
constexpr float kSnake[4] = {-0x1.555548p-3f, 0x1.110e6ap-7f, -0x1.9f5ff4p-13f, 0x1.5cf932p-19f};

struct SnakeRows {
  const float* x = nullptr; const float* x2 = nullptr;
  const float* ab = nullptr;
  void* raw = nullptr; void* y = nullptr;
  int M = 0, N = 0;
  int half = 0;
};
void snake_rows(const SnakeRows& a, hipStream_t st);

struct SpecConv {
  const uint16_t* in = nullptr; int H = 0, W = 0, Cin = 0, ldc = 0;
  const void* wf = nullptr;
  int Cout = 0, kh = 1, kw = 1, pad_t = 0, pad_l = 0;
  const float* bias = nullptr;
  const uint16_t* resid = nullptr;
  const float* snake = nullptr;
  int sy = 1, sx = 1, oy = 0, ox = 0;
  uint16_t* raw = nullptr; uint16_t* y = nullptr;

  int var = 0, shape = 0, group = 0;

  const uint16_t* wt = nullptr;
};
void spec_conv(const SpecConv& a, hipStream_t st);
bool spec_conv_asm_ok(const SpecConv& a);
bool spec_wino_ok(const SpecConv& a);

std::vector<uint16_t> spec_wino_pack(int Cout, int kh, int kw, int Cin, const std::function<float(int o, int y, int x, int i)>& w);

struct SpecFold {
  const uint16_t* p = nullptr;
  uint16_t* y = nullptr;
  float b0 = 0.f, b1 = 0.f;
  int H = 0, W = 0;
};
void spec_fold(const SpecFold& a, hipStream_t st);

struct SpecBuild { int var, tm, tn, b, sx, ws, waves; };
const SpecBuild* spec_build(int var);

constexpr int kSpecN = 4096;
struct SpecIfft {
  const uint16_t* l = nullptr; const uint16_t* r = nullptr; int ldc = 16;
  const float* tw = nullptr;
  const float* win = nullptr;
  float* y = nullptr;
  int T = 0;
};
void spec_ifft(const SpecIfft& a, hipStream_t st);

struct OverlapAdd {
  const float* y = nullptr; const float* inv = nullptr;
  float* out = nullptr;
  int T = 0, hop = 480, N = 0;
};
void overlap_add(const OverlapAdd& a, hipStream_t st);

namespace hip {
void snake_rows(const SnakeRows& a, hipStream_t st);
void spec_conv(const SpecConv& a, hipStream_t st);
void spec_ifft(const SpecIfft& a, hipStream_t st);
void spec_fold(const SpecFold& a, hipStream_t st);
void overlap_add(const OverlapAdd& a, hipStream_t st);
}

}
