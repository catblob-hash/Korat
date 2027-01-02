

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

typedef uint16_t bf16_t;

namespace kern {

struct VisPlan { int nx = 0, ny = 0, tile = 0; };

enum class Fn : int {
  Relu = 1,
  LeakyRelu = 2,
  HardSwish = 3,
  HardSigmoid = 4,
  Sigmoid = 5,
  Silu = 6,
  GeluErf = 7,
  Exp = 8,
  Expm1 = 9,
  Exp1p = 10,
  Softplus = 11,
  SignExpm1 = 12
};
struct FnArgs {
  const void* x = nullptr; int64_t ldx = 0;
  void* y = nullptr; int64_t ldy = 0;
  int64_t M = 0; int N = 0;
  Fn fn = Fn::Relu;
  float p = 0.f;
  bool x32 = false, y32 = false;
  VisPlan plan = {};
};
void fn_rows(const FnArgs& a, hipStream_t st);

enum class Resize : int {
  Bilinear = 0,
  BilinearAlign = 1,
  Nearest = 2
};
struct ResizeArgs {
  const bf16_t* x = nullptr;
  int n = 1, H = 0, W = 0, C = 0, Cp = 0;
  bf16_t* y = nullptr;
  int Ho = 0, Wo = 0;
  Resize mode = Resize::Bilinear;
  float sy = 0.f, sx = 0.f;

  VisPlan plan = {};
  int64_t ldy = 0;
};
void resize(const ResizeArgs& a, hipStream_t st);

struct D2SArgs {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int n = 1, H = 0, W = 0, C = 0, r = 2, crop = 0;
  bool shuffle = false;
  bf16_t* y = nullptr; int Cp = 0;
  VisPlan plan = {};
};
void depth_to_space(const D2SArgs& a, hipStream_t st);

struct PoolArgs {
  const bf16_t* x = nullptr;
  int n = 1, H = 0, W = 0, C = 0, Cp = 0;
  int kh = 2, kw = 2, stride = 2, pad_t = 0, pad_l = 0;
  bool avg = false, in_only = false;
  bf16_t* y = nullptr; int Ho = 0, Wo = 0;
  VisPlan plan = {};
};
void pool(const PoolArgs& a, hipStream_t st);

void pool_global(const bf16_t* x, int n, int64_t P, int C, int Cp, bf16_t* y, hipStream_t st);

void scale_channels(const bf16_t* x, int n, int64_t P, int Cp, const bf16_t* s, bf16_t* y, hipStream_t st);

struct GConvArgs {
  const bf16_t* x = nullptr;
  int n = 1, H = 0, W = 0, C = 0, Cp = 0;
  const bf16_t* w = nullptr;
  const float* bias = nullptr;
  int groups = 1, Cout = 0, Coutp = 0;
  int kh = 3, kw = 3, stride = 1, pad_t = 1, pad_l = 1, dil = 1;
  int fn = 0;
  float p = 0.f;
  bf16_t* y = nullptr; int Ho = 0, Wo = 0;
  VisPlan plan = {};
};
void conv_grouped(const GConvArgs& a, hipStream_t st);

struct SampleArgs {
  const bf16_t* x = nullptr;
  int n = 1, H = 0, W = 0, C = 0, Cp = 0;
  const float* grid = nullptr;
  int64_t N = 0;
  bool norm = false, align = false, border = false;
  bf16_t* y = nullptr;
  VisPlan plan = {};
};
void sample(const SampleArgs& a, hipStream_t st);

struct RoiArgs {
  const bf16_t* x = nullptr;
  int n = 1, H = 0, W = 0, C = 0, Cp = 0;
  const float* boxes = nullptr;
  const int* idx = nullptr;
  int R = 0, oh = 7, ow = 7;
  float scale = 1.f;
  int ratio = -1;
  bool aligned = false;
  bf16_t* y = nullptr;
  VisPlan plan = {};
};
void roi_align(const RoiArgs& a, hipStream_t st);

struct QKVArgs;
void qk_layernorm_rope(const QKVArgs& a, hipStream_t st);

}
