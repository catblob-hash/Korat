// torch's CPU generator: torch.Generator(device="cpu").manual_seed(seed) and torch.randn(n, generator=g,
// dtype=torch.float32) for n >= 16, bit for bit as x86-64 torch builds draw it (CPU capability AVX2 or AVX512:
// normal_fill_AVX2): n uniforms of 24 bits from mt19937, Box-Muller over blocks of 16 with (u[j], u[j + 8]) pairs, the
// last 16 redrawn when n is not a multiple of 16, log / sin / cos by avx_mathfun's Cephes polynomials with the fused
// multiply-adds GCC makes of them (checked against torch 2.12 on a Zen 4: identical over 3 x 2^20 draws). The draws
// continue across calls like one generator object. (Builds without AVX2, e.g. ARM, use libm instead: the last bit
// can differ there.)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>

#include "core/common.h"

namespace korat {

class TorchCpuGen {
 public:
  explicit TorchCpuGen(uint64_t seed = 67280421310721ull) : mt_((uint32_t)(seed & 0xffffffffu)) {}
  void randn(float* d, size_t n) {
    if (n < 16) FAIL("TorchCpuGen::randn: %zu < 16 values (torch's scalar path is not implemented)", n);
    for (size_t i = 0; i < n; i++) d[i] = uniform();
    for (size_t i = 0; i + 16 <= n; i += 16) fill16(d + i);
    if (n % 16) {
      float* t = d + n - 16;
      for (int i = 0; i < 16; i++) t[i] = uniform();
      fill16(t);
    }
  }

  // torch.rand(n, generator=g, dtype=torch.float32)
  void rand(float* d, size_t n) {
    for (size_t i = 0; i < n; i++) d[i] = uniform();
  }

 private:
  static float fb(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  static uint32_t ub(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
  }
  float uniform() { return (float)((double)(mt_() & 0xffffffu) * (1.0 / 16777216.0)); }
  // avx_mathfun log256_ps
  static float log_ps(float x) {
#pragma clang fp contract(off)
    x = std::max(x, fb(0x00800000u));
    const int e0 = (int)(ub(x) >> 23);
    x = fb((ub(x) & ~0x7f800000u) | ub(0.5f));
    float e = (float)(e0 - 0x7f) + 1.f;
    const bool m = x < 0.707106781186547524f;
    const float tmp = m ? x : 0.f;
    x = x - 1.f;
    e = e - (m ? 1.f : 0.f);
    x = x + tmp;
    const float z = x * x;
    float y = 7.0376836292E-2f;
    y = std::fmaf(y, x, -1.1514610310E-1f);
    y = std::fmaf(y, x, 1.1676998740E-1f);
    y = std::fmaf(y, x, -1.2420140846E-1f);
    y = std::fmaf(y, x, 1.4249322787E-1f);
    y = std::fmaf(y, x, -1.6668057665E-1f);
    y = std::fmaf(y, x, 2.0000714765E-1f);
    y = std::fmaf(y, x, -2.4999993993E-1f);
    y = std::fmaf(y, x, 3.3333331174E-1f);
    y = y * x;
    y = std::fmaf(y, z, e * -2.12194440e-4f);
    y = std::fmaf(-z, 0.5f, y);
    x = x + y;
    return std::fmaf(e, 0.693359375f, x);
  }
  // avx_mathfun sincos256_ps (x >= 0 here)
  static void sincos_ps(float x, float* s, float* c) {
#pragma clang fp contract(off)
    uint32_t sign_sin = ub(x) & 0x80000000u;
    x = fb(ub(x) & 0x7fffffffu);
    const int j = ((int)(x * 1.27323954473516f) + 1) & ~1;
    const float y = (float)j;
    const uint32_t swap = (uint32_t)(j & 4) << 29, sign_cos = (uint32_t)(~(j - 2) & 4) << 29;
    const bool poly = (j & 2) == 0;
    x = std::fmaf(y, -0.78515625f, x);
    x = std::fmaf(y, -2.4187564849853515625e-4f, x);
    x = std::fmaf(y, -3.77489497744594108e-8f, x);
    sign_sin ^= swap;
    const float z = x * x;
    float yc = 2.443315711809948E-005f;
    yc = std::fmaf(yc, z, -1.388731625493765E-003f);
    yc = std::fmaf(yc, z, 4.166664568298827E-002f);
    yc = yc * z;
    yc = std::fmaf(yc, z, -(z * 0.5f));
    yc = yc + 1.f;
    float ys = -1.9515295891E-4f;
    ys = std::fmaf(ys, z, 8.3321608736E-3f);
    ys = std::fmaf(ys, z, -1.6666654611E-1f);
    ys = ys * z;
    ys = std::fmaf(ys, x, x);
    *s = fb(ub(poly ? ys : yc) ^ sign_sin);
    *c = fb(ub(poly ? yc : ys) ^ sign_cos);
  }
  static void fill16(float* d) {
#pragma clang fp contract(off)
    for (int j = 0; j < 8; j++) {
      const float u1 = 1.f - d[j], u2 = d[j + 8];
      const float radius = std::sqrt(-2.f * log_ps(u1));
      float s, c;
      sincos_ps((float)(2.0 * M_PI) * u2, &s, &c);
      d[j] = radius * c;
      d[j + 8] = radius * s;
    }
  }
  std::mt19937 mt_;
};

}  // namespace korat
