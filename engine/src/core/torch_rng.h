// torch.randn on the CPU: a generator with a seed, fp32, for sixteen values and more (ATen's normal_fill: a Mersenne twister's 24 low bits, Box-Muller on blocks of 16; the last block,
// where n is no multiple, drawn anew). Its vector build takes logarithm, sine and cosine from SLEEF: the last bit may differ
#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace korat {
inline std::vector<float> torch_randn(uint32_t seed, size_t n) {
  std::mt19937 g(seed);
  auto uniform = [&] { return (float)(g() & 0xffffffu) * 0x1p-24f; };
  auto block = [](float* d) {
    for (int j = 0; j < 8; j++) {
      const float r = std::sqrt(-2.f * std::log(1.f - d[j])), th = 2.f * (float)M_PI * d[j + 8];
      d[j] = r * std::cos(th);
      d[j + 8] = r * std::sin(th);
    }
  };
  std::vector<float> v(n < 16 ? 16 : n);
  for (float& x : v) x = uniform();
  for (size_t i = 0; i + 16 <= v.size(); i += 16) block(&v[i]);
  if (v.size() % 16) {
    float* d = &v[v.size() - 16];
    for (int j = 0; j < 16; j++) d[j] = uniform();
    block(d);
  }
  v.resize(n);
  return v;
}
}  // namespace korat
