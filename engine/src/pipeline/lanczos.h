
// the rows first, then the columns, a byte after each.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "core/parallel.h"

namespace korat {

inline std::vector<uint8_t> lanczos_x2(const uint8_t* rgb, int W, int H) {
  struct Taps { int from = 0; std::vector<int> w; };
  auto taps = [](int n) {
    auto sinc = [](double v) { return v == 0.0 ? 1.0 : std::sin(v * M_PI) / (v * M_PI); };
    std::vector<Taps> t(2 * (size_t)n);
    for (int x = 0; x < 2 * n; x++) {
      const double c = (x + 0.5) * 0.5;
      const int a = std::max((int)(c - 3.0 + 0.5), 0), b = std::min((int)(c + 3.0 + 0.5), n);
      std::vector<double> k;
      double sum = 0;
      for (int i = a; i < b; i++) {
        const double d = i - c + 0.5;
        k.push_back(d >= -3.0 && d < 3.0 ? sinc(d) * sinc(d / 3.0) : 0.0);
        sum += k.back();
      }
      t[x].from = a;
      for (double w : k) {
        const double v = (sum != 0.0 ? w / sum : w) * (1 << 22);
        t[x].w.push_back((int)(w / (sum != 0.0 ? sum : 1.0) < 0 ? -0.5 + v : 0.5 + v));
      }
    }
    return t;
  };
  auto byte = [](int64_t v) { return (uint8_t)std::clamp<int64_t>(v >> 22, 0, 255); };
  const std::vector<Taps> tx = taps(W), ty = taps(H);
  std::vector<uint8_t> wide((size_t)H * 2 * W * 3), out((size_t)2 * H * 2 * W * 3);
  parallel_ranges(H, 16, [&](int64_t a, int64_t b) {
    for (int64_t y = a; y < b; y++)
      for (int x = 0; x < 2 * W; x++)
        for (int c = 0; c < 3; c++) {
          int64_t s = 1 << 21;
          for (size_t i = 0; i < tx[x].w.size(); i++) s += (int64_t)tx[x].w[i] * rgb[((size_t)y * W + tx[x].from + i) * 3 + c];
          wide[((size_t)y * 2 * W + x) * 3 + c] = byte(s);
        }
  });
  const size_t row = (size_t)2 * W * 3;
  parallel_ranges(2 * H, 16, [&](int64_t a, int64_t b) {
    for (int64_t y = a; y < b; y++)
      for (size_t x = 0; x < row; x++) {
        int64_t s = 1 << 21;
        for (size_t i = 0; i < ty[y].w.size(); i++) s += (int64_t)ty[y].w[i] * wide[(ty[y].from + i) * row + x];
        out[(size_t)y * row + x] = byte(s);
      }
  });
  return out;
}

}  // namespace korat
