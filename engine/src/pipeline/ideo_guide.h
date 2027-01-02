
// lies around it. px: RGBA8 [H][W], sides multiples of 16; invert: dark and light change places, middle grey stays; rgb: the grey picture the VAE reads [H][W][3] in -1 .. 1
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace korat {

inline std::vector<float> guide_counts(const uint8_t* px, int W, int H, bool invert, std::vector<float>& rgb) {
  const int h = H / 16, w = W / 16;
  std::vector<float> grey((size_t)W * H), conf(grey.size());
  rgb.resize(grey.size() * 3);
  for (size_t i = 0; i < grey.size(); i++) {
    float c = (px[i * 4] / 255.f + px[i * 4 + 1] / 255.f + px[i * 4 + 2] / 255.f) / 3.f;
    if (invert && !(fabsf(c - 0.5f) < 0.005f)) c = 1.f - c;     // (middle grey stays)
    grey[i] = c;
    conf[i] = std::min(1.f, fabsf(c - 0.5f) / 0.28f);
    for (int k = 0; k < 3; k++) rgb[i * 3 + k] = c * 2.f - 1.f;
  }
  // means over 15 x 15 with nothing outside the picture, twice
  auto blur = [&](const std::vector<float>& a) {
    std::vector<double> s((size_t)(W + 1) * (H + 1), 0.0);
    for (int y = 0; y < H; y++) {
      double row = 0;
      for (int x = 0; x < W; x++) row += a[(size_t)y * W + x], s[(size_t)(y + 1) * (W + 1) + x + 1] = s[(size_t)y * (W + 1) + x + 1] + row;
    }
    std::vector<float> o(a.size());
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        const int y0 = std::max(0, y - 7), y1 = std::min(H, y + 8), x0 = std::max(0, x - 7), x1 = std::min(W, x + 8);
        auto at = [&](int yy, int xx) { return s[(size_t)yy * (W + 1) + xx]; };
        o[(size_t)y * W + x] = (float)((at(y1, x1) - at(y0, x1) - at(y1, x0) + at(y0, x0)) / 225.0);
      }
    return o;
  };
  const std::vector<float> soft = blur(blur(conf));
  std::vector<float> out((size_t)h * w);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      double s = 0;
      for (int j = 0; j < 16; j++)
        for (int i = 0; i < 16; i++) {
          const size_t p = (size_t)(y * 16 + j) * W + x * 16 + i;
          s += std::max(conf[p] * 0.85f, soft[p]);
        }
      out[(size_t)y * w + x] = (float)(s / 256.0);
    }
  return out;
}

}  // namespace korat
