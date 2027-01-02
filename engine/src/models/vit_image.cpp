#include "models/vit_image.h"
#include <algorithm>
#include <cmath>
#include "core/parallel.h"

namespace korat {

int round_even(double v) { return (int)std::nearbyint(v); }  // (the default rounding mode)

namespace {
// taps and weights of one axis as cv2 computes them: n of `out` samples of an axis of `in`
template <int N, class F>
void taps(int in, int out, std::vector<int>& at, std::vector<float>& c, F&& weights) {
  at.resize((size_t)out * N);
  c.resize((size_t)out * N);
  const double scale = (double)in / out;
  for (int i = 0; i < out; i++) {
    float f = (float)((i + 0.5) * scale - 0.5);
    int s = (int)floorf(f);
    f -= s;
    weights(f, &c[(size_t)i * N]);
    for (int k = 0; k < N; k++) at[(size_t)i * N + k] = std::clamp(s - N / 2 + 1 + k, 0, in - 1);  // (the outer samples repeat)
  }
}
void cubic_weights(float x, float* c) {
  const float A = -0.75f;
  c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
  c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
  c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
  c[3] = 1.f - c[0] - c[1] - c[2];
}
}  // namespace

std::vector<uint8_t> resize_pil(const uint8_t* rgb, int W, int H, int w, int h, Pil how, int C) {
  constexpr int kBits = 32 - 8 - 2;
  auto filter = [&](double x) {
    x = std::fabs(x);
    if (how == Pil::Bilinear) return x < 1.0 ? 1.0 - x : 0.0;
    constexpr double a = -0.5;
    return x < 1.0 ? ((a + 2.0) * x - (a + 3.0)) * x * x + 1 : x < 2.0 ? (((x - 5) * x + 8) * x - 4) * a : 0.0;
  };
  struct Axis { std::vector<int> at, n, k; int size; };
  auto axis = [&](int in, int out) {
    Axis a;
    const double scale = (double)in / out, f = std::max(scale, 1.0), support = (how == Pil::Bilinear ? 1.0 : 2.0) * f;
    a.size = (int)std::ceil(support) * 2 + 1;
    a.k.assign((size_t)out * a.size, 0);
    for (int i = 0; i < out; i++) {
      const double c = (i + 0.5) * scale;
      const int lo = std::max((int)(c - support + 0.5), 0), n = std::min((int)(c + support + 0.5), in) - lo;
      std::vector<double> w(n);
      double sum = 0;
      for (int x = 0; x < n; x++) sum += w[x] = filter((x + lo - c + 0.5) * (1.0 / f));
      for (int x = 0; x < n; x++) {
        const double v = (sum != 0.0 ? w[x] / sum : w[x]) * (1 << kBits);
        a.k[(size_t)i * a.size + x] = (int)(v < 0 ? v - 0.5 : v + 0.5);
      }
      a.at.push_back(lo);
      a.n.push_back(n);
    }
    return a;
  };
  auto u8 = [](int v) { return (uint8_t)std::clamp(v >> kBits, 0, 255); };
  std::vector<uint8_t> t;
  const uint8_t* s0 = rgb;
  if (w != W) {
    const Axis a = axis(W, w);
    std::vector<uint8_t> o((size_t)w * H * C);
    parallel_ranges(H, 64, [&](int64_t y0, int64_t y1) {
      for (int64_t y = y0; y < y1; y++)
        for (int x = 0; x < w; x++) {
          const uint8_t* p = s0 + ((size_t)y * W + a.at[x]) * C;
          const int *k = &a.k[(size_t)x * a.size], n = a.n[x];
          for (int c = 0; c < C; c++) {
            int s = 1 << (kBits - 1);
            for (int i = 0; i < n; i++) s += p[i * C + c] * k[i];
            o[((size_t)y * w + x) * C + c] = u8(s);
          }
        }
    });
    t = std::move(o);
    s0 = t.data();
  }
  if (h == H) return s0 == rgb ? std::vector<uint8_t>(rgb, rgb + (size_t)W * H * C) : t;
  const Axis a = axis(H, h);
  const size_t row = (size_t)w * C;
  std::vector<uint8_t> o(row * h);
  parallel_ranges(h, 32, [&](int64_t y0, int64_t y1) {
    std::vector<int> s(row);
    for (int64_t y = y0; y < y1; y++) {
      std::fill(s.begin(), s.end(), 1 << (kBits - 1));
      for (int i = 0; i < a.n[y]; i++) {
        const uint8_t* p = s0 + (a.at[y] + i) * row;
        const int k = a.k[(size_t)y * a.size + i];
        for (size_t x = 0; x < row; x++) s[x] += p[x] * k;
      }
      for (size_t x = 0; x < row; x++) o[y * row + x] = u8(s[x]);
    }
  });
  return o;
}

std::vector<float> resize_cubic(const uint8_t* rgb, int W, int H, int w, int h) {
  std::vector<float> o((size_t)w * h * 3);
  if (W == w && H == h) {
    for (size_t i = 0; i < o.size(); i++) o[i] = (float)(rgb[i] / 255.0);
    return o;
  }
  std::vector<int> ax, ay;
  std::vector<float> cx, cy;
  taps<4>(W, w, ax, cx, cubic_weights);
  taps<4>(H, h, ay, cy, cubic_weights);
  std::vector<double> mid((size_t)w * H * 3);
  for (int y = 0; y < H; y++) {
    const uint8_t* p = rgb + (size_t)y * W * 3;
    for (int x = 0; x < w; x++)
      for (int c = 0; c < 3; c++) {
        double v = 0;
        for (int k = 0; k < 4; k++) v += p[ax[4 * x + k] * 3 + c] / 255.0 * cx[4 * x + k];
        mid[((size_t)y * w + x) * 3 + c] = v;
      }
  }
  for (int y = 0; y < h; y++)
    for (int i = 0; i < w * 3; i++) {
      double v = 0;
      for (int k = 0; k < 4; k++) v += mid[(size_t)ay[4 * y + k] * w * 3 + i] * cy[4 * y + k];
      o[(size_t)y * w * 3 + i] = (float)v;
    }
  return o;
}

}  // namespace korat
