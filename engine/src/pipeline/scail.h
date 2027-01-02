// What SCAIL-2's job (engine_scail.cpp) works out on the CPU: which frames a segment or a window has, the masks' planes, how the parts of a long video are
// joined. Nothing of the GPU: tools/scail_test.cpp checks it against torch.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace korat::scail {

struct Piece { int at, n; };  // frames [at, at + n) of the new video (at < 0: the first ones are the video's before it)

// Segments of `len` frames, each from the last `over` of the one before on. rest: what is left behind the whole ones too, 4 k + 1 frames of it (the makers leave it

inline std::vector<Piece> pieces(int frames, int len, int over, bool rest, bool lead = false) {
  const int first = lead ? -over : 0, all = frames - first;
  if (all <= len) return {{first, (all - 1) / 4 * 4 + 1}};
  std::vector<Piece> v;
  int at = 0;
  for (; at + len <= all; at += len - over) v.push_back({first + at, len});
  if (rest && all - at > over) v.push_back({first + at, std::max(over + 4, (all - at - 1) / 4 * 4 + 1)});
  while (v.back().at + v.back().n > frames) v.back().n -= 4;
  if (v.back().n <= over) v.pop_back();
  return v;
}

// Windows over a video's latent frames, all denoised together (ComfyUI's context windows, static_standard): `len` of them at a time, `over` shared by neighbours; the last one
// is moved back to be a whole one. A window that does not begin with the video has the frame before it in front as the first frame it reads (causal_window_fix),
// whose answer is not used: `drop`
struct Window { int at, n, drop; };
inline std::vector<Window> windows(int frames, int len, int over) {
  if (frames <= len) return {{0, frames, 0}};
  std::vector<Window> v;
  for (int at = 0;; at += len - over) {
    const bool last = at + len >= frames;
    if (last) at = frames - len;
    v.push_back(at ? Window{at - 1, len + 1, 1} : Window{0, len, 0});
    if (last) return v;
  }
}
// how much a window's frame i counts: rising from its edges to its middle ("pyramid", FreeNoise)
inline float weight(const Window& w, int i) {
  const int n = w.n - w.drop, k = i - w.drop;
  return k < 0 ? 0.f : (float)std::min(k + 1, n - k);
}
// FreeNoise (Qiu et al. 2023, arXiv 2310.15169): behind the first window every stretch of `len` - `over` frames has the noise of the frames one window before it, in another order.
// pick(n): a permutation of 0 .. n - 1
inline void free_noise(std::vector<float>& x, size_t frame, int frames, int len, int over, const std::function<std::vector<int>(int)>& pick) {
  for (int to = len; to < frames; to += len - over) {
    size_t k = to;
    for (int i : pick(std::min(len - over, frames - to))) memcpy(x.data() + k++ * frame, x.data() + (size_t)(to - len + i) * frame, frame * 4);
  }
}

// the driving frame that stands at frame i of the new video: before it (a video that is gone on from) the driving video runs backwards into it
inline int driven(int i, int frames) { return std::min(i < 0 ? -i : i, frames - 1); }

// colours -> seven planes of 0 / 1 (white, red, green, blue, yellow, magenta, cyan) as means over 8 x 8 pixels: [H / 8][W / 8][7]
inline void colour_planes(const float* rgb, int W, int H, float* out) {  // rgb: 0 .. 255
  const int w = W / 8, h = H / 8;
  std::fill_n(out, (size_t)w * h * 7, 0.f);
  for (int y = 0; y < h * 8; y++)
    for (int x = 0; x < w * 8; x++) {
      const float* p = rgb + ((size_t)y * W + x) * 3;
      const int k = (p[0] > 225.f) | (p[1] > 225.f) << 1 | (p[2] > 225.f) << 2;
      static constexpr int plane[8] = {-1, 1, 2, 4, 3, 5, 6, 0};
      if (plane[k] >= 0) out[((size_t)(y / 8) * w + x / 8) * 7 + plane[k]] += 1.f / 64;
    }
}
// frames' planes [F][h][w][7] -> four frames a latent frame, the first one four times: [T][h][w][28]
inline std::vector<float> stack_planes(const std::vector<float>& p, int F, int h, int w) {
  const int T = (F - 1) / 4 + 1;
  const size_t n = (size_t)h * w;
  std::vector<float> z((size_t)T * n * 28);
  for (int t = 0; t < T; t++)
    for (int k = 0; k < 4; k++) {
      const float* s = p.data() + (t ? (size_t)(4 * (t - 1) + 1 + k) * n * 7 : 0);
      for (size_t i = 0; i < n; i++) memcpy(z.data() + (t * n + i) * 28 + k * 7, s + i * 7, 7 * 4);
    }
  return z;
}
inline std::vector<float> half_size(const std::vector<uint8_t>& px, int W, int H) {  // torch's bilinear at a scale of 1/2: the mean of 2 x 2
  std::vector<float> o((size_t)(W / 2) * (H / 2) * 3);
  for (int y = 0; y < H / 2; y++)
    for (int x = 0; x < W / 2; x++)
      for (int c = 0; c < 3; c++) {
        const uint8_t *a = px.data() + ((size_t)2 * y * W + 2 * x) * 3 + c, *b = a + (size_t)W * 3;
        o[((size_t)y * (W / 2) + x) * 3 + c] = (a[0] + a[3] + b[0] + b[3]) / 4.f;
      }
  return o;
}
// latents [n][16] beside their four mask channels: [n][20]
inline std::vector<float> with_mask(const std::vector<float>& z, float mask) {
  const size_t n = z.size() / 16;
  std::vector<float> o(n * 20, mask);
  for (size_t i = 0; i < n; i++) memcpy(o.data() + i * 20, z.data() + i * 16, 16 * 4);
  return o;
}

// ---------------- the colours of a segment, to the ones of the segment before ----------------
enum class Join { None, Mean, Lab };

// sRGB in 0 .. 1 <-> CIE Lab under D65 (kornia's rgb_to_lab, lab_to_rgb)
inline std::array<float, 3> to_lab(const float* p) {
  const auto lin = [](float v) { return v > 0.04045f ? powf((v + 0.055f) / 1.055f, 2.4f) : v / 12.92f; };
  const float r = lin(p[0]), g = lin(p[1]), b = lin(p[2]);
  const auto f = [](float t) { return t > 0.008856f ? cbrtf(t) : 7.787f * t + 4.f / 29.f; };
  const float x = f((0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.95047f), y = f(0.212671f * r + 0.715160f * g + 0.072169f * b),
              z = f((0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.08883f);
  return {116.f * y - 16.f, 500.f * (x - y), 200.f * (y - z)};
}
inline void from_lab(const std::array<float, 3>& l, float* p) {
  const float fy = (l[0] + 16.f) / 116.f, fx = l[1] / 500.f + fy, fz = std::max(fy - l[2] / 200.f, 0.f);
  const auto g = [](float v) { return v > 0.2068966f ? v * v * v : (v - 4.f / 29.f) / 7.787f; };
  const float x = g(fx) * 0.95047f, y = g(fy), z = g(fz) * 1.08883f;
  const float c[3] = {3.2404813432005266f * x - 1.5371515162713185f * y - 0.4985363261688878f * z, -0.9692549499965682f * x + 1.8759900014898907f * y + 0.0415559265582928f * z,
                      0.0556466391351772f * x - 0.2040413383665112f * y + 1.0573110696453443f * z};
  for (int k = 0; k < 3; k++) {
    const float v = c[k] > 0.0031308f ? 1.055f * powf(std::max(c[k], 0.0031308f), 1.f / 2.4f) - 0.055f : 12.92f * c[k];
    p[k] = std::clamp(v, 0.f, 1.f);
  }
}

// Frames are [H][W][3] in -1 .. 1. `run(n, f)`: f(i) for every i < n, on several threads.
class Joiner {
 public:
  using Run = std::function<void(int, const std::function<void(int)>&)>;
  Joiner(Join how, size_t pixels, Run run) : how_(how), px_(pixels), run_(std::move(run)) {}
  // what the next segment is held against: the last frames of a video (n of them)
  void after(const float* frames, int n) {
    if (how_ == Join::None || n < 1) return;
    const size_t one = px_ * 3;
    if (how_ == Join::Lab) {
      ref_ = lab_stats(frames + (size_t)(n - 1) * one);
    } else {
      n_ = std::min(n, 5);
      means_.assign(n_, {});
      run_(n_, [&](int i) { means_[i] = mean(frames + (size_t)(n - n_ + i) * one); });
    }
    ready_ = true;
  }
  // a segment's new frames, all of them at once
  void match(float* frames, int n) {
    if (how_ == Join::None || !ready_ || n < 1) return;
    const size_t one = px_ * 3;
    if (how_ == Join::Lab) {  // each frame's mean and spread in Lab become those of the last frame before (ComfyUI's ColorTransfer "reinhard_lab", per_frame)
      run_(n, [&](int i) {
        float* f = frames + (size_t)i * one;
        const Stats s = lab_stats(f);
        for (size_t p = 0; p < px_; p++) {
          float v[3];
          for (int c = 0; c < 3; c++) v[c] = unit(f[p * 3 + c]);
          std::array<float, 3> l = to_lab(v);
          for (int c = 0; c < 3; c++) l[c] = (l[c] - s.mean[c]) * (ref_.dev[c] / s.dev[c]) + ref_.mean[c];
          from_lab(l, v);
          for (int c = 0; c < 3; c++) f[p * 3 + c] = v[c] * 2.f - 1.f;
        }
      });
      return;
    }
    // the step in the frames' mean colour across the seam is taken back, up to 0.02, and of what each frame then differs from the last one before up to 0.004
    // (ComfyUI-WanAnimatePlus, "auto_drift")
    const int k = std::min(n_, n);
    std::vector<std::array<float, 3>> m(n);
    run_(n, [&](int i) { m[i] = mean(frames + (size_t)i * one); });
    std::array<float, 3> off{};
    float most = 0.f;
    for (int c = 0; c < 3; c++) {
      float a = 0.f, b = 0.f;
      for (int i = 0; i < k; i++) a += m[i][c], b += means_[n_ - k + i][c];
      off[c] = (a - b) / (float)k;
      most = std::max(most, fabsf(off[c]));
    }
    for (int c = 0; c < 3; c++) off[c] = most > 0.0005f ? std::clamp(off[c], -0.02f, 0.02f) : 0.f;
    const std::array<float, 3> last = means_[n_ - 1];
    run_(n, [&](int i) {
      float* f = frames + (size_t)i * one;
      float d[3];
      for (int c = 0; c < 3; c++) d[c] = std::clamp(last[c] - (m[i][c] - off[c]), -0.004f, 0.004f) - off[c];
      for (size_t p = 0; p < px_; p++)
        for (int c = 0; c < 3; c++) f[p * 3 + c] = std::clamp(unit(f[p * 3 + c]) + d[c], 0.f, 1.f) * 2.f - 1.f;
    });
  }

 private:
  struct Stats { std::array<float, 3> mean{}, dev{}; };
  static float unit(float v) { return (std::clamp(v, -1.f, 1.f) + 1.f) / 2.f; }
  std::array<float, 3> mean(const float* f) const {
    double s[3] = {};
    for (size_t p = 0; p < px_; p++)
      for (int c = 0; c < 3; c++) s[c] += unit(f[p * 3 + c]);
    return {(float)(s[0] / (double)px_), (float)(s[1] / (double)px_), (float)(s[2] / (double)px_)};
  }
  Stats lab_stats(const float* f) const {
    double s[3] = {}, q[3] = {};
    for (size_t p = 0; p < px_; p++) {
      float v[3];
      for (int c = 0; c < 3; c++) v[c] = unit(f[p * 3 + c]);
      const std::array<float, 3> l = to_lab(v);
      for (int c = 0; c < 3; c++) s[c] += l[c], q[c] += (double)l[c] * l[c];
    }
    Stats r;
    for (int c = 0; c < 3; c++) {
      const double m = s[c] / (double)px_;
      r.mean[c] = (float)m;
      r.dev[c] = std::max((float)std::sqrt(std::max(q[c] / (double)px_ - m * m, 0.0)), 1e-6f);
    }
    return r;
  }

  Join how_;
  size_t px_;
  Run run_;
  bool ready_ = false;
  int n_ = 0;
  std::vector<std::array<float, 3>> means_;
  Stats ref_;
};

}  // namespace korat::scail
