#include "llm/pictures.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/parallel.h"
#include "models/vit_image.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {
// the taps of one axis (ATen UpSampleKernel.cpp: _compute_index_ranges_weights and the 16-bit weights)
struct Axis {
  std::vector<int> at, n;
  std::vector<int16_t> k;
  int size = 0, bits = 0;
  Axis(int in, int out, bool lanczos) {
    const double scale = (double)in / out, f = std::max(scale, 1.0), support = (lanczos ? 3.0 : 2.0) * f, ss = 1.0 / f;
    auto sinc = [](double v) { return v == 0.0 ? 1.0 : std::sin(v * M_PI) / (v * M_PI); };
    size = (int)std::ceil(support) * 2 + 1;
    std::vector<double> w((size_t)out * size, 0.0);
    double top = 0;
    for (int i = 0; i < out; i++) {
      const double c = scale * (i + 0.5);
      const int lo = std::max((int)(int64_t)(c - support + 0.5), 0), m = std::min((int)(int64_t)(c + support + 0.5), in) - lo;
      double sum = 0;
      double* p = &w[(size_t)i * size];
      for (int j = 0; j < m; j++) {
        const double x = std::fabs((j + lo - c + 0.5) * ss), a = -0.5;
        sum += p[j] = lanczos ? (x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0) : x < 1.0 ? ((a + 2.0) * x - (a + 3.0)) * x * x + 1 : x < 2.0 ? (((x - 5) * x + 8) * x - 4) * a : 0.0;
      }
      for (int j = 0; j < m; j++) {
        if (sum != 0.0) p[j] /= sum;
        top = std::max(top, p[j]);
      }
      at.push_back(lo);
      n.push_back(m);
    }
    for (; bits < 22; bits++)
      if ((int)(0.5 + top * (1 << (bits + 1))) >= 1 << 15) break;
    k.resize(w.size());
    for (size_t i = 0; i < w.size(); i++) k[i] = (int16_t)(w[i] < 0 ? (int)(-0.5 + w[i] * (1 << bits)) : (int)(0.5 + w[i] * (1 << bits)));
  }
};
}  // namespace

std::vector<uint8_t> resize_torch(const uint8_t* rgb, int W, int H, int w, int h, bool lanczos) {
  std::vector<uint8_t> t;
  const uint8_t* in = rgb;
  if (w != W) {
    const Axis a(W, w, lanczos);
    t.resize((size_t)w * H * 3);
    parallel_for((H + 31) / 32, 8, [&](int b) {
      for (int y = b * 32; y < std::min(H, b * 32 + 32); y++) {
        const uint8_t* row = in + (size_t)y * W * 3;
        uint8_t* o = &t[(size_t)y * w * 3];
        for (int x = 0; x < w; x++, o += 3) {
          const int16_t* k = &a.k[(size_t)x * a.size];
          const uint8_t* p = row + (size_t)a.at[x] * 3;
          int s[3] = {1 << (a.bits - 1), 1 << (a.bits - 1), 1 << (a.bits - 1)};
          for (int i = 0; i < a.n[x]; i++, p += 3) s[0] += p[0] * k[i], s[1] += p[1] * k[i], s[2] += p[2] * k[i];
          for (int c = 0; c < 3; c++) o[c] = (uint8_t)std::clamp(s[c] >> a.bits, 0, 255);
        }
      }
    });
    in = t.data();
  }
  if (h == H) return w != W ? t : std::vector<uint8_t>(rgb, rgb + (size_t)W * H * 3);
  const Axis a(H, h, lanczos);
  const size_t row = (size_t)w * 3;
  std::vector<uint8_t> o(row * h);
  parallel_for((h + 15) / 16, 8, [&](int b) {
    std::vector<int> s(row);
    for (int y = b * 16; y < std::min(h, b * 16 + 16); y++) {
      std::fill(s.begin(), s.end(), 1 << (a.bits - 1));
      for (int i = 0; i < a.n[y]; i++) {
        const uint8_t* p = in + (size_t)(a.at[y] + i) * row;
        const int k = a.k[(size_t)y * a.size + i];
        for (size_t x = 0; x < row; x++) s[x] += p[x] * k;
      }
      for (size_t x = 0; x < row; x++) o[(size_t)y * row + x] = (uint8_t)std::clamp(s[x] >> a.bits, 0, 255);
    }
  });
  return o;
}

// ---------------- a model's rules ----------------
static json read_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) return json::object();
  json j = json::parse(f, nullptr, false);
  return j.is_object() ? j : json::object();
}

// cv2.resize(fp32, INTER_CUBIC): four taps of a = -0.75 at half pixels however much it shrinks, the edge repeated, columns before rows
static std::vector<float> resize_cv(const uint8_t* p, int H, int W, int h, int w) {
  auto taps = [](int n, int to, std::vector<int>* at, std::vector<float>* k) {
    const double scale = (double)n / to;
    for (int i = 0; i < to; i++) {
      float x = (float)((i + 0.5) * scale - 0.5);
      const int s = (int)std::floor(x);
      x -= (float)s;
      const float A = -0.75f;
      float c[4];
      c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
      c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
      c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
      c[3] = 1.f - c[0] - c[1] - c[2];
      for (int j = 0; j < 4; j++) at->push_back(std::clamp(s - 1 + j, 0, n - 1)), k->push_back(c[j]);
    }
  };
  std::vector<int> ax, ay;
  std::vector<float> kx, ky, t((size_t)H * w * 3), o((size_t)h * w * 3);
  taps(W, w, &ax, &kx);
  taps(H, h, &ay, &ky);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < w; x++)
      for (int c = 0; c < 3; c++) {
        const uint8_t* a = p + (size_t)y * W * 3 + c;
        const float* k = &kx[(size_t)x * 4];
        const int* i = &ax[(size_t)x * 4];
        t[((size_t)y * w + x) * 3 + c] = a[i[0] * 3] * k[0] + a[i[1] * 3] * k[1] + a[i[2] * 3] * k[2] + a[i[3] * 3] * k[3];
      }
  for (int y = 0; y < h; y++) {
    const float* k = &ky[(size_t)y * 4];
    const float* r[4];
    for (int j = 0; j < 4; j++) r[j] = &t[(size_t)ay[(size_t)y * 4 + j] * w * 3];
    float* d = &o[(size_t)y * w * 3];
    for (int n = 0; n < w * 3; n++) d[n] = r[0][n] * k[0] + r[1][n] * k[1] + r[2][n] * k[2] + r[3][n] * k[3];
  }
  return o;
}

PictureRules picture_rules(const std::string& dir, const TowerConfig& c) {
  PictureRules r;
  r.kind = c.kind;
  r.patch = c.patch;
  r.merge = c.merge;
  r.steps = c.steps;
  if (c.kind == TowerConfig::More) {
    const float m[3] = {0.48145466f, 0.4578275f, 0.40821073f}, s[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    std::copy(m, m + 3, r.mean);
    std::copy(s, s + 3, r.std);
    r.least = 3136;
    r.most = 11289600;
    r.cv = c.more.family == "Pixtral (Mistral)";
    r.fit = c.more.merge == TowerMore::Adapter ? PictureRules::Cells : PictureRules::Longest;
    if (r.fit == PictureRules::Cells) {  // (MuseGlimmerImageProcessor, MuseGlimmerVideoProcessor; a time step's rows: the first version's 144, 1.5's 256)
      std::fill_n(r.mean, 3, 0.5f);
      std::fill_n(r.std, 3, 0.5f);
      r.pool = c.more.pool;
      r.vcells = c.more.pos == TowerMore::Upright ? 256 : 144;
    }
  }
  const json all = read_json(dir + "/processor_config.json");
  auto part = [&](const char* in, const char* file) { return all.contains(in) && all[in].is_object() ? all[in] : read_json(dir + "/" + file); };
  const json p = part("image_processor", "preprocessor_config.json"), v = part("video_processor", "video_preprocessor_config.json");
  auto num = [](const json& j, const char* k, auto def) { return j.contains(k) && j[k].is_number() ? j[k].get<decltype(def)>() : def; };
  auto size = [&](const json& j, int64_t* lo, int64_t* hi) {
    if (j.contains("size") && j["size"].is_object()) *lo = num(j["size"], "shortest_edge", *lo), *hi = num(j["size"], "longest_edge", *hi);
    *lo = num(j, "min_pixels", *lo);
    *hi = num(j, "max_pixels", *hi);
  };
  size(p, &r.least, &r.most);
  size(v, &r.vleast, &r.vmost);
  for (int i = 0; i < 3; i++)
    for (auto [k, to] : {std::pair<const char*, float*>{"image_mean", r.mean}, {"image_std", r.std}})
      if (p.contains(k) && p[k].is_array() && p[k].size() == 3) to[i] = p[k][i].get<float>();
  if (p.contains("size") && p["size"].is_object()) r.longest = num(p["size"], "longest_edge", r.longest);
  r.cells = std::max(1, num(p, "max_image_tokens", r.cells));
  r.vcells = std::max(1, num(v, "max_video_frame_tokens", r.vcells));
  return r;
}

// ---------------- sizes ----------------
namespace {
struct Size { int h, w; };

// multiples of `f` with between least and most pixels, over t frames
Size smart(int64_t t, int H, int W, int f, int64_t least, int64_t most, bool grow) {
  if (grow && (H < f || W < f)) {
    const double s = std::max((double)f / H, (double)f / W);
    H = (int)(H * s);
    W = (int)(W * s);
  }
  if ((double)std::max(H, W) / std::min(H, W) > 200) FAIL("a picture of %d x %d: one side more than 200 times the other", W, H);
  int h = round_even((double)H / f) * f, w = round_even((double)W / f) * f;
  if (t * h * w > most) {
    const double b = std::sqrt((double)(t * H * W) / (double)most);
    h = std::max(f, (int)std::floor(H / b / f) * f);
    w = std::max(f, (int)std::floor(W / b / f) * f);
  } else if (t * h * w < least) {
    const double b = std::sqrt((double)least / (double)(t * H * W));
    h = (int)std::ceil(H * b / f) * f;
    w = (int)std::ceil(W * b / f) * f;
  }
  return {h, w};
}

// Muse Glimmer's smart_resize: the grid of blocks of f pixels nearest in shape, of at most `most`. A square picture's two grids are equally near, and the official code takes the one its
// Python set of the up to four candidates lists first: a table of eight places by the tuple's hash (Objects/tupleobject.c, setobject.c), the same on every machine
Size cells(int H, int W, int f, int64_t most) {
  double a = (double)H / f, b = (double)W / f;
  const double ratio = b / a;
  if (a * b > (double)most) a = std::pow((double)most / ratio, 0.5), b = a * ratio;
  Size table[8] = {};
  bool taken[8] = {};
  for (int y : {(int)std::floor(a), (int)std::ceil(a)})
    for (int x : {(int)std::floor(b), (int)std::ceil(b)}) {
      uint64_t h = 2870177450012600261ull;
      for (uint64_t v : {(uint64_t)y, (uint64_t)x}) h += v * 14029467366897019727ull, h = (h << 31 | h >> 33) * 11400714785074694791ull;
      h += 2 ^ (2870177450012600261ull ^ 3527539ull);
      size_t i = h & 7;
      while (taken[i] && (table[i].h != y || table[i].w != x)) h >>= 5, i = (i * 5 + 1 + h) & 7;
      taken[i] = true;
      table[i] = {y, x};
    }
  Size s{0, 0};
  double least = INFINITY;
  for (int i = 0; i < 8; i++) {
    const Size& t = table[i];
    if (!taken[i] || t.h < 1 || t.w < 1 || (int64_t)t.h * t.w > most) continue;
    const double e = std::fabs((double)t.h / t.w - (double)H / W);
    if (e < least) least = e, s = t;
  }
  if (!s.h) s = {std::max(1, round_even(a)), std::max(1, round_even(b))};
  return {s.h * f, s.w * f};
}

std::vector<Cut> cut(const PictureRules& r, const PictureWish& q, const uint8_t* rgb, int n, int H, int W, bool video, int only) {
  if (n < 1 || H < 1 || W < 1) FAIL("a picture of %d x %d", W, H);
  const int P = r.patch;
  // the picture as h x w pixels of 8 bits; into a tile: [frames][h][w][3] as the model wants the values
  auto scaled = [&](int f, Size s) {
    const uint8_t* p = rgb + (size_t)f * H * W * 3;
    return s.h == H && s.w == W ? std::vector<uint8_t>(p, p + (size_t)H * W * 3) : resize_torch(p, W, H, s.w, s.h, r.fit == PictureRules::Cells);
  };
  float m[3], d[3];
  for (int c = 0; c < 3; c++) m[c] = r.mean[c] * 255.f, d[c] = r.std[c] * 255.f;
  float lut[3][256];
  for (int c = 0; c < 3; c++)
    for (int v = 0; v < 256; v++) lut[c][v] = ((float)v - m[c]) / d[c];
  auto put = [&](Tile& t, const uint8_t* p, int stride, Size s) {  // one frame more
    if (!rgb) return;
    const size_t at = t.px.size();
    t.px.resize(at + (size_t)s.h * s.w * 3);
    for (int y = 0; y < s.h; y++) {
      const uint8_t* a = p + (size_t)y * stride * 3;
      float* o = &t.px[at + (size_t)y * s.w * 3];
      for (int x = 0; x < s.w; x++, a += 3, o += 3) o[0] = lut[0][a[0]], o[1] = lut[1][a[1]], o[2] = lut[2][a[2]];
    }
  };
  std::vector<Cut> out;
  if (r.fit == PictureRules::Longest && video) FAIL("videos of this model are not wired: its frames one by one as pictures");
  Size s;
  int step = 1;
  if (r.fit == PictureRules::Cells) {
    const int f = P * r.merge * (video ? r.pool : 1);
    const int64_t most = video ? r.vcells : r.cells;
    s = cells(H, W, f, q.most ? std::clamp<int64_t>(q.most / f / f, 1, most) : most);
    step = video ? r.steps : 1;
  } else if (r.fit == PictureRules::Longest) {
    const int f = P * r.merge;
    const double k = std::max((double)H / r.longest, (double)W / r.longest);
    int h = H, w = W;
    if (k > 1 && r.cv) h = (int)std::nearbyint(H / k), w = (int)std::nearbyint(W / k);
    else if (k > 1) h = (int)std::floor(H / k), w = (int)std::floor(W / k);
    s = {(std::max(h, 1) - 1) / f * f + f, (std::max(w, 1) - 1) / f * f + f};
  } else {
    const int64_t lo = q.least ? q.least : video ? r.vleast : r.least, hi = q.most ? q.most : video ? r.vmost : r.most;
    const int f = P * r.merge;
    if (video) {
      if (n < r.steps) FAIL("a video of %d frames: at least %d", n, r.steps);
      step = r.steps;
      s = smart((n + step - 1) / step * step, H, W, f, lo, hi, true);
    } else {
      s = smart(1, H, W, f, lo, hi, false);
    }
  }
  for (int f = only < 0 ? 0 : only * step; f < n; f += only < 0 ? step : n) {
    Cut c;
    Tile t;
    t.h = s.h / P; t.w = s.w / P; t.frames = step;
    if (rgb && r.cv) {
      t.px = resize_cv(rgb + (size_t)f * H * W * 3, H, W, s.h, s.w);
      for (size_t i = 0; i < t.px.size(); i++) t.px[i] = (t.px[i] / 255.f - r.mean[i % 3]) / r.std[i % 3];
    }
    for (int k = 0; rgb && !r.cv && k < step; k++) put(t, scaled(std::min(f + k, n - 1), s).data(), s.w, s);  // (the last frame fills up a step)
    c.tiles.push_back(std::move(t));
    out.push_back(std::move(c));
  }
  return out;
}
}  // namespace

std::vector<Cut> cut_pictures(const PictureRules& r, const PictureWish& w, const uint8_t* rgb, int n, int H, int W, bool video, int only) { return cut(r, w, rgb, n, H, W, video, only); }
std::vector<Cut> cut_sizes(const PictureRules& r, const PictureWish& w, int n, int H, int W, bool video) { return cut(r, w, nullptr, n, H, W, video, -1); }

}  // namespace korat::llm
