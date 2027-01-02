#include "pipeline/flash_song.h"
#include <algorithm>
#include <cmath>
#include "core/common.h"
#include "core/parallel.h"

namespace korat {

namespace { constexpr int Z = 128, SPF = 1920; }

int64_t FlashWindow::stable() const { return (int64_t)(last ? end : std::max(0, end - hold)) * SPF; }

void FlashTimeline::branch(std::vector<float> latent, std::vector<float> after) {
  latent_ = std::move(latent);
  given_ = (int64_t)frames() * SPF;
  if (after.size() > (size_t)kFlashContext * SPF * 2) after.resize((size_t)kFlashContext * SPF * 2);
  pending_ = std::move(after);
  branched_ = true;
}

int FlashTimeline::wanted() const {
  const int had = frames(), over = std::min(had, kFlashContext);
  if (first_ == kFlashWindow) return had - over + kFlashWindow;
  return had || branched_ ? had + kFlashHop : first_;
}

bool FlashTimeline::next(int have, bool closed, FlashWindow& w) const {
  const int had = frames(), want = wanted();
  if (have <= had || (!closed && have < want)) return false;
  w.overlap = std::min(had, kFlashContext);
  w.start = had - w.overlap;
  w.end = std::min(have, want);
  w.redo = branched_ ? 0 : std::min(w.overlap, redo_);
  w.last = closed && w.end == have;
  w.hold = hold_;
  return true;
}

std::vector<float> FlashTimeline::reference(const FlashWindow& w) const { return {latent_.begin() + (size_t)w.start * Z, latent_.begin() + (size_t)(w.start + w.overlap) * Z}; }

std::vector<float> FlashTimeline::accept(const FlashWindow& w, const std::vector<float>& latent, std::vector<float> sound, int64_t from) {
  const int n = w.end - w.start;
  if (frames() != w.start + w.overlap || latent.size() != (size_t)n * Z || from > given_ || (int64_t)sound.size() / 2 != (int64_t)w.end * SPF - from) FAIL("internal: a window that does not follow the song");
  sound.erase(sound.begin(), sound.begin() + (given_ - from) * 2);
  // the end of the window before goes over into this one's
  const size_t fade = std::min(pending_.size(), sound.size()) / 2;
  for (size_t i = 0; i < fade; i++) {
    const float a = fade > 1 ? (float)i / (float)(fade - 1) : 0.f;
    for (int c = 0; c < 2; c++) sound[2 * i + c] = (1.f - a) * pending_[2 * i + c] + a * sound[2 * i + c];
  }
  const int64_t count = std::min<int64_t>((int64_t)sound.size() / 2, std::max<int64_t>(0, w.stable() - given_));
  std::vector<float> out(sound.begin(), sound.begin() + count * 2);
  given_ += count;
  pending_.assign(sound.begin() + count * 2, sound.end());
  latent_.resize((size_t)w.start * Z);
  latent_.insert(latent_.end(), latent.begin(), latent.end());
  branched_ = false;
  return out;
}

std::vector<float> FlashTimeline::finish() {
  given_ += (int64_t)pending_.size() / 2;
  return std::move(pending_);
}

// ---------------- noise ----------------
static float inverse_erf(float y) {  // (torch's: a rational start, two Newton steps. Functions in fp64, rounded once: a C library's fp32 ones round as they like)
  const float a = std::fabs(y);
  if (a >= 1.f) return std::copysign(INFINITY, y);
  float x;
  if (a <= .7f) {
    const float z = y * y, n = ((-0.140543331f * z + 0.914624893f) * z - 1.645349621f) * z + 0.886226899f, d = (((0.012229801f * z - 0.329097515f) * z + 1.442710462f) * z - 2.118377725f) * z + 1.f;
    x = y * n / d;
  } else {
    const float z = std::sqrt(-(float)std::log((double)((1.f - a) / 2.f))), n = ((1.641345311f * z + 3.429567803f) * z - 1.624906493f) * z - 1.970840454f, d = (1.637067800f * z + 3.543889200f) * z + 1.f;
    x = std::copysign(n, y) / d;
  }
  for (int i = 0; i < 2; i++) x = x - ((float)std::erf((double)x) - y) / ((2.f / std::sqrt((float)M_PI)) * (float)std::exp((double)(-x * x)));
  return x;
}

std::vector<float> flash_noise(int rows, uint64_t seed) {
  const uint32_t half = (uint32_t)rows * Z / 2, hi = (uint32_t)(seed >> 32), lo = (uint32_t)seed, key[3] = {hi, lo, hi ^ lo ^ 0x1BD11BDAu};
  std::vector<float> v((size_t)2 * half);
  const float upper = std::nextafter(1.f, 0.f);
  const auto normal = [&](uint32_t u) {
    float x = std::min((float)u * 0x1p-32f, upper);
    x = x * 2.f;
    x = x - upper;
    return inverse_erf(x) * (float)std::sqrt(2.0);
  };
  parallel_ranges(half, 4096, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) {
      uint32_t l = (uint32_t)i + hi, r = (uint32_t)i + half + lo;
      constexpr int turn[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
      for (int k = 0; k < 5; k++) {
        for (int s : turn[k % 2]) {
          l += r;
          r = l ^ (r << s | r >> (32 - s));
        }
        l += key[(k + 1) % 3];
        r += key[(k + 2) % 3] + (uint32_t)k + 1;
      }
      v[(size_t)i] = normal(l);
      v[(size_t)i + half] = normal(r);
    }
  });
  return v;
}

// ---------------- the solvers ----------------
namespace {
// t of the ends of n intervals: torch.linspace(1, 0, n + 1), shifted, in fp32
std::vector<double> grid(int n, float shift) {
  std::vector<double> t(n + 1);
  const float step = -1.f / (float)n;
  for (int i = 0; i <= n; i++) {
    const float u = i < (n + 1) / 2 ? 1.f + step * (float)i : 0.f - step * (float)(n - i);
    t[i] = shift * u / (1.f + (shift - 1.f) * u);
  }
  return t;
}
// weights of the polynomial through the last velocities over [end, start], newest first (two-point Gauss-Legendre)
std::vector<double> bashforth(const std::vector<double>& nodes, double start, double end) {
  const double mid = (start + end) / 2, half = (start - end) / 2, at[2] = {mid - half / std::sqrt(3.0), mid + half / std::sqrt(3.0)};
  std::vector<double> w(nodes.size(), 0.0);
  for (size_t i = 0; i < nodes.size(); i++)
    for (double x : at) {
      double p = 1;
      for (size_t j = 0; j < nodes.size(); j++) if (j != i) p *= (x - nodes[j]) / (nodes[i] - nodes[j]);
      w[i] += p / 2;
    }
  return w;
}
}  // namespace

std::vector<float> flash_solve(const FlashSolver& s, const std::vector<float>& noise, const FlashVelocity& velocity) {
  if (s.steps < 1 || (s.kind != "midpoint" && s.kind != "euler" && s.kind != "ab3")) FAIL("no solver %s with %d steps", s.kind.c_str(), s.steps);
  const size_t n = noise.size();
  const std::vector<double> t = grid(s.steps, s.shift);
  std::vector<float> x0(n, 0.f), eps = noise, state(n), a(n), b(n), v(n), w(n);
  // the pair whose x_t runs straight on from `state` at t with velocity v
  const auto pair = [&](double time, const std::vector<float>& vel, std::vector<float>& p, std::vector<float>& q) {
    const float ft = (float)time, fr = (float)(1.0 - time);
    for (size_t i = 0; i < n; i++) p[i] = state[i] - ft * vel[i], q[i] = state[i] + fr * vel[i];
  };
  std::vector<std::pair<double, std::vector<float>>> past;
  for (int k = 0; k < s.steps; k++) {
    const double from = t[k], to = t[k + 1];
    const float ft = (float)from, fr = (float)(1.0 - from);
    for (size_t i = 0; i < n; i++) state[i] = fr * x0[i] + ft * eps[i];
    if (!velocity(x0, eps, from, v)) return {};
    if (s.kind == "midpoint" || (s.kind == "ab3" && k == 0)) {
      if (s.kind == "ab3") past.insert(past.begin(), {from, v});
      pair(from, v, a, b);
      if (!velocity(a, b, s.kind == "ab3" ? from - (from - to) / 2 : (from + to) / 2, w)) return {};
      pair(from, w, x0, eps);
    } else if (s.kind == "euler") {
      pair(from, v, x0, eps);
    } else {
      past.insert(past.begin(), {from, v});
      if (past.size() > 3) past.pop_back();
      std::vector<double> at;
      for (auto& p : past) at.push_back(p.first);
      const std::vector<double> c = bashforth(at, from, from - (from - to));
      std::fill(w.begin(), w.end(), 0.f);
      for (size_t j = 0; j < past.size(); j++) for (size_t i = 0; i < n; i++) w[i] += (float)c[j] * past[j].second[i];
      pair(from, w, x0, eps);
    }
  }
  return x0;
}

std::vector<float> flash_denoise(const FlashSolver& s, int n, const std::vector<float>& known, int locked, const std::vector<float>& noise, const std::vector<float>& rest,
                                 const std::function<bool(const std::vector<float>&, float, std::vector<float>&)>& eval) {
  const size_t frames = (size_t)n * Z, held = (size_t)locked * Z;
  if (noise.size() != frames || known.size() < held || known.size() > frames) FAIL("internal: a window's noise or what is known of it");
  std::vector<float> start(noise), state(frames + rest.size());
  start.insert(start.end(), rest.begin(), rest.end());
  std::copy(rest.begin(), rest.end(), state.begin() + frames);
  std::vector<float> x = flash_solve(s, start, [&](const std::vector<float>& x0, const std::vector<float>& eps, double t, std::vector<float>& v) {
    const float a = (float)(1.0 - t), b = (float)t;
    for (size_t i = 0; i < frames; i++) state[i] = i < held ? a * known[i] + b * noise[i] : a * x0[i] + b * eps[i];
    return eval(state, b, v);
  });
  if (x.empty()) return x;
  x.resize(frames);
  std::copy_n(known.begin(), held, x.begin());
  const int go = (int)(known.size() / Z) - locked;
  for (int i = 0; i < go; i++) {
    const float a = go > 1 ? (float)i / (float)(go - 1) : 0.f;
    for (int c = 0; c < Z; c++) {
      const size_t k = held + (size_t)i * Z + c;
      x[k] = known[k] + a * (x[k] - known[k]);
    }
  }
  return x;
}

}  // namespace korat
