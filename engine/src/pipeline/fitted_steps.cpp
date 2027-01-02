#include "pipeline/fitted_steps.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include "core/common.h"
#include <nlohmann/json.hpp>

namespace korat {
using nlohmann::json;

static json numbers(const std::string& file) {
  std::ifstream f(file);
  const json j = f ? json::parse(f, nullptr, false) : json();
  if (!j.is_object()) FAIL("%s: not the numbers of the fast sampler (weights.json of ComfyUI-Ideogram46-FastUpscale)", file.c_str());
  return j;
}

FittedSteps::Set FittedSteps::read(const std::string& runs) const {
  const json j = numbers(file_);
  if (!j.contains(runs) || !j[runs].contains("steps") || !j[runs].contains("jumps")) FAIL("%s has no numbers for \"%s\"", file_.c_str(), runs.c_str());
  Set s;
  s.steps = j[runs]["steps"].get<std::vector<int>>();
  for (auto& e : j[runs]["jumps"]) s.jumps.push_back({e.at("w").get<std::vector<float>>(), e.at("b0").get<std::vector<float>>(), e.at("b1").get<std::vector<float>>()});
  bool ok = !s.steps.empty() && s.steps[0] == 0 && s.steps.size() == s.jumps.size() && s.steps.back() < kSteps && std::adjacent_find(s.steps.begin(), s.steps.end(), std::greater_equal<int>()) == s.steps.end();
  for (size_t i = 0; ok && i < s.jumps.size(); i++) ok = s.jumps[i].w.size() == 2 * (1 + std::min<size_t>(i + 1, 3)) && s.jumps[i].b0.size() == 128 && s.jumps[i].b1.size() == 128;
  if (!ok) FAIL("%s: the numbers for \"%s\" are of another kind", file_.c_str(), runs.c_str());
  return s;
}

FittedSteps::FittedSteps(const std::string& file, const std::string& runs, int lh, int lw, bool references) : file_(file), lh_(lh), lw_(lw) {
  p_ = std::log2((double)lh * lw * 256 / (1 << 20)) / 2;
  auto_ = runs == "auto" && references;  // (without a reference picture its rule was not fitted)
  set_ = read(runs == "auto" ? "6" : runs);
  if (auto_) {
    const json a = numbers(file_).at("auto");
    rule_ = a.at("w").get<std::vector<double>>(), cuts_ = a.at("cuts").get<std::vector<double>>();
    if (rule_.size() != 4 || cuts_.size() != 2) FAIL("%s: the rule of \"auto\" is of another kind", file.c_str());
  }
}

bool FittedSteps::evaluates(int step) const { return std::find(set_.steps.begin(), set_.steps.end(), step) != set_.steps.end(); }

// A picture's variance, channel by channel and averaged over them: within blocks of 2 x 2 (fine) and over the whole channel (all). An odd last row or column has no block and counts in neither.
struct Detail { double fine, all; };
static Detail detail(const std::vector<float>& z, int rows, int cols) {
  const int h = rows & ~1, w = cols & ~1;
  const double n = (double)h * w;
  const auto at = [&](int y, int u, int k) { return (double)z[((size_t)y * cols + u) * 128 + k]; };
  Detail d{0, 0};
  for (int k = 0; k < 128; k++) {
    double sum = 0, squares = 0;
    for (int y = 0; y < h; y += 2)
      for (int u = 0; u < w; u += 2) {
        const double a = at(y, u, k), b = at(y, u + 1, k), c = at(y + 1, u, k), e = at(y + 1, u + 1, k);
        const double s = a + b + c + e, q = a * a + b * b + c * c + e * e;
        d.fine += q - s * s / 4;
        sum += s, squares += q;
      }
    d.all += squares - sum * sum / n;
  }
  d.fine /= n * 128, d.all /= n * 128;
  return d;
}

const std::vector<float>& FittedSteps::mix(int step, const std::vector<float>& x, const std::vector<float>& x0) {
  if (x.size() != (size_t)lh_ * lw_ * 128 || x0.size() != x.size()) FAIL("fitted steps: %zu and %zu values for a picture of %d x %d tokens", x.size(), x0.size(), lh_, lw_);
  if (auto_ && step == 0) {  // (every set evaluates step 0, so the choice can wait for its estimate: the more fine detail, the more evaluations)
    const Detail d = detail(x0, lh_, lw_);
    const double r = std::exp(rule_[0] + rule_[1] * p_ + rule_[2] * std::log(d.fine + 1e-9) + rule_[3] * std::log(d.fine / d.all + 1e-9));
    set_ = read(r < cuts_[0] ? "4" : r < cuts_[1] ? "5" : "6");
    LOGI("fitted steps: %d evaluations for a detail of %.4g (cuts %.4g, %.4g)", evaluations(), r, cuts_[0], cuts_[1]);
  }
  const size_t nth = std::find(set_.steps.begin(), set_.steps.end(), step) - set_.steps.begin();
  if (nth == set_.steps.size()) FAIL("fitted steps: step %d is not one the model runs at", step);
  const size_t n = std::min<size_t>(nth + 1, 3);  // the estimates in use, this one among them
  if (z_.size() + 1 < n) FAIL("fitted steps: step %d came without the evaluations before it", step);
  z_.push_back(x0);
  z_.erase(z_.begin(), z_.end() - n);

  const Jump& j = set_.jumps[nth];
  const auto sized = [&](float first, float second) { return (float)(first + p_ * second); };
  float a[4], c[128];  // of x and the estimates, oldest first; the constants, from the file's (c, dy, dx) to our (dy, dx, c)
  for (size_t i = 0; i <= n; i++) a[i] = sized(j.w[i], j.w[n + 1 + i]);
  for (int k = 0; k < 128; k++) c[k] = sized(j.b0[k % 32 * 4 + k / 32], j.b1[k % 32 * 4 + k / 32]);
  m_.resize(x.size());
  for (size_t t = 0; t < x.size(); t += 128) {
    float* m = &m_[t];
    for (int k = 0; k < 128; k++) m[k] = a[0] * x[t + k];
    for (size_t i = 0; i < n; i++)
      for (int k = 0; k < 128; k++) m[k] += a[i + 1] * z_[i][t + k];
    for (int k = 0; k < 128; k++) m[k] += c[k];
  }
  return m_;
}

}  // namespace korat
