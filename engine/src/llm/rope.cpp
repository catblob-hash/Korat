
// (default, linear, llama3, yarn), and the factor YaRN puts on cos and sin.
#include <algorithm>
#include <cmath>
#include "core/common.h"
#include "llm/config.h"

namespace korat::llm {

std::vector<float> rope_inv_freq(const Config& c, float* mscale) { return rope_inv_freq(c.rope, c.rope_theta, c.rot_dim, mscale); }

std::vector<float> rope_inv_freq(const Rope& r, double theta, int dim, float* mscale) {
  const int half = dim / 2;
  *mscale = 1.f;
  std::vector<float> f(half), pf(half);
  for (int i = 0; i < half; i++) {
    pf[i] = std::pow((float)theta, (float)(2 * i) / (float)dim);
    f[i] = 1.f / pf[i];
  }
  if (r.type == "default") return f;
  const float factor = (float)r.factor;
  if (r.type == "factors") {
    if ((int)r.by.size() != half) FAIL("%zu RoPE factors for %d frequencies", r.by.size(), half);
    for (int i = 0; i < half; i++) f[i] /= r.by[i];
  } else if (r.type == "linear") {
    for (float& v : f) v /= factor;
  } else if (r.type == "llama3") {
    const float lo = (float)(r.orig_ctx / r.low_freq_factor), hi = (float)(r.orig_ctx / r.high_freq_factor);
    for (float& v : f) {
      const float wl = (float)(2 * M_PI) / v, base = wl > lo ? v / factor : v;
      if (!(wl < hi) && !(wl > lo)) {
        const float s = ((float)r.orig_ctx / wl - (float)r.low_freq_factor) / (float)(r.high_freq_factor - r.low_freq_factor);
        v = (1.f - s) * base / factor + s * base;
      } else {
        v = base;
      }
    }
  } else if (r.type == "yarn") {
    auto dim_of = [&](double rot) { return dim * std::log(r.orig_ctx / (rot * 2 * M_PI)) / (2 * std::log(theta)); };
    double lo = dim_of(r.beta_fast), hi = dim_of(r.beta_slow);
    if (r.truncate) lo = std::floor(lo), hi = std::ceil(hi);
    lo = std::max(lo, 0.0);
    hi = std::min(hi, (double)(dim - 1));
    if (lo == hi) hi += 0.001;
    for (int i = 0; i < half; i++) {
      const float ramp = std::min(1.f, std::max(0.f, ((float)i - (float)lo) / (float)(hi - lo))), ex = 1.f - ramp;
      f[i] = 1.f / (factor * pf[i]) * (1.f - ex) + 1.f / pf[i] * ex;
    }
    auto ms = [&](double k) { return r.factor <= 1 ? 1.0 : 0.1 * k * std::log(r.factor) + 1.0; };
    *mscale = (float)(r.attention_factor > 0 ? r.attention_factor : r.mscale != 0 && r.mscale_all_dim != 0 ? ms(r.mscale) / ms(r.mscale_all_dim) : ms(1.0));
  } else {
    FAIL("unsupported rope_type %s", r.type.c_str());
  }
  return f;
}

void rope_turns(const Config& c, const std::vector<float>& f, float mscale, const int* pos, int M, float* cs) {
  const int half = (int)f.size();
  const std::vector<uint8_t> ax = c.mrope.on() ? c.mrope.axes(half) : std::vector<uint8_t>();
  for (int m = 0; m < M; m++)
    for (int i = 0; i < half; i++) {
      const float ang = (float)(ax.empty() ? pos[m] : pos[(size_t)m * 3 + ax[i]]) * f[i];
      float* const o = cs + ((size_t)m * half + i) * 2;
      o[0] = (float)std::cos((double)ang);
      o[1] = (float)std::sin((double)ang);
      if (mscale != 1.f) o[0] *= mscale, o[1] *= mscale;
    }
}

}  // namespace korat::llm
