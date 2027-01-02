// Guidance beyond plain CFG, for every family's denoiser: the job's "guidance" (absent, null or "cfg": v_u + cfg (v_c - v_u) as before)
//   {"kind": "zero_star", "zero_steps": 1}     CFG-Zero* (Fan et al. 2025, their code): the unconditional velocity times the factor that brings it nearest to the
//                                              conditional one; the first `zero_steps` steps stand still
//   {"kind": "apg", "eta": 0, "momentum": 0, "threshold": 0}   Adaptive Projected Guidance (Sadat et al. 2024) on the clean pictures, as ComfyUI's APG node: the difference with
//                                              its history (momentum), at most `threshold` long (0: any), its part along the conditional picture times eta
//   {.., "rescale": 0..1}                      with any kind: the guided velocity at the deviation of the conditional one, so much of it (Lin et al. 2023, diffusers' rescale_noise_cfg)
//   {.., "norm": true}                         ... each token's clean picture no longer than the conditional one's (ComfyUI's CFGNorm)
//   {.., "identity": 3, "identity_start": 0, "identity_end": 1}    beside any of them (struct Identity): behind the guided prediction, so many times what a pass without the reference voices
//                              misses (LTX's: ComfyUI's LTXV Reference Audio), in this part of the way
// Numbers are fp64 sums over all of a picture's values, results fp32.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "pipeline/engine_util.h"

namespace korat {

struct Guidance {
  enum Kind { Cfg, ZeroStar, Apg } kind = Cfg;
  int zero_steps = 1;
  double eta = 0, momentum = 0, threshold = 0, rescale = 0;
  bool norm = false;
  std::vector<double> run;  // APG's history

  static Guidance of(const json& job) {
    Guidance g;
    if (!job.contains("guidance") || job["guidance"].is_null()) return g;
    const json& j = job["guidance"];
    const std::string k = j.is_string() ? j.get<std::string>() : j.value("kind", std::string("cfg"));
    if (k == "zero_star") g.kind = ZeroStar;
    else if (k == "apg") g.kind = Apg;
    else if (k != "cfg") FAIL("guidance %s: cfg, zero_star or apg", k.c_str());
    if (j.is_string()) return g;
    g.zero_steps = j.value("zero_steps", 1);
    g.eta = j.value("eta", 0.0); g.momentum = j.value("momentum", 0.0); g.threshold = j.value("threshold", 0.0);
    g.rescale = j.value("rescale", 0.0); g.norm = j.value("norm", false);
    if (g.rescale < 0 || g.rescale > 1 || g.threshold < 0 || g.zero_steps < 0) FAIL("guidance: rescale lies in 0 .. 1, threshold and zero_steps are not below 0");
    return g;
  }
  bool plain() const { return kind == Cfg && rescale == 0 && !norm; }

  // v: the conditional velocity, then the guided one; vu the unconditional one; x the noisy picture at sigma, C values a token
  void combine(AccelRun& ac, AccelRun::Guide m, float cfg, std::vector<float>& v, const std::vector<float>& vu, const float* x, float sigma, int step, int C) {
    if (plain() || m != AccelRun::Full) return ac.combine(m, cfg, v, vu);
    const size_t n = v.size();
    const std::vector<float> c = v;
    auto dot = [n](auto&& a, auto&& b) {
      double s = 0;
      for (size_t i = 0; i < n; i++) s += (double)a(i) * (double)b(i);
      return s;
    };
    const double g = cfg, sg = sigma;
    std::vector<double> o(n);
    if (kind == ZeroStar) {
      const auto fc = [&](size_t i) { return c[i]; };
      const auto fu = [&](size_t i) { return vu[i]; };
      const double a = dot(fc, fu) / (dot(fu, fu) + 1e-8);
      const bool still = step < zero_steps;
      for (size_t i = 0; i < n; i++) o[i] = still ? 0 : a * vu[i] + g * (c[i] - a * vu[i]);
    } else if (kind == Apg) {
      // clean pictures: x - sigma v; their difference: sigma (v_u - v_c)
      if (run.size() != n || step == 0) run.assign(n, 0.0);
      for (size_t i = 0; i < n; i++) run[i] = sg * ((double)vu[i] - c[i]) + momentum * run[i];
      std::vector<double> d = run;
      if (threshold > 0) {
        const auto fd = [&](size_t i) { return d[i]; };
        const double s = std::min(1.0, threshold / std::max(sqrt(dot(fd, fd)), 1e-12));
        for (double& q : d) q *= s;
      }
      const auto x0 = [&](size_t i) { return (double)x[i] - sg * c[i]; };
      const double along = dot([&](size_t i) { return d[i]; }, x0) / std::max(dot(x0, x0), 1e-24);
      // u + cfg (d_across + eta d_along), as a velocity again
      for (size_t i = 0; i < n; i++) o[i] = vu[i] - g * (d[i] - (1 - eta) * along * x0(i)) / std::max(sg, 1e-9);
    } else {
      for (size_t i = 0; i < n; i++) o[i] = vu[i] + g * ((double)c[i] - vu[i]);
    }
    if (norm && !(kind == ZeroStar && step < zero_steps))
      for (size_t t = 0; t + C <= n; t += C) {
        double a = 0, b = 0;
        for (int k = 0; k < C; k++) {
          const double p = x[t + k] - sg * c[t + k], q = x[t + k] - sg * o[t + k];
          a += p * p; b += q * q;
        }
        const double s = std::min(1.0, sqrt(a) / (sqrt(b) + 1e-8));
        for (int k = 0; k < C; k++) o[t + k] = (x[t + k] - s * (x[t + k] - sg * o[t + k])) / std::max(sg, 1e-9);
      }
    if (rescale > 0) {
      auto dev = [&](auto&& f) {
        double m1 = 0, m2 = 0;
        for (size_t i = 0; i < n; i++) m1 += f(i);
        m1 /= n;
        for (size_t i = 0; i < n; i++) m2 += (f(i) - m1) * (f(i) - m1);
        return sqrt(m2 / (n - 1));  // (torch's: n - 1)
      };
      const double sc = dev([&](size_t i) { return (double)c[i]; }), so = dev([&](size_t i) { return o[i]; });
      const double f = rescale * (so > 0 ? sc / so : 1.0) + 1 - rescale;
      for (double& q : o) q *= f;
    }
    for (size_t i = 0; i < n; i++) v[i] = (float)o[i];
    if (ac.keeps_delta()) {
      ac.delta.resize(n);
      for (size_t i = 0; i < n; i++) ac.delta[i] = c[i] - vu[i];
    }
  }
  // ... for models whose velocities go from the noise to the picture (Ideogram 4.6, MiniMax H3: clean = x + sigma v)
  void combine_onward(AccelRun& ac, AccelRun::Guide m, float cfg, std::vector<float>& v, const std::vector<float>& vu, const float* x, float sigma, int step, int C) {
    if (plain() || m != AccelRun::Full) return ac.combine(m, cfg, v, vu);
    auto turned = [](std::vector<float> a) {
      for (float& q : a) q = -q;
      return a;
    };
    v = turned(std::move(v));
    combine(ac, m, cfg, v, turned(vu), x, sigma, step, C);
    v = turned(std::move(v));
    if (ac.keeps_delta()) ac.delta = turned(std::move(ac.delta));
  }
};


struct Identity {
  double scale = 0, start = 0, end = 1;

  static Identity of(const json& job) {
    Identity g;
    if (!job.contains("guidance") || !job["guidance"].is_object()) return g;
    const json& j = job["guidance"];
    g.scale = j.value("identity", 0.0); g.start = j.value("identity_start", 0.0); g.end = j.value("identity_end", 1.0);
    if (g.scale < 0 || g.start < 0 || g.end > 1) FAIL("guidance: identity is not below 0, identity_start and identity_end lie in 0 .. 1");
    return g;
  }
  // shift: the model's own (ModelSamplingFlux.percent_to_sigma)
  bool on(float sigma, double shift) const {
    auto at = [&](double part) { return part <= 0 ? 1.0 : part >= 1 ? 0.0 : exp(shift) / (exp(shift) + (1 / (1 - part) - 1)); };
    return scale > 0 && sigma <= at(start) && sigma >= at(end);
  }
  // o: the guided clean values; c: the conditional ones, wo: the same without the references
  void add(float* o, const float* c, const float* wo, size_t n) const {
    for (size_t i = 0; i < n; i++) o[i] += (float)scale * (c[i] - wo[i]);
  }
};

}  // namespace korat
