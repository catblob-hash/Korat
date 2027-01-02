#include "pipeline/samplers_more.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include "core/common.h"
#include "pipeline/samplers_log.h"

namespace korat {

float below_one(float shift) {
  const double t = 1.0 - 1e-4, a = shift > 0.f ? shift : 1.0;
  return (float)(a * t / (1 + (a - 1) * t));
}

const std::vector<std::string>& more_samplers() {
  static const std::vector<std::string> l = {"dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m_sde_heun", "dpmpp_3m_sde", "heunpp2", "ipndm", "ab3",
                                             "res_2s_ode", "res_3s_ode", "gradient_estimation"};
  return l;
}
bool is_more_sampler(const std::string& name) { return std::find(more_samplers().begin(), more_samplers().end(), name) != more_samplers().end(); }

namespace {
using Vec = std::vector<float>;
struct Term {
  double c;
  const Vec* v;
};
// out = the sum of the terms, in fp64 (out may be one of them)
void mix(Vec& out, std::initializer_list<Term> terms) {
  std::array<Term, 8> t{};
  size_t n = 0;
  for (auto& x : terms)
    if (x.v && x.c != 0) t[n++] = x;
  each_range(out.size(), 16, [&](size_t a, size_t b) {
    for (size_t k = a; k < b; k++) {
      double s = 0;
      for (size_t i = 0; i < n; i++) s += t[i].c * (*t[i].v)[k];
      out[k] = (float)s;
    }
  });
}
double phi1(double h) { return h == 0 ? 1 : expm1(h) / h; }             // (e^h - 1) / h
double phi2(double h) { return h == 0 ? 0.5 : (phi1(h) - 1) / h; }

// Integral over a step of the Lagrange polynomials through the nodes (up to 4), by Gauss-Legendre with 4 points (exact to degree 7)
double lagrange(const std::vector<double>& nodes, size_t j, double a, double b) {
  static const double gx[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526}, gw[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  double s = 0;
  for (int i = 0; i < 4; i++) {
    const double t = (a + b) / 2 + (b - a) / 2 * gx[i];
    double p = 1;
    for (size_t k = 0; k < nodes.size(); k++)
      if (k != j) p *= (t - nodes[k]) / (nodes[j] - nodes[k]);
    s += gw[i] * p;
  }
  return s * (b - a) / 2;
}
}  // namespace

bool sample_more(const SamplerParams& sp, const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng, const Denoiser& model, const StepCallback& cb) {
  const std::string& name = sp.sampler;
  const size_t n = x.size();
  const int steps = (int)sigmas.size() - 1;
  std::vector<float> sg = sigmas;
  auto is = [&](std::initializer_list<const char*> l) { return std::any_of(l.begin(), l.end(), [&](const char* s) { return name == s; }); };
  // those that step in the log-SNR cannot start at sigma 1
  if (steps >= 1 && sg[0] >= 1.f && is({"dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m_sde_heun", "dpmpp_3m_sde"}))
    sg[0] = below_one(sp.shift);
  auto lam = [](double s) { return log((1 - s) / s); };
  auto sig = [](double l) { return 1 / (1 + exp(l)); };
  Vec d0(n), d1(n), d2(n), u(n), w1, w2;
  auto noise = [&](Vec& v) {
    v.resize(n);
    rng.normal(v.data(), n);
  };
  const double eta = sp.eta, sn = sp.s_noise;
  std::deque<Vec> hist;       // data predictions or slopes, newest first
  std::deque<double> at;      // what they belong to

  for (int i = 0; i < steps; i++) {
    const double s = sg[i], t = sg[i + 1];
    const bool last = t == 0;
    model(x, (float)s, d0);
    if (is({"dpm_2", "dpm_2_ancestral"})) {
      const Down a = name == "dpm_2" ? Down{t, 1, 0} : flow_down(s, t, eta);
      if (a.down == 0) {
        x = d0;
      } else {
        const double mid = sqrt(s * a.down);
        mix(u, {{mid / s, &x}, {1 - mid / s, &d0}});
        model(u, (float)mid, d1);
        const double c = (a.down - s) / mid;  // x + (u - d1) / mid (down - s)
        mix(x, {{1, &x}, {c, &u}, {-c, &d1}});
        if (a.renoise > 0 || a.scale != 1) {
          noise(w1);
          mix(x, {{a.scale, &x}, {sn * a.renoise, &w1}});
        }
      }
    } else if (name == "dpmpp_2s_ancestral") {
      const Down a = flow_down(s, t, eta);
      if (last) {
        x = d0;
      } else {
        const double mid = s == 1 ? 0.9999 : sig((lam(s) + lam(a.down)) / 2);
        mix(u, {{mid / s, &x}, {1 - mid / s, &d0}});
        model(u, (float)mid, d1);
        mix(x, {{a.down / s, &x}, {1 - a.down / s, &d1}});
        if (eta > 0) {
          noise(w1);
          mix(x, {{a.scale, &x}, {sn * a.renoise, &w1}});
        }
      }
    } else if (name == "dpmpp_sde") {
      if (last) {
        x = d0;
      } else {
        // in sigma / alpha = e^-lambda, as k-diffusion's ancestral step: down and up of a step from one to the other
        const double ls = lam(s), lt = lam(t), lm = (ls + lt) / 2, m = sig(lm);
        auto up_down = [&](double from, double to) {
          const double up = std::min(to, eta * sqrt(std::max(0.0, to * to * (from * from - to * to) / (from * from))));
          return std::pair<double, double>{sqrt(to * to - up * up), up};
        };
        const auto [dn1, up1] = up_down(exp(-ls), exp(-lm));
        double r = dn1 / exp(-ls);  // e^-h of the step down
        noise(w1);
        mix(u, {{(1 - m) / (1 - s) * r, &x}, {(1 - m) * (1 - r), &d0}, {(1 - m) * sn * up1, &w1}});
        model(u, (float)m, d1);
        const auto [dn2, up2] = up_down(exp(-ls), exp(-lt));
        r = dn2 / exp(-ls);
        // (one Brownian path: the noise of the whole step is that of its two parts)
        noise(w2);
        const double p1 = sqrt((s - m) / (s - t)), p2 = sqrt((m - t) / (s - t)), c = (1 - t) * sn * up2;
        mix(x, {{(1 - t) / (1 - s) * r, &x}, {(1 - t) * (1 - r), &d1}, {c * p1, &w1}, {c * p2, &w2}});
      }
    } else if (is({"dpmpp_2m_sde", "dpmpp_2m_sde_heun", "dpmpp_3m_sde"})) {
      if (last) {
        x = d0;
      } else {
        const double h = lam(t) - lam(s), he = h * (eta + 1), a = 1 - t, em = -expm1(-he);
        double c0 = a * em, c1 = 0, c2 = 0;  // weights of the predictions: now, one and two steps ago
        const double p2 = expm1(-he) / he + 1, p3 = p2 / he - 0.5;
        if (name == "dpmpp_3m_sde" && hist.size() >= 2) {
          const double r0 = at[0] / h, r1 = at[1] / h;
          // d10 = (d0 - d-1) / r0, d11 = (d-1 - d-2) / r1; D1 = d10 + (d10 - d11) r0 / (r0 + r1), D2 = (d10 - d11) / (r0 + r1)
          const double f = r0 / (r0 + r1), g = 1 / (r0 + r1);
          const double k10 = a * p2 * (1 + f) - a * p3 * g, k11 = -a * p2 * f + a * p3 * g;
          c0 += k10 / r0, c1 += -k10 / r0 + k11 / r1, c2 += -k11 / r1;
        } else if (!hist.empty()) {
          const double r = at[0] / h, k = name == "dpmpp_2m_sde" ? 0.5 * a * em / r : a * p2 / r;
          c0 += k, c1 -= k;
        }
        const double nz = eta > 0 && sn > 0 ? t * sqrt(-expm1(-2 * h * eta)) * sn : 0;
        if (nz > 0) noise(w1);
        mix(x, {{t / s * exp(-h * eta), &x}, {c0, &d0}, {c1, hist.size() > 0 ? &hist[0] : nullptr}, {c2, hist.size() > 1 ? &hist[1] : nullptr}, {nz, nz > 0 ? &w1 : nullptr}});
        hist.push_front(d0);
        at.push_front(h);
        if (hist.size() > 2) hist.pop_back(), at.pop_back();
      }
    } else if (name == "heunpp2") {
      // slopes at the step's start, its end and the next step's end, weighed by their sigmas; the last step but one takes two of them, the last one its
      // start's alone. The schedule's end counts, not sigma 0: one that is cut off ends above it
      const double end = sg[steps];
      if (last) {
        x = d0;
      } else if (t == end) {
        mix(x, {{t / s, &x}, {1 - t / s, &d0}});
      } else {
        const double nx = sg[i + 2];
        const bool two = nx == end;
        mix(u, {{t / s, &x}, {1 - t / s, &d0}});
        model(u, (float)t, d1);
        const double w = (two ? 2 : 3) * (double)sg[0], b = t / w, c = two ? 0 : nx / w, a = 1 - b - c, dt = t - s;
        if (two) {
          mix(x, {{1 + dt * a / s, &x}, {-dt * a / s, &d0}, {dt * b / t, &u}, {-dt * b / t, &d1}});
        } else {
          Vec v(n);
          mix(v, {{nx / t, &u}, {1 - nx / t, &d1}});
          model(v, (float)nx, d2);
          mix(x, {{1 + dt * a / s, &x}, {-dt * a / s, &d0}, {dt * b / t, &u}, {-dt * b / t, &d1}, {dt * c / nx, &v}, {-dt * c / nx, &d2}});
        }
      }
    } else if (name == "ipndm" || name == "ab3") {
      const size_t most = name == "ab3" ? 2 : 3;
      if (last && name == "ipndm") {
        x = d0;
      } else {
        Vec slope(n);
        mix(slope, {{1 / s, &x}, {-1 / s, &d0}});
        double c[4] = {t - s, 0, 0, 0};
        if (name == "ipndm") {  // (the weights of equal steps)
          static const double k[4][4] = {{1, 0, 0, 0}, {3. / 2, -1. / 2, 0, 0}, {23. / 12, -16. / 12, 5. / 12, 0}, {55. / 24, -59. / 24, 37. / 24, -9. / 24}};
          for (int j = 0; j < 4; j++) c[j] = (t - s) * k[hist.size()][j];
        } else if (hist.empty()) {  // the first step by its middle
          const double m = (s + t) / 2;
          mix(u, {{1, &x}, {m - s, &slope}});
          model(u, (float)m, d1);
          mix(x, {{1, &x}, {(t - s) / m, &u}, {-(t - s) / m, &d1}});
          c[0] = 0;
        } else {
          std::vector<double> nodes = {s};
          nodes.insert(nodes.end(), at.begin(), at.end());
          for (size_t j = 0; j < nodes.size(); j++) c[j] = lagrange(nodes, j, s, t);
        }
        mix(x, {{1, &x}, {c[0], &slope}, {c[1], hist.size() > 0 ? &hist[0] : nullptr}, {c[2], hist.size() > 1 ? &hist[1] : nullptr}, {c[3], hist.size() > 2 ? &hist[2] : nullptr}});
        hist.push_front(std::move(slope));
        at.push_front(s);
        if (hist.size() > most) hist.pop_back(), at.pop_back();
      }
    } else if (is({"res_2s_ode", "res_3s_ode"})) {
      if (last) {
        x = d0;
      } else {
        const double h = log(s / t), m = s * exp(-0.5 * h);
        const double a21 = 0.5 * phi1(-0.5 * h);
        mix(u, {{m / s, &x}, {h * a21, &d0}});
        model(u, (float)m, d1);
        if (name == "res_2s_ode") {
          const double b2 = phi2(-h) / 0.5;
          mix(x, {{t / s, &x}, {h * (phi1(-h) - b2), &d0}, {h * b2, &d1}});
        } else {  // nodes 0, 1/2, 1
          const double g = 4, a32 = g * 0.5 * phi2(-0.5 * h) + 2 * phi2(-h), a31 = phi1(-h) - a32;
          mix(u, {{t / s, &x}, {h * a31, &d0}, {h * a32, &d1}});
          model(u, (float)t, d2);
          const double b3 = phi2(-h) / (g * 0.5 + 1), b2 = g * b3;
          mix(x, {{t / s, &x}, {h * (phi1(-h) - b2 - b3), &d0}, {h * b2, &d1}, {h * b3, &d2}});
        }
      }
    } else if (name == "gradient_estimation") {
      if (last) {
        x = d0;
      } else {
        Vec slope(n);
        mix(slope, {{1 / s, &x}, {-1 / s, &d0}});
        mix(x, {{1, &x}, {(t - s) * (hist.empty() ? 1 : 2), &slope}, {hist.empty() ? 0 : -(t - s), hist.empty() ? nullptr : &hist[0]}});  // gamma 2
        hist.assign(1, std::move(slope));
      }
    } else {
      FAIL("unknown sampler %s", name.c_str());
    }
    if (cb && !cb(i + 1, steps, d0)) return false;
  }
  return true;
}

}  // namespace korat
