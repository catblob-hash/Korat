#include "pipeline/sampling.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "core/common.h"

namespace korat {

// ---------------- RNG ----------------
static inline void philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
  const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
  const uint32_t h0 = p0 >> 32, l0 = (uint32_t)p0, h1 = p1 >> 32, l1 = (uint32_t)p1;
  const uint32_t n0 = h1 ^ c1 ^ k0, n1 = l1, n2 = h0 ^ c3 ^ k1, n3 = l0;
  c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

void Rng::normal(float* out, size_t n) {
  size_t i = 0;
  while (i < n) {
    uint32_t c0 = (uint32_t)ctr_, c1 = (uint32_t)(ctr_ >> 32), c2 = 0, c3 = 0;
    uint32_t k0 = (uint32_t)seed_, k1 = (uint32_t)(seed_ >> 32);
    for (int r = 0; r < 10; r++) {
      philox_round(c0, c1, c2, c3, k0, k1);
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    ctr_++;
    const uint32_t u[4] = {c0, c1, c2, c3};
    for (int j = 0; j < 4 && i < n; j += 2) {
      const double a = ((u[j] >> 8) + 0.5) / 16777216.0, b = ((u[j + 1] >> 8) + 0.5) / 16777216.0;
      const double r = sqrt(-2.0 * log(a)), th = 2.0 * M_PI * b;
      out[i++] = (float)(r * cos(th));
      if (i < n) out[i++] = (float)(r * sin(th));
    }
  }
}

// ---------------- schedules ----------------
float qwen21_mu(int tokens) {
  const double m = (0.9 - 0.5) / (8192 - 256), b = 0.5 - m * 256;
  return (float)(tokens * m + b);
}

static double time_shift(double mu, double t) {
  if (t <= 0) return 0;
  return exp(mu) / (exp(mu) + (1.0 / t - 1.0));
}

// regularized incomplete beta I_x(a, b) via continued fraction (Numerical Recipes betacf)
static double betacf(double a, double b, double x) {
  const int MAXIT = 300;
  const double EPS = 3e-14, FPMIN = 1e-300;
  double qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
  if (fabs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  double h = d;
  for (int m = 1; m <= MAXIT; m++) {
    int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (fabs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (fabs(c) < FPMIN) c = FPMIN;
    d = 1 / d; h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (fabs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (fabs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    double del = d * c;
    h *= del;
    if (fabs(del - 1) < EPS) break;
  }
  return h;
}
static double ibeta(double a, double b, double x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  double bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
  return 1 - bt * betacf(b, a, 1 - x) / b;
}
static double beta_ppf(double p, double a, double b) {
  double lo = 0, hi = 1;
  for (int i = 0; i < 100; i++) {
    double mid = 0.5 * (lo + hi);
    if (ibeta(a, b, mid) < p) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

std::vector<float> make_sigmas(const ScheduleParams& p, int tokens) {
  const int steps = std::max(1, p.steps);
  const double mu = p.mu >= 0 ? p.mu : qwen21_mu(tokens);
  std::vector<double> s;
  if (p.scheduler == "flowmatch" || p.scheduler.empty()) {
    for (int i = 0; i < steps; i++) {
      const double t = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);  // linspace(1, 1/N, N)
      s.push_back(time_shift(mu, (float)t));
    }
    if (p.shift_terminal > 0) {
      const double scale = (1 - s.back()) / (1 - p.shift_terminal);
      for (auto& v : s) v = 1 - (1 - v) / scale;
    }
  } else {
    // ComfyUI-style schedules over the model's sigma table sigma(t) = shift(mu, t), t = (i + 1) / 1000
    std::vector<double> table(1000);
    for (int i = 0; i < 1000; i++) table[i] = time_shift(mu, (i + 1) / 1000.0);
    const double smin = table[0], smax = table[999];
    auto sig = [&](double t) { return time_shift(mu, t); };
    if (p.scheduler == "simple") {
      const double ss = 1000.0 / steps;
      for (int i = 0; i < steps; i++) s.push_back(table[999 - (int)(i * ss)]);
    } else if (p.scheduler == "normal" || p.scheduler == "sgm_uniform") {
      const bool sgm = p.scheduler == "sgm_uniform";
      const int n = sgm ? steps + 1 : steps;
      for (int i = 0; i < steps; i++) {
        const double t = n == 1 ? smax : smax + (smin - smax) * i / (n - 1);
        s.push_back(sig(t));
      }
    } else if (p.scheduler == "karras") {
      const double rho = 7, a = pow(smax, 1 / rho), b = pow(smin, 1 / rho);
      for (int i = 0; i < steps; i++) {
        const double r = steps == 1 ? 0 : (double)i / (steps - 1);
        s.push_back(pow(a + r * (b - a), rho));
      }
    } else if (p.scheduler == "exponential") {
      for (int i = 0; i < steps; i++) {
        const double r = steps == 1 ? 0 : (double)i / (steps - 1);
        s.push_back(exp(log(smax) + r * (log(smin) - log(smax))));
      }
    } else if (p.scheduler == "beta") {
      std::vector<int> idx;
      for (int i = 0; i < steps; i++) {
        const double q = 1.0 - (double)i / steps;
        idx.push_back((int)lrint(beta_ppf(q, 0.6, 0.6) * 999));
      }
      int last = -1;
      for (int i : idx)
        if (i != last) { s.push_back(table[i]); last = i; }
    } else if (p.scheduler == "linear_quadratic") {
      const int thr = steps / 2;
      const double thr_noise = 0.025;
      std::vector<double> ls;
      for (int i = 0; i < thr; i++) ls.push_back(i * thr_noise / thr);
      const int qsteps = steps - thr;
      const double ldiff = thr_noise / thr - thr_noise, qc = ldiff / (thr * qsteps * qsteps);
      const double lc = thr_noise / thr - 2 * thr_noise / (qsteps * qsteps), cc = thr_noise - qc * thr * thr - lc * thr;
      for (int i = thr; i < steps; i++) ls.push_back(qc * i * i + lc * i + cc);
      for (auto v : ls) s.push_back(1.0 - v);
    } else {
      FAIL("unknown scheduler %s", p.scheduler.c_str());
    }
  }
  std::vector<float> out;
  for (auto v : s) out.push_back((float)v);
  out.push_back(0.f);
  if (p.denoise < 1.f && p.denoise > 0.f) {
    // keep the tail of a longer schedule (ComfyUI semantics)
    ScheduleParams q = p;
    q.denoise = 1.f;
    q.steps = (int)(steps / p.denoise);
    auto full = make_sigmas(q, tokens);
    out.assign(full.end() - (steps + 1), full.end());
  }
  return out;
}

std::vector<std::string> list_samplers() { return {"euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"}; }
std::vector<std::string> list_schedulers() {
  return {"flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"};
}

// ---------------- samplers ----------------
bool sample(const SamplerParams& sp, const std::vector<float>& sig, std::vector<float>& x, Rng& rng,
            const Denoiser& model, const StepCallback& cb) {
  const size_t n = x.size();
  const int steps = (int)sig.size() - 1;
  std::vector<float> x0(n), old(n), x2(n), x02(n), noise(n);
  bool have_old = false;
  for (int i = 0; i < steps; i++) {
    const float s = sig[i], sn = sig[i + 1];
    model(x, s, x0);
    if (sp.sampler == "euler" || sp.sampler == "ddim") {
      for (size_t k = 0; k < n; k++) {
        const float d = (x[k] - x0[k]) / s;
        x[k] += d * (sn - s);
      }
    } else if (sp.sampler == "euler_ancestral") {
      if (sn == 0.f) {
        x = x0;
      } else {
        const double ratio = 1 + (sn / s - 1) * sp.eta;
        const double sd = sn * ratio, a1 = 1 - sn, ad = 1 - sd;
        const double renoise = sqrt(std::max(0.0, (double)sn * sn - sd * sd * a1 * a1 / (ad * ad)));
        const double r = sd / s;
        for (size_t k = 0; k < n; k++) x[k] = (float)(r * x[k] + (1 - r) * x0[k]);
        if (sp.eta > 0) {
          rng.normal(noise.data(), n);
          for (size_t k = 0; k < n; k++) x[k] = (float)(a1 / ad * x[k] + noise[k] * sp.s_noise * renoise);
        }
      }
    } else if (sp.sampler == "heun") {
      std::vector<float> d(n);
      for (size_t k = 0; k < n; k++) { d[k] = (x[k] - x0[k]) / s; x2[k] = x[k] + d[k] * (sn - s); }
      if (sn == 0.f) {
        x = x2;
      } else {
        model(x2, sn, x02);
        for (size_t k = 0; k < n; k++) {
          const float d2 = (x2[k] - x02[k]) / sn;
          x[k] += (d[k] + d2) * 0.5f * (sn - s);
        }
      }
    } else if (sp.sampler == "dpmpp_2m") {
      if (sn == 0.f) {
        x = x0;
      } else {
        const double t = -log(s), tn = -log(sn), h = tn - t;
        const double ratio = sn / s, em = -expm1(-h);
        if (!have_old) {
          for (size_t k = 0; k < n; k++) x[k] = (float)(ratio * x[k] + em * x0[k]);
        } else {
          const double hl = t - (-log(sig[i - 1])), r = hl / h;
          const double c1 = 1 + 1 / (2 * r), c2 = 1 / (2 * r);
          for (size_t k = 0; k < n; k++) x[k] = (float)(ratio * x[k] + em * (c1 * x0[k] - c2 * old[k]));
        }
      }
      old = x0;
      have_old = true;
    } else if (sp.sampler == "lcm") {
      x = x0;
      if (sn > 0.f) {
        rng.normal(noise.data(), n);
        for (size_t k = 0; k < n; k++) x[k] = sn * noise[k] + (1 - sn) * x[k];
      }
    } else {
      FAIL("unknown sampler %s", sp.sampler.c_str());
    }
    if (cb && !cb(i + 1, steps, x0)) return false;
  }
  return true;
}

}  // namespace korat
