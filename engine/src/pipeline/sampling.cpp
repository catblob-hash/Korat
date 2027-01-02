#include "pipeline/sampling.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include "core/common.h"
#include "pipeline/samplers_log.h"
#include "pipeline/samplers_more.h"

namespace korat {

// ---------------- RNG ----------------
static inline void philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
  const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
  const uint32_t h0 = p0 >> 32, l0 = (uint32_t)p0, h1 = p1 >> 32, l1 = (uint32_t)p1;
  const uint32_t n0 = h1 ^ c1 ^ k0, n1 = l1, n2 = h0 ^ c3 ^ k1, n3 = l0;
  c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

void each_range(size_t n, size_t grain, const std::function<void(size_t, size_t)>& f) {
  const size_t T = std::min<size_t>({n / (1 << 18), std::max(1u, std::thread::hardware_concurrency() / 2), 8});
  if (T < 2) return f(0, n);
  const size_t part = (n / T + grain) / grain * grain;
  std::vector<std::thread> th;
  for (size_t a = part; a < n; a += part) th.emplace_back([&f, a, part, n] { f(a, std::min(n, a + part)); });
  f(0, std::min(part, n));
  for (auto& t : th) t.join();
}

void Rng::normal(float* out, size_t n) {
  if (n >= (1 << 19)) {  // (counter-based: any part of the stream from its own counter, the same numbers)
    const uint64_t c0 = ctr_;
    each_range(n, 4, [&](size_t a, size_t b) {
      Rng r(seed_);
      r.ctr_ = c0 + a / 4;
      for (size_t i = a; i < b; i += 1 << 18) r.normal(out + i, std::min<size_t>(b - i, 1 << 18));
    });
    ctr_ = c0 + (n + 3) / 4;
    return;
  }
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

// The integral of u^(a - 1) (1 - u)^(b - 1) from 0 to x <= 1/2, term by term of the binomial series of its second factor
static double beta_part(double a, double b, double x) {
  double sum = 0, c = 1;
  for (int n = 0; n < 60; n++) sum += c / (a + n), c *= (n + 1 - b) / (n + 1) * x;
  return sum * pow(x, a);
}
// Where a Beta(a, b) variable has the part p of its weight below it: looked for in the half of [0, 1] it lies in, by halving
static double beta_quantile(double p, double a, double b) {
  const double left = beta_part(a, b, 0.5), all = left + beta_part(b, a, 0.5);
  const bool low = p * all <= left;
  if (!low) std::swap(a, b);
  const double want = (low ? p : 1 - p) * all;
  double lo = 0, hi = 0.5;
  for (int i = 0; i < 60; i++) (beta_part(a, b, (lo + hi) / 2) <= want ? lo : hi) = (lo + hi) / 2;
  return low ? hi : 1 - hi;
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
    // The schedules the Stable Diffusion front ends offer (named as ComfyUI names them), over the model's sigma table
    // sigma(t) = shift(mu, t), t = (i + 1) / 1000:
    //   simple: every (1000 / steps)-th entry of the table from the top; normal / sgm_uniform: evenly spaced in t
    //   (sgm_uniform spaces steps + 1 points and drops the last); karras: Karras et al. 2022 (arXiv 2206.00364)
    //   eq. 5, rho 7; exponential: evenly spaced in log sigma; beta: Lee et al. 2024 (arXiv 2407.12173), table
    //   indices at the Beta(0.6, 0.6) quantiles, repeats dropped (beta57: Beta(0.5, 0.7), RES4LYF's); linear_quadratic: Genmo's Mochi 1 schedule, below.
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
    } else if (p.scheduler == "kl_optimal") {  // Sabour et al. 2024 (arXiv 2404.14507), theorem 3.1: evenly spaced in atan sigma
      for (int i = 0; i < steps; i++) {
        const double r = steps == 1 ? 0 : (double)i / (steps - 1);
        s.push_back(tan(r * atan(smin) + (1 - r) * atan(smax)));
      }
    } else if (p.scheduler == "ddim_uniform") {  // every (1000 / steps)-th entry from the second on (steps more or fewer where they do not divide)
      for (int i = 1; i < 1000; i += std::max(1000 / steps, 1)) s.insert(s.begin(), table[i]);
    } else if (p.scheduler == "bong_tangent") {
      // The curve known by this name from RES4LYF, sigma itself (not over the shift table): an arctangent over steps + 2 points, its knee at 3 / 5 of them; the side in front of the
      // knee is stretched over 1 .. 0.5, the side behind it over 0.5 .. 0. The point next to the knee would be a second 0.5 and is left out; the last one is the 0 added below
      if (steps == 1) return {1.f, 0.f};
      const int n = steps + 2, knee = n * 3 / 5, rest = n - 1 - knee;
      auto bend = [&](int k) { return atan(8.0 * k / n); };
      for (int k = knee; k > 1; k--) s.push_back(0.5 + 0.5 * (bend(k) - bend(1)) / (bend(knee) - bend(1)));
      for (int k = 0; k < rest; k++) s.push_back(0.5 - 0.5 * bend(k) / bend(rest));
    } else if (p.scheduler == "beta" || p.scheduler == "beta57") {
      const double ba = p.scheduler == "beta57" ? 0.5 : 0.6, bb = p.scheduler == "beta57" ? 0.7 : 0.6;
      std::vector<int> idx;
      for (int i = 0; i < steps; i++) {
        const double q = 1.0 - (double)i / steps;
        idx.push_back((int)lrint(beta_quantile(q, ba, bb) * 999));
      }
      int last = -1;
      for (int i : idx)
        if (i != last) { s.push_back(table[i]); last = i; }
    } else if (p.scheduler == "linear_quadratic") {
      // Mochi 1 (genmoai/models, Apache-2.0; not over the shift table): 1 - sigma climbs linearly to 0.025 over the
      // first half of the steps (L = steps / 2), then along a quadratic a i^2 + b i + c through 0.025 at i = L that
      // reaches 1 at i = steps; integer products as the original's ints
      if (steps == 1) {
        s.push_back(1.0);
      } else {
        const int L = steps / 2, Q = steps - L;
        const double thr = 0.025, gap = L - thr * steps;
        const double a = gap / (double)(L * Q * Q), b = thr / L - 2 * gap / (double)(Q * Q), c = a * (double)(L * L);
        for (int i = 0; i < steps; i++) s.push_back(1.0 - (i < L ? i * thr / L : a * (double)(i * i) + b * i + c));
      }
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

std::vector<std::string> list_samplers() {
  return {"euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp", "lcm", "er_sde", "unipc", "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m_sde_heun",
          "dpmpp_3m_sde", "heunpp2", "ipndm", "ab3", "res_multistep", "res_multistep_ancestral", "res_2s_ode", "res_3s_ode", "gradient_estimation", "seeds_2", "seeds_3", "exp_heun_2_x0",
          "exp_heun_2_x0_sde", "sa_solver", "sa_solver_pece"};
}
std::vector<std::string> list_schedulers() {
  return {"flowmatch", "simple", "normal", "sgm_uniform", "beta", "beta57", "karras", "exponential", "linear_quadratic", "ddim_uniform", "kl_optimal", "bong_tangent"};
}

// ---------------- samplers ----------------
bool sample(const SamplerParams& sp, const std::vector<float>& sig, std::vector<float>& x, Rng& rng,
            const Denoiser& model, const StepCallback& cb) {
  if (is_log_sampler(sp.sampler)) return sample_log(sp, sig, x, rng, model, cb);
  if (is_more_sampler(sp.sampler)) return sample_more(sp, sig, x, rng, model, cb);
  const size_t n = x.size();
  const int steps = (int)sig.size() - 1;
  std::vector<float> x0(n), old(n), x2(n), x02(n), noise(n);
  bool have_old = false;
  // UniPC (Zhao et al. 2023, arXiv 2302.04867) as Wan's pipelines run it (their FlowUniPCMultistepScheduler: order 2, B2(h),
  // data prediction, first order at both ends): each evaluation first corrects the step that led to it, then predicts the next
  const bool upc = sp.sampler == "unipc";
  std::vector<float> last, older;  // the corrected state the last step started from; its data prediction is `old`, before it `older`
  int order = 0;                   // the last step's
  auto lambda = [&](int i) { return log(1.0 - (double)sig[i]) - log((double)sig[i]); };
  for (int i = 0; i < steps; i++) {
    const float s = sig[i], sn = sig[i + 1];
    model(x, s, x0);
    if (sp.sampler == "euler" || sp.sampler == "ddim") {
      for (size_t k = 0; k < n; k++) {
        const float d = (x[k] - x0[k]) / s;
        x[k] += d * (sn - s);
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
    } else if (sp.sampler == "dpmpp") {
      // DPM-Solver++ (Lu et al. 2022, arXiv 2211.01095) 2M, midpoint, as Wan's pipelines run it (FlowDPMSolverMultistepScheduler): steps in the log-SNR of the
      // flow, log((1 - s) / s), where dpmpp_2m above takes -log(s); first order at both ends
      if (sn == 0.f) {
        x = x0;
      } else {
        const double ratio = (double)sn / s, em = 1 - ratio;
        const double h = i ? lambda(i + 1) - lambda(i) : 0, r = i ? (lambda(i) - lambda(i - 1)) / h : 0;  // (sigma 1: log-SNR -inf, r inf)
        const double c = have_old && std::isfinite(r) ? em / (2 * r) : 0;
        for (size_t k = 0; k < n; k++) x[k] = (float)(ratio * x[k] + em * x0[k] + (c ? c * (x0[k] - old[k]) : 0));
      }
      old = x0;
      have_old = true;
    } else if (sp.sampler == "lcm") {
      x = x0;
      if (sn > 0.f) {
        rng.normal(noise.data(), n);
        for (size_t k = 0; k < n; k++) x[k] = sn * noise[k] + (1 - sn) * x[k];
      }
    } else if (upc) {
      if (i > 0) {  // the step i - 1 -> i once more from its start, with the prediction made at its end
        const double st = s, ss = sig[i - 1], at = 1 - st, h = lambda(i) - lambda(i - 1), hh = -h, B = expm1(hh);
        double c1 = 0, c2 = 0.5;  // weights of (older - old) and (x0 - old)
        if (order == 2) {
          const double rk = (lambda(i - 2) - lambda(i - 1)) / h;
          const double p1 = B / hh - 1, b1 = p1 / B, b2 = 2 * (p1 / hh - 0.5) / B;
          const double r1 = std::isinf(rk) ? 0 : (b2 - b1) / (rk - 1);
          c1 = r1 == 0 ? 0 : r1 / rk;
          c2 = b1 - r1;
        }
        for (size_t k = 0; k < n; k++) {
          const double m0 = old[k];
          x[k] = (float)(st / ss * last[k] - at * B * (m0 + c2 * (x0[k] - m0) + (order == 2 ? c1 * (older[k] - m0) : 0.0)));
        }
      }
      last = x;
      const int ord = std::min({2, steps - i, i + 1});
      if (sn == 0.f) {
        x = x0;
      } else {
        const double at = 1 - (double)sn, h = lambda(i + 1) - lambda(i), B = expm1(-h);
        const double rk = ord == 2 ? (lambda(i - 1) - lambda(i)) / h : 1;
        for (size_t k = 0; k < n; k++) {
          const double m0 = x0[k], d1 = ord == 2 ? (old[k] - m0) / rk : 0.0;
          x[k] = (float)((double)sn / s * x[k] - at * B * (m0 + 0.5 * d1));
        }
      }
      order = ord;
      older = old;
      old = x0;
    } else {
      FAIL("unknown sampler %s", sp.sampler.c_str());
    }
    if (sp.after && sn != 0.f) sp.after(x);
    if (cb && !cb(i + 1, steps, x0)) return false;
  }
  return true;
}

}  // namespace korat
