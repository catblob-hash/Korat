// A sampler here is a Method: it is handed the picture seen at the start of each step and lays x down at the end of it. The walk over the schedule is the same for all.
// Every update is a sum of vectors with fp64 coefficients, rounded to fp32 once (sum_to).
#include "pipeline/samplers_log.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include "core/common.h"

namespace korat {
namespace {

using Vec = std::vector<float>;

struct Term { double c; const Vec* v; };

// out = the sum of c v; out may be one of the v
void sum_to(Vec& out, const std::vector<Term>& terms) {
  const size_t n = terms[0].v->size();
  out.resize(n);
  each_range(n, 16, [&](size_t a, size_t b) {
    double acc[512];  // (a short run at a time: one plain loop a term)
    for (size_t m; a < b; a += m) {
      m = std::min<size_t>(512, b - a);
      std::fill(acc, acc + m, 0.0);
      for (const Term& t : terms) {
        const float* v = t.v->data() + a;
        for (size_t j = 0; j < m; j++) acc[j] += t.c * v[j];
      }
      for (size_t j = 0; j < m; j++) out[a + j] = (float)acc[j];
    }
  });
}

double sq(double v) { return v * v; }

// half log-SNR of a noise level, and back
double log_snr(double s) { return log((1 - s) / s); }
double level_at(double l) { return 1 / (1 + exp(l)); }

// the noise level of the schedule with flow shift a (0: none) where a straight one has u
double shifted(double u, double a) {
  if (!(a > 0)) a = 1;
  return a * u / (1 + (a - 1) * u);
}

struct Step { size_t i, of; double s, t; };  // step i goes from noise level s to t

// what all samplers work with
struct Tools {
  const SamplerParams& sp;
  Rng& rng;
  const Denoiser& model;
  const double eta = sp.eta, k = sp.s_noise;

  void draw(Vec& n, size_t size) const {
    n.resize(size);
    rng.normal(n.data(), size);
  }
};

class Method {
 public:
  explicit Method(const Tools& tools) : with(tools) {}
  virtual ~Method() = default;
  // d has just been seen at (x, s): the place to correct both before the step
  virtual void settle(const Step&, Vec& /*x*/, Vec& /*d*/) {}
  // x from s to t > 0
  virtual void advance(const Step& at, Vec& x, const Vec& d) = 0;

 protected:
  const Tools with;
};

// ---------------- ancestral Euler ----------------

// back up to t from t * shrink: the picture's share grows to `clean` and carries the noise along, what then lacks of t's variance is new
Down back_up(double t, double shrink, double clean) {
  const double down = t * shrink, scale = clean / (1 - down);
  return {down, scale, sqrt(std::max(0.0, sq(t) - sq(down * scale)))};
}

class EulerAncestral : public Method {
 public:
  using Method::Method;
  void advance(const Step& at, Vec& x, const Vec& d) override {
    // (the shares in fp32, unlike flow_down's, and the clean picture first in the sum: the last bits of a seed's picture hang on both)
    const float s = (float)at.s, t = (float)at.t, eta = with.sp.eta;
    const float shrink = 1.f + (t / s - 1.f) * eta, clean = 1.f - t;
    const Down to = back_up(at.t, shrink, clean);
    const double keep = to.down / at.s;
    sum_to(x, {{1 - keep, &d}, {keep, &x}});
    if (!(eta > 0)) return;
    with.draw(n_, x.size());
    sum_to(n_, {{with.k, &n_}});
    sum_to(x, {{to.scale, &x}, {to.renoise, &n_}});
  }

 private:
  Vec n_;
};

// ---------------- refined exponential solver, two steps ----------------

// Zhang et al. 2023, Improved Order Analysis and Design of Exponential Integrator for Diffusion Models Sampling (arXiv 2308.02157). In l = -ln s, as for a model that only adds noise.
class ResMultistep : public Method {
 public:
  ResMultistep(const Tools& tools, bool ancestral) : Method(tools), eta_(ancestral ? tools.eta : 0) {}
  void advance(const Step& at, Vec& x, const Vec& d) override {
    const double s = at.s, t = at.t;
    const double up = std::min(t, eta_ * sqrt(sq(t) * (sq(s) - sq(t)) / sq(s))), down = sqrt(sq(t) - sq(up));
    const double len = log(s / down);  // (inf for down = 0)
    if (down > 0 && last_len_ > 0) {
      // the picture as a line in l through the last two seen; c: where the earlier one lies, in lengths of this step
      const double c = -last_len_ / len, p1 = expm1(-len) / -len, p2 = (p1 - 1) / -len;
      const double before = p2 / c, now = p1 - before;
      sum_to(x, {{exp(-len), &x}, {len * now, &d}, {len * before, &last_}});
    } else {
      sum_to(x, {{down / s, &x}, {1 - down / s, &d}});
    }
    if (up > 0) {
      with.draw(n_, x.size());
      sum_to(x, {{1, &x}, {with.k * up, &n_}});
    }
    last_ = d;
    last_len_ = len;
  }

 private:
  const double eta_;
  double last_len_ = 0;  // 0: no step yet, or one that says nothing
  Vec last_, n_;
};

// ---------------- ER-SDE ----------------

// Cui et al. 2023, Elucidating the Solution Space of Extended Reverse-Time SDE for Diffusion Models (arXiv 2309.06169): the third-order Taylor solver for data prediction
// with their noise scaling function SDE_5. Follows the authors' program ER-SDE-Solver (MIT licence).
class ErSde : public Method {
 public:
  using Method::Method;
  void advance(const Step& at, Vec& x, const Vec& d) override {
    const double a = 1 - at.t, ys = at.s / (1 - at.s), yt = at.t / a, dy = yt - ys;
    const double ft = f(yt), r = ft / f(ys);
    sum_to(x, {{a / (1 - at.s) * r, &x}, {a * (1 - r), &d}});

    if (seen_ > 0) {
      double int0 = 0, int1 = 0;  // of 1 / f and (y - ys) / f from yt to ys
      for (int j = 0; j < kParts; j++) {
        const double y = yt - dy * j / kParts, w = -dy / kParts / f(y);
        int0 += w;
        int1 += w * (y - ys);
      }
      // the picture's slope and curve in y by divided differences, written out as weights of the pictures themselves (0: this one, 1 and 2: those before)
      const double slope = a * (dy + int0 * ft), g01 = 1 / (ys - y1_);
      double w0 = slope * g01, w1 = -w0, w2 = 0;
      if (seen_ > 1) {
        const double curve = a * (sq(dy) / 2 + int1 * ft) / ((ys - y2_) / 2), g12 = 1 / (y1_ - y2_);
        w0 += curve * g01;
        w1 -= curve * (g01 + g12);
        w2 = curve * g12;
      }
      std::vector<Term> sum = {{1, &x}, {w0, &d}, {w1, &d1_}};
      if (seen_ > 1) sum.push_back({w2, &d2_});
      sum_to(x, sum);
    }

    if (with.k > 0) {
      with.draw(n_, x.size());
      sum_to(x, {{1, &x}, {a * with.k * sqrt(std::max(0.0, sq(yt) - sq(ys) * sq(r))), &n_}});
    }
    d2_.swap(d1_);
    d1_ = d;
    y2_ = y1_;
    y1_ = ys;
    seen_++;
  }

 private:
  static constexpr int kParts = 200;
  static double f(double y) { return y * (exp(pow(y, 0.3)) + 10); }

  size_t seen_ = 0;  // pictures before this step's
  double y1_ = 0, y2_ = 0;
  Vec d1_, d2_, n_;
};

// ---------------- SEEDS and exponential Heun ----------------

// One Ornstein-Uhlenbeck path of unit variance along a step, starting from 0: kept as its draws and the coefficient each has by now, so that a state takes them in with one rounding.
class OuPath {
 public:
  OuPath(const Tools& tools, double speed, size_t size) : with_(tools), speed_(speed), size_(size) {}
  // on to the part r of the step
  void go(double r) {
    if (!(r > at_)) return;
    const double run = (r - at_) * speed_;
    for (double& c : c_) c *= exp(-run);
    c_.push_back(sqrt(-expm1(-2 * run)));
    n_.emplace_back();
    with_.draw(n_.back(), size_);
    at_ = r;
  }
  void add(std::vector<Term>& sum, double by) const {
    for (size_t j = 0; j < c_.size(); j++) sum.push_back({by * c_[j], &n_[j]});
  }

 private:
  const Tools& with_;
  const double speed_;
  const size_t size_;
  double at_ = 0;
  std::vector<double> c_;
  std::vector<Vec> n_;
};

// Gonzalez et al. 2023, SEEDS: Exponential SDE Solvers for Fast High-Quality Sampling from Diffusion Models (arXiv 2305.14267), data prediction.
class Seeds : public Method {
 public:
  // a stage reaches the part r of the step from the pictures seen so far; the weights sum to e^(-r H) - 1
  struct Stage { double r; std::vector<double> w; };
  using Plan = std::vector<Stage> (*)(double H);  // H: the step's length in half log-SNR times 1 + strength

  Seeds(const Tools& tools, Plan plan, bool noise) : Method(tools), plan_(plan), strength_(noise ? tools.eta : 0) {}

  void advance(const Step& at, Vec& x, const Vec& d) override {
    const double from = log_snr(at.s), h = log_snr(at.t) - from;
    const bool noisy = strength_ > 0 && with.k > 0;
    const std::vector<Stage> stages = plan_(h * (1 + strength_));
    OuPath path(with, h * strength_, x.size());
    std::vector<Vec> inner(stages.size() - 1, Vec(x.size()));  // pictures seen on the way
    for (size_t j = 0; j < stages.size(); j++) {
      const Stage& to = stages[j];
      const double m = to.r == 1 ? at.t : level_at(from + to.r * h);
      std::vector<Term> sum = {{m / at.s * exp(-to.r * h * strength_), &x}};
      for (size_t p = 0; p < to.w.size(); p++)
        if (to.w[p] != 0) sum.push_back({-(1 - m) * to.w[p], p ? &inner[p - 1] : &d});
      if (noisy) {
        path.go(to.r);
        path.add(sum, m * with.k);
      }
      sum_to(state_, sum);
      if (j < inner.size()) with.model(state_, (float)m, inner[j]);
    }
    x.swap(state_);
  }

  static std::vector<Stage> two(double H) { return {{0.5, {expm1(-H / 2)}}, {1, {0, expm1(-H)}}}; }
  static std::vector<Stage> heun(double H) {
    const double b = ramp(-H);
    return {{1, {expm1(-H)}}, {1, {expm1(-H) - b, b}}};
  }
  static std::vector<Stage> three(double H) {
    const double r1 = 1.0 / 3, r2 = 2.0 / 3, b = r2 / r1 * ramp(-r2 * H), c = ramp(-H) / r2;
    return {{r1, {expm1(-r1 * H)}}, {r2, {expm1(-r2 * H) - b, b}}, {1, {expm1(-H) - c, 0, c}}};
  }

 private:
  // weight of the change of a picture that grows evenly over the stage
  static double ramp(double v) { return (expm1(v) - v) / v; }

  const Plan plan_;
  const double strength_;
  Vec state_;
};

// ---------------- stochastic Adams ----------------

// Stochastic Adams' weights of the data predictions at `at` (half log-SNRs, oldest first) for the step s -> t at noise strength tau: alpha_t (1 + tau^2) times the integral
// of e^((1 + tau^2)(x - t)) l_j(x) over it, l_j by its moments (integration by parts) and a solve of the Vandermonde system
std::vector<double> adams(const std::vector<double>& at, double s, double t, double tau, double alpha) {
  const int n = (int)at.size();
  const double m = 1 + tau * tau, e = exp(-m * (t - s));
  // (about t: the powers stay small and the system well set)
  std::vector<double> mom(n), a(n * n), w(n);
  for (int p = 0; p < n; p++) mom[p] = (p == 0 ? 1.0 : 0.0) - pow(s - t, p) * e - (p ? p / m * mom[p - 1] : 0.0);
  for (int p = 0; p < n; p++)
    for (int j = 0; j < n; j++) a[p * n + j] = pow(at[j] - t, p);
  for (int c = 0; c < n; c++) {  // Gauss with row pivots
    int r = c;
    for (int i = c + 1; i < n; i++)
      if (fabs(a[i * n + c]) > fabs(a[r * n + c])) r = i;
    for (int j = 0; j < n; j++) std::swap(a[c * n + j], a[r * n + j]);
    std::swap(mom[c], mom[r]);
    for (int i = 0; i < n; i++) {
      if (i == c) continue;
      const double f = a[i * n + c] / a[c * n + c];
      for (int j = c; j < n; j++) a[i * n + j] -= f * a[c * n + j];
      mom[i] -= f * mom[c];
    }
  }
  for (int j = 0; j < n; j++) w[j] = alpha * mom[j] / a[j * n + j];
  return w;
}

// Xue et al. 2023, SA-Solver: Stochastic Adams Solver for Fast Sampling of Diffusion Models (arXiv 2309.05019): predictor of order 3, corrector of order 4, data prediction.
// Follows the steps of the authors' program SA-Solver (MIT licence).
class StochasticAdams : public Method {
 public:
  // twice: the model looks again at the corrected state
  StochasticAdams(const Tools& tools, bool to_zero, bool twice)
      : Method(tools), to_zero_(to_zero), twice_(twice), noise_from_(shifted(0.8, tools.sp.shift)), noise_to_(shifted(0.2, tools.sp.shift)) {}

  void settle(const Step& at, Vec& x, Vec& d) override {
    seen_.push_back({log_snr(at.s), d});
    if (at.i == 0 || (at.t == 0 && !twice_)) return;
    lay(x, order(4, at.of - at.i));
    if (!twice_) return;
    with.model(x, (float)at.s, d);
    seen_.back().d = d;
  }

  void advance(const Step& at, Vec& x, const Vec&) override {
    if (seen_.size() > 3) seen_.erase(seen_.begin());
    z_.swap(x);
    leg_ = {at.s, at.t, at.t >= noise_to_ && at.t <= noise_from_ ? 1.0 : 0.0};
    noisy_ = leg_.tau > 0 && with.k > 0;
    if (noisy_) {
      with.draw(n_, z_.size());
      sum_to(n_, {{at.t * sqrt(-expm1(-2 * sq(leg_.tau) * (log_snr(at.t) - log_snr(at.s)))) * with.k, &n_}});
    }
    lay(x, order(3, at.of - 1 - at.i));
  }

 private:
  struct Seen { double l; Vec d; };
  struct Leg { double s, t, tau; };

  // pictures to use: at most `most`, no more than are there; towards a clean end fewer and fewer
  size_t order(size_t most, size_t left) const { return std::min({most, seen_.size(), to_zero_ ? left : most}); }

  // x at the end of the leg, from the settled state at its start and the last `count` pictures
  void lay(Vec& x, size_t count) const {
    const double from = log_snr(leg_.s), to = log_snr(leg_.t);
    const size_t first = seen_.size() - count;
    std::vector<double> at;
    for (size_t j = first; j < seen_.size(); j++) at.push_back(seen_[j].l);
    const std::vector<double> w = adams(at, from, to, leg_.tau, 1 - leg_.t);
    std::vector<Term> sum = {{leg_.t / leg_.s * exp(-sq(leg_.tau) * (to - from)), &z_}};
    for (size_t j = 0; j < count; j++) sum.push_back({w[j], &seen_[first + j].d});
    if (noisy_) sum.push_back({1, &n_});
    sum_to(x, sum);
  }

  const bool to_zero_, twice_;
  const double noise_from_, noise_to_;  // noise is put in at the levels between
  std::vector<Seen> seen_;              // oldest first
  Leg leg_{};                           // the step last made, for the corrector to make again
  Vec z_, n_;                           // its settled start and its noise
  bool noisy_ = false;
};

std::unique_ptr<Method> make_method(const std::string& name, const Tools& tools, bool to_zero) {
  if (name == "euler_ancestral") return std::make_unique<EulerAncestral>(tools);
  if (name == "res_multistep") return std::make_unique<ResMultistep>(tools, false);
  if (name == "res_multistep_ancestral") return std::make_unique<ResMultistep>(tools, true);
  if (name == "er_sde") return std::make_unique<ErSde>(tools);
  if (name == "exp_heun_2_x0") return std::make_unique<Seeds>(tools, Seeds::heun, false);
  if (name == "exp_heun_2_x0_sde") return std::make_unique<Seeds>(tools, Seeds::heun, true);
  if (name == "seeds_2") return std::make_unique<Seeds>(tools, Seeds::two, true);
  if (name == "seeds_3") return std::make_unique<Seeds>(tools, Seeds::three, true);
  if (name == "sa_solver") return std::make_unique<StochasticAdams>(tools, to_zero, false);
  if (name == "sa_solver_pece") return std::make_unique<StochasticAdams>(tools, to_zero, true);
  FAIL("unknown sampler %s", name.c_str());
}

}  // namespace

const std::vector<std::string>& log_samplers() {
  static const std::vector<std::string> names = {"euler_ancestral", "res_multistep", "res_multistep_ancestral", "er_sde", "exp_heun_2_x0", "exp_heun_2_x0_sde", "seeds_2", "seeds_3",
                                                 "sa_solver", "sa_solver_pece"};
  return names;
}

bool is_log_sampler(const std::string& name) {
  const auto& all = log_samplers();
  return std::find(all.begin(), all.end(), name) != all.end();
}

Down flow_down(double s, double t, double eta) { return back_up(t, 1 + (t / s - 1) * eta, 1 - t); }

bool sample_log(const SamplerParams& sp, const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng, const Denoiser& model, const StepCallback& cb) {
  if (sigmas.size() < 2) return true;
  const size_t steps = sigmas.size() - 1;
  const bool res = sp.sampler == "res_multistep" || sp.sampler == "res_multistep_ancestral", euler = sp.sampler == "euler_ancestral";
  const bool put_back = sp.after && (euler || sp.sampler == "er_sde");

  std::vector<float> level = sigmas;
  if (level[0] == 1 && !res && !euler) level[0] = (float)shifted(1 - 1e-4, sp.shift);  // (pure noise has no finite log-SNR)

  const auto method = make_method(sp.sampler, Tools{sp, rng, model}, level.back() == 0);
  Vec d(x.size());  // (the model writes into it as it is)
  for (size_t i = 0; i < steps; i++) {
    const Step at{i, steps, level[i], level[i + 1]};
    model(x, level[i], d);
    method->settle(at, x, d);
    if (at.t == 0) {
      x = d;
    } else {
      method->advance(at, x, d);
      if (put_back) sp.after(x);
    }
    if (cb && !cb((int)i + 1, (int)steps, d)) return false;
  }
  return true;
}

}  // namespace korat
