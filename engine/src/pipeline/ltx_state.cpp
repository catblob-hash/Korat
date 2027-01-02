#include "pipeline/ltx_state.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "core/common.h"

namespace korat {

LtxLatent LtxLatent::cut(int from, int n) const {
  if (from < 0 || n < 0 || from + n > f) FAIL("LTX: latent frames %d .. %d of %d", from, from + n, f);
  return {n, h, w, std::vector<float>(x.begin() + from * frame(), x.begin() + (from + n) * frame())};
}
LtxLatent LtxLatent::joined(const std::vector<LtxLatent>& parts) {
  LtxLatent o;
  for (const LtxLatent& p : parts) {
    if (!p) continue;
    if (o && (o.h != p.h || o.w != p.w)) FAIL("LTX: latents of two sizes");
    o.h = p.h; o.w = p.w; o.f += p.f;
    o.x.insert(o.x.end(), p.x.begin(), p.x.end());
  }
  return o;
}

LtxState::LtxState(int f, int h, int w, float fps, int na, const LtxLatent& from, const std::vector<float>& sound) : fps_(fps), f_(f), h_(h), w_(w), M0_(f * h * w), N0_(na) {
  if (f < 0 || na < 0 || (f && (h < 1 || w < 1)) || (!f && !na) || !(fps > 0)) FAIL("LTX: nothing to make");
  if (from && (from.f != f || from.h != h || from.w != w)) FAIL("LTX: latents of %d x %d x %d for a video of %d x %d x %d", from.f, from.h, from.w, f, h, w);
  if (!sound.empty() && sound.size() != (size_t)na * ZC) FAIL("LTX: %zu values of sound where %d tokens were to come", sound.size(), na);
  M_ = M0_; N_ = N0_;
  x.assign(values(), 0.f);
  if (from) std::copy(from.x.begin(), from.x.end(), x.begin());
  std::copy(sound.begin(), sound.end(), x.begin() + (size_t)M_ * ZC);
  clean_ = x;
  m_.assign(M_ + N_, 1.f);
  if (f) {
    LtxClip c;
    c.f = f; c.h = h; c.w = w; c.t = LtxDiT::times(f, fps);
    clips_.push_back(c);
  }
  if (na) {
    LtxSound s;
    s.t = LtxDiT::audio_times(na);
    sounds_.push_back(s);
  }
}

static float strength_of(float s) {
  if (!(s >= 0.f && s <= 1.f)) FAIL("a strength of %g (0 .. 1)", s);
  return 1.f - s;
}

void LtxState::replace(const LtxLatent& z, float strength, int at) {
  if (z.h != h_ || z.w != w_ || at < 0 || at + z.f > f_) FAIL("LTX: latents of %d x %d x %d do not go into frame %d of %d x %d x %d", z.f, z.h, z.w, at, f_, h_, w_);
  const size_t r0 = (size_t)at * h_ * w_, n = (size_t)z.f * h_ * w_;
  std::copy(z.x.begin(), z.x.end(), clean_.begin() + r0 * ZC);
  std::fill_n(m_.begin() + r0, n, strength_of(strength));
}
void LtxState::replace_sound(const float* z, int n, float strength, int at) {
  if (at < 0 || n < 0 || at + n > N0_) FAIL("LTX: sound tokens %d .. %d of %d", at, at + n, N0_);
  std::copy_n(z, (size_t)n * ZC, clean_.begin() + (size_t)(M_ + at) * ZC);
  std::fill_n(m_.begin() + M_ + at, n, strength_of(strength));
}

// tokens behind the pictures' last ones
void LtxState::add(LtxClip c, const std::vector<float>& clean, const std::vector<float>& latent) {
  const int n = c.rows();
  const size_t at = (size_t)M_ * ZC;
  if (clean.size() != (size_t)n * ZC || latent.size() != clean.size()) FAIL("internal: a clip of %zu values", clean.size());
  clean_.insert(clean_.begin() + at, clean.begin(), clean.end());
  x.insert(x.begin() + at, latent.begin(), latent.end());
  std::vector<float> m(n);
  for (int i = 0; i < n; i++) m[i] = c.mask_at(i);
  m_.insert(m_.begin() + M_, m.begin(), m.end());
  M_ += n;
  clips_.push_back(std::move(c));
}

void LtxState::guide(const LtxLatent& z, float strength, int at) {
  LtxClip c;
  c.f = z.f; c.h = z.h; c.w = z.w;
  c.mask = {strength_of(strength)};

  if (z.f == 1) c.t = {((float)at / fps_ + (float)(at + 1) / fps_) / 2.f};
  else if (at == 0) c.t = LtxDiT::times(z.f, fps_);
  else
    for (int i = 0; i < z.f; i++) c.t.push_back(((float)(at + 8 * i) / fps_ + (float)(at + 8 * i + 8) / fps_) / 2.f);
  add(c, z.x, std::vector<float>(z.x.size(), 0.f));
}

void LtxState::reference(const LtxLatent& z, float strength, int space, int every, int skip, int at, std::vector<float> attention) {
  if (space < 1 || every < 1 || skip < 0) FAIL("LTX: a guide 1 / %d of the size, every %d frames", space, every);
  if (skip >= z.f) return;
  LtxClip c;
  c.f = z.f - skip; c.h = z.h; c.w = z.w; c.space = space;
  c.mask = {strength_of(strength)};
  c.attention = std::move(attention);

  const float rate = fps_ / (float)every, first = 1.f / fps_;
  for (int i = skip; i < z.f; i++) {
    float a = std::max(0.f, (float)(i * 8 + 1 - 8)) / rate, b = std::max(0.f, (float)((i + 1) * 8 + 1 - 8)) / rate;
    if (every != 1) a = std::max(0.f, a - (float)(every - 1) * first), b = std::max(0.f, b - (float)(every - 1) * first);
    c.t.push_back(((float)at / fps_ + a + (float)at / fps_ + b) / 2.f);
  }
  const std::vector<float> v(z.x.begin() + skip * z.frame(), z.x.end());
  add(c, v, std::vector<float>(v.size(), 0.f));
}

void LtxState::slots(const std::vector<int>& at, const LtxLatent& from) {
  if (at.empty()) return;
  if (slot0_ >= 0) FAIL("internal: keyframe slots twice");
  if (from && (from.f != (int)at.size() || from.h != h_ || from.w != w_)) FAIL("LTX: %d x %d x %d latents for %zu keyframes of %d x %d", from.f, from.h, from.w, at.size(), h_, w_);
  LtxClip c;
  c.f = (int)at.size(); c.h = h_; c.w = w_; c.key = true;
  for (size_t i = 0; i < at.size(); i++) {
    if (at[i] < 0 || at[i] > (f_ - 1) * 8 || (i && at[i] <= at[i - 1])) FAIL("LTX: a keyframe at %d of %d frames", at[i], (f_ - 1) * 8 + 1);
    c.t.push_back(((float)at[i] / fps_ + (float)(at[i] + 1) / fps_) / 2.f);
  }
  slot0_ = M_;
  slots_ = at;
  const size_t n = (size_t)c.rows() * ZC;
  add(c, std::vector<float>(n, 0.f), from ? from.x : std::vector<float>(n, 0.f));
}

void LtxState::region(bool video, bool sound, float from, float to) {
  if (!(from < to)) FAIL("LTX: from %g to %g seconds", from, to);

  for (int i = 0; i < f_ && video; i++) {
    const float a = std::max(0.f, (float)(i * 8 + 1 - 8)) / fps_, b = std::max(0.f, (float)((i + 1) * 8 + 1 - 8)) / fps_;
    std::fill_n(m_.begin() + (size_t)i * h_ * w_, h_ * w_, b > from && a < to ? 1.f : 0.f);
  }
  for (int i = 0; i < N0_ && sound; i++) {
    const float a = std::max(0.f, (float)(i * 4 + 1 - 4)) * 160.f / 16000.f, b = std::max(0.f, (float)((i + 1) * 4 + 1 - 4)) * 160.f / 16000.f;
    m_[M_ + i] = b > from && a < to ? 1.f : 0.f;
  }
}
void LtxState::region(const std::vector<float>& mask) {
  if (mask.size() != (size_t)M0_) FAIL("LTX: a mask of %zu places for %d", mask.size(), M0_);
  for (int i = 0; i < M0_; i++) m_[i] = std::min(m_[i], std::clamp(mask[i], 0.f, 1.f));
}

void LtxState::voice(const float* z, int n, float strength, float gap) {
  if (n < 1 || !N0_) FAIL("LTX: a voice of %d tokens", n);
  LtxSound s;

  const float len = std::max(0.f, (float)(n * 4 + 1 - 4)) * 160.f / 16000.f;
  for (int i = 0; i < n; i++) {
    const float a = std::max(0.f, (float)(i * 4 + 1 - 4)) * 160.f / 16000.f - len - gap, b = std::max(0.f, (float)((i + 1) * 4 + 1 - 4)) * 160.f / 16000.f - len - gap;
    s.t.push_back((a + b) / 2.f);
  }
  s.mask = {strength_of(strength)};
  clean_.insert(clean_.end(), z, z + (size_t)n * ZC);
  x.resize(x.size() + (size_t)n * ZC, 0.f);
  m_.resize(m_.size() + n, s.mask[0]);
  N_ += n;
  sounds_.push_back(std::move(s));
}

void LtxState::noise(Rng& rng, float sv, float sa) {
  // the own tokens' masks go to the network with their clip
  if (M0_ && std::any_of(m_.begin(), m_.begin() + M0_, [](float v) { return v != 1.f; })) clips_[0].mask.assign(m_.begin(), m_.begin() + M0_);
  if (N0_ && std::any_of(m_.begin() + M_, m_.begin() + M_ + N0_, [](float v) { return v != 1.f; })) sounds_[0].mask.assign(m_.begin() + M_, m_.begin() + M_ + N0_);
  std::vector<float> e((size_t)(M0_ + N0_) * ZC), more((size_t)(M_ - M0_ + N_ - N0_) * ZC);
  rng.normal(e.data(), e.size());
  if (!more.empty()) rng.normal(more.data(), more.size());
  auto lay = [&](size_t to, size_t n, const float* z, float s) {
    for (size_t k = 0; k < n * ZC; k++) {
      float& v = x[to * ZC + k];
      v = s >= 1.f ? z[k] : v == 0.f ? s * z[k] : (1.f - s) * v + s * z[k];
    }
  };
  if (!still_v) {
    lay(0, M0_, e.data(), sv);
    lay(M0_, M_ - M0_, more.data(), sv);
  }
  if (!still_a) {
    lay(M_, N0_, e.data() + (size_t)M0_ * ZC, sa);
    lay(M_ + N0_, N_ - N0_, more.data() + (size_t)(M_ - M0_) * ZC, sa);
  }
  given(x);
  if (still_v) std::copy(clean_.begin(), clean_.begin() + (size_t)M_ * ZC, x.begin()), std::fill_n(m_.begin(), M_, 0.f);
  if (still_a) std::copy(clean_.begin() + (size_t)M_ * ZC, clean_.end(), x.begin() + (size_t)M_ * ZC), std::fill_n(m_.begin() + M_, N_, 0.f);
}

void LtxState::given(std::vector<float>& v) const {
  each_range(m_.size(), 512, [&](size_t a, size_t b) {
    for (size_t t = a; t < b; t++) {
      const float m = m_[t];
      if (m == 1.f) continue;
      float* o = v.data() + t * ZC;
      const float* c = clean_.data() + t * ZC;
      if (m == 0.f) memcpy(o, c, ZC * 4);
      else
        for (int k = 0; k < ZC; k++) o[k] = o[k] * m + c[k] * (1.f - m);
    }
  });
}
void LtxState::given_whole(std::vector<float>& v) const {
  for (size_t t = 0; t < m_.size(); t++)
    if (m_[t] == 0.f) memcpy(v.data() + t * ZC, clean_.data() + t * ZC, ZC * 4);
}
void LtxState::denoised(const std::vector<float>& in, const std::vector<float>& v, float sigma, std::vector<float>& x0) const {
  x0.resize(in.size());
  each_range(m_.size(), 512, [&](size_t a, size_t b) {
    for (size_t t = a; t < b; t++) {
      const float s = m_[t] == 1.f ? sigma : m_[t] * sigma;
      for (size_t k = t * ZC; k < (t + 1) * ZC; k++) x0[k] = in[k] - s * v[k];
    }
  });
}
std::vector<float> LtxState::masks() const {
  std::vector<float> o;
  for (float m : m_)
    if (std::find(o.begin(), o.end(), m) == o.end() && o.size() < 64) o.push_back(m);
  return o;
}

LtxLatent LtxState::video() const {
  return {f_, h_, w_, std::vector<float>(x.begin(), x.begin() + (size_t)M0_ * ZC)};
}
std::vector<float> LtxState::sound() const { return std::vector<float>(x.begin() + (size_t)M_ * ZC, x.begin() + (size_t)(M_ + N0_) * ZC); }
LtxLatent LtxState::made() const {
  if (slot0_ < 0) return {};
  const size_t a = (size_t)slot0_ * ZC, n = slots_.size() * h_ * w_ * ZC;
  return {(int)slots_.size(), h_, w_, std::vector<float>(x.begin() + a, x.begin() + a + n)};
}

// ---------------- samplers ----------------
int ltx_evaluations(const std::string& s, int steps) { return s == "res_2s" ? 2 * steps + 1 : steps; }


static void even_noise(Rng& rng, const LtxState& s, std::vector<float>& z) {
  z.resize(s.values());
  rng.normal(z.data(), z.size());
  const size_t nv = (size_t)s.M() * LtxState::ZC;
  for (int a = 0; a < 2; a++) {
    const size_t b = a ? nv : 0, e = a ? z.size() : nv;
    if (e - b < 2) continue;
    double m = 0, q = 0;
    for (size_t k = b; k < e; k++) m += z[k];
    m /= (double)(e - b);
    for (size_t k = b; k < e; k++) q += (z[k] - m) * (z[k] - m);
    const double sd = sqrt(q / (double)(e - b - 1));
    for (size_t k = b; k < e; k++) z[k] = (float)((z[k] - m) / sd);
  }
}


static bool res_2s(const std::vector<float>& sigmas, LtxState& s, Rng& rng, float eta, const LtxEval& eval, const StepCallback& cb) {
  const size_t n = s.values();
  const int steps = (int)sigmas.size() - 1;
  std::vector<float> sg = sigmas;
  const bool ends = sg.back() == 0.f;
  if (ends) sg.back() = 0.0011f, sg.push_back(0.f);
  std::vector<double> x0(n), e1(n), mid(n), next(n);
  std::vector<float> d1, d2, z, xm(n);
  auto phi = [](int j, double z) {
    if (fabs(z) < 1e-10) return j == 1 ? 1.0 : 0.5;
    return j == 1 ? (exp(z) - 1) / z : (exp(z) - 1 - z) / (z * z);
  };
  // Res2sDiffusionStep: from a to b, noise again up to b's level
  auto again = [&](const std::vector<double>& from, std::vector<double>& to, double a, double b, double eta) {
    even_noise(rng, s, z);
    const double up = std::min(b * eta, b * 0.9999), rest = sqrt(std::max(0.0, b * b - up * up)), ratio = 1 - b + rest, down = rest / ratio;
    if (up != 0 && b != 0)
      for (size_t k = 0; k < n; k++) {
        const double e = (from[k] - to[k]) / (a - b);
        to[k] = ratio * (from[k] - a * e + down * e) + up * z[k];
      }
    std::vector<float> t(to.begin(), to.end());
    s.given(t);
    for (size_t k = 0; k < n; k++) to[k] = t[k];
  };
  for (int i = 0; i < steps; i++) {
    const double a = sg[i], b = sg[i + 1], h = -log(b / a), sub = sqrt(a * b);
    eval(s.x, sg[i], d1, nullptr);
    const double a21 = 0.5 * phi(1, -h * 0.5), b2 = phi(2, -h) / 0.5, b1 = phi(1, -h) - b2;
    for (size_t k = 0; k < n; k++) {
      x0[k] = s.x[k];
      e1[k] = d1[k] - x0[k];
      mid[k] = x0[k] + h * a21 * e1[k];
    }
    again(x0, mid, a, sub, 0.5);
    if (h < 0.5 && a > 0.03)
      each_range(n, 1024, [&](size_t p, size_t q) {
        for (size_t k = p; k < q; k++)
          for (int r = 0; r < 100; r++) {
            x0[k] = mid[k] - h * a21 * e1[k];
            e1[k] = d1[k] - x0[k];
          }
      });
    for (size_t k = 0; k < n; k++) xm[k] = (float)mid[k];
    eval(xm, (float)sub, d2, nullptr);
    for (size_t k = 0; k < n; k++) next[k] = x0[k] + h * (b1 * e1[k] + b2 * (d2[k] - x0[k]));
    again(x0, next, a, b, eta);
    for (size_t k = 0; k < n; k++) s.x[k] = (float)next[k];
    if (cb && !cb(i + 1, steps, d2)) return false;
  }
  if (ends) {
    eval(s.x, sg[steps], d1, nullptr);
    s.x = d1;
  }
  return true;
}

bool ltx_sample(const SamplerParams& sp, const std::vector<float>& sg, LtxState& s, Rng& rng, const LtxEval& eval, const StepCallback& cb) {
  const size_t n = s.values();
  const int steps = (int)sg.size() - 1;
  if (sp.sampler == "res_2s") return res_2s(sg, s, rng, sp.eta, eval, cb);
  std::vector<float> x0, un, z;
  if (sp.sampler == "euler_cfg_pp") {
    for (int i = 0; i < steps; i++) {
      eval(s.x, sg[i], x0, &un);
      if (sg[i + 1] == 0.f) {
        s.x = x0;
      } else {
        const float eps = 1.1920929e-7f, as = std::max(eps, 1.f - sg[i]), at = std::max(eps, 1.f - sg[i + 1]);
        const float from = sg[i] / as, to = sg[i + 1] / at;
        const float up = sp.eta ? std::min(to, sp.eta * sqrtf(to * to * std::max(0.f, from * from - to * to) / (from * from))) : 0.f, down = at * sqrtf(std::max(0.f, to * to - up * up));
        const bool more = sp.eta > 0.f && sp.s_noise > 0.f;
        if (more) z.resize(n), rng.normal(z.data(), n);
        for (size_t k = 0; k < n; k++) {
          const float d = (s.x[k] - as * un[k]) / sg[i];
          s.x[k] = at * x0[k] + down * d + (more ? at * z[k] * sp.s_noise * up : 0.f);
        }
        if (more) s.given(s.x);
      }
      if (cb && !cb(i + 1, steps, x0)) return false;
    }
    return true;
  }
  SamplerParams q = sp;
  if (sp.sampler == "euler_ancestral" && sp.eta > 0.f) q.after = [&](std::vector<float>& v) { s.given(v); };  // (behind new noise what is given is put back)
  return sample(q, sg, s.x, rng, [&](const std::vector<float>& x, float sigma, std::vector<float>& o) { eval(x, sigma, o, nullptr); }, cb);
}

// ---------------- windows ----------------
namespace {
struct Span { int a, b, up, down; float at(int i) const { return (i - a < up ? (float)(i - a + 1) / (float)(up + 1) : 1.f) * (b - 1 - i < down ? (float)(b - i) / (float)(down + 1) : 1.f); } };
std::vector<Span> pinned(int n, int size, int lap) {
  if (n <= size) return {{0, n, 0, 0}};
  if (lap < 0 || lap * 2 > size) FAIL("tiles of %d places that share %d", size, lap);
  const int limit = std::max(2, 1 + (n - size) / ((size + 1) / 2));
  int k = 2;
  while (k < limit && k * size - n < lap * (k - 1)) k++;
  const int step = (n - size) / (k - 1), rest = (n - size) % (k - 1);
  std::vector<int> o{0};
  for (int i = 0; i + 1 < k; i++) o.push_back(o.back() + step + (i < rest));
  std::vector<Span> v;
  for (int i = 0; i < k; i++) v.push_back({o[i], o[i] + size, i ? o[i - 1] + size - o[i] : 0, i + 1 < k ? o[i] + size - o[i + 1] : 0});
  return v;
}
std::vector<Span> counted_spans(int n, int k, int lap) {
  if (k <= 1 || n < k) return {{0, n, 0, 0}};
  lap = std::min(lap, n - k);
  const int all = n + lap * (k - 1), size = all / k, rest = all % k;
  std::vector<Span> v;
  for (int i = 0; i < k; i++) {
    const int a = i * (size - lap) + std::min(i, rest);
    v.push_back({a, a + size + (i < rest), i ? lap : 0, i + 1 < k ? lap : 0});
  }
  return v;
}
}  // namespace

std::vector<LtxState::Cut> LtxState::cuts(int height, int width, int lap_h, int lap_w, bool counted) const {
  std::vector<Cut> o;
  std::vector<int> kept(M_, 0);
  for (const Span& y : counted ? counted_spans(h_, height, lap_h) : pinned(h_, height, lap_h))
    for (const Span& x : counted ? counted_spans(w_, width, lap_w) : pinned(w_, width, lap_w)) {
      Cut c{y.a, y.b, x.a, x.b, {}, {}, {}};
      int at = 0;
      for (size_t k = 0; k < clips_.size(); k++) {
        const LtxClip& q = clips_[k];
        const int s = q.space;
        // (a clip before the video: whole)
        const bool all = k && !q.t.empty() && q.t[0] < 0.f;
        const int ha = all ? 0 : std::min(q.h, y.a / s), hb = all ? q.h : std::min(q.h, (y.b + s - 1) / s), wa = all ? 0 : std::min(q.w, x.a / s), wb = all ? q.w : std::min(q.w, (x.b + s - 1) / s);
        if (ha < hb && wa < wb) {
          LtxClip p = q;
          p.h = hb - ha; p.w = wb - wa;
          p.y0 = q.y0 + (float)(32 * (s * ha - y.a)); p.x0 = q.x0 + (float)(32 * (s * wa - x.a));
          const bool many = q.mask.size() != 1 && q.mask.size() != (size_t)q.f, look = q.attention.size() != 1;
          if (many) p.mask.clear();
          if (look) p.attention.clear();
          for (int f = 0; f < q.f; f++)
            for (int i = ha; i < hb; i++)
              for (int j = wa; j < wb; j++) {
                const int t = (f * q.h + i) * q.w + j;
                if (many) p.mask.push_back(q.mask[t]);
                if (look) p.attention.push_back(q.attention[t]);
                c.tokens.push_back(at + t);
                c.weight.push_back(k ? 1.f : y.at(i) * x.at(j));
                kept[at + t]++;
              }
          c.clips.push_back(std::move(p));
        }
        at += q.rows();
      }
      o.push_back(std::move(c));
    }
  for (Cut& c : o)
    for (size_t i = 0; i < c.tokens.size(); i++)
      if (c.tokens[i] >= M0_) c.weight[i] = 1.f / (float)kept[c.tokens[i]];
  return o;
}

std::vector<LtxWindow> ltx_windows(int F, int size, int carry) {
  if (F < 1 || (F - 1) % 8) FAIL("internal: a video of %d frames", F);
  if (size <= 0 || size >= F) return {{0, F, 0}};
  if ((size - 1) % 8 || carry < 17 || (carry - 1) % 8 || carry >= size) FAIL("windows of %d frames, %d of them carried on (both 1 + 8 k, at least 17 carried)", size, carry);

  const int lf = (F - 1) / 8 + 1, ls = (size - 1) / 8 + 1, lc = (carry - 1) / 8 + 1, more = ls - lc, full = (lf - ls) / more, rest = (lf - ls) % more;
  std::vector<LtxWindow> o{{0, size, 0}};
  for (int i = 0; i < full; i++) o.push_back({0, size, carry});
  if (rest) o.push_back({0, (lc + rest - 1) * 8 + 1, carry});
  for (size_t i = 1; i < o.size(); i++) o[i].start = o[i - 1].start + o[i - 1].frames - carry;
  return o;
}

}  // namespace korat
