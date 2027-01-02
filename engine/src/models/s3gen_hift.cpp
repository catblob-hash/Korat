// HiFT, S3Gen's vocoder, see s3gen.h.
#include <cmath>
#include <random>
#include "models/s3gen_parts.h"

namespace korat {
using namespace s3;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr int N = kern::kHiftTaps, HOP = kern::kHiftHop, K = kern::kHiftBins;
const int kUp[3] = {8, 5, 3}, kWide[3] = {16, 11, 7};
}  // namespace

void Hift::load(const SafeTensors& st, const std::string& p) {
  *this = Hift();
  auto keep = [&](Conv1dLayer c) { bytes_ += c.bytes(); return c; };
  // (the mean of three residual blocks: their sum, a third of it in the weights of what reads it)
  auto third = [](std::vector<float>& w) { for (float& v : w) v *= 1.f / 3.f; };
  auto res = [&](const std::string& n) {
    Res r;
    for (int i = 0; st.has(n + strf("activations1.%d.alpha", i)); i++) {
      Unit u;
      u.a1 = load_snake(st, n + strf("activations1.%d.alpha", i)); u.a2 = load_snake(st, n + strf("activations2.%d.alpha", i));
      u.c1 = keep(load_conv1d(st, n + strf("convs1.%d", i), 2 * i + 1)); u.c2 = keep(load_conv1d(st, n + strf("convs2.%d", i)));
      bytes_ += u.a1.size() + u.a2.size();
      r.push_back(std::move(u));
    }
    if (r.size() != 3) FAIL("%s%s: %zu units in a residual block", st.path().c_str(), n.c_str(), r.size());
    return r;
  };
  for (int i = 0; st.has(p + strf("f0_predictor.condnet.%d.bias", 2 * i)); i++) f0_.push_back(keep(load_conv1d(st, p + strf("f0_predictor.condnet.%d", 2 * i))));
  pitch_ = keep(linear(st, p + "f0_predictor.classifier"));
  pre_ = keep(load_conv1d(st, p + "conv_pre"));
  if (st.has(p + "ups.3.bias") || !st.has(p + "ups.2.bias")) FAIL("%s: a HiFT of another shape than Chatterbox's", st.path().c_str());
  for (int i = 0; i < 3; i++) {
    std::vector<int64_t> sh;
    std::vector<float> w = weight_normed(st, p + strf("ups.%d", i), sh);
    if (sh.size() != 3 || sh[2] != kWide[i]) FAIL("%s: ups.%d of HiFT has another kernel than %d", st.path().c_str(), i, kWide[i]);
    if (i) third(w);
    const int pad = (kWide[i] - kUp[i]) / 2;
    ups_.push_back(keep(make_tconv1d(w, st.to_f32(p + strf("ups.%d.bias", i)), (int)sh[0], (int)sh[1], (int)sh[2], kUp[i], pad, 2 * pad)));
    const int s = i == 0 ? 15 : i == 1 ? 3 : 1;  // the source has 120 places a frame, this stage 8, 40, 120
    down_.push_back(keep(load_sconv1d(st, p + strf("source_downs.%d", i), s, s / 2)));
    src_.push_back(res(p + strf("source_resblocks.%d.", i)));
    for (int j = 0; j < 3; j++) rb_.push_back(res(p + strf("resblocks.%d.", 3 * i + j)));
  }
  {
    std::vector<int64_t> sh;
    std::vector<float> w = weight_normed(st, p + "conv_post", sh);
    third(w);
    post_ = make_conv1d(w, st.to_f32(p + "conv_post.bias"), (int)sh[0], (int)sh[1], (int)sh[2]);
    post_.in_off = -(int)(sh[2] - 1) / 2;
    post_ = keep(std::move(post_));
    if (post_.cout != 2 * K) FAIL("%s: a head of %d channels in HiFT", st.path().c_str(), post_.cout);
  }
  w_ = st.to_f32(p + "m_source.l_linear.weight");
  b_ = st.to_f32(p + "m_source.l_linear.bias")[0];
  if (w_.size() != (size_t)kern::kSrcH) FAIL("%s: a source of %zu harmonics", st.path().c_str(), w_.size());
  // the source's spectrum; the inverse: its window, the transform and the envelope of a place in the middle in one table; at both ends three frames of four reach
  const std::vector<float> h = hann_window(N);
  std::vector<float> win((size_t)2 * K * N, 0.f), inv((size_t)N * N), ends(2 * HOP);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < N; i++) {
      win[(size_t)k * N + i] = (float)(h[i] * std::cos(2 * kPi * k * i / N));
      if (k && k < K - 1) win[(size_t)(K + k) * N + i] = (float)(-h[i] * std::sin(2 * kPi * k * i / N));
    }
  auto env = [&](int r, int from, int to) { double s = 0; for (int f = from; f < to; f++) s += (double)h[r + f * HOP] * h[r + f * HOP]; return s; };
  for (int i = 0; i < N; i++) {
    const double e = h[i] / (N * env(i % HOP, 0, 4));
    for (int k = 0; k < K; k++) inv[(size_t)i * N + k] = (float)(e * (k == 0 || k == K - 1 ? 1 : 2) * std::cos(2 * kPi * k * i / N));
    for (int k = 1; k < K - 1; k++) inv[(size_t)i * N + K + k - 1] = (float)(-2 * e * std::sin(2 * kPi * k * i / N));
  }
  for (int j = 0; j < HOP; j++) { ends[j] = (float)(env(j, 0, 4) / env(j, 0, 3)); ends[HOP + j] = (float)(env(j, 0, 4) / env(j, 1, 4)); }
  win_ = upload(win, false); tab_ = upload(inv, false); ends_ = upload(ends, false);
}

// y = the residual block's output, y not x
void Hift::res(const Res& r, const float* x, int T, float* y) const {
  const int C = r[0].c1.cout;
  const int64_t n = (int64_t)C * T;
  DBuf s = floats(n), t = floats(n), h[2] = {floats(n), floats(n)};
  kern::snake1d(x, s.as<float>(), 1, C, T, r[0].a1.as<float>(), st_main());
  for (size_t i = 0; i < r.size(); i++) {
    s3::run(r[i].c1, s.as<float>(), 1, T, t.as<float>(), kern::Act1d::Snake, 0.f, nullptr, r[i].a2.as<float>());
    kern::Conv1dStep c = r[i].c2.step(t.as<float>(), 1, T);
    c.resid = i ? h[(i - 1) & 1].as<float>() : x;
    if (i + 1 == r.size()) c.y = y;
    else { c.y = h[i & 1].as<float>(); c.ab = r[i + 1].a1.as<float>(); c.sy = s.as<float>(); }  // (and the next unit's first Snake)
    run_conv1d(c);
  }
}

size_t Hift::work(int frames) const {
  // the last stage: a residual block's four planes, its three results, the sum
  const int64_t T = (int64_t)frames * kFrame / HOP + 1;
  return (size_t)(4 * (T * ups_[2].cout * 9 + T / 3 * ups_[1].cout * 4 + T * 24)) + (64ull << 20);
}

std::vector<float> Hift::run(const float* mel, int F, uint64_t seed, const Given& g) const {
  if (!loaded()) FAIL("HiFT is not loaded");
  hipStream_t st = st_main();
  // ---- the pitch ----
  std::vector<float> f0;
  {
    const int64_t n = (int64_t)f0_[0].cout * F;
    DBuf a = floats(n), b = floats(n), p = floats(F);
    const float* x = mel;
    for (auto& c : f0_) {
      s3::run(c, x, 1, F, b.as<float>(), kern::Act1d::Elu, 1.f);
      std::swap(a, b);
      x = a.as<float>();
    }
    s3::run(pitch_, x, 1, F, p.as<float>());
    f0 = download<float>(p.as<float>(), F);
    for (float& v : f0) v = std::fabs(v);
  }
  if (tap) { DBuf d = upload(f0); tap("f0", d.as<float>(), 1, F, F); }
  if (g.pitch) {
    if (g.pitch->size() != (size_t)F) FAIL("a pitch of %zu frames for %d", g.pitch->size(), F);
    f0 = *g.pitch;
  }
  // ---- the source: its phases as turns, kept exactly here ----
  std::vector<float> tab((size_t)F * kern::kSrcRow, 0.f);
  double turn[kern::kSrcH] = {};
  if (g.phase) {
    if (g.phase->size() != (size_t)kern::kSrcH) FAIL("%zu first angles", g.phase->size());
    for (int h = 0; h < kern::kSrcH; h++) turn[h] = (*g.phase)[h] / (2 * kPi);
  } else {
    std::mt19937_64 r(seed ^ 0x6869667470686173ull);
    for (int h = 1; h < kern::kSrcH; h++) turn[h] = (double)(r() >> 11) * 0x1p-53 - 0.5;
  }
  for (int q = 0; q < F; q++) {
    float* r = &tab[(size_t)q * kern::kSrcRow];
    for (int h = 0; h < kern::kSrcH; h++) {
      double rad = (double)f0[q] * (h + 1) / S3Gen::kRate;
      rad -= std::rint(rad);
      const double mid = turn[h] + rad * (kFrame / 2);  // (told from the frame's middle: half the way for the slope's last bit)
      r[h] = (float)(mid - std::rint(mid));
      r[10 + h] = (float)rad;
      turn[h] += rad * kFrame;
      turn[h] -= std::rint(turn[h]);
    }
    r[19] = f0[q] > 10.f ? 1.f : 0.f;
  }
  const DBuf dt = upload(tab);
  DBuf dz;
  kern::HarmonicSource s;
  s.p = dt.as<float>(); s.win = win_.as<float>(); s.bias = b_; s.F = F; s.hop = kFrame;
  double ww = 0;
  for (int h = 0; h < kern::kSrcH; h++) { s.w[h] = 0.1f * w_[h]; ww += (double)w_[h] * w_[h]; }  // (nine noises through nine weights: one of their length)
  s.s1 = (float)(0.003 * std::sqrt(ww)); s.s0 = (float)(0.1 / 3 * std::sqrt(ww));
  s.seed[0] = (uint32_t)seed; s.seed[1] = (uint32_t)(seed >> 32) + 0x68696674u;
  if (g.noise) {
    if (g.noise->size() != (size_t)F * kFrame) FAIL("noise of %zu samples for %d", g.noise->size(), F * kFrame);
    dz = upload(*g.noise);
    s.z = dz.as<float>();
  }
  const int Ts = F * (kFrame / HOP) + 1, S8 = up_to(2 * K, 8);
  DBuf src = floats((int64_t)S8 * Ts);
  HIP_CHECK(hipMemsetAsync(src.as<float>() + (int64_t)2 * K * Ts, 0, (size_t)(S8 - 2 * K) * Ts * 4, st));  // (whole eights of channels are read)
  s.y = src.as<float>(); s.ldy = Ts;
  kern::hift_source1d(s, st);
  if (tap) tap("src", src.as<float>(), 2 * K, Ts, Ts);
  // ---- the net ----
  int L = F;
  DBuf h = floats((int64_t)pre_.cout * L);
  s3::run(pre_, mel, 1, L, h.as<float>(), kern::Act1d::Leaky, 0.1f);
  for (int i = 0; i < 3; i++) {
    const bool last = i == 2;
    const int C = ups_[i].cout, T = ups_[i].out_len(L) + (last ? 1 : 0);
    const int64_t n = (int64_t)C * T;
    DBuf d = floats(n), e = floats(n), x = floats(n);
    kern::Conv1dStep c = down_[i].step(src.as<float>(), 1, Ts);
    if (c.N != T) FAIL("HiFT's source has %d places for %d", c.N, T);
    c.y = d.as<float>();
    run_conv1d(c);
    res(src_[i], d.as<float>(), T, e.as<float>());
    if (last) {
      s3::run(ups_[i], h.as<float>(), 1, L, d.as<float>());
      kern::mirror_add1d(d.as<float>(), e.as<float>(), C, T - 1, x.as<float>(), st);
    } else {
      s3::run(ups_[i], h.as<float>(), 1, L, x.as<float>(), e.as<float>());
    }
    if (tap) tap(i == 0 ? "up0" : i == 1 ? "up1" : "up2", x.as<float>(), C, T, T);
    h = floats(n);
    for (int j = 0; j < 3; j++) res(rb_[3 * i + j], x.as<float>(), T, (j == 0 ? d : j == 1 ? e : h).as<float>());
    kern::sum3_leaky1d(d.as<float>(), e.as<float>(), h.as<float>(), last ? 0.01f : 0.1f, h.as<float>(), n, st);
    L = T;
  }
  DBuf p = floats((int64_t)2 * K * L), wav = floats((int64_t)F * kFrame);
  s3::run(post_, h.as<float>(), 1, L, p.as<float>());
  if (tap) tap("post", p.as<float>(), 2 * K, L, L);
  kern::hift_istft1d({p.as<float>(), L, tab_.as<float>(), ends_.as<float>(), wav.as<float>()}, st);
  return download<float>(wav.as<float>(), (size_t)F * kFrame);
}

}  // namespace korat
