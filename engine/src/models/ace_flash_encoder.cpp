#include "models/ace_flash_encoder.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include "core/parallel.h"
#include "runtime/ops.h"

namespace korat {

namespace {
using C32 = std::complex<float>;
constexpr int Z = 128, D = 640, HOP = 480;
constexpr float EPS = 1e-4f;

// the spectrum of a real signal: columns c = 0 .. cols - 1, each the bins 0 .. bins - 1 of n samples around c hop (zeros beyond the ends) under a Hann window: [cols][bins]
std::vector<C32> stft(const float* x, int64_t len, int n, int hop, int cols, int bins) {
  int lg = 0;
  while (1 << lg < n) lg++;
  std::vector<std::complex<double>> tw(n / 2);
  std::vector<double> win(n);
  std::vector<int> rev(n, 0);
  for (int k = 0; k < n / 2; k++) tw[k] = {flash_turn(k, n).c, -flash_turn(k, n).s};
  for (int k = 0; k < n; k++) {
    win[k] = 0.5 - 0.5 * flash_turn(k, n).c;
    for (int b = 0; b < lg; b++) rev[k] |= (k >> b & 1) << (lg - 1 - b);
  }
  std::vector<C32> y((size_t)cols * bins);
  parallel_ranges((cols + 1) / 2, 4, [&](int64_t a, int64_t e) {
    std::vector<std::complex<double>> v(n);
    for (int64_t p = a; p < e; p++) {  // two columns in one transform
      for (int k = 0; k < n; k++) {
        const auto at = [&](int64_t c) { const int64_t i = c * hop - n / 2 + k; return c < cols && i >= 0 && i < len ? x[i] * win[k] : 0.0; };
        v[rev[k]] = {at(2 * p), at(2 * p + 1)};
      }
      for (int h = 1; h < n; h *= 2)
        for (int s = 0; s < n; s += 2 * h)
          for (int j = 0; j < h; j++) {
            const std::complex<double> u = v[s + j], t = v[s + j + h] * tw[(size_t)j * (n / 2 / h)];
            v[s + j] = u + t;
            v[s + j + h] = u - t;
          }
      for (int k = 0; k < bins; k++) {
        const std::complex<double> f = v[k], g = std::conj(v[(n - k) % n]);
        y[(size_t)(2 * p) * bins + k] = C32(0.5 * (f + g));
        if (2 * p + 1 < cols) y[(size_t)(2 * p + 1) * bins + k] = C32(std::complex<double>(0, -0.5) * (f - g));
      }
    }
  });
  return y;
}
// (functions in fp64, rounded once: a C library's fp32 ones round as they like)
float size(C32 v) { return (float)std::sqrt((double)v.real() * v.real() + (double)v.imag() * v.imag()); }
float power(float x, float p) { return (float)std::pow((double)x, (double)p); }
C32 squeezed(C32 v, float p) { return v / power(size(v) + EPS, p); }
// unit phasors' advance from one column to the next (the first: 0): what [cols][bins] columns v / (|v| + eps) turn by
std::vector<C32> advance(const std::vector<C32>& v, int cols, int bins, float eps) {
  std::vector<C32> u(v.size()), a(v.size());
  for (size_t i = 0; i < v.size(); i++) u[i] = v[i] / (size(v[i]) + eps);
  for (int c = 1; c < cols; c++) for (int k = 0; k < bins; k++) a[(size_t)c * bins + k] = u[(size_t)c * bins + k] * std::conj(u[(size_t)(c - 1) * bins + k]);
  return a;
}

// y [M][N] = x [M][K] w' + b
std::vector<float> times(const std::vector<float>& x, int M, const std::vector<float>& w, const std::vector<float>& b, int N, int K) {
  std::vector<float> y((size_t)M * N);
  parallel_ranges(N, 32, [&](int64_t a, int64_t e) {
    for (int64_t n = a; n < e; n++) {
      const float* const r = &w[(size_t)n * K];
      for (int m = 0; m < M; m++) {
        const float* const v = &x[(size_t)m * K];
        float s[16] = {}, t = b[(size_t)n];
        int k = 0;
        for (; k + 16 <= K; k += 16) for (int j = 0; j < 16; j++) s[j] += r[k + j] * v[k + j];
        for (; k < K; k++) t += r[k] * v[k];
        for (float q : s) t += q;
        y[(size_t)m * N + (size_t)n] = t;
      }
    }
  });
  return y;
}
void layer_norm(std::vector<float>& x, int K, const std::vector<float>& w, const std::vector<float>& b) {
  parallel_ranges((int64_t)(x.size() / K), 16, [&](int64_t a, int64_t e) {
    for (int64_t m = a; m < e; m++) {
      float* const v = &x[(size_t)m * K];
      double s = 0, q = 0;
      for (int k = 0; k < K; k++) s += v[k];
      s /= K;
      for (int k = 0; k < K; k++) q += (v[k] - s) * (v[k] - s);
      const float r = (float)(1.0 / std::sqrt(q / K + 1e-5));
      for (int k = 0; k < K; k++) v[k] = (float)(v[k] - s) * r * w[k] + b[k];
    }
  });
}
float silu(float x) { return x / (1.f + (float)std::exp((double)-x)); }
}  // namespace

void AceFlashEncoder::load(const std::string& path) {
  if (loaded() && path == path_) return;
  unload();
  Timer t;
  const SafeTensors st(path);
  const auto lin = [&](const std::string& n, int N, int K) {
    Lin l;
    l.w = st.to_f32(n + ".weight");
    l.b = st.to_f32(n + ".bias");
    l.N = N; l.K = K;
    if (l.w.size() != (size_t)N * K || (int)l.b.size() != N) FAIL("%s: %s has another shape than the MS2 encoder's", path.c_str(), n.c_str());
    return l;
  };
  const auto norm = [&](const std::string& n, int K) {
    Norm m{st.to_f32(n + ".weight"), st.to_f32(n + ".bias")};
    if ((int)m.w.size() != K || (int)m.b.size() != K) FAIL("%s: %s has another shape than the MS2 encoder's", path.c_str(), n.c_str());
    return m;
  };
  const char* const names[4] = {"joint.0", "joint.1", "fuse.0", "fuse.1"};
  const int shape[4][6] = {{48, 96, 3, 6, 1, 4}, {96, 192, 3, 6, 1, 4}, {192, 192, 4, 4, 2, 2}, {192, 256, 4, 4, 2, 2}};
  for (int i = 0; i < 4; i++) {
    Down& d = pyramid_[i];
    d.cin = shape[i][0]; d.cout = shape[i][1]; d.kt = shape[i][2]; d.kf = shape[i][3]; d.st = shape[i][4]; d.sf = shape[i][5];
    const std::string n = names[i], l = n + ".local.";
    // [out][in][t][f] -> [out][t f][in]: the rows a pixel's patch is gathered in
    const std::vector<float> w = st.to_f32(n + ".down.weight");
    const int taps = d.kt * d.kf;
    if (w.size() != (size_t)d.cout * d.cin * taps) FAIL("%s: %s has another shape than the MS2 encoder's", path.c_str(), n.c_str());
    std::vector<float> r(w.size());
    for (int o = 0; o < d.cout; o++) for (int c = 0; c < d.cin; c++) for (int k = 0; k < taps; k++) r[((size_t)o * taps + k) * d.cin + c] = w[((size_t)o * d.cin + c) * taps + k];
    d.w = upload(r, false);
    d.b = upload(st.to_f32(n + ".down.bias"), false);
    d.g1w = upload(st.to_f32(l + "0.weight"), false); d.g1b = upload(st.to_f32(l + "0.bias"), false);
    const std::vector<float> w3 = st.to_f32(l + "2.weight");
    const DBuf raw = upload(w3);
    d.w3 = DBuf(w3.size() * 4, false);
    kern::vidu::conv_wt(raw.as<float>(), d.cout, d.cout, 1, d.w3.as<float>(), st_main());
    d.b3 = upload(st.to_f32(l + "2.bias"), false);
    d.g2w = upload(st.to_f32(l + "3.weight"), false); d.g2b = upload(st.to_f32(l + "3.bias"), false);
    d.w1 = upload(st.to_f32(l + "5.weight"), false); d.b1 = upload(st.to_f32(l + "5.bias"), false);
    sync();
    for (const DBuf* b : {&d.w, &d.w3, &d.w1}) bytes_ += b->size();
  }
  n_proj_ = norm("proj.0", 2048); proj_ = lin("proj.1", D, 2048);
  low_ = lin("low", D, 512);
  n_wide_ = norm("wide.0", 8192); wide_ = lin("wide.1", D, 8192);
  n_head_ = norm("head.0", D); head_ = lin("head.1", Z, D);
  for (int i = 0; i < 12; i++) {
    const std::string n = strf(i < 6 ? "seq.%d." : "seq2.%d.", i % 6);
    Step s;
    s.pre = norm(n + "pre", D);
    s.expand = lin(n + "expand", 4 * D, D);
    s.out = lin(n + "out", D, 2 * D);
    s.cw = st.to_f32(n + "conv.weight");
    s.cb = st.to_f32(n + "conv.bias");
    s.dil = 1 << i % 3;
    if (s.cw.size() != (size_t)2 * D * 5 || s.cb.size() != (size_t)2 * D) FAIL("%s: %sconv has another shape than the MS2 encoder's", path.c_str(), n.c_str());
    steps_.push_back(std::move(s));
  }
  const int in[3] = {960, 256, 256}, out[3] = {256, 256, 128}, kernel[3] = {3, 3, 1};
  for (int i = 0; i < 3; i++) {
    Lin l = lin(strf("bass_patch.%d", 2 * i), out[i], in[i] * kernel[i]);  // [out][in][k] -> [out][k][in]
    std::vector<float> r(l.w.size());
    for (int o = 0; o < out[i]; o++) for (int c = 0; c < in[i]; c++) for (int k = 0; k < kernel[i]; k++) r[((size_t)o * kernel[i] + k) * in[i] + c] = l.w[((size_t)o * in[i] + c) * kernel[i] + k];
    l.w = std::move(r);
    patch_[i] = std::move(l);
  }
  mean_ = st.to_f32("mean"); std_ = st.to_f32("std"); sub_ = st.to_f32("subspace");
  dirs_ = (int)(sub_.size() / Z);
  if (mean_.size() != Z || std_.size() != Z || !dirs_) FAIL("%s: another file than the MS2 encoder's", path.c_str());
  path_ = path;
  LOGI("MS2 latent encoder loaded from %s, %.0f ms", path.c_str(), t.ms());
}

void AceFlashEncoder::unload() {
  for (Down& d : pyramid_) d = Down();
  steps_.clear();
  path_.clear();
  bytes_ = 0;
}

// a strided convolution (its patches gathered, a zero pixel behind the picture), then x + [norm, silu, 3 x 3, norm, silu, 1 x 1] of it; [H][W][C] fp32
DBuf AceFlashEncoder::down(const Down& d, DBuf x, int& H, int& W) const {
  hipStream_t st = st_main();
  const int Ho = (H + 2 - d.kt) / d.st + 1, Wo = (W + 2 - d.kf) / d.sf + 1, taps = d.kt * d.kf, P = Ho * Wo, C = d.cout;
  std::vector<int> idx((size_t)P * taps);
  for (int h = 0; h < Ho; h++)
    for (int w = 0; w < Wo; w++)
      for (int a = 0; a < d.kt; a++)
        for (int b = 0; b < d.kf; b++) {
          const int y = h * d.st - 1 + a, c = w * d.sf - 1 + b;
          idx[((size_t)(h * Wo + w) * d.kt + a) * d.kf + b] = y >= 0 && y < H && c >= 0 && c < W ? y * W + c : H * W;
        }
  DBuf y((size_t)P * C * 4), a((size_t)P * C * 4), b((size_t)P * C * 4), stats((size_t)2 * 8 * 4);
  {
    const DBuf at = upload(idx);
    DBuf p((size_t)P * taps * d.cin * 4);
    kern::gather_rows(x.get(), p.get(), at.as<int>(), P * taps, (int64_t)d.cin * 4, st);
    kern::gemm_f32(p.as<float>(), (int64_t)taps * d.cin, d.w.as<float>(), (int64_t)taps * d.cin, d.b.as<float>(), y.as<float>(), C, P, C, taps * d.cin, false, st);
    sync();
  }
  kern::vidu::group_norm_f32(y.as<float>(), P, C, 8, d.g1w.as<float>(), d.g1b.as<float>(), 1e-5f, nullptr, true, stats.as<float>(), a.as<float>(), st);
  kern::vidu::conv_f32(a.as<float>(), 1, Ho, Wo, C, d.w3.as<float>(), d.b3.as<float>(), C, 1, b.as<float>(), st);
  kern::vidu::group_norm_f32(b.as<float>(), P, C, 8, d.g2w.as<float>(), d.g2b.as<float>(), 1e-5f, nullptr, true, stats.as<float>(), a.as<float>(), st);
  DBuf z((size_t)(P + 1) * C * 4);
  z.zero();
  HIP_CHECK(hipMemcpyAsync(z.get(), y.get(), (size_t)P * C * 4, hipMemcpyDeviceToDevice, st));
  kern::gemm_f32(a.as<float>(), C, d.w1.as<float>(), C, d.b1.as<float>(), z.as<float>(), C, P, C, C, true, st);
  sync();
  H = Ho;
  W = Wo;
  return z;
}

std::vector<float> AceFlashEncoder::trunk(const float* mid, const float* side, int T) const {
  const int F = 4 * T, B = 2048;
  const int64_t len = (int64_t)T * kFlashSamples;
  const std::vector<C32> m = stft(mid, len, 4096, HOP, F, B), s = stft(side, len, 4096, HOP, F, B), sm = advance(m, F, B, EPS), ss = advance(s, F, B, EPS);
  std::vector<float> planes(((size_t)F * 512 + 1) * 48, 0.f), low((size_t)T * 512), wide((size_t)T * 8192);
  parallel_ranges(F, 8, [&](int64_t a, int64_t e) {
    for (int64_t f = a; f < e; f++)
      for (int k = 0; k < B; k++) {
        const size_t i = (size_t)f * B + k;
        const C32 cm = squeezed(m[i], .7f), cs = squeezed(s[i], .7f);
        const float am = size(m[i]), as = size(s[i]);
        const C32 x = s[i] / (as + EPS) * std::conj(m[i] / (am + EPS));
        const float v[12] = {cm.real(), cm.imag(), sm[i].real(), sm[i].imag(), cs.real(), cs.imag(), ss[i].real(), ss[i].imag(), x.real(), x.imag(), (float)std::log((double)((as + EPS) / (am + EPS))) / 4, as / (am + as + EPS)};
        std::copy_n(v, 12, &planes[i * 12]);
        if (k < 64) low[(size_t)f * 128 + 2 * k] = cm.real(), low[(size_t)f * 128 + 2 * k + 1] = cm.imag();
      }
  });
  for (int t = 0; t < T; t++)
    for (int c = 0; c < 2; c++)
      for (int h = 0; h < 4; h++)
        for (int k = 0; k < 1024; k++) {
          const C32* v = &(c ? s : m)[((size_t)t * 4 + h) * B + 2 * k];
          wide[(size_t)t * 8192 + ((size_t)c * 4 + h) * 1024 + k] = .5f * (power(size(v[0]) + EPS, .3f) + power(size(v[1]) + EPS, .3f));
        }
  DBuf x = upload(planes);
  int H = F, W = 512;
  for (const Down& d : pyramid_) x = down(d, std::move(x), H, W);
  if (H != T || W != 8) FAIL("internal: the encoder's pyramid ends with %d x %d", H, W);
  const std::vector<float> p = download<float>(x.get(), (size_t)T * 8 * 256);
  std::vector<float> h((size_t)T * 2048);
  for (int t = 0; t < T; t++) for (int f = 0; f < 8; f++) for (int c = 0; c < 256; c++) h[(size_t)t * 2048 + c * 8 + f] = p[((size_t)t * 8 + f) * 256 + c];
  layer_norm(h, 2048, n_proj_.w, n_proj_.b);
  h = times(h, T, proj_.w, proj_.b, D, 2048);
  const std::vector<float> l = times(low, T, low_.w, low_.b, D, 512);
  layer_norm(wide, 8192, n_wide_.w, n_wide_.b);
  const std::vector<float> w = times(wide, T, wide_.w, wide_.b, D, 8192);
  for (size_t i = 0; i < h.size(); i++) h[i] += l[i] + w[i];
  for (const Step& q : steps_) {
    std::vector<float> v(h);
    layer_norm(v, D, q.pre.w, q.pre.b);
    const std::vector<float> e = times(v, T, q.expand.w, q.expand.b, 4 * D, D);
    std::vector<float> g((size_t)T * 2 * D);
    for (int t = 0; t < T; t++)
      for (int c = 0; c < 2 * D; c++) {
        float y = q.cb[c];
        for (int k = 0; k < 5; k++) if (const int at = t + (k - 2) * q.dil; at >= 0 && at < T) y += q.cw[(size_t)c * 5 + k] * e[(size_t)at * 4 * D + c];
        g[(size_t)t * 2 * D + c] = silu(y) * e[(size_t)t * 4 * D + 2 * D + c];
      }
    const std::vector<float> o = times(g, T, q.out.w, q.out.b, D, 2 * D);
    for (size_t i = 0; i < h.size(); i++) h[i] += o[i];
  }
  layer_norm(h, D, n_head_.w, n_head_.b);
  std::vector<float> z = times(h, T, head_.w, head_.b, Z, D);
  for (int t = 0; t < T; t++) for (int c = 0; c < Z; c++) z[(size_t)t * Z + c] = mean_[c] + std_[c] * z[(size_t)t * Z + c];
  return z;
}

// what the bass network adds along the latent's directions
std::vector<float> AceFlashEncoder::bass(const float* mid, const std::vector<float>& z, const std::vector<float>& low, int T) const {
  const int64_t len = (int64_t)T * kFlashSamples;
  std::vector<float> x((size_t)T * 960);
  const auto put = [&](int t, int at, C32 v) { x[(size_t)t * 960 + at] = v.real(); x[(size_t)t * 960 + at + 1] = v.imag(); };
  for (int t = 0; t < T; t++) for (int c = 0; c < Z; c++) x[(size_t)t * 960 + c] = (z[(size_t)t * Z + c] - mean_[c]) / std_[c];
  const std::vector<C32> s = stft(mid, len, 4096, HOP, 4 * T, 16), a = stft(mid, len, 16384, kFlashSamples, T, 32), f = stft(mid, len, 2048, 120, 16 * T, 7), p = stft(low.data(), len, 4096, HOP, 4 * T, 16);
  const std::vector<C32> sa = advance(a, T, 32, 2.f), sf = advance(f, 16 * T, 7, 1e-3f);
  for (int t = 0; t < T; t++) {
    for (int h = 0; h < 4; h++)
      for (int k = 0; k < 16; k++) {
        const C32 u = s[((size_t)t * 4 + h) * 16 + k], v = p[((size_t)t * 4 + h) * 16 + k];
        put(t, 128 + (h * 16 + k) * 2, squeezed(u, .7f));
        put(t, 832 + (h * 16 + k) * 2, 2.f * (u - v) / power(1.f + size(u) + size(v), .65f));
      }
    for (int k = 0; k < 32; k++) put(t, 256 + 2 * k, squeezed(a[(size_t)t * 32 + k], .7f)), put(t, 320 + 2 * k, 3.f * sa[(size_t)t * 32 + k]);
    for (int h = 0; h < 16; h++)
      for (int k = 0; k < 7; k++) {
        const size_t i = ((size_t)t * 16 + h) * 7 + k;
        put(t, 384 + (h * 14 + k) * 2, squeezed(f[i], .7f));
        put(t, 384 + (h * 14 + 7 + k) * 2, sf[i]);
      }
  }
  int C = 960;
  for (int i = 0; i < 3; i++) {
    const int k = patch_[i].K / C;
    if (k == 3) {
      std::vector<float> w((size_t)T * 3 * C, 0.f);
      for (int t = 0; t < T; t++) for (int j = 0; j < 3; j++) if (const int q = t + j - 1; q >= 0 && q < T) std::copy_n(&x[(size_t)q * C], C, &w[((size_t)t * 3 + j) * C]);
      x = std::move(w);
    }
    x = times(x, T, patch_[i].w, patch_[i].b, patch_[i].N, patch_[i].K);
    C = patch_[i].N;
    if (i < 2) for (float& v : x) v = silu(v);
  }
  std::vector<float> d((size_t)T * Z, 0.f);
  for (int t = 0; t < T; t++)
    for (int r = 0; r < dirs_; r++) {
      double v = 0;
      for (int c = 0; c < Z; c++) v += (double)x[(size_t)t * Z + c] * std_[c] * sub_[(size_t)c * dirs_ + r];
      for (int c = 0; c < Z; c++) d[(size_t)t * Z + c] += (float)v * sub_[(size_t)c * dirs_ + r];
    }
  return d;
}

std::vector<float> AceFlashEncoder::window(const float* x, int T, AceFlashDecoder& dec) const {
  const size_t n = (size_t)T * kFlashSamples;
  std::vector<float> mid(n), side(n);
  for (size_t i = 0; i < n; i++) mid[i] = (x[2 * i] + x[2 * i + 1]) * .5f, side[i] = (x[2 * i] - x[2 * i + 1]) * .5f;
  std::vector<float> z = trunk(mid.data(), side.data(), T);
  const std::vector<float> d = bass(mid.data(), z, dec.low(z.data(), T), T);
  for (size_t i = 0; i < z.size(); i++) z[i] += d[i];
  return z;
}

std::vector<float> AceFlashEncoder::encode(const std::vector<float>& sound, AceFlashDecoder& dec, const std::function<bool(int, int)>& tell) const {
  if (!loaded() || !dec.loaded()) FAIL("internal: the encoder or its decoder is not loaded");
  std::vector<float> x(sound);
  const size_t f = (size_t)kFlashSamples * 2;
  x.resize((x.size() + f - 1) / f * f, 0.f);
  const int T = (int)(x.size() / f);
  std::vector<float> out;
  for (int s = 0; s < T; s += kWindow) {
    if (tell && !tell(s, T)) return {};
    const int a = std::max(0, s - kContext), e = std::min(T, s + kWindow + kContext), n = std::min(kWindow, T - s);
    const std::vector<float> z = window(&x[(size_t)a * f], e - a, dec);
    out.insert(out.end(), z.begin() + (size_t)(s - a) * Z, z.begin() + (size_t)(s - a + n) * Z);
  }
  return out;
}

}  // namespace korat
