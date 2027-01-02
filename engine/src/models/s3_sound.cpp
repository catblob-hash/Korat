// See s3_sound.h.
#include "models/s3_sound.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <functional>
#include <numeric>
#include <thread>
#include "core/common.h"

namespace korat {
namespace {
constexpr double kPi = 3.14159265358979323846;
using C = std::complex<double>;
C mul(C a, C b) { return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()}; }

struct Fft {  // N = 2^a 3^b 5^c complex values
  int N;
  std::vector<C> w;
  explicit Fft(int n) : N(n), w(n) {
    for (int k = 0; k < n; k++) w[k] = std::polar(1.0, -2 * kPi * k / n);
    for (int p : {2, 3, 5}) while (n % p == 0) n /= p;
    if (n != 1) FAIL("a spectrum of %d points", N);
  }
  void run(const C* x, int s, int n, C* y) const {  // x[0], x[s], .. (n of them) -> y[0 .. n)
    if (n == 1) { y[0] = x[0]; return; }
    const int r = n % 2 == 0 ? 2 : n % 3 == 0 ? 3 : 5, m = n / r, tw = N / n;
    for (int i = 0; i < r; i++) run(x + i * s, s * r, m, y + i * m);
    for (int k = 0; k < m; k++) {
      C a[5];
      for (int i = 0; i < r; i++) a[i] = i ? mul(y[i * m + k], w[(size_t)i * k * tw % N]) : y[k];
      if (r == 2) { y[k] = a[0] + a[1]; y[m + k] = a[0] - a[1]; continue; }
      for (int j = 0; j < r; j++) {
        C v = a[0];
        for (int i = 1; i < r; i++) v += mul(a[i], w[(size_t)(i * j % r) * (N / r)]);
        y[j * m + k] = v;
      }
    }
  }
};
// on(t, |X|^2 of the bins 0 .. N / 2) for frames t < F whose N values get() writes; two frames as one complex one
void powers(int N, int F, const std::function<void(int t, double* v)>& get, const std::function<void(int t, const double* p)>& on) {
  const Fft fft(N);
  std::atomic<int> next{0};
  auto run = [&] {
    std::vector<C> x(N), y(N);
    std::vector<double> a(N), b(N), p(N / 2 + 1), q(N / 2 + 1);
    for (int t; (t = next.fetch_add(2)) < F;) {
      get(t, a.data());
      if (t + 1 < F) get(t + 1, b.data()); else std::fill(b.begin(), b.end(), 0.0);
      for (int i = 0; i < N; i++) x[i] = C(a[i], b[i]);
      fft.run(x.data(), 1, N, y.data());
      for (int k = 0; k <= N / 2; k++) {
        const C u = y[k], v = std::conj(y[(N - k) % N]);
        p[k] = std::norm((u + v) * 0.5);
        q[k] = std::norm((u - v) * 0.5);
      }
      on(t, p.data());
      if (t + 1 < F) on(t + 1, q.data());
    }
  };
  std::vector<std::thread> th;
  for (int i = 1; i < std::min(4, F / 32); i++) th.emplace_back(run);
  run();
  for (std::thread& t : th) t.join();
}
struct Band { int from = 0; std::vector<float> w; };  // of a few bins
Band band(const std::vector<float>& w) {
  Band b;
  int a = 0, e = (int)w.size();
  while (a < e && w[a] == 0.f) a++;
  while (e > a && w[e - 1] == 0.f) e--;
  b.from = a; b.w.assign(w.begin() + a, w.begin() + e);
  return b;
}
double sum(const Band& b, const double* p) {
  double s = 0;
  for (size_t i = 0; i < b.w.size(); i++) s += (double)b.w[i] * p[b.from + i];
  return s;
}
// librosa.filters.mel(sr, n_fft, n_mels, fmin 0, fmax): Slaney's scale, triangles of equal area
std::vector<Band> slaney(int sr, int N, int mels, double fmax) {
  const double step = std::log(6.4) / 27.0;
  auto mel = [&](double f) { return f >= 1000 ? 15 + std::log(f / 1000) / step : f * 3 / 200; };
  auto hz = [&](double m) { return m >= 15 ? 1000 * std::exp(step * (m - 15)) : m * 200 / 3; };
  std::vector<double> e(mels + 2);
  for (int i = 0; i < mels + 2; i++) e[i] = hz(mel(fmax) * i / (mels + 1));
  std::vector<Band> b;
  for (int m = 0; m < mels; m++) {
    std::vector<float> w(N / 2 + 1);
    for (int k = 0; k <= N / 2; k++) {
      const double f = (double)k * sr / N;
      w[k] = (float)((double)(float)std::max(0.0, std::min((f - e[m]) / (e[m + 1] - e[m]), (e[m + 2] - f) / (e[m + 2] - e[m + 1]))) * (2.0 / (e[m + 2] - e[m])));
    }
    b.push_back(band(w));
  }
  return b;
}
std::vector<double> hann(int n, bool periodic) {
  std::vector<double> w(n);
  for (int i = 0; i < n; i++) w[i] = (float)(0.5 - 0.5 * std::cos(2 * kPi * i / (periodic ? n : n - 1)));
  return w;
}
int64_t mirrored(int64_t i, int64_t n) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; }
}  // namespace

std::vector<float> sinc_resample(const std::vector<float>& x, int from, int to) {
  if (from == to || x.empty()) return x;
  const int g = std::gcd(from, to), a = from / g, b = to / g;
  const double base = std::min(a, b) * 0.99;
  const int w = (int)std::ceil(6 * a / base), K = 2 * w + a;
  std::vector<float> k((size_t)b * K);
  for (int j = 0; j < b; j++)
    for (int i = 0; i < K; i++) {
      double t = std::clamp((-(double)j / b + (double)(i - w) / a) * base, -6.0, 6.0);
      const double c = std::cos(t * kPi / 6 / 2);
      t *= kPi;
      k[(size_t)j * K + i] = (float)((t == 0 ? 1.0 : std::sin(t) / t) * (c * c * (base / a)));
    }
  const int64_t n = (int64_t)x.size(), N = ((int64_t)b * n + a - 1) / a;
  std::vector<float> y(N);
  for (int64_t o = 0; o < N; o++) {
    const float* t = &k[(size_t)(o % b) * K];
    const int64_t at = o / b * a - w;
    double s = 0;
    for (int64_t i = std::max<int64_t>(0, -at); i < K && at + i < n; i++) s += (double)t[i] * x[at + i];
    y[o] = (float)s;
  }
  return y;
}

std::vector<float> trim_silence(const std::vector<float>& x, double top_db) {
  const int64_t n = (int64_t)x.size(), F = 1 + n / 512;
  if (!n) return x;
  std::vector<double> p(F);
  double top = 0;
  for (int64_t f = 0; f < F; f++) {
    for (int64_t i = std::max<int64_t>(0, f * 512 - 1024); i < std::min(n, f * 512 + 1024); i++) p[f] += (double)x[i] * x[i];
    top = std::max(top, p[f] /= 2048);
  }
  auto db = [](double v) { return 10 * std::log10(std::max(1e-10, v)); };  // (amplitudes from 1e-5 on)
  int64_t a = -1, b = -1;
  for (int64_t f = 0; f < F; f++) if (db(p[f]) - db(top) > -top_db) { if (a < 0) a = f; b = f; }
  if (a < 0) return {};
  return std::vector<float>(x.begin() + std::min(n, a * 512), x.begin() + std::min(n, (b + 1) * 512));
}

std::vector<float> matcha_mel(const std::vector<float>& x, int& rows) {
  constexpr int N = 1920, H = 480, P = (N - H) / 2, M = 80;
  const int64_t n = (int64_t)x.size();
  if (n <= P) FAIL("a sound of %lld samples is too short for a voice", (long long)n);
  rows = (int)((n + 2 * P - N) / H + 1);
  static const std::vector<Band> bank = slaney(24000, N, M, 8000);
  static const std::vector<double> win = hann(N, true);
  std::vector<float> y((size_t)rows * M);
  powers(N, rows, [&](int t, double* v) { for (int i = 0; i < N; i++) v[i] = x[mirrored((int64_t)t * H + i - P, n)] * win[i]; },
         [&](int t, const double* p) {
           double q[N / 2 + 1];
           for (int k = 0; k <= N / 2; k++) q[k] = std::sqrt(p[k] + 1e-9);
           for (int m = 0; m < M; m++) y[(size_t)t * M + m] = (float)std::log(std::max(sum(bank[m], q), 1e-5));
         });
  return y;
}

std::vector<float> kaldi_bank(const std::vector<float>& x, int& rows) {
  constexpr int W = 400, H = 160, N = 512, M = 80;
  if (x.size() < W) FAIL("a sound of %zu samples is too short for a voice", x.size());
  rows = (int)((x.size() - W) / H + 1);
  static const std::vector<double> win = [] {
    std::vector<double> w = hann(W, false);
    for (double& v : w) v = std::pow(v, 0.85);
    return w;
  }();
  static const std::vector<Band> bank = [] {
    auto mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
    const double lo = mel(20), d = (mel(8000) - lo) / (M + 1);
    std::vector<Band> b;
    for (int m = 0; m < M; m++) {
      std::vector<float> w(N / 2 + 1, 0.f);
      for (int k = 0; k < N / 2; k++) {
        const double f = mel(16000.0 / N * k), l = lo + m * d, c = lo + (m + 1.0) * d, r = lo + (m + 2.0) * d;
        w[k] = (float)std::max(0.0, std::min((f - l) / (c - l), (r - f) / (r - c)));
      }
      b.push_back(band(w));
    }
    return b;
  }();
  std::vector<float> y((size_t)rows * M);
  const int F = rows;
  powers(N, F, [&](int t, double* v) {
           const float* s = &x[(size_t)t * H];
           double m = 0;
           for (int i = 0; i < W; i++) m += s[i];
           m /= W;
           for (int i = 0; i < W; i++) v[i] = ((s[i] - m) - 0.97 * (s[i ? i - 1 : 0] - m)) * win[i];
           std::fill(v + W, v + N, 0.0);
         },
         [&](int t, const double* p) { for (int m = 0; m < M; m++) y[(size_t)m * F + t] = (float)std::log(std::max(sum(bank[m], p), 0x1p-23)); });
  for (int m = 0; m < M; m++) {
    float* r = &y[(size_t)m * F];
    double s = 0;
    for (int t = 0; t < F; t++) s += r[t];
    for (int t = 0; t < F; t++) r[t] = (float)(r[t] - s / F);
  }
  return y;
}

std::vector<float> power_mel40(const std::vector<float>& x, int& rows) {
  constexpr int N = 400, H = 160, M = 40;
  const int64_t n = (int64_t)x.size();
  if (n <= N / 2) FAIL("a sound of %lld samples is too short for a voice", (long long)n);
  rows = (int)(1 + n / H);
  static const std::vector<Band> bank = slaney(16000, N, M, 8000);
  static const std::vector<double> win = hann(N, true);
  std::vector<float> y((size_t)rows * M);
  powers(N, rows, [&](int t, double* v) { for (int i = 0; i < N; i++) v[i] = x[mirrored((int64_t)t * H + i - N / 2, n)] * win[i]; },
         [&](int t, const double* p) { for (int m = 0; m < M; m++) y[(size_t)t * M + m] = (float)sum(bank[m], p); });
  return y;
}

}  // namespace korat
