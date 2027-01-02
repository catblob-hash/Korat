#include "models/speech_mel.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstring>
#include <thread>
#include "core/common.h"
#include "pipeline/torch_rng.h"

namespace korat {
namespace {

using C = std::complex<double>;

template <class F>
void parallel_for(int n, F&& f) {
  std::atomic<int> next{0};
  auto run = [&] { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
  std::vector<std::thread> th;
  for (int t = 1; t < std::min(8, n); t++) th.emplace_back(run);
  run();
  for (std::thread& t : th) t.join();
}

// a transform of N = 2^a 5^b complex values
struct Fft {
  int N;
  std::vector<C> w;  // e^(-2 pi i k / N)
  explicit Fft(int n) : N(n), w(n) {
    for (int k = 0; k < n; k++) w[k] = std::polar(1.0, -2 * 3.14159265358979323846 * k / n);
    for (; n % 2 == 0; n /= 2) {}
    for (; n % 5 == 0; n /= 5) {}
    if (n != 1) FAIL("a spectrum of %d points", N);
  }
  // x[0], x[s], .. (n of them) -> y[0 .. n)
  void run(const C* x, int s, int n, C* y) const {
    if (n == 1) { y[0] = x[0]; return; }
    const int r = n % 2 ? 5 : 2, m = n / r, tw = N / n;
    for (int i = 0; i < r; i++) run(x + i * s, s * r, m, y + i * m);
    if (r == 2) {
      for (int k = 0; k < m; k++) {
        const C a = y[k], b = mul(y[m + k], w[k * tw]);
        y[k] = a + b;
        y[m + k] = a - b;
      }
      return;
    }
    for (int k = 0; k < m; k++) {
      C a[5];
      for (int i = 0; i < 5; i++) a[i] = mul(y[i * m + k], w[(size_t)i * k * tw % N]);
      for (int j = 0; j < 5; j++) {
        C v = a[0];
        for (int i = 1; i < 5; i++) v += mul(a[i], w[(i * j % 5) * (N / 5)]);
        y[j * m + k] = v;
      }
    }
  }
  static C mul(C a, C b) { return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()}; }
};

// slaney's scale: linear below 1 kHz, logarithmic above; triangles of equal area: [bins][mels], in fp32 as the official extractors keep them
std::vector<float> mel_bank(int mels, int bins) {
  const double step = std::log(6.4) / 27, top = 15 + std::log(8.0) / step;
  auto hz = [&](double m) { return m < 15 ? m * 200 / 3 : 1000 * std::exp((m - 15) * step); };
  std::vector<double> e(mels + 2);
  std::vector<float> w((size_t)bins * mels);
  for (int i = 0; i < mels + 2; i++) e[i] = hz(top * i / (mels + 1));
  for (int b = 0; b < bins; b++)
    for (int m = 0; m < mels; m++) {
      const double f = 8000.0 * b / (bins - 1), up = (f - e[m]) / (e[m + 1] - e[m]), down = (e[m + 2] - f) / (e[m + 2] - e[m + 1]);
      w[(size_t)b * mels + m] = (float)(std::max(0.0, std::min(up, down)) * 2 / (e[m + 2] - e[m]));
    }
  return w;
}

}  // namespace

std::vector<float> mel_rows_live(const float* pcm, int64_t base, int64_t n, int64_t f0, int64_t f1, int mels, float top) {
  constexpr int N = 400, H = 160, bins = N / 2 + 1;
  static const Fft fft(N);
  static const std::vector<double> win = [] {
    std::vector<double> w(N);
    for (int i = 0; i < N; i++) w[i] = (float)(0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * i / N));
    return w;
  }();
  static const std::vector<float> bank128 = mel_bank(128, bins);
  const std::vector<float> other = mels == 128 ? std::vector<float>() : mel_bank(mels, bins);
  const std::vector<float>& bank = mels == 128 ? bank128 : other;
  const int F = (int)(f1 - f0);
  if (F < 1) return {};
  auto sample = [&](int64_t j) -> double { return j >= base && j < base + n ? pcm[j - base] : 0.0; };
  std::vector<float> out((size_t)F * mels);
  auto some = [&](int g) {
    std::vector<C> x(N), y(N);
    for (int t = g * 32; t < std::min(F, g * 32 + 32); t += 2) {  // two frames as one complex one
      const bool two = t + 1 < F;
      const int64_t at = (f0 + t) * H - N / 2;
      for (int i = 0; i < N; i++) x[i] = C(sample(at + i) * win[i], two ? sample(at + H + i) * win[i] : 0);
      fft.run(x.data(), 1, N, y.data());
      for (int i = 0; i < (two ? 2 : 1); i++)
        for (int m = 0; m < mels; m++) {
          double v = 0;
          for (int b = 0; b < bins; b++)
            if (const float w = bank[(size_t)b * mels + m]; w > 0) {
              const C a = y[b], c = std::conj(y[(N - b) % N]);
              v += (double)w * std::norm(i ? (a - c) * 0.5 : (a + c) * 0.5);
            }
          out[(size_t)(t + i) * mels + m] = (std::max((float)std::log10(std::max(v, 1e-10)), top - 8.f) + 4.f) / 4.f;
        }
    }
  };
  if (F <= 32) some(0);
  else parallel_for((F + 31) / 32, some);
  return out;
}

std::vector<float> mel_rows(const float* pcm, size_t n, const MelSpec& s) {
  const int F = s.frames(n), N = s.n_fft, bins = N / 2 + 1, W = s.win, at = (N - W) / 2;
  if (F < 1) return {};
  std::vector<float> own;
  if (s.dither > 0.f && n >= 16) {
    own.resize(n);
    TorchCpuGen g((uint64_t)n);
    g.randn(own.data(), n);
    for (size_t i = 0; i < n; i++) own[i] = pcm[i] + s.dither * own[i];
    pcm = own.data();
  }
  if (s.preemphasis != 0.f) {
    std::vector<float> y(n);
    y[0] = pcm[0];
    for (size_t i = 1; i < n; i++) y[i] = pcm[i] - s.preemphasis * pcm[i - 1];
    own = std::move(y);
    pcm = own.data();
  }
  std::vector<double> win(W);
  for (int i = 0; i < W; i++) win[i] = (float)(0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * i / (s.periodic ? W : W - 1)));
  const Fft fft(N);
  const std::vector<float> bank = mel_bank(s.mels, bins);
  std::vector<int> b0(s.mels, bins), b1(s.mels, 0);
  for (int b = 0; b < bins; b++)
    for (int m = 0; m < s.mels; m++)
      if (bank[(size_t)b * s.mels + m] > 0) b0[m] = std::min(b0[m], b), b1[m] = std::max(b1[m], b + 1);
  const int64_t L = (int64_t)n;
  auto sample = [&](int64_t j) -> double {
    if (j >= 0 && j < L) return pcm[j];
    if (!s.reflect) return 0;
    if (j < 0) j = -j;
    if (j >= L) j = 2 * (L - 1) - j;
    return j >= 0 && j < L ? pcm[j] : 0;
  };
  std::vector<float> out((size_t)F * s.mels);
  const bool whisper = s.norm == MelSpec::Norm::Whisper;
  parallel_for((F + 31) / 32, [&](int g) {
    std::vector<C> x(N), y(N);
    for (int t = g * 32; t < std::min(F, g * 32 + 32); t += 2) {  // two frames as one complex one
      std::fill(x.begin(), x.end(), C(0, 0));
      const bool two = t + 1 < F;
      for (int i = 0; i < W; i++) {
        const int64_t j = (int64_t)t * s.hop - N / 2 + at + i;
        x[at + i] = C(sample(j) * win[i], two ? sample(j + s.hop) * win[i] : 0);
      }
      fft.run(x.data(), 1, N, y.data());
      double p[2][1025];
      for (int k = 0; k < bins; k++) {
        const C a = y[k], b = std::conj(y[(N - k) % N]), u = (a + b) * 0.5, v = (a - b) * 0.5;
        p[0][k] = std::norm(u);
        p[1][k] = std::norm(v);
      }
      for (int i = 0; i < (two ? 2 : 1); i++)
        for (int m = 0; m < s.mels; m++) {
          double v = 0;
          for (int b = b0[m]; b < b1[m]; b++) v += (double)bank[(size_t)b * s.mels + m] * p[i][b];
          out[(size_t)(t + i) * s.mels + m] = (float)(whisper ? std::log10(std::max(v, 1e-10)) : std::log(v + 0x1p-24));
        }
    }
  });
  if (whisper) {
    const float top = *std::max_element(out.begin(), out.end());
    for (float& v : out) v = (std::max(v, top - 8.f) + 4.f) / 4.f;
  } else if (s.norm == MelSpec::Norm::Bands) {
    for (int m = 0; m < s.mels; m++) {
      double a = 0, q = 0;
      for (int t = 0; t < F; t++) a += out[(size_t)t * s.mels + m];
      a /= F;
      for (int t = 0; t < F; t++) q += (out[(size_t)t * s.mels + m] - a) * (out[(size_t)t * s.mels + m] - a);
      const double d = std::sqrt(q / std::max(1, F - 1)) + 1e-5;  // (the official code divides by F - 1 = 0 for a clip of one frame)
      for (int t = 0; t < F; t++) out[(size_t)t * s.mels + m] = (float)((out[(size_t)t * s.mels + m] - a) / d);
    }
  }
  return out;
}

}  // namespace korat
