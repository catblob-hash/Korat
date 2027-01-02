#include "models/ltx_audio_enc.h"
#include "core/parallel.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <complex>

namespace korat {

static std::string prefix(const SafeTensors& st) {
  for (const char* p : {"", "audio_vae."})
    if (st.has(std::string(p) + "encoder.mid.block_1.conv1.conv.weight") && st.has(std::string(p) + "encoder.down.0.block.0.conv1.conv.weight")) return p;
  return "?";
}
bool LtxAudioEncoder::has(const SafeTensors& st) { return prefix(st) != "?"; }

void LtxAudioEncoder::load(const std::string& path) {
  if (loaded_ && path == path_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  const std::string p = prefix(st);
  if (p == "?") FAIL("%s has no encoder of LTX's audio VAE", path.c_str());
  const bool d = st.has(p + "latents_mean");
  mean_ = st.to_f32(p + (d ? "latents_mean" : "per_channel_statistics.mean-of-means"));
  std_ = st.to_f32(p + (d ? "latents_std" : "per_channel_statistics.std-of-means"));
  if (mean_.size() != ZC || std_.size() != ZC) FAIL("%s: unexpected latent statistics", path.c_str());
  auto conv = [&](const std::string& n) {
    Conv c = load_conv(st, p + "encoder." + n);
    bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size();
    return c;
  };
  auto res = [&](const std::string& n) {
    Res r;
    r.c1 = conv(n + ".conv1.conv");
    r.c2 = conv(n + ".conv2.conv");
    if (st.has(p + "encoder." + n + ".nin_shortcut.conv.weight")) {
      r.sc = conv(n + ".nin_shortcut.conv");
      r.has_sc = true;
    }
    return r;
  };
  if (st.has(p + "encoder.mid.attn_1.q.weight")) FAIL("%s: attention in the audio VAE is not supported", path.c_str());
  in_ = conv("conv_in.conv");
  int widest = in_.cout_p;
  for (int i = 0; st.has(p + strf("encoder.down.%d.block.0.conv1.conv.weight", i)); i++) {
    Level L;
    for (int j = 0; st.has(p + strf("encoder.down.%d.block.%d.conv1.conv.weight", i, j)); j++) L.r.push_back(res(strf("down.%d.block.%d", i, j)));
    if (st.has(p + strf("encoder.down.%d.downsample.conv.weight", i))) {
      L.down = conv(strf("down.%d.downsample.conv", i));
      L.has_down = true;
    }
    widest = std::max(widest, L.r.back().c2.cout_p);
    levels_.push_back(std::move(L));
  }
  mid_[0] = res("mid.block_1");
  mid_[1] = res("mid.block_2");
  out_ = conv("conv_out.conv");
  if (levels_.size() != 3 || !levels_[0].has_down || !levels_[1].has_down || levels_[2].has_down || in_.cin != 2 || out_.cout != 16) FAIL("%s: unexpected audio VAE", path.c_str());
  ones_ = upload(std::vector<float>(widest, 1.f), false);
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("LTX audio encoder loaded (%.0f MB) in %.0f ms", bytes_ / 1048576.0, tm.ms());
}

void LtxAudioEncoder::unload() {
  sync();
  levels_.clear();
  in_ = Conv();
  out_ = Conv();
  mid_[0] = Res();
  mid_[1] = Res();
  ones_.reset();
  loaded_ = false;
  bytes_ = 0;
  path_.clear();
}

// ---------------- log-mels ----------------
namespace {
constexpr int kN = 1024, kHop = 160, kBins = kN / 2 + 1, kBands = LtxAudioEncoder::BANDS;
using C = std::complex<double>;
struct Tables {
  C w[kN / 2];
  int rev[kN];
  double win[kN];
  float bank[kBands][kBins];
  int b0[kBands], b1[kBands];
  Tables() {
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < kN / 2; k++) w[k] = std::polar(1.0, -2 * pi * k / kN);
    for (int i = 0; i < kN; i++) {
      rev[i] = 0;
      for (int b = 0; b < 10; b++) rev[i] |= (i >> b & 1) << (9 - b);
      win[i] = (float)(0.5 - 0.5 * std::cos(2 * pi * i / kN));
    }
    // Slaney's scale: linear below 1 kHz, logarithmic above
    const double step = std::log(6.4) / 27, top = 15 + std::log(8.0) / step;
    double e[kBands + 2];
    for (int i = 0; i < kBands + 2; i++) {
      const double m = top * i / (kBands + 1);
      e[i] = m < 15 ? m * 200 / 3 : 1000 * std::exp((m - 15) * step);
    }
    for (int m = 0; m < kBands; m++) {
      b0[m] = kBins, b1[m] = 0;
      for (int b = 0; b < kBins; b++) {
        const double f = 8000.0 * b / (kBins - 1), up = (f - e[m]) / (e[m + 1] - e[m]), down = (e[m + 2] - f) / (e[m + 2] - e[m + 1]);
        bank[m][b] = (float)(std::max(0.0, std::min(up, down)) * 2 / (e[m + 2] - e[m]));
        if (bank[m][b] > 0.f) b0[m] = std::min(b0[m], b), b1[m] = b + 1;
      }
    }
  }
};
void fft(const Tables& t, C* x) {
  for (int i = 0; i < kN; i++)
    if (t.rev[i] > i) std::swap(x[i], x[t.rev[i]]);
  for (int n = 2; n <= kN; n *= 2)
    for (int a = 0; a < kN; a += n)
      for (int k = 0; k < n / 2; k++) {
        const C w = t.w[k * (kN / n)], q = x[a + n / 2 + k], v(w.real() * q.real() - w.imag() * q.imag(), w.real() * q.imag() + w.imag() * q.real());
        x[a + n / 2 + k] = x[a + k] - v;
        x[a + k] += v;
      }
}
}  // namespace

std::vector<float> LtxAudioEncoder::mels(const float* x, size_t n) {
  static const Tables t;
  if (n <= kN / 2) FAIL("a sound of %zu samples: too short", n);
  const int T = 1 + (int)(n / kHop);
  std::vector<float> o((size_t)2 * T * kBands);
  auto sample = [&](int64_t j, int c) {  // (the ends mirrored)
    if (j < 0) j = -j;
    if (j >= (int64_t)n) j = 2 * ((int64_t)n - 1) - j;
    return (double)x[j * 2 + c];
  };
  parallel_for(T, 0, [&](int64_t f) {  // both channels as one complex signal
    C y[kN];
    for (int i = 0; i < kN; i++) y[i] = C(sample(f * kHop - kN / 2 + i, 0) * t.win[i], sample(f * kHop - kN / 2 + i, 1) * t.win[i]);
    fft(t, y);
    double mag[2][kBins];
    for (int b = 0; b < kBins; b++) {
      const C a = y[b], c = std::conj(y[(kN - b) % kN]);
      mag[0][b] = std::abs(a + c) * 0.5;
      mag[1][b] = std::abs(a - c) * 0.5;
    }
    for (int c = 0; c < 2; c++)
      for (int m = 0; m < kBands; m++) {
        double v = 0;
        for (int b = t.b0[m]; b < t.b1[m]; b++) v += t.bank[m][b] * mag[c][b];
        o[((size_t)c * T + f) * kBands + m] = logf(std::max((float)v, 1e-5f));
      }
  });
  return o;
}

// ---------------- convolutions ----------------
// rows are times: a kernel reaches its whole length back in them, evenly to both sides in the bands; a halving one reads the band behind the last as silence
LtxAudioEncoder::Img LtxAudioEncoder::conv(const Conv& c, const Img& x, int stride, const Img* resid) const {
  if (x.Cp != c.cin_p) FAIL("LTX audio VAE: %d channels where a convolution reads %d", x.Cp, c.cin_p);
  Img y;
  y.H = (x.H + stride - 1) / stride; y.W = x.W / stride; y.C = c.cout; y.Cp = c.cout_p;
  y.b = DBuf((size_t)y.H * y.W * y.Cp * 2);
  kern::ConvParams p{};
  p.in = x.b.as<bf16_t>(); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = p.kw = c.k; p.stride = stride;
  p.pad_t = c.k - 1; p.pad_l = stride == 2 ? 0 : c.k / 2; p.upsample = 0;
  p.Ho = y.H; p.Wo = y.W; p.bias = c.b.as<float>(); p.resid = resid ? resid->b.as<bf16_t>() : nullptr;
  p.out = y.b.as<bf16_t>();
  rt::conv2d(p, st_main());
  return y;
}
LtxAudioEncoder::Img LtxAudioEncoder::normed(const Img& x) const {
  Img y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.b = DBuf((size_t)x.H * x.W * x.Cp * 2);
  kern::vae_norm(x.b.as<bf16_t>(), x.H * x.W, x.C, x.Cp, ones_.as<float>(), true, y.b.as<bf16_t>(), st_main());
  return y;
}
LtxAudioEncoder::Img LtxAudioEncoder::res(const Res& r, Img x) const {
  const Img n = normed(conv(r.c1, normed(x), 1, nullptr));
  if (!r.has_sc) return conv(r.c2, n, 1, &x);
  const Img s = conv(r.sc, x, 1, nullptr);
  return conv(r.c2, n, 1, &s);
}

std::vector<float> LtxAudioEncoder::latents(const std::vector<float>& mel, int T) const {
  if (!loaded_) FAIL("the audio encoder is not loaded");
  if (T < 1 || mel.size() != (size_t)2 * T * BANDS) FAIL("LTX audio VAE: %zu log-mels for %d rows", mel.size(), T);
  Img x;
  x.H = T; x.W = BANDS; x.C = 2; x.Cp = in_.cin_p;
  std::vector<uint16_t> b((size_t)T * BANDS * x.Cp, 0);
  for (int c = 0; c < 2; c++)
    for (int t = 0; t < T; t++)
      for (int m = 0; m < BANDS; m++) b[((size_t)t * BANDS + m) * x.Cp + c] = f2bf(mel[((size_t)c * T + t) * BANDS + m]);
  x.b = upload(b);
  x = conv(in_, x, 1, nullptr);
  for (const Level& L : levels_) {
    for (const Res& r : L.r) x = res(r, std::move(x));
    if (L.has_down) x = conv(L.down, x, 2, nullptr);
  }
  for (const Res& r : mid_) x = res(r, std::move(x));
  x = conv(out_, normed(x), 1, nullptr);
  if (x.W != 16) FAIL("LTX audio VAE: %d bands of latents", x.W);
  const auto v = download<uint16_t>(x.b.get(), (size_t)x.H * x.W * x.Cp);
  std::vector<float> z((size_t)x.H * ZC);
  for (int t = 0; t < x.H; t++)
    for (int c = 0; c < 8; c++)  // (the means: the first half)
      for (int f = 0; f < 16; f++) {
        const int i = c * 16 + f;
        z[(size_t)t * ZC + i] = (bf2f(v[((size_t)t * 16 + f) * x.Cp + c]) - mean_[i]) / std_[i];
      }
  return z;
}

std::vector<float> LtxAudioEncoder::encode(const float* s, size_t n) const {
  Timer tm;
  const std::vector<float> z = latents(mels(s, n), 1 + (int)(n / kHop));
  LOGI("LTX sound: %zu samples x 2 -> %zu latents in %.1f ms", n, z.size() / ZC, tm.ms());
  return z;
}

}  // namespace korat
