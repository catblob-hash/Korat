#include "models/ltx_audio.h"
#include "core/os.h"
#include "runtime/ops.h"
#include "runtime/sched/free1d.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace korat {

static constexpr int kDil[3] = {1, 3, 5};

template <class F> static void parallel_for(int n, int threads, F&& f) {
  std::vector<std::thread> t;
  for (int k = 0; k < threads; k++) t.emplace_back([&, k] { for (int i = (int)((int64_t)n * k / threads); i < (int)((int64_t)n * (k + 1) / threads); i++) f(i); });
  for (auto& x : t) x.join();
}

// ---------------- vocoder ----------------
std::string LtxVocoder::nm(const std::string& d) const {
  std::string n = d + ".";
  if (orig_)
    for (auto& [a, b] : {std::pair<const char*, const char*>{"resnets.", "resblocks."}, {"upsamplers.", "ups."}, {"conv_in.", "conv_pre."}, {"conv_out.", "conv_post."}, {"act_out.", "act_post."},
                         {".downsample.", ".downsample.lowpass."}})
      if (const size_t i = n.find(a); i != std::string::npos) n = n.substr(0, i) + b + n.substr(i + strlen(a));
  n.pop_back();
  return pre_ + n;
}
bool LtxVocoder::has(const SafeTensors& st, const std::string& p) { return st.has(p + "conv_in.weight") || st.has(p + "conv_pre.weight"); }

LtxVocoder::Act LtxVocoder::load_act(const SafeTensors& st, const std::string& p) {
  Act a;
  if (!snake_) return a;
  const std::vector<float> al = st.to_f32(nm(p + "act.alpha")), be = st.to_f32(nm(p + "act.beta")), fu = st.to_f32(nm(p + "upsample.filter")), fd = st.to_f32(nm(p + "downsample.filter"));
  if (al.size() != be.size() || fu.size() != 12 || fd.size() != 12) FAIL("%s: unexpected activation", nm(p).c_str());
  std::vector<float> ab(2 * al.size());
  for (size_t i = 0; i < al.size(); i++) {
    ab[i] = expf(al[i]);
    ab[al.size() + i] = 1.f / (expf(be[i]) + 1e-9f);
  }
  a.ab = upload(ab, false);
  bytes_ += a.ab.size();
  if (filt_.up[5] == 0.f) {
    memcpy(filt_.up, fu.data(), 48);
    memcpy(filt_.down, fd.data(), 48);
  } else if (memcmp(filt_.up, fu.data(), 48) || memcmp(filt_.down, fd.data(), 48)) {
    FAIL("%s: resampling filters differ between activations", nm(p).c_str());
  }
  return a;
}

void LtxVocoder::load(const SafeTensors& st, const std::string& prefix, const std::vector<int>& rates, bool tanh_out) {
  pre_ = prefix;
  orig_ = st.has(prefix + "conv_pre.weight");
  tanh_ = tanh_out;
  snake_ = st.has(nm("act_out.act.alpha"));
  // (LTX-2.3 has two vocoders, the first of 768 channels: with the usual widths by blocks of 4 they would hold 88 MiB more than the kept kernels' weights, so 63)
  const sched::Free1dRooms room(st.info(orig_ ? prefix + "conv_pre.weight" : nm("conv_in") + ".weight").shape[0] == 1024 ? sched::Free1dRoom() : sched::Free1dRoom{192, 192, 384});
  in_ = load_conv1d(st, nm("conv_in"));
  int nr = 0;
  while (st.has(nm(strf("resnets.%d.convs1.0.weight", nr)))) nr++;
  const int ns = (int)rates.size(), nk = nr / std::max(ns, 1);
  if (!ns || nr % ns || !st.has(nm(strf("upsamplers.%d.weight", ns - 1))) || st.has(nm(strf("upsamplers.%d.weight", ns)))) FAIL("%s*: not a vocoder of %d stages", prefix.c_str(), ns);
  bytes_ = in_.bytes();
  for (int s = 0; s < ns; s++) {
    Stage S;
    const int k = (int)st.info(nm(strf("upsamplers.%d.weight", s))).shape[2];
    S.up = load_tconv1d(st, nm(strf("upsamplers.%d", s)), rates[s], (k - rates[s]) / 2, 0);
    if (S.up.out_len(100) != 100 * rates[s]) FAIL("%s: a stage of stride %d and kernel %d", prefix.c_str(), rates[s], k);
    hop_ *= rates[s];
    bytes_ += S.up.bytes();
    for (int j = 0; j < nk; j++) {
      Unit u;
      const std::string p = strf("resnets.%d.", s * nk + j);
      for (int m = 0; m < 3; m++) {
        u.c1[m] = load_conv1d(st, nm(p + strf("convs1.%d", m)), kDil[m]);
        u.c2[m] = load_conv1d(st, nm(p + strf("convs2.%d", m)));
        u.a[2 * m] = load_act(st, p + strf("acts1.%d.", m));
        u.a[2 * m + 1] = load_act(st, p + strf("acts2.%d.", m));
        bytes_ += u.c1[m].bytes() + u.c2[m].bytes();
      }
      S.u.push_back(std::move(u));
    }
    stages_.push_back(std::move(S));
  }
  last_ = load_act(st, "act_out.");
  out_ = load_conv1d(st, nm("conv_out"));
  bytes_ += out_.bytes();
  if (out_.cout != 2) FAIL("%s*: %d channels of sound", prefix.c_str(), out_.cout);
  if (out_.cin % 8) FAIL("%s*: %d channels before the last convolution", prefix.c_str(), out_.cin);
  sync();
}

void LtxVocoder::act(const Act& a, const float* x, int C, int L, float* y, float slope) const {
  if (snake_) kern::h3a_act(x, y, 1, C, L, a.ab.as<float>(), filt_, st_main());
  else kern::point1d(kern::Point1d::Leaky, slope, x, y, (int64_t)C * L, st_main());
}

std::vector<float> LtxVocoder::run(const float* xin, int T) const {
  int L = T;
  DBuf x = dalloc<float>((size_t)in_.cout * L);
  {
    DBuf b = upload(std::vector<float>(xin, xin + (size_t)in_.cin * T));
    kern::Conv1dStep s = in_.step(b.as<float>(), 1, L);
    s.y = x.as<float>();
    kern::conv1d_step(s, st_main());
  }
  auto conv = [&](const Conv1dLayer& c, const float* a, float* y, const float* resid) {
    kern::Conv1dStep s = c.step(a, 1, L);
    s.y = y;
    s.resid = resid;
    kern::conv1d_step(s, st_main());
  };
  for (const Stage& S : stages_) {
    if (!snake_) act({}, x.as<float>(), S.up.cin, L, x.as<float>(), 0.1f);
    const int C = S.up.cout, Lo = S.up.out_len(L);
    const size_t n = (size_t)C * Lo;
    DBuf h = dalloc<float>(n), sum = dalloc<float>(n), r = dalloc<float>(n), t1 = dalloc<float>(n), t2 = dalloc<float>(n);
    {
      kern::Conv1dStep s = S.up.step(x.as<float>(), 1, L);
      s.y = h.as<float>();
      kern::conv1d_step(s, st_main());
    }
    x.reset();
    L = Lo;
    // the mean of the residual blocks, summed in order
    for (size_t j = 0; j < S.u.size(); j++) {
      const Unit& u = S.u[j];
      float* w = j == 0 ? sum.as<float>() : r.as<float>();
      const float* src = h.as<float>();
      for (int m = 0; m < 3; m++) {
        act(u.a[2 * m], src, C, L, t1.as<float>(), 0.1f);
        conv(u.c1[m], t1.as<float>(), t2.as<float>(), nullptr);
        act(u.a[2 * m + 1], t2.as<float>(), C, L, t1.as<float>(), 0.1f);
        conv(u.c2[m], t1.as<float>(), w, src);
        src = w;
      }
      if (j > 0) kern::h3a_acc(sum.as<float>(), r.as<float>(), (int64_t)n, j + 1 == S.u.size() ? (float)S.u.size() : 1.f, st_main());
    }
    x = std::move(sum);
  }
  DBuf t = dalloc<float>((size_t)out_.cin * L), o = dalloc<float>((size_t)2 * L);
  act(last_, x.as<float>(), out_.cin, L, t.as<float>(), 0.01f);  // (2.0's last one has torch's own slope)
  kern::Conv1dStep s = out_.step(t.as<float>(), 1, L);
  s.y = o.as<float>();
  kern::conv1d_step(s, st_main());
  if (tanh_) kern::point1d(kern::Point1d::Tanh, 0.f, o.as<float>(), o.as<float>(), (int64_t)2 * L, st_main());
  return download<float>(o.get(), (size_t)2 * L);
}

// ---------------- mel decoder ----------------
static std::string vae_prefix(const SafeTensors& st) {
  for (const char* p : {"", "audio_vae."})
    if (st.has(std::string(p) + "decoder.mid.block_1.conv1.conv.weight") && st.has(std::string(p) + "decoder.up.0.block.0.conv1.conv.weight")) return p;
  return "?";
}
bool LtxAudio::is_audio_vae(const SafeTensors& st) { return vae_prefix(st) != "?"; }

void LtxAudio::load(const std::string& vae, const std::string& voc) {
  if (loaded_ && vae == vae_ && voc == voc_) return;
  unload();
  Timer tm;
  {
    SafeTensors st(vae);
    const std::string p = vae_prefix(st);
    if (p == "?") FAIL("%s is not LTX-2's audio VAE", vae.c_str());
    const bool d = st.has(p + "latents_mean");
    mean_ = st.to_f32(p + (d ? "latents_mean" : "per_channel_statistics.mean-of-means"));
    std_ = st.to_f32(p + (d ? "latents_std" : "per_channel_statistics.std-of-means"));
    if (mean_.size() != ZC || std_.size() != ZC) FAIL("%s: unexpected latent statistics", vae.c_str());
    auto conv = [&](const std::string& n) {
      Conv c = load_conv(st, p + "decoder." + n + ".conv");
      bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size();
      return c;
    };
    auto res = [&](const std::string& n) {
      Res r;
      r.c1 = conv(n + ".conv1");
      r.c2 = conv(n + ".conv2");
      if (st.has(p + "decoder." + n + ".nin_shortcut.conv.weight")) {
        r.sc = conv(n + ".nin_shortcut");
        r.has_sc = true;
      }
      return r;
    };
    if (st.has(p + "decoder.mid.attn_1.q.weight")) FAIL("%s: attention in the audio VAE is not supported", vae.c_str());
    in_ = conv("conv_in");
    mid_[0] = res("mid.block_1");
    mid_[1] = res("mid.block_2");
    int n = 0;
    while (st.has(p + strf("decoder.up.%d.block.0.conv1.conv.weight", n))) n++;
    int widest = in_.cout_p;
    for (int i = n - 1; i >= 0; i--) {
      Level L;
      for (int j = 0; st.has(p + strf("decoder.up.%d.block.%d.conv1.conv.weight", i, j)); j++) L.r.push_back(res(strf("up.%d.block.%d", i, j)));
      if (i) {
        L.up = conv(strf("up.%d.upsample.conv", i));
        L.has_up = true;
      }
      levels_.push_back(std::move(L));
    }
    out_ = conv("conv_out");
    if (n != 3 || in_.cin != 8 || out_.cout != 2) FAIL("%s: unexpected audio VAE", vae.c_str());
    ones_ = upload(std::vector<float>(widest, 1.f), false);
  }
  {
    SafeTensors st(voc);
    std::string p = "?";
    for (const char* q : {"", "vocoder."})
      if (LtxVocoder::has(st, std::string(q) + "vocoder.") || LtxVocoder::has(st, q)) { p = q; break; }
    if (p == "?") FAIL("%s holds no LTX-2 vocoder", voc.c_str());
    if (LtxVocoder::has(st, p + "bwe_generator.")) {
      v1_.load(st, p + "vocoder.", {5, 2, 2, 2, 2, 2}, false);
      v2_.load(st, p + "bwe_generator.", {6, 5, 2, 2, 2}, false);
      const std::vector<float> b = st.to_f32(p + "mel_stft.stft_fn.forward_basis");
      melb_ = st.to_f32(p + "mel_stft.mel_basis");
      if (b.size() != 514 * 512 || melb_.size() != 64 * 257 || v1_.hop() != 160 || v2_.hop() != 240) FAIL("%s: unexpected second stage of the vocoder", voc.c_str());
      stft_ = upload(b, false);
      rate_ = 48000;
    } else {
      v1_.load(st, LtxVocoder::has(st, p + "vocoder.") ? p + "vocoder." : p, {6, 5, 2, 2, 2}, true);
      rate_ = 24000;
    }
    if (v1_.in_channels() != 128) FAIL("%s: a vocoder of %d channels in", voc.c_str(), v1_.in_channels());
  }
  sync();
  vae_ = vae;
  voc_ = voc;
  loaded_ = true;
  LOGI("LTX audio decoder loaded (%d Hz, %.0f MB) in %.0f ms", rate_, bytes() / 1048576.0, tm.ms());
}

void LtxAudio::unload() {
  sync();
  levels_.clear();
  in_ = Conv();
  out_ = Conv();
  mid_[0] = Res();
  mid_[1] = Res();
  v1_ = LtxVocoder();
  v2_ = LtxVocoder();
  stft_.reset();
  ones_.reset();
  melb_.clear();
  loaded_ = false;
  bytes_ = 0;
}

// rows are times: a kernel reaches its whole length back in them, evenly to both sides in the bins. up: nearest 2 x before it, the first row out dropped
LtxAudio::Img LtxAudio::conv(const Conv& c, const Img& x, int pad_top, bool up, const Img* resid) const {
  if (x.Cp != c.cin_p) FAIL("LTX audio VAE: %d channels where a convolution reads %d", x.Cp, c.cin_p);
  Img y;
  y.H = up ? 2 * x.H - 1 : x.H; y.W = up ? 2 * x.W : x.W; y.C = c.cout; y.Cp = c.cout_p;
  y.b = DBuf((size_t)y.H * y.W * y.Cp * 2);
  kern::ConvParams p{};
  p.in = x.b.as<bf16_t>(); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = p.kw = c.k; p.stride = 1;
  p.pad_t = up ? pad_top - 1 : pad_top; p.pad_l = c.k / 2; p.upsample = up;
  p.Ho = y.H; p.Wo = y.W; p.bias = c.b.as<float>(); p.resid = resid ? resid->b.as<bf16_t>() : nullptr;
  p.out = y.b.as<bf16_t>();
  rt::conv2d(p, st_main());
  return y;
}
LtxAudio::Img LtxAudio::normed(const Img& x) const {
  Img y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.b = DBuf((size_t)x.H * x.W * x.Cp * 2);
  kern::vae_norm(x.b.as<bf16_t>(), x.H * x.W, x.C, x.Cp, ones_.as<float>(), true, y.b.as<bf16_t>(), st_main());
  return y;
}
LtxAudio::Img LtxAudio::res(const Res& r, Img x) const {
  const Img h = conv(r.c1, normed(x), 2, false, nullptr), n = normed(h);
  if (!r.has_sc) return conv(r.c2, n, 2, false, &x);
  const Img s = conv(r.sc, x, 0, false, nullptr);
  return conv(r.c2, n, 2, false, &s);
}

std::vector<float> LtxAudio::mels(const float* z, int n) const {
  if (!loaded_) FAIL("the audio decoder is not loaded");
  if (n < 1) FAIL("no sound latents");
  Img x;
  x.H = n; x.W = 16; x.C = 8; x.Cp = 32;
  std::vector<uint16_t> b((size_t)n * 16 * 32, 0);
  for (int t = 0; t < n; t++)
    for (int c = 0; c < 8; c++)
      for (int f = 0; f < 16; f++) {
        const int i = c * 16 + f;
        b[((size_t)t * 16 + f) * 32 + c] = f2bf(z[(size_t)t * ZC + i] * std_[i] + mean_[i]);
      }
  x.b = upload(b);
  x = conv(in_, x, 2, false, nullptr);
  x = res(mid_[0], std::move(x));
  x = res(mid_[1], std::move(x));
  for (const Level& L : levels_) {
    for (const Res& r : L.r) x = res(r, std::move(x));
    if (L.has_up) x = conv(L.up, x, 2, true, nullptr);
  }
  x = conv(out_, normed(x), 2, false, nullptr);
  const auto v = download<uint16_t>(x.b.get(), (size_t)x.H * x.W * x.Cp);
  const int T = x.H;
  if (T != 4 * n - 3 || x.W != 64) FAIL("LTX audio VAE: a picture of %d x %d", T, x.W);
  std::vector<float> m((size_t)2 * 64 * T);
  for (int t = 0; t < T; t++)
    for (int f = 0; f < 64; f++)
      for (int c = 0; c < 2; c++) m[((size_t)c * 64 + f) * T + t] = bf2f(v[((size_t)t * 64 + f) * x.Cp + c]);
  return m;
}

std::vector<float> LtxAudio::samples(const std::vector<float>& mel, int T) const {
  std::vector<float> w = v1_.run(mel.data(), T);  // [2][n]
  int n = T * v1_.hop();
  std::vector<float> o;
  if (!v2_.loaded()) {
    o.resize((size_t)2 * n);
    for (int i = 0; i < n; i++)
      for (int c = 0; c < 2; c++) o[(size_t)i * 2 + c] = w[(size_t)c * n + i];
    return o;
  }
  // ---- the mels of what came out, from windows of 512 samples ending with each hop of 80 ----
  constexpr int kWin = 512, kHop = 80, kBins = 257;
  const int F = n / kHop, pad = kWin - kHop;  // (n is a multiple of 160)
  std::vector<float> spec;
  {
    std::vector<float> x((size_t)2 * (pad + n), 0.f);
    for (int c = 0; c < 2; c++) std::copy_n(w.data() + (size_t)c * n, n, x.data() + (size_t)c * (pad + n) + pad);
    DBuf b = upload(x), s = dalloc<float>((size_t)2 * F * 2 * kBins);
    for (int c = 0; c < 2; c++)
      kern::gemm_f32(b.as<float>() + (size_t)c * (pad + n), kHop, stft_.as<float>(), kWin, nullptr, s.as<float>() + (size_t)c * F * 2 * kBins, 2 * kBins, F, 2 * kBins, kWin, false, st_main());
    spec = download<float>(s.get(), (size_t)2 * F * 2 * kBins);
  }
  std::vector<float> m2((size_t)2 * 64 * F);
  parallel_for(F, 8, [&](int t) {
    float mag[kBins];
    for (int c = 0; c < 2; c++) {
      const float* s = spec.data() + ((size_t)c * F + t) * 2 * kBins;
      for (int k = 0; k < kBins; k++) mag[k] = sqrtf(s[k] * s[k] + s[kBins + k] * s[kBins + k]);
      for (int f = 0; f < 64; f++) {
        float a = 0.f;
        for (int k = 0; k < kBins; k++) a += melb_[(size_t)f * kBins + k] * mag[k];
        m2[((size_t)c * 64 + f) * F + t] = logf(std::max(a, 1e-5f));
      }
    }
  });
  const std::vector<float> hi = v2_.run(m2.data(), F);  // [2][3 n]
  // ---- the samples themselves at three times the rate: a sinc under a Hann window, 6 zeros to a side ----
  constexpr int kUp = 3, kSide = 7, kTaps = 2 * kSide * kUp + 1;
  float h[kTaps];
  for (int i = 0; i < kTaps; i++) {
    const float t = ((float)i / kUp - kSide) * 0.99f, q = std::clamp(t, -6.f, 6.f), win = cosf(q * (float)M_PI / 6.f / 2.f);
    const float s = t == 0.f ? 1.f : sinf((float)M_PI * t) / ((float)M_PI * t);
    h[i] = s * win * win * 0.99f / kUp;
  }
  o.resize((size_t)2 * 3 * n);
  // place i of the transposed convolution over x padded by its ends (kSide each): sum_q x[q] h[i - 3 q], the first 2 kSide kUp of them left out
  parallel_for(3 * n, 8, [&](int j) {
    const int i = j + 2 * kSide * kUp;
    for (int c = 0; c < 2; c++) {
      const float* x = w.data() + (size_t)c * n;
      float a = 0.f;
      for (int q = (i - kTaps + kUp) / kUp; q <= i / kUp; q++) a += x[std::clamp(q - kSide, 0, n - 1)] * h[i - kUp * q];
      o[(size_t)j * 2 + c] = std::clamp(hi[(size_t)c * 3 * n + j] + a * kUp, -1.f, 1.f);
    }
  });
  return o;
}

std::vector<float> LtxAudio::decode(const float* z, int n) const {
  Timer tm;
  const std::vector<float> o = samples(mels(z, n), 4 * n - 3);
  LOGI("LTX sound: %d latents -> %zu samples x 2 at %d Hz in %.1f ms", n, o.size() / 2, rate_, tm.ms());
  return o;
}

}  // namespace korat
