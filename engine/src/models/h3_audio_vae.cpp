#include "models/h3_audio_vae.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>

namespace korat {

static constexpr int kDil[3] = {1, 3, 5};  // resblock_dilation_sizes (official default, not in the metadata)

bool H3AudioVAE::is_h3_audio(const SafeTensors& st) {
  return st.has("dec_in_proj.weight") && st.has("decoder.conv_pre.weight") && st.has("decoder.ups.0.0.weight") &&
         st.has("decoder.conv_post.weight");
}

// Conv1d [Cout, Cin, k] -> tap-major [Cout][k][Cin]
H3AudioVAE::C1d H3AudioVAE::load_c1d(const SafeTensors& st, const std::string& p, int dil, bool bias) {
  const TInfo& ti = st.info(p + ".weight");
  if (ti.shape.size() != 3) FAIL("%s: expected a Conv1d weight", p.c_str());
  C1d c;
  c.cout = (int)ti.shape[0];
  c.cin = (int)ti.shape[1];
  c.k = (int)ti.shape[2];
  c.dil = dil;
  if (c.cin % 8) FAIL("%s: %d input channels (need a multiple of 8)", p.c_str(), c.cin);
  std::vector<float> w = st.to_f32(p + ".weight");
  if (c.k > 1) {
    std::vector<float> t(w.size());
    for (int co = 0; co < c.cout; co++)
      for (int ci = 0; ci < c.cin; ci++)
        for (int j = 0; j < c.k; j++)
          t[((size_t)co * c.k + j) * c.cin + ci] = w[((size_t)co * c.cin + ci) * c.k + j];
    w.swap(t);
  }
  c.w = upload(w, false);
  if (bias) c.b = upload(st.to_f32(p + ".bias"), false);
  bytes_ += c.w.size() + c.b.size();
  return c;
}

// ConvTranspose1d [Cin, Cout, K], stride R, padding (K - R) / 2, split into R phases:
//   y[co][t] = b[co] + sum_ci sum_m W[ci][co][p + m R] * x[ci][q - m],   t + pad = q R + p
H3AudioVAE::Up H3AudioVAE::load_up(const SafeTensors& st, const std::string& p, int rate) {
  const TInfo& ti = st.info(p + ".weight");
  if (ti.shape.size() != 3) FAIL("%s: expected a ConvTranspose1d weight", p.c_str());
  Up u;
  u.cin = (int)ti.shape[0];
  u.cout = (int)ti.shape[1];
  u.k = (int)ti.shape[2];
  u.r = rate;
  u.pad = (u.k - u.r) / 2;
  u.ntap = (u.k + u.r - 1) / u.r;
  if (u.cin % 8 || u.k < u.r) FAIL("%s: unsupported transposed conv (Cin %d, K %d, stride %d)", p.c_str(), u.cin, u.k, u.r);
  const std::vector<float> w = st.to_f32(p + ".weight");
  std::vector<float> t((size_t)u.r * u.cout * u.ntap * u.cin, 0.f);
  for (int ph = 0; ph < u.r; ph++)
    for (int co = 0; co < u.cout; co++)
      for (int m = 0; m < u.ntap; m++) {
        const int j = ph + m * u.r;
        if (j >= u.k) continue;
        float* dst = &t[(((size_t)ph * u.cout + co) * u.ntap + m) * u.cin];
        for (int ci = 0; ci < u.cin; ci++) dst[ci] = w[((size_t)ci * u.cout + co) * u.k + j];
      }
  u.w = upload(t, false);
  u.b = upload(st.to_f32(p + ".bias"), false);
  bytes_ += u.w.size() + u.b.size();
  return u;
}

H3AudioVAE::Act H3AudioVAE::load_act(const SafeTensors& st, const std::string& p) {
  const std::vector<float> al = st.to_f32(p + ".act.alpha"), be = st.to_f32(p + ".act.beta");
  if (al.size() != be.size() || al.empty()) FAIL("%s: bad SnakeBeta parameters", p.c_str());
  Act a;
  a.c = (int)al.size();
  std::vector<float> ab(2 * al.size());
  for (size_t i = 0; i < al.size(); i++) {
    ab[i] = expf(al[i]);
    const float eb = expf(be[i]);
    ab[al.size() + i] = 1.f / (eb + 1e-9f);
  }
  a.ab = upload(ab, false);
  bytes_ += a.ab.size();
  // resampling filters: identical Kaiser-sinc buffers in every activation; keep one copy, verify the rest
  const std::vector<float> fu = st.to_f32(p + ".upsample.filter"), fd = st.to_f32(p + ".downsample.lowpass.filter");
  if (fu.size() != 12 || fd.size() != 12) FAIL("%s: expected 12-tap resampling filters", p.c_str());
  if (filt_.up[5] == 0.f) {
    memcpy(filt_.up, fu.data(), 48);
    memcpy(filt_.down, fd.data(), 48);
  } else if (memcmp(filt_.up, fu.data(), 48) || memcmp(filt_.down, fd.data(), 48)) {
    FAIL("%s: resampling filters differ between activations", p.c_str());
  }
  return a;
}

void H3AudioVAE::load(const std::string& path) {
  if (loaded_ && path == path_) return;
  unload();
  Timer t;
  SafeTensors st(path);
  if (!is_h3_audio(st)) FAIL("%s is not a MiniMax-H3 audio VAE", path.c_str());
  zc_ = (int)st.info("dec_in_proj.weight").shape[1];
  // latent statistics: the fp64-printed values in the metadata JSON (rounded to fp32 like the pipeline's
  // torch.tensor(config.latents_mean)); the stored fp32 tensors as a fallback
  std::vector<int> rates = {5, 5, 2, 2, 2, 2, 2};
  auto md = st.metadata().find("minimax_h3_audio_vae");
  if (md != st.metadata().end()) {
    const auto j = nlohmann::json::parse(md->second);
    for (const auto& v : j.at("latents_mean")) mean_.push_back((float)v.get<double>());
    for (const auto& v : j.at("latents_std")) std_.push_back((float)v.get<double>());
    if (j.contains("kwargs") && j["kwargs"].contains("decoder_rates")) {
      rates.clear();
      for (const auto& v : j["kwargs"]["decoder_rates"]) rates.push_back(v.get<int>());
    }
  } else {
    mean_ = st.to_f32("latents_mean");
    std_ = st.to_f32("latents_std");
  }
  if ((int)mean_.size() != zc_ || (int)std_.size() != zc_) FAIL("%s: latent statistics do not match %d channels", path.c_str(), zc_);

  in_proj_ = load_c1d(st, "dec_in_proj", 1);
  pre_ = load_c1d(st, "decoder.conv_pre", 1);
  int nup = 0, nrb = 0;
  while (st.has(strf("decoder.ups.%d.0.weight", nup))) nup++;
  while (st.has(strf("decoder.resblocks.%d.convs1.0.weight", nrb))) nrb++;
  if (nup != (int)rates.size() || nup == 0 || nrb % nup) FAIL("%s: %d upsamplers / %d resblocks vs %d rates", path.c_str(), nup, nrb, (int)rates.size());
  const int nk = nrb / nup;
  hop_ = 1;
  for (int i = 0; i < nup; i++) {
    Stage S;
    S.up = load_up(st, strf("decoder.ups.%d.0", i), rates[i]);
    hop_ *= rates[i];
    for (int j = 0; j < nk; j++) {
      const std::string p = strf("decoder.resblocks.%d.", i * nk + j);
      AMP A;
      for (int m = 0; m < 3; m++) {
        A.c1[m] = load_c1d(st, p + strf("convs1.%d", m), kDil[m]);
        A.c2[m] = load_c1d(st, p + strf("convs2.%d", m), 1);
        if (A.c1[m].cin != S.up.cout || A.c1[m].cout != S.up.cout || A.c2[m].cin != S.up.cout || A.c2[m].cout != S.up.cout)
          FAIL("%s: channel mismatch", p.c_str());
      }
      for (int m = 0; m < 6; m++) A.a[m] = load_act(st, p + strf("activations.%d", m));
      S.rb.push_back(std::move(A));
    }
    stages_.push_back(std::move(S));
  }
  post_act_ = load_act(st, "decoder.activation_post");
  {
    const TInfo& ti = st.info("decoder.conv_post.weight");  // [1, C, k], no bias
    if (ti.shape.size() != 3 || ti.shape[0] != 1) FAIL("%s: unexpected conv_post", path.c_str());
    post_c_ = (int)ti.shape[1];
    post_k_ = (int)ti.shape[2];
    post_w_ = upload(st.to_f32("decoder.conv_post.weight"), false);
    bytes_ += post_w_.size();
  }
  if (pre_.cin != in_proj_.cout || stages_[0].up.cin != pre_.cout || post_c_ != stages_.back().up.cout)
    FAIL("%s: unexpected decoder widths", path.c_str());
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("H3 audio VAE decoder loaded from %s (%d stages, hop %d, %.0f MB) in %.0f ms", path.c_str(), nup, hop_,
       bytes_ / 1048576.0, t.ms());
}

void H3AudioVAE::unload() {
  in_proj_ = C1d();
  pre_ = C1d();
  stages_.clear();
  post_act_ = Act();
  post_w_.reset();
  mean_.clear();
  std_.clear();
  filt_ = kern::H3AFilter{};
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

void H3AudioVAE::conv(const C1d& c, const float* x, int B, int L, float* y, const float* resid) {
  kern::H3AConv p;
  p.x = x; p.xbs = (int64_t)c.cin * L; p.Lin = L; p.Cin = c.cin;
  p.w = c.w.as<float>(); p.bias = c.b ? c.b.as<float>() : nullptr;
  p.Cout = c.cout; p.taps = c.k; p.dil = c.dil; p.in_off = -c.dil * (c.k - 1) / 2;
  p.y = y; p.ybs = (int64_t)c.cout * L; p.ldy = L; p.N = L; p.ostride = 1; p.out_off = 0;
  p.resid = resid;
  p.B = B;
  kern::h3a_conv(p, st_main());
}

void H3AudioVAE::up(const Up& u, const float* x, int B, int L, float* y) {
  const int Lo = (L - 1) * u.r - 2 * u.pad + u.k;
  for (int ph = 0; ph < u.r; ph++) {
    const int q0 = u.pad > ph ? (u.pad - ph + u.r - 1) / u.r : 0;  // first q with q R + ph - pad >= 0
    const int off = q0 * u.r + ph - u.pad;
    if (off >= Lo) continue;
    kern::H3AConv p;
    p.x = x; p.xbs = (int64_t)u.cin * L; p.Lin = L; p.Cin = u.cin;
    p.w = u.w.as<float>() + (size_t)ph * u.cout * u.ntap * u.cin; p.bias = u.b.as<float>();
    p.Cout = u.cout; p.taps = u.ntap; p.dil = -1; p.in_off = q0;  // tap m reads x[q - m], q = n + q0
    p.y = y; p.ybs = (int64_t)u.cout * Lo; p.ldy = Lo; p.N = (Lo - off + u.r - 1) / u.r; p.ostride = u.r; p.out_off = off;
    p.B = B;
    kern::h3a_conv(p, st_main());
  }
}

void H3AudioVAE::act(const Act& a, const float* x, int B, int L, float* y) {
  kern::h3a_act(x, y, B, a.c, L, a.ab.as<float>(), filt_, st_main());
}

std::vector<float> H3AudioVAE::decode(const std::vector<float>& zn, int Ta) {
  if (!loaded_) FAIL("H3 audio VAE not loaded");
  const int B = 2;
  if (Ta < 1 || zn.size() != (size_t)B * zc_ * Ta) FAIL("H3 audio VAE decode: %zu latent values for Ta=%d", zn.size(), Ta);
  Timer tm;
  // de-normalise (fp32 multiply, then add, as torch)
  std::vector<float> z(zn.size());
  for (int b = 0; b < B; b++)
    for (int c = 0; c < zc_; c++)
      for (int t = 0; t < Ta; t++) {
        const size_t i = ((size_t)b * zc_ + c) * Ta + t;
        const float s = zn[i] * std_[c];
        z[i] = s + mean_[c];
      }
  DBuf x;
  {
    DBuf zb = upload(z);
    DBuf h = dalloc<float>((size_t)B * in_proj_.cout * Ta);
    conv(in_proj_, zb.as<float>(), B, Ta, h.as<float>(), nullptr);
    x = dalloc<float>((size_t)B * pre_.cout * Ta);
    conv(pre_, h.as<float>(), B, Ta, x.as<float>(), nullptr);
  }
  int L = Ta;
  for (const Stage& S : stages_) {
    const int C = S.up.cout, Lo = (L - 1) * S.up.r - 2 * S.up.pad + S.up.k;
    const size_t n = (size_t)B * C * Lo;
    DBuf h = dalloc<float>(n), sum = dalloc<float>(n), r = dalloc<float>(n), t1 = dalloc<float>(n), t2 = dalloc<float>(n);
    up(S.up, x.as<float>(), B, L, h.as<float>());
    x.reset();
    L = Lo;
    // mean of the AMP blocks, each x <- x + conv2(act(conv1(act(x)))) per dilation; summed in order, then / count
    for (size_t j = 0; j < S.rb.size(); j++) {
      const AMP& A = S.rb[j];
      float* w = j == 0 ? sum.as<float>() : r.as<float>();
      const float* src = h.as<float>();
      for (int m = 0; m < 3; m++) {
        act(A.a[2 * m], src, B, L, t1.as<float>());
        conv(A.c1[m], t1.as<float>(), B, L, t2.as<float>(), nullptr);
        act(A.a[2 * m + 1], t2.as<float>(), B, L, t1.as<float>());
        conv(A.c2[m], t1.as<float>(), B, L, w, src);
        src = w;
      }
      if (j > 0) kern::h3a_acc(sum.as<float>(), r.as<float>(), (int64_t)n, j + 1 == S.rb.size() ? (float)S.rb.size() : 1.f, st_main());
    }
    x = std::move(sum);
  }
  const int C = post_c_;
  DBuf t1 = dalloc<float>((size_t)B * C * L), out = dalloc<float>((size_t)B * L);
  act(post_act_, x.as<float>(), B, L, t1.as<float>());
  kern::h3a_post(t1.as<float>(), B, C, L, post_w_.as<float>(), post_k_, out.as<float>(), st_main());
  std::vector<float> o = download<float>(out.get(), (size_t)B * L);
  LOGI("H3 audio VAE decode: %d latents -> %d samples x 2 in %.1f ms", Ta, L, tm.ms());
  return o;
}

}  // namespace korat
