#include "models/h3_audio_vae.h"
#include "core/parallel.h"
#include "runtime/sched/free1d.h"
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

H3AudioVAE::C1d H3AudioVAE::load_c1d(const SafeTensors& st, const std::string& p, int dil, bool bias) {
  const TInfo& ti = st.info(p + ".weight");
  if (ti.shape.size() != 3) FAIL("%s: expected a Conv1d weight", p.c_str());
  C1d c;
  c.cout = (int)ti.shape[0];
  c.cin = (int)ti.shape[1];
  c.k = (int)ti.shape[2];
  c.dil = dil;
  if (c.cin % 8) FAIL("%s: %d input channels (need a multiple of 8)", p.c_str(), c.cin);
  c.f = make_conv1d(st.to_f32(p + ".weight"), bias ? st.to_f32(p + ".bias") : std::vector<float>(), c.cout, c.cin, c.k);
  c.f.dil = dil; c.f.in_off = -dil * (c.k - 1) / 2;
  bytes_ += c.f.bytes();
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
  u.f = make_tconv1d(w, st.to_f32(p + ".bias"), u.cin, u.cout, u.k, u.r, u.pad, 2 * u.pad);
  bytes_ += u.f.bytes();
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

  const sched::Free1dRooms room({256, 256, 512});  // (62 MiB more than the kept kernels' weights; with 7 taps by 4 up to 512 channels 80)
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
  kern::Conv1dStep s = c.f.step(x, B, L);
  s.y = y; s.resid = resid;
  run_conv1d(s);
}

void H3AudioVAE::up(const Up& u, const float* x, int B, int L, float* y) {
  kern::Conv1dStep s = u.f.step(x, B, L);
  s.y = y;
  run_conv1d(s);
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

// ---------------- encoder ----------------
void H3AudioEncoder::load(const std::string& path) {
  if (loaded() && path == path_) return;
  unload();
  Timer t;
  SafeTensors st(path);
  if (!st.has("encoder.block.0.weight") || !st.has("pre_block.attn.qkv.weight")) FAIL("%s has no encoder of MiniMax H3's audio VAE", path.c_str());
  if (auto md = st.metadata().find("minimax_h3_audio_vae"); md != st.metadata().end()) {
    const auto j = nlohmann::json::parse(md->second);
    for (const auto& v : j.at("latents_mean")) mean_.push_back((float)v.get<double>());
    for (const auto& v : j.at("latents_std")) std_.push_back((float)v.get<double>());
  } else {
    mean_ = st.to_f32("latents_mean");
    std_ = st.to_f32("latents_std");
  }
  enc_.load(st, "encoder.");
  if (enc_.channels() != 2048 || enc_.out_len(8000) != 10 || mean_.size() != 32 || std_.size() != 32) FAIL("%s: 2048 channels every 800 samples, 32 values a latent expected", path.c_str());
  const std::string p = "pre_block.";
  auto lin = [&](const std::string& n) {
    Lin l;
    l.w = st.to_f32(n + ".weight");
    l.b = st.to_f32(n + ".bias");
    l.out = (int)st.info(n + ".weight").shape[0];
    l.in = (int)(l.w.size() / l.out);
    return l;
  };
  std::vector<float> qb = st.to_f32(p + "attn.q_bias");
  const std::vector<float> vb = st.to_f32(p + "attn.v_bias"), w = st.to_f32(p + "attn.qkv.weight");
  if (qb.size() != 2048 || vb.size() != 2048 || w.size() != (size_t)6144 * 2048) FAIL("%s: pre_block's attention", path.c_str());
  const std::vector<float> kb = st.has(p + "attn.zero_k_bias") ? st.to_f32(p + "attn.zero_k_bias") : std::vector<float>(2048, 0.f);
  if (kb.size() != 2048) FAIL("%s: pre_block's attention", path.c_str());
  qb.insert(qb.end(), kb.begin(), kb.end());
  qb.insert(qb.end(), vb.begin(), vb.end());
  qkv_ = make_linear1d(w, qb, 6144, 2048);
  n1w_ = upload_vec1d(st.to_f32(p + "norm1.weight"));
  n1b_ = upload_vec1d(st.to_f32(p + "norm1.bias"));
  proj_ = lin(p + "proj"); attn_ = lin(p + "attn.proj"); w0_ = lin(p + "mlp.w0"); w1_ = lin(p + "mlp.w1"); w2_ = lin(p + "mlp.w2"); mean_proj_ = lin("mean_proj");
  if (proj_.in != 2048 || proj_.out != 32 || w0_.out != 64 || w1_.out != 64 || attn_.in != 32 || attn_.out != 32 || w0_.in != 32 || w2_.out != 32 || mean_proj_.in != 32 || mean_proj_.out != 32) FAIL("%s: pre_block's sizes", path.c_str());
  n3w_ = st.to_f32(p + "norm3.weight"); n3b_ = st.to_f32(p + "norm3.bias");
  n2w_ = st.to_f32(p + "norm2.weight"); n2b_ = st.to_f32(p + "norm2.bias");
  nmw_ = st.to_f32(p + "mlp.norm.weight"); nmb_ = st.to_f32(p + "mlp.norm.bias");
  bytes_ = qkv_.bytes() + n1w_.size() + n1b_.size();
  sync();
  path_ = path;
  LOGI("H3 audio VAE's encoder loaded from %s (%.0f MB) in %.0f ms", path.c_str(), bytes() / 1048576.0, t.ms());
}

std::vector<float> H3AudioEncoder::encode(const std::vector<float>& stereo, int& Ta) {
  if (!loaded()) FAIL("H3 audio VAE's encoder is not loaded");
  const size_t n = stereo.size() / 2;
  if (!n) FAIL("H3 audio VAE: an empty sound");
  Ta = (int)((n + 799) / 800);
  const int T = Ta, L = T * 800;
  std::vector<float> x((size_t)2 * L, 0.f);
  for (int c = 0; c < 2; c++) std::copy_n(stereo.begin() + c * n, n, x.begin() + (size_t)c * L);
  const DBuf dx = upload(x), h = enc_.encode(dx.as<float>(), 2, L);
  DBuf xn((size_t)2048 * T * 4), qkv((size_t)6144 * T * 4);
  std::vector<float> z((size_t)2 * 32 * T);
  auto norm = [](const float* a, int C, const std::vector<float>& w, const std::vector<float>& b, float* y) {
    double m = 0, v = 0;
    for (int i = 0; i < C; i++) m += a[i];
    m /= C;
    for (int i = 0; i < C; i++) v += (a[i] - m) * (a[i] - m);
    const float r = (float)(1.0 / std::sqrt(v / C + 1e-5));
    for (int i = 0; i < C; i++) y[i] = (float)(a[i] - m) * r * w[i] + b[i];
  };
  auto run = [](const Lin& l, const float* a, float* y) {
    for (int i = 0; i < l.out; i++) {
      float s = l.b[i];
      const float* w = &l.w[(size_t)i * l.in];
      for (int k = 0; k < l.in; k++) s += w[k] * a[k];
      y[i] = s;
    }
  };
  for (int c = 0; c < 2; c++) {
    const float* hc = h.as<float>() + (size_t)c * 2048 * T;
    kern::DwNorm1d d;
    d.x = hc; d.T = T; d.C = 2048; d.taps = 1; d.pad = 0; d.nw = n1w_.as<float>(); d.nb = n1b_.as<float>(); d.eps = 1e-5f; d.y = xn.as<float>();
    kern::dw_norm1d(d, st_main());
    kern::Conv1dStep s = qkv_.step(xn.as<float>(), 1, T);
    s.y = qkv.as<float>();
    run_conv1d(s);
    const std::vector<float> H = download<float>(hc, (size_t)2048 * T), Q = download<float>(qkv.get(), (size_t)6144 * T);
    std::vector<float> R((size_t)T * 6144);  // rows [q | k | v], 8 heads of 256 each
    parallel_ranges(6144, 64, [&](int64_t a, int64_t b) {
      for (int64_t k = a; k < b; k++)
        for (int t = 0; t < T; t++) R[(size_t)t * 6144 + k] = Q[(size_t)k * T + t];
    });
    parallel_ranges(T, 4, [&](int64_t t0, int64_t t1) {
      std::vector<float> r(2048), rn(2048), at(T), O(256);
      for (int64_t t = t0; t < t1; t++) {
        // causal attention, the heads' outputs added up
        std::fill(O.begin(), O.end(), 0.f);
        for (int hd = 0; hd < 8; hd++) {
          const float* q = &R[(size_t)t * 6144 + hd * 256];
          float top = -INFINITY, sum = 0.f;
          for (int64_t j = 0; j <= t; j++) {
            const float* k = &R[(size_t)j * 6144 + 2048 + hd * 256];
            float d[8] = {};
            for (int i = 0; i < 256; i += 8)
              for (int e = 0; e < 8; e++) d[e] += q[i + e] * k[i + e];
            at[j] = (((d[0] + d[1]) + (d[2] + d[3])) + ((d[4] + d[5]) + (d[6] + d[7]))) / 16;
            top = std::max(top, at[j]);
          }
          for (int64_t j = 0; j <= t; j++) sum += at[j] = std::exp(at[j] - top);
          for (int64_t j = 0; j <= t; j++) {
            const float* v = &R[(size_t)j * 6144 + 4096 + hd * 256];
            const float p = at[j] / sum;
            for (int i = 0; i < 256; i++) O[i] += p * v[i];
          }
        }
        for (int k = 0; k < 2048; k++) r[k] = H[(size_t)k * T + t];
        norm(r.data(), 2048, n3w_, n3b_, rn.data());
        float y[32], p[32], m[32], g[64], u[64], f[32];
        run(proj_, rn.data(), y);
        for (int k = 0; k < 32; k++) {  // the heads' mean, then the mean of 8 neighbours each
          float s8 = 0;
          for (int j = 0; j < 8; j++) s8 += O[k * 8 + j];
          p[k] = s8 / 64;
        }
        run(attn_, p, m);
        for (int k = 0; k < 32; k++) y[k] += m[k];
        norm(y, 32, n2w_, n2b_, p);
        norm(p, 32, nmw_, nmb_, m);
        run(w0_, m, g);
        run(w1_, m, u);
        for (int k = 0; k < w0_.out; k++) {  // GELU, the tanh form
          const float v = g[k];
          g[k] = 0.5f * v * (1.f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))) * u[k];
        }
        run(w2_, g, f);
        for (int k = 0; k < 32; k++) y[k] += f[k];
        run(mean_proj_, y, m);
        for (int k = 0; k < 32; k++) z[((size_t)c * 32 + k) * T + t] = (m[k] - mean_[k]) / std_[k];
      }
    });
  }
  return z;
}

}  // namespace korat
