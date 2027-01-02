#include "models/zipenhancer.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include "arch/denoise.h"
#include "arch/maps32.h"
#include "core/common.h"
#include "runtime/ops.h"

namespace korat {
namespace {

constexpr int kFft = 400, kHop = 100, kBins = kFft / 2 + 1;
using cd = std::complex<double>;

// the discrete Fourier transform of n values `step` apart (n = 2^a 5^b)
void fft(const cd* x, int n, int step, cd* y, const std::vector<cd>& turn, int N) {
  if (n == 1) { y[0] = x[0]; return; }
  const int r = n % 2 == 0 ? 2 : 5, m = n / r;
  for (int k = 0; k < r; k++) fft(x + k * step, m, step * r, y + k * m, turn, N);
  cd v[5];
  for (int j = 0; j < m; j++) {
    for (int k = 0; k < r; k++) v[k] = y[k * m + j] * turn[(size_t)((int64_t)j * k * (N / n) % N)];
    for (int q = 0; q < r; q++) {
      cd s = v[0];
      for (int k = 1; k < r; k++) s += v[k] * turn[(size_t)((int64_t)q * k * (N / r) % N)];
      y[q * m + j] = s;
    }
  }
}

struct Spectrum {
  std::vector<cd> turn, back;
  std::vector<double> win;
  Spectrum() : turn(kFft), back(kFft), win(kFft) {
    for (int i = 0; i < kFft; i++) {
      turn[i] = std::polar(1.0, -2 * M_PI * i / kFft);
      back[i] = std::conj(turn[i]);
      win[i] = (double)(float)(0.5 - 0.5 * std::cos(2 * M_PI * i / kFft));
    }
  }
};
const Spectrum& spectrum() {
  static const Spectrum s;
  return s;
}

}  // namespace

// (the decoders' first convolutions make 2 C channels a column: channel 2 c + u is channel c of column 2 f + u)
static bool shuffled(const std::string& name) { return name.find("_conv.0.conv1.") != std::string::npos; }

bool ZipEnhancer::is_zipenhancer(const SafeTensors& st) {
  for (const char* p : {"", "generator.", "model."})
    if (st.has(std::string(p) + "TSConformer.encoders.0.f_layers.0.self_attn_weights.linear_pos.weight") && st.has(std::string(p) + "mask_decoder.mask_conv.3.weight")) return true;
  return false;
}

void ZipEnhancer::unload() {
  t_.clear(); scale_.clear(); pool_.clear(); down_.clear();
  C_ = 0; bytes_ = 0;
}

void ZipEnhancer::load(const std::string& path) {
  unload();
  const SafeTensors st(path);
  if (!is_zipenhancer(st)) FAIL("%s is not ZipEnhancer", path.c_str());
  for (const char* p : {"", "generator.", "model."})
    if (st.has(std::string(p) + "dense_encoder.dense_conv_1.0.weight")) pre_ = p;
  for (auto& [name, info] : st.all()) {
    if (name.rfind(pre_, 0) != 0) continue;
    const std::string n = name.substr(pre_.size());
    if (n.rfind("dense_encoder.", 0) != 0 && n.rfind("TSConformer.", 0) != 0 && n.rfind("mask_decoder.", 0) != 0 && n.rfind("phase_decoder.", 0) != 0) continue;
    std::vector<float> v = st.to_f32(name);
    if (n.size() > 10 && n.compare(n.size() - 10, 10, ".log_scale") == 0) {
      scale_[n.substr(0, n.size() - 10)] = (float)std::exp((double)v.at(0));
      continue;
    }
    if (n.find(".downsample_") != std::string::npos) {  // (weights of what is taken together)
      double top = *std::max_element(v.begin(), v.end()), s = 0;
      for (float& f : v) f = (float)std::exp((double)f - top), s += f;
      for (float& f : v) f = (float)(f / s);
      pool_[n] = v;
    }
    if (n.find("dense_block.dense_block.") != std::string::npos && info.shape.size() == 4) {  // [out][in][2][3] -> six products of rows, [2][3][out][in]
      const size_t O = (size_t)info.shape[0], I = (size_t)info.shape[1];
      if (info.shape[2] != 2 || info.shape[3] != 3) FAIL("ZipEnhancer: %s has another kernel", n.c_str());
      std::vector<float> t(v.size());
      for (size_t o = 0; o < O; o++)
        for (size_t i = 0; i < I; i++)
          for (size_t k = 0; k < 6; k++) t[(k * O + o) * I + i] = v[(o * I + i) * 6 + k];
      v.swap(t);
    } else if (info.shape.size() == 4) {  // [out][in][1][k] -> a product of windows, [out][k][in]; an output that is shuffled into twice the columns: the first ones' channels, then the second ones'
      const size_t O = (size_t)info.shape[0], I = (size_t)info.shape[1], k = (size_t)info.shape[3];
      if (info.shape[2] != 1) FAIL("ZipEnhancer: %s has another kernel", n.c_str());
      std::vector<float> t(v.size());
      for (size_t o = 0; o < O; o++)
        for (size_t i = 0; i < I; i++)
          for (size_t j = 0; j < k; j++) t[((shuffled(n) ? o % 2 * (O / 2) + o / 2 : o) * k + j) * I + i] = v[(o * I + i) * k + j];
      v.swap(t);
    } else if (shuffled(n)) {
      std::vector<float> t(v.size());
      for (size_t o = 0; o < v.size(); o++) t[o % 2 * (v.size() / 2) + o / 2] = v[o];
      v.swap(t);
    }
    bytes_ += v.size() * 4;
    t_.emplace(n, upload(v));
  }
  auto dim = [&](const std::string& n, int d) { return (int)st.info(pre_ + n).shape.at((size_t)d); };
  const std::string L = "TSConformer.encoders.0.f_layers.0.";
  C_ = dim(L + "self_attn_weights.in_proj.weight", 1);
  pos_ = dim(L + "self_attn_weights.linear_pos.weight", 1);
  dp_ = dim(L + "self_attn_weights.linear_pos.weight", 0) / H_;
  dq_ = (dim(L + "self_attn_weights.in_proj.weight", 0) / H_ - dp_) / 2;
  dv_ = dim(L + "self_attn1.in_proj.weight", 0) / H_;
  K_ = dim(L + "conv_module1.depthwise_conv.weight", 2);
  for (int b = 0;; b++) {
    const std::string p = strf("TSConformer.encoders.%d.", b);
    const bool plain = t_.count(p + "f_layers.0.bypass_scale") > 0;
    if (!plain && !t_.count(p + "encoder.f_layers.0.bypass_scale")) break;
    auto of = [&](const char* n) { auto it = pool_.find(p + n); return it == pool_.end() ? 1 : (int)it->second.size(); };
    down_.push_back({of("downsample_t.bias"), of("downsample_f.bias")});
  }
  sync();
}

const float* ZipEnhancer::w(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) FAIL("ZipEnhancer: %s is missing", name.c_str());
  return it->second.as<float>();
}

void ZipEnhancer::norm(const std::string& p, float* x, int T, int F, int64_t lt, int64_t lf, bool border) {
  // (<p>1: the norm, <p>2: the slopes; numbered from the convolution in front of them)
  const size_t dot = p.rfind('.');
  const int k = std::stoi(p.substr(dot + 1));
  const std::string q = p.substr(0, dot + 1), a = q + std::to_string(k + 1), b = q + std::to_string(k + 2);
  DBuf sums((size_t)(T + 1) * C_ * 16, false);
  kern::ZipMap m;
  m.x = x; m.T = T; m.F = F; m.C = C_; m.lt = lt; m.lf = lf;
  kern::zip_norm(m, w(a + ".weight"), w(a + ".bias"), w(b + ".weight"), border, sums.as<double>(), st_main());
}

// four convolutions of 2 times (1, 2, 4, 8 apart, none ahead) by 3 columns, each over everything before it (the newest channels first): six products each, of the map's rows moved by so
// many, with zeros around the map
void ZipEnhancer::dense(const std::string& p, DBuf& map, int T, int F) {
  constexpr int kTop = 9;
  const int64_t W = F + 2, R = (int64_t)(T + kTop + 1) * W, L = 5 * C_;
  DBuf all((size_t)(R * L) * 4, false);
  HIP_CHECK(hipMemsetAsync(all.get(), 0, all.size(), st_main()));
  float* const a = all.as<float>();
  auto rows = [&](const float* x, int64_t ldx, int64_t bx, float* y, int64_t ldy, int64_t by) {
    kern::CopyRowsArgs c;
    c.x = x; c.ldx = ldx; c.bx = bx; c.y = y; c.ldy = ldy; c.by = by; c.n = T; c.r = F; c.D = C_;
    kern::copy_rows(c, st_main());
  };
  rows(map.as<float>(), C_, F, a + (kTop * W + 1) * L + 4 * C_, L, W);
  for (int i = 0; i < 4; i++) {
    const std::string q = p + strf("dense_block.%d.1", i);
    const int K = C_ * (i + 1);
    float* const y = a + kTop * W * L + (3 - i) * C_;
    for (int k = 0; k < 6; k++) {
      const int64_t by = (int64_t)(k < 3 ? -(1 << i) : 0) * W + k % 3 - 1;
      kern::gemm_f32(a + (kTop * W + by) * L + (4 - i) * C_, L, w(q + ".weight") + (int64_t)k * C_ * K, K, k ? nullptr : w(q + ".bias"), y, L, (int)(T * W), C_, K, k > 0, st_main());
    }
    norm(q, y + L, T, F, W * L, L, true);
  }
  rows(a + (kTop * W + 1) * L, L, W, map.as<float>(), C_, F);
}

void ZipEnhancer::layer(const std::string& p, DBuf& x, int T, int F, bool over_t) {
  const int C = C_;
  const int64_t n = (int64_t)T * F;
  kern::ZipSeq q;
  q.S = over_t ? T : F; q.B = over_t ? F : T; q.ss = over_t ? F : 1; q.bs = over_t ? 1 : F;
  auto dims = [&](const std::string& name) { return (int)(t_.at(name + ".bias").size() / 4); };
  auto buf = [&](int64_t c) { return DBuf((size_t)(n * c * 4), false); };
  auto lin = [&](const std::string& name, const float* a, int K, float* y, bool add) { kern::gemm_f32(a, K, w(name + ".weight"), K, w(name + ".bias"), y, dims(name), (int)n, dims(name), K, add, st_main()); };
  float* const v = x.as<float>();
  DBuf first = buf(C);
  HIP_CHECK(hipMemcpyAsync(first.get(), v, (size_t)n * C * 4, hipMemcpyDeviceToDevice, st_main()));
  // how far apart two elements are, squeezed: log, then atan, then turns
  std::vector<float> pe((size_t)(2 * q.S - 1) * pos_);
  const double squeeze = std::sqrt((double)pos_), unit = pos_ / (2.0 * M_PI);
  for (int i = 0; i < 2 * q.S - 1; i++) {
    const double d = i - (q.S - 1), c = squeeze * (d > 0 ? 1 : d < 0 ? -1 : 0) * (std::log(std::fabs(d) + squeeze) - std::log(squeeze)), a = std::atan(c / unit);
    for (int k = 0; k < pos_ / 2; k++) pe[(size_t)i * pos_ + 2 * k] = (float)std::cos(a * (k + 1)), pe[(size_t)i * pos_ + 2 * k + 1] = (float)std::sin(a * (k + 1));
    pe[(size_t)i * pos_ + pos_ - 1] = 1.f;
  }
  const DBuf ped = upload(pe);
  DBuf pos((size_t)(2 * q.S - 1) * H_ * dp_ * 4, false), a((size_t)H_ * q.B * q.S * q.S * 4, false);
  kern::gemm_f32(ped.as<float>(), pos_, w(p + "self_attn_weights.linear_pos.weight"), pos_, nullptr, pos.as<float>(), H_ * dp_, 2 * q.S - 1, H_ * dp_, pos_, false, st_main());
  {
    DBuf qkp = buf(H_ * (2 * dq_ + dp_));
    lin(p + "self_attn_weights.in_proj", v, C, qkp.as<float>(), false);
    kern::zip_weights(qkp.as<float>(), q, H_, dq_, dp_, pos.as<float>(), a.as<float>(), st_main());
  }
  auto forward = [&](const char* name) {
    const std::string o = p + name;
    const int M = dims(o + ".in_proj");
    DBuf h = buf(M);
    lin(o + ".in_proj", v, C, h.as<float>(), false);
    kern::zip_act(h.as<float>(), n * M, kern::ZipAct::SwooshL, st_main());
    lin(o + ".out_proj", h.as<float>(), M, v, true);
  };
  auto attend = [&](const char* name) {
    const std::string o = p + name;
    DBuf in = buf(H_ * dv_), out = buf(H_ * dv_);
    lin(o + ".in_proj", v, C, in.as<float>(), false);
    kern::zip_apply(a.as<float>(), in.as<float>(), q, H_, dv_, out.as<float>(), st_main());
    lin(o + ".out_proj", out.as<float>(), H_ * dv_, v, true);
  };
  auto convolve = [&](const char* name) {
    const std::string o = p + name;
    DBuf in = buf(2 * C), out = buf(C);
    lin(o + ".in_proj", v, C, in.as<float>(), false);
    kern::zip_conv1(in.as<float>(), q, C, w(o + ".depthwise_conv.weight"), w(o + ".depthwise_conv.bias"), K_, out.as<float>(), st_main());
    kern::zip_act(out.as<float>(), n * C, kern::ZipAct::SwooshR, st_main());
    lin(o + ".out_proj", out.as<float>(), C, v, true);
  };
  forward("feed_forward1");
  {  // (with the first head's weights)
    const std::string o = p + "nonlin_attention";
    const int M = dims(o + ".in_proj") / 3;
    DBuf in = buf(3 * M), g = buf(M), out = buf(M);
    lin(o + ".in_proj", v, C, in.as<float>(), false);
    kern::zip_gate_in(in.as<float>(), n, M, g.as<float>(), st_main());
    kern::zip_apply(a.as<float>(), g.as<float>(), q, 1, M, out.as<float>(), st_main());
    kern::zip_gate_out(in.as<float>(), n, M, out.as<float>(), st_main());
    lin(o + ".out_proj", out.as<float>(), M, v, true);
  }
  attend("self_attn1");
  convolve("conv_module1");
  forward("feed_forward2");
  kern::zip_bypass(first.as<float>(), n, C, w(p + "bypass_mid.bypass_scale"), nullptr, 1.f, v, st_main());
  attend("self_attn2");
  convolve("conv_module2");
  forward("feed_forward3");
  kern::zip_bypass(first.as<float>(), n, C, w(p + "bypass.bypass_scale"), w(p + "norm.bias"), scale_.at(p + "norm"), v, st_main());
}

void ZipEnhancer::block(const std::string& p, DBuf& x, int T, int F) {
  for (int i = 0; t_.count(p + strf("f_layers.%d.bypass_scale", i)); i++)
    for (int over_t : {0, 1}) {
      const std::string l = p + (over_t ? "t_layers." : "f_layers.") + std::to_string(i) + ".";
      DBuf first(x.size(), false);
      HIP_CHECK(hipMemcpyAsync(first.get(), x.get(), x.size(), hipMemcpyDeviceToDevice, st_main()));
      layer(l, x, T, F, over_t != 0);
      kern::zip_bypass(first.as<float>(), (int64_t)T * F, C_, w(p + strf("bypass_layers.%d.bypass_scale", 2 * i + over_t)), nullptr, 1.f, x.as<float>(), st_main());
    }
}

std::vector<float> ZipEnhancer::pass(const std::vector<float>& in) {
  const int N = (int)in.size(), T = N / kHop + 1, F = kBins;
  if (N <= kFft / 2) FAIL("a recording of %d samples", N);
  double e = 0;
  for (float v : in) e += (double)v * v;
  if (e <= 0) return in;
  const double even = std::sqrt(N / e);
  const Spectrum& sp = spectrum();
  std::vector<float> mp((size_t)2 * T * F);  // [T][F][magnitude, phase]
  {
    std::vector<cd> a(kFft), b(kFft);
    for (int t = 0; t < T; t++) {
      for (int i = 0; i < kFft; i++) {
        int64_t k = (int64_t)t * kHop + i - kFft / 2;
        if (k < 0) k = -k;
        if (k >= N) k = 2 * (int64_t)(N - 1) - k;
        a[i] = cd(in[(size_t)std::clamp<int64_t>(k, 0, N - 1)] * even * sp.win[i], 0);
      }
      fft(a.data(), kFft, 1, b.data(), sp.turn, kFft);
      b[0] = b[0].real(); b[kFft / 2] = b[kFft / 2].real();  // (as they are, of a real sound: their phase is 0 or pi)
      // (a window mirrored about its middle: all of it is real, and which of pi and -pi a value below 0 has would be rounding's to say)
      if (!t || t * kHop == N - 1) for (int f = 0; f < F; f++) b[f] = b[f].real();
      for (int f = 0; f < F; f++) {
        mp[((size_t)t * F + f) * 2] = (float)std::pow(std::sqrt(std::norm(b[f]) + 1e-9), 0.3);
        mp[((size_t)t * F + f) * 2 + 1] = (float)std::atan2(b[f].imag(), b[f].real() + 1e-5);
      }
    }
  }
  if (tap) tap("spectrum", mp);
  auto show = [&](const char* name, const DBuf& b, size_t n) { if (tap) tap(name, download<float>(b.get(), n)); };
  const DBuf x0 = upload(mp);
  const int64_t n = (int64_t)T * F;
  DBuf x((size_t)n * C_ * 4, false);
  auto rows = [&](const float* x, int64_t bx, float* y, int64_t by, int r, int D) {
    kern::CopyRowsArgs c;
    c.x = x; c.ldx = D; c.bx = bx; c.y = y; c.ldy = D; c.by = by; c.n = T; c.r = r; c.D = D;
    kern::copy_rows(c, st_main());
  };
  // y [T][Fy][out]: windows of k columns, sf apart, of the map from [T][Fi][K] with `pad` columns of zeros around, times the weights: rows that lie in one another. A window or two behind a
  // time's last is made too and left out (y null: they stay, `each` a time)
  auto conv = [&](const std::string& p, const float* from, int K, float* y, int k, int sf, int pad, int out, int Fi, int Fy, int* each = nullptr) {
    const float *W = w(p + ".weight"), *b = w(p + ".bias");
    if (k == 1) { kern::gemm_f32(from, K, W, K, b, y, out, (int)((int64_t)T * Fi), out, K, false, st_main()); return DBuf(); }
    const int R = (Fi + 2 * pad + sf - 1) / sf;
    const int64_t line = (int64_t)R * sf;
    DBuf m((size_t)((T * line + k) * K) * 4, false), o((size_t)T * R * out * 4, false);
    HIP_CHECK(hipMemsetAsync(m.get(), 0, m.size(), st_main()));
    rows(from, Fi, m.as<float>() + (size_t)pad * K, line, Fi, K);
    kern::gemm_f32(m.as<float>(), (int64_t)sf * K, W, (int64_t)k * K, b, o.as<float>(), out, T * R, out, k * K, false, st_main());
    if (y) rows(o.as<float>(), R, y, Fy, Fy, out);
    if (each) *each = R;
    return o;
  };
  auto even_out = [&](const std::string& p, DBuf& m, int Fy) { norm(p, m.as<float>(), T, Fy, (int64_t)Fy * C_, C_, false); };
  const std::string E = "dense_encoder.";
  conv(E + "dense_conv_1.0", x0.as<float>(), 2, x.as<float>(), 1, 1, 0, C_, F, F);
  even_out(E + "dense_conv_1.0", x, F);
  dense(E + "dense_block.", x, T, F);
  const int G = (F + 2 - 3) / 2 + 1;
  const int64_t m = (int64_t)T * G;
  DBuf r((size_t)m * C_ * 4, false);
  conv(E + "dense_conv_2.0", x.as<float>(), C_, r.as<float>(), 3, 2, 1, C_, F, G);
  even_out(E + "dense_conv_2.0", r, G);
  show("encoded", r, (size_t)m * C_);
  for (size_t b = 0; b < down_.size(); b++) {
    const std::string p = strf("TSConformer.encoders.%zu.", b);
    const auto [dt, df] = down_[b];
    if (dt == 1 && df == 1) {
      block(p, r, T, G);
    } else {
      const int Td = (T + dt - 1) / dt, Gd = (G + df - 1) / df;
      DBuf a((size_t)Td * G * C_ * 4, false), c((size_t)Td * Gd * C_ * 4, false), up((size_t)m * C_ * 4, false);
      const DBuf one = dt > 1 && df > 1 ? DBuf() : upload(std::vector<float>{1.f});
      kern::zip_down(r.as<float>(), T, G, C_, false, dt, dt > 1 ? w(p + "downsample_t.bias") : one.as<float>(), a.as<float>(), st_main());
      kern::zip_down(a.as<float>(), Td, G, C_, true, df, df > 1 ? w(p + "downsample_f.bias") : one.as<float>(), c.as<float>(), st_main());
      block(p + "encoder.", c, Td, Gd);
      kern::zip_up(c.as<float>(), Td, G, C_, true, df, a.as<float>(), st_main());
      kern::zip_up(a.as<float>(), T, G, C_, false, dt, up.as<float>(), st_main());
      kern::zip_bypass(r.as<float>(), m, C_, w(p + "out_combiner.bypass_scale"), nullptr, 1.f, up.as<float>(), st_main());
      std::swap(r, up);
      sync();
    }
    show(strf("block%zu", b).c_str(), r, (size_t)m * C_);
  }
  // the decoders: twice the columns, and the last one off
  std::vector<std::vector<float>> got;
  for (const char* side : {"mask", "phase"}) {
    const std::string p = std::string(side) + "_decoder.", c = p + side + "_conv.";
    DBuf z((size_t)m * C_ * 4, false), u((size_t)m * 2 * C_ * 4, false);
    HIP_CHECK(hipMemcpyAsync(z.get(), r.get(), (size_t)m * C_ * 4, hipMemcpyDeviceToDevice, st_main()));
    dense(p + "dense_block.", z, T, G);
    conv(c + "0.conv1", z.as<float>(), C_, u.as<float>(), 3, 1, 1, 2 * C_, G, G);
    even_out(c + "0", u, 2 * G);
    for (const std::string& last : side[0] == 'm' ? std::vector<std::string>{c + "3"} : std::vector<std::string>{p + "phase_conv_r", p + "phase_conv_i"}) {
      int R = 0;
      const DBuf o = conv(last, u.as<float>(), C_, nullptr, 2, 1, 0, 1, 2 * G, F, &R);
      const std::vector<float> all = download<float>(o.get(), (size_t)T * R);
      std::vector<float> v((size_t)n);
      for (int t = 0; t < T; t++) std::copy_n(&all[(size_t)t * R], F, &v[(size_t)t * F]);
      got.push_back(std::move(v));
    }
  }
  if (tap) for (int k = 0; k < 3; k++) tap(k == 0 ? "mask" : k == 1 ? "real" : "imaginary", got[(size_t)k]);
  // back: windows laid over each other
  std::vector<double> sum((size_t)(T - 1) * kHop + kFft, 0.0), all(sum.size(), 0.0);
  {
    std::vector<cd> a(kFft), b(kFft);
    for (int t = 0; t < T; t++) {
      for (int f = 0; f < F; f++) {
        const size_t i = (size_t)t * F + f;
        a[f] = std::polar(std::pow((double)std::max(got[0][i], 0.f), 1 / 0.3), std::atan2((double)got[2][i], (double)got[1][i]));
      }
      a[0] = a[0].real(); a[kFft / 2] = a[kFft / 2].real();
      for (int f = F; f < kFft; f++) a[f] = std::conj(a[kFft - f]);
      fft(a.data(), kFft, 1, b.data(), sp.back, kFft);
      for (int i = 0; i < kFft; i++) sum[(size_t)t * kHop + i] += b[i].real() / kFft * sp.win[i], all[(size_t)t * kHop + i] += sp.win[i] * sp.win[i];
    }
  }
  std::vector<float> out(in.size(), 0.f);
  for (size_t i = 0; i < out.size() && i + kFft / 2 < sum.size() - kFft / 2; i++) out[i] = (float)(sum[i + kFft / 2] / all[i + kFft / 2] / even);
  return out;
}

std::vector<float> ZipEnhancer::clean(std::vector<float> x, const std::function<bool(int, int)>& on) {
  const size_t n = x.size();
  // audio_norm: to -25 dB over all, then again by what is louder than the mean
  auto level = [](const std::vector<float>& v, double above) {
    double s = 0;
    size_t k = 0;
    for (float f : v)
      if ((double)f * f > above) s += (double)f * f, k++;
    return k ? s / (double)k : 0.0;
  };
  const double want = std::pow(10.0, -25.0 / 20);
  double mean = 0;
  for (float f : x) mean += (double)f * f;
  mean /= std::max<size_t>(n, 1);
  if (mean <= 0) return x;
  for (float& f : x) f = (float)(f * (want / std::sqrt(mean)));
  mean = 0;
  for (float f : x) mean += (double)f * f;
  mean /= (double)n;
  const double loud = level(x, mean);
  if (loud > 0) for (float& f : x) f = (float)(f * (want / std::sqrt(loud)));

  constexpr size_t W = 2 * kRate, S = W * 3 / 4, half = (W - S) / 2;
  std::vector<float> out;
  if (n <= 3 * W) {
    x.resize(std::max(n, W), 0.f);
    out = pass(x);
    if (on) on(1, 1);
  } else {
    if ((n - W) % S) x.resize(((n - W) / S + 1) * S + W, 0.f);
    out.assign(x.size(), 0.f);
    const int all = (int)((x.size() - W) / S) + 1;
    for (int k = 0; k < all; k++) {
      const size_t at = (size_t)k * S;
      const std::vector<float> y = pass(std::vector<float>(x.begin() + at, x.begin() + at + W));
      std::copy(y.begin() + (k ? half : 0), y.end() - half, out.begin() + at + (k ? half : 0));
      if (on && !on(k + 1, all)) return {};
    }
  }
  out.resize(n);
  // (written as 16 bits there)
  for (float& f : out) f = (float)((double)std::trunc(std::clamp((double)f * 32768.0, -32768.0, 32767.0)) / 32768.0);
  return out;
}

}  // namespace korat
