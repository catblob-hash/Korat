#include "models/ltx_upsampler.h"
#include "runtime/ops.h"
#include <cstring>

namespace korat {

static std::string prefix_of(const SafeTensors& st) {
  for (const char* p : {"", "upsampler_model.", "model."})
    if (st.has(std::string(p) + "initial_conv.weight") && st.has(std::string(p) + "post_upsample_res_blocks.0.conv1.weight")) return p;
  return "?";
}
bool LtxUpsampler::is_upsampler(const SafeTensors& st) { return prefix_of(st) != "?"; }

void LtxUpsampler::load(const std::string& path) {
  if (loaded_ && path == path_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  const std::string P = prefix_of(st);
  if (P == "?") FAIL("%s is not a latent upscaler of LTX-2", path.c_str());
  // a convolution [Co][Ci]([3])[3][3], the frames' taps side by side; its rows as depth_to_space has the pixels: place (y ss + x) first, then the channel
  auto conv = [&](const std::string& n, int places) {
    const TInfo& t = st.info(P + n + ".weight");
    const int Co = (int)t.shape[0], Ci = (int)t.shape[1], kt = t.shape.size() == 5 ? 3 : 1;
    if (t.shape.back() != 3 || Ci % 32 || Co % 32) FAIL("%s: unexpected convolution %s", path.c_str(), n.c_str());
    Conv c;
    c.cout = c.cout_p = Co;
    c.cin = c.cin_p = kt * Ci;
    c.k = 3;
    const std::vector<float> w = st.to_f32(P + n + ".weight"), b = st.to_f32(P + n + ".bias");
    auto src = [&](int o) { const int d = Co / places; return o % d * places + o / d; };
    conv_weights(c, false, [&](int o, uint16_t* d) {
      const size_t r = src(o);
      for (int tp = 0; tp < 9; tp++)
        for (int dt = 0; dt < kt; dt++, d += Ci)
          for (int i = 0; i < Ci; i++) d[i] = f2bf(w[((r * Ci + i) * kt + dt) * 9 + tp]);
    });
    std::vector<float> v(Co);
    for (int o = 0; o < Co; o++) v[o] = b[src(o)];
    c.b = upload(v, false);
    bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size();
    return c;
  };
  auto norm = [&](const std::string& n) { return Norm{load_vec_f32(st, P + n + ".weight"), load_vec_f32(st, P + n + ".bias")}; };
  auto blocks = [&](const char* n) {
    std::vector<Block> v;
    for (int i = 0; st.has(P + strf("%s.%d.conv1.weight", n, i)); i++) {
      const std::string p = strf("%s.%d.", n, i);
      v.push_back({conv(p + "conv1", 1), conv(p + "conv2", 1), norm(p + "norm1"), norm(p + "norm2")});
    }
    return v;
  };
  in_ = conv("initial_conv", 1);
  C_ = in_.cout;
  n_ = norm("initial_norm");
  pre_ = blocks("res_blocks");
  const std::string u = st.has(P + "upsampler.conv.weight") ? "upsampler.conv" : "upsampler.0";
  const TInfo& ut = st.info(P + u + ".weight");
  time_ = ut.shape.size() == 5;
  if (ut.shape[0] != (time_ ? 2 : 4) * C_) FAIL("%s: only the upscalers of twice the size or twice the frames are supported (%d -> %d channels)", path.c_str(), C_, (int)ut.shape[0]);
  up_ = conv(u, time_ ? 2 : 4);
  post_ = blocks("post_upsample_res_blocks");
  out_ = conv("final_conv", 1);
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("LTX latent upscaler loaded from %s: %s, %d wide, %.2f GiB, %.0f ms", path.c_str(), time_ ? "frames" : "space", C_, bytes_ / 1073741824.0, tm.ms());
}

void LtxUpsampler::unload() {
  sync();
  pre_.clear();
  post_.clear();
  for (Conv* c : {&in_, &out_, &up_}) *c = Conv();
  loaded_ = false;
  bytes_ = 0;
  path_.clear();
}

// a launch a frame over it and the ones beside it; a frame past an end: zeros
LtxUpsampler::Vol LtxUpsampler::conv(const Conv& c, const Vol& x) const {
  const int kt = c.cin_p / x.C;
  Vol y;
  y.T = x.T; y.H = x.H; y.W = x.W; y.C = c.cout_p;
  y.b = DBuf((size_t)y.px() * y.C * 2);
  DBuf zero, stk;
  if (kt == 3) {
    zero = DBuf((size_t)x.H * x.W * x.C * 2);
    zero.zero();
  }
  for (int t = 0; t < x.T; t++) {
    kern::ConvParams p{};
    p.H = p.Ho = x.H; p.W = p.Wo = x.W; p.Cin = c.cin_p;
    p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = p.kw = 3; p.stride = 1; p.pad_t = p.pad_l = 1; p.bias = c.b.as<float>();
    p.out = y.f(t);
    p.in = x.f(t);
    if (kt == 3) {
      const bf16_t* f[3] = {t ? x.f(t - 1) : zero.as<bf16_t>(), x.f(t), t + 1 < x.T ? x.f(t + 1) : zero.as<bf16_t>()};
      p.frames = 3; p.in = f[0]; p.more[0] = f[1]; p.more[1] = f[2];
      if (!sched::conv_takes(p)) {
        if (!stk) stk = DBuf((size_t)3 * x.H * x.W * x.C * 2);
        kern::VaeStack s;
        for (int i = 0; i < 3; i++) s.src[i] = f[i];
        s.T = 1; s.stride = 1; s.taps = 3; s.P = (int64_t)x.H * x.W; s.Cp = x.C; s.out = stk.as<bf16_t>();
        kern::vae_stack(s, st_main());
        p.in = stk.as<bf16_t>(); p.more[0] = p.more[1] = nullptr; p.frames = 1;
      }
    }
    rt::conv2d(p, st_main());
  }
  return y;
}

void LtxUpsampler::norm(const Norm& n, Vol& x, bool silu) const {
  DBuf s(kern::group_norm_scratch(x.px(), x.C));
  kern::group_norm(x.b.as<bf16_t>(), x.px(), x.C, x.C, 32, n.w.as<float>(), n.b.as<float>(), 1e-5f, silu, x.b.as<bf16_t>(), s.as<float>(), st_main());
}

LtxUpsampler::Vol LtxUpsampler::block(const Block& b, Vol x) const {
  Vol y = conv(b.c1, x);
  norm(b.n1, y, true);
  y = conv(b.c2, y);
  norm(b.n2, y, false);
  kern::add_bf16(y.b.as<bf16_t>(), x.b.as<bf16_t>(), y.b.as<bf16_t>(), y.px() * y.C, st_main());
  kern::FnArgs f;
  f.x = f.y = y.b.get(); f.M = y.px(); f.N = y.C; f.ldx = f.ldy = y.C; f.fn = kern::Fn::Silu;
  rt::fn_rows(f, st_main());
  return y;
}

std::vector<float> LtxUpsampler::run(const std::vector<float>& z, int f, int h, int w) const {
  if (!loaded_) FAIL("the latent upscaler is not loaded");
  if (z.size() != (size_t)f * h * w * ZC) FAIL("latent upscaler: %zu values for %d x %d x %d", z.size(), f, h, w);
  Timer tm;
  Vol x;
  x.T = f; x.H = h; x.W = w; x.C = ZC;
  {
    std::vector<uint16_t> b(z.size());
    for (size_t i = 0; i < z.size(); i++) b[i] = f2bf(z[i]);
    x.b = upload(b);
  }
  x = conv(in_, x);
  norm(n_, x, true);
  for (const Block& b : pre_) x = block(b, std::move(x));
  Vol u = conv(up_, x), y;
  if (time_) {  // channel (p, c): the frame 2 t + p; the clip's first is dropped
    y.T = 2 * x.T - 1; y.H = x.H; y.W = x.W; y.C = C_;
    y.b = DBuf((size_t)y.px() * C_ * 2);
    for (int t = 0; t < y.T; t++)
      HIP_CHECK(hipMemcpy2DAsync(y.f(t), (size_t)C_ * 2, u.f((t + 1) / 2) + (t + 1) % 2 * C_, (size_t)2 * C_ * 2, (size_t)C_ * 2, (size_t)y.H * y.W, hipMemcpyDeviceToDevice, st_main()));
  } else {
    y.T = x.T; y.H = 2 * x.H; y.W = 2 * x.W; y.C = C_;
    y.b = DBuf((size_t)y.px() * C_ * 2);
    kern::D2SArgs d;
    d.x = u.b.as<bf16_t>(); d.n = x.T; d.H = x.H; d.W = x.W; d.C = C_; d.r = 2; d.y = y.b.as<bf16_t>(); d.Cp = C_;
    rt::depth_to_space(d, st_main());
  }
  for (const Block& b : post_) y = block(b, std::move(y));
  y = conv(out_, y);
  const auto v = download<uint16_t>(y.b.get(), (size_t)y.px() * ZC);
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); i++) o[i] = bf2f(v[i]);
  LOGI("LTX latent upscaler: %d x %d x %d -> %d x %d x %d in %.1f ms", f, h, w, y.T, y.H, y.W, tm.ms());
  return o;
}

}  // namespace korat
