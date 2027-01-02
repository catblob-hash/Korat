#include "models/tiny_vae.h"
#include "runtime/datapath/codec/pak/pak.h"
#include <cmath>
#include <filesystem>
#include "arch/vision.h"
#include "runtime/ops.h"

namespace korat {

namespace {
// where a half lies in a file, and what is to be added to diffusers' numbers of its layers (ComfyUI's decoder has its clamp as layer 0)
struct Half { std::string p; int add = 0; bool on = false; };
Half half_of(const SafeTensors& st, bool enc) {
  auto is = [&](const std::string& k, int out, int in) {
    if (!st.has(k)) return false;
    const auto& s = st.info(k).shape;
    return s.size() == 4 && s[0] == out && (in == 0 || s[1] == in) && s[2] == 3;
  };
  const std::string w = enc ? "encoder." : "decoder.";
  if (is(w + "layers.0.weight", 64, enc ? 3 : 0)) return {w + "layers.", 0, true};
  for (const std::string& p : {w, std::string(enc ? "taesd_encoder." : "taesd_decoder."), std::string()})
    if (is(p + (enc ? "0.weight" : "1.weight"), 64, enc ? 3 : 0) && st.has(p + (enc ? "1.conv.0.weight" : "3.conv.0.weight"))) return {p, enc ? 0 : 1, true};
  return {};
}
std::string partner(std::string p, bool enc) {
  const std::string a = enc ? "decoder" : "encoder", b = enc ? "encoder" : "decoder";
  const size_t at = p.rfind(a);
  return at == std::string::npos ? std::string() : p.replace(at, a.size(), b);
}
// scale, shift: of the result
Conv conv_of(const SafeTensors& st, const std::string& n, float scale = 1.f, float shift = 0.f) {
  const auto& s = st.info(n + ".weight").shape;
  if (s.size() != 4 || s[2] != s[3]) FAIL("%s: %s is no convolution", st.path().c_str(), n.c_str());
  Conv c;
  c.cout = (int)s[0], c.cin = (int)s[1], c.k = (int)s[2], c.cin_p = pad32(c.cin), c.cout_p = pad32(c.cout);
  const std::vector<float> w = st.to_f32(n + ".weight");
  const int taps = c.k * c.k;
  conv_weights(c, false, [&](int o, uint16_t* d) {
    for (int i = 0; i < c.cin; i++)
      for (int t = 0; t < taps; t++) d[(size_t)t * c.cin_p + i] = f2bf(w[((size_t)o * c.cin + i) * taps + t] * scale);
  });
  if (st.has(n + ".bias") || shift != 0.f) {
    std::vector<float> b(c.cout_p, 0.f);
    if (st.has(n + ".bias")) {
      const std::vector<float> v = st.to_f32(n + ".bias");
      std::copy(v.begin(), v.end(), b.begin());
    }
    for (int i = 0; i < c.cout; i++) b[i] = b[i] * scale + shift;
    c.b = upload(b, false);
  }
  return c;
}
FMap conv(const Conv& c, const FMap& x, bool relu, bool up = false, int stride = 1, const bf16_t* resid = nullptr) {
  FMap y = fmap(up ? 2 * x.H : x.H / stride, up ? 2 * x.W : x.W / stride, c.cout, c.cout_p);
  kern::ConvParams p{};
  p.in = x.p(); p.H = x.H; p.W = x.W; p.Cin = c.cin_p; p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p;
  p.kh = p.kw = c.k; p.stride = stride; p.pad_t = p.pad_l = c.k / 2; p.upsample = up; p.Ho = y.H; p.Wo = y.W;
  p.bias = c.b.as<float>(); p.resid = resid; p.out = y.p(); p.fn = relu ? (int)kern::Fn::Relu : 0;
  rt::conv2d(p, st_main());
  return y;
}
}  // namespace

bool TinyVae::is(const SafeTensors& st) { return half_of(st, true).on || half_of(st, false).on; }

void TinyVae::load(const std::string& path) {
  unload();
  for (const bool enc : {true, false}) {
    auto st = std::make_unique<SafeTensors>(path);
    Half h = half_of(*st, enc);
    if (!h.on) {
      const std::string o = partner(path, enc);
      if (!o.empty() && pak::there(o)) st = std::make_unique<SafeTensors>(o), h = half_of(*st, enc);
      if (!h.on) FAIL("%s: a tiny autoencoder without its %s (%s beside it)", path.c_str(), enc ? "encoder" : "decoder", o.empty() ? "a second file" : o.c_str());
    }
    auto name = [&](int i) { return h.p + std::to_string(i + h.add); };
    std::vector<Step>& out = enc ? enc_ : dec_;
    auto one = [&](int i, bool relu, bool up, int stride, float scale = 1.f, float shift = 0.f) {
      Step s;
      s.relu = relu, s.up = up, s.stride = stride, s.c = conv_of(*st, name(i), scale, shift);
      out.push_back(std::move(s));
    };
    auto blocks = [&](int i, int n) {
      for (int k = 0; k < n; k++) {
        if (st->has(name(i + k) + ".skip.weight")) FAIL("%s: a block that changes its width", path.c_str());
        Step s;
        s.block = true;
        for (int c = 0; c < 3; c++) s.b.c[c] = conv_of(*st, name(i + k) + strf(".conv.%d", 2 * c));
        out.push_back(std::move(s));
      }
    };
    if (enc) {
      zc_ = (int)st->info(name(14) + ".weight").shape[0];
      one(0, false, false, 1), blocks(1, 1), one(2, false, false, 2), blocks(3, 3), one(6, false, false, 2), blocks(7, 3), one(10, false, false, 2), blocks(11, 3), one(14, false, false, 1);
    } else {  // (the picture x 2 - 1: in the last convolution)
      one(0, true, false, 1), blocks(2, 3), one(6, false, true, 1), blocks(7, 3), one(11, false, true, 1), blocks(12, 3), one(16, false, true, 1), blocks(17, 1), one(18, false, false, 1, 2.f, -1.f);
      if (dec_[0].c.cin != zc_) FAIL("%s: a decoder of %d channels beside an encoder of %d", path.c_str(), dec_[0].c.cin, zc_);
    }
  }
  half_.cin = half_.cout = 3, half_.cin_p = half_.cout_p = 32, half_.k = 1;
  conv_weights(half_, false, [&](int o, uint16_t* d) { if (o < 3) d[o] = f2bf(0.5f); });
  std::vector<float> b(32, 0.f);
  b[0] = b[1] = b[2] = 0.5f;
  half_.b = upload(b, false);
  sync();
  path_ = path;
  LOGI("tiny autoencoder loaded from %s: %d latent channels, %.1f MiB", path.c_str(), zc_, bytes() / 1048576.0);
}

size_t TinyVae::bytes() const {
  size_t n = 0;
  auto add = [&](const Conv& c) { n += c.w.size() + c.wf.size() + c.wz.size() + c.b.size(); };
  for (auto* l : {&enc_, &dec_})
    for (const Step& s : *l) {
      add(s.c);
      for (auto& c : s.b.c) add(c);
    }
  return n;
}

FMap TinyVae::run(const std::vector<Step>& steps, FMap x) {
  for (const Step& s : steps) {
    if (s.block) {
      FMap h = conv(s.b.c[0], x, true);
      h = conv(s.b.c[1], h, true);
      x = conv(s.b.c[2], h, true, false, 1, x.p());
    } else {
      x = conv(s.c, x, s.relu, s.up, s.stride);
    }
  }
  return x;
}

FMap TinyVae::encode(FMap x) {
  if (!loaded()) FAIL("the tiny autoencoder is not loaded");
  if (x.H % 8 || x.W % 8) FAIL("the tiny autoencoder: a picture of %d x %d", x.W, x.H);
  x = conv(half_, x, false);
  return run(enc_, std::move(x));
}

FMap TinyVae::decode(const std::vector<float>& z, int h, int w) {
  if (!loaded()) FAIL("the tiny autoencoder is not loaded");
  const int Cp = pad32(zc_);
  std::vector<uint16_t> v((size_t)h * w * Cp, 0);
  for (size_t i = 0; i < (size_t)h * w; i++)
    for (int c = 0; c < zc_; c++) v[i * Cp + c] = f2bf(3.f * tanhf(bf2f(f2bf(z[i * zc_ + c])) / 3.f));
  FMap x;
  x.H = h, x.W = w, x.C = zc_, x.Cp = Cp, x.buf = upload(v);
  return run(dec_, std::move(x));
}

}  // namespace korat
