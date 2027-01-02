#include "models/h3_tiny.h"
#include <algorithm>
#include <cmath>
#include "arch/vision.h"
#include "models/bands.h"
#include "runtime/ops.h"

namespace korat {

namespace {
Conv conv_of(const SafeTensors& st, const std::string& n, int out, int in) {
  const auto& s = st.info(n + ".weight").shape;
  if (s.size() != 4 || s[0] != out || s[1] != in || s[2] != s[3]) FAIL("%s: %s is not the convolution of a tiny decoder", st.path().c_str(), n.c_str());
  Conv c;
  c.cout = out, c.cin = in, c.k = (int)s[2], c.cin_p = pad32(in), c.cout_p = pad32(out);
  const std::vector<float> w = st.to_f32(n + ".weight");
  const int taps = c.k * c.k;
  conv_weights(c, false, [&](int o, uint16_t* d) {
    for (int i = 0; i < in; i++)
      for (int t = 0; t < taps; t++) d[(size_t)t * c.cin_p + i] = f2bf(w[((size_t)o * in + i) * taps + t]);
  });
  if (st.has(n + ".bias")) {
    std::vector<float> b = st.to_f32(n + ".bias");
    b.resize(c.cout_p, 0.f);
    c.b = upload(b, false);
  }
  return c;
}
FMap conv(const Conv& c, const FMap& x, bool relu, bool up = false, const bf16_t* resid = nullptr) {
  FMap y = fmap(up ? 2 * x.H : x.H, up ? 2 * x.W : x.W, c.cout, c.cout_p);
  kern::ConvParams p{};
  p.in = x.p(); p.H = x.H; p.W = x.W; p.Cin = c.cin_p; p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p;
  p.kh = p.kw = c.k; p.stride = 1; p.pad_t = p.pad_l = c.k / 2; p.upsample = up; p.Ho = y.H; p.Wo = y.W;
  p.bias = c.b.as<float>(); p.resid = resid; p.out = y.p(); p.fn = relu ? (int)kern::Fn::Relu : 0;
  rt::conv2d(p, st_main());
  return y;
}
// the channels of a, then b's (null: zeros)
FMap beside(const FMap& a, const FMap* b) {
  FMap y = fmap(a.H, a.W, 2 * a.C, 2 * a.Cp);
  const size_t rb = (size_t)a.Cp * 2;
  auto put = [&](const void* src, size_t at) { HIP_CHECK(hipMemcpy2DAsync((uint8_t*)y.buf.get() + at, 2 * rb, src, rb, rb, a.px(), hipMemcpyDeviceToDevice, st_main())); };
  if (!b) y.buf.zero();
  put(a.p(), 0);
  if (b) put(b->p(), rb);
  return y;
}
// channels [from, from + n) of a map
FMap part(const FMap& a, int from, int n) {
  FMap y = fmap(a.H, a.W, n, n);
  HIP_CHECK(hipMemcpy2DAsync(y.buf.get(), (size_t)n * 2, a.p() + from, (size_t)a.Cp * 2, (size_t)n * 2, a.px(), hipMemcpyDeviceToDevice, st_main()));
  return y;
}
}  // namespace

void H3Tiny::load(const std::string& path) {
  if (path == path_) return;
  path_.clear();
  const SafeTensors st(path);
  const std::string p = st.has("decoder.1.weight") ? "decoder." : "";
  auto name = [&](int i) { return p + std::to_string(i); };
  auto size = [&](int i, const char* n, int d) { return (int)st.info(name(i) + n).shape.at(d); };
  in_ = conv_of(st, name(1), size(1, ".weight", 0), size(1, ".weight", 1));
  int n = in_.cout;
  for (int k = 0; k < 3; k++) {
    Level& L = l_[k];
    const int at = 3 + 6 * k;
    for (int b = 0; b < 3; b++)
      for (int c = 0; c < 3; c++) L.mem[b][c] = conv_of(st, name(at + b) + strf(".conv.%d", 2 * c), n, c ? n : 2 * n);
    L.times = std::max(1, size(at + 4, ".conv.weight", 0) / n);
    L.grow = conv_of(st, name(at + 4) + ".conv", n * L.times, n);
    L.out = conv_of(st, name(at + 5), size(at + 5, ".weight", 0), n);
    n = L.out.cout;
  }
  last_ = conv_of(st, name(22), size(22, ".weight", 0), n);
  patch_ = (int)lrint(std::sqrt(last_.cout / 3.0));
  if (patch_ % 2 || last_.cout != 3 * patch_ * patch_) FAIL("%s: %d values a place out of the tiny decoder", path.c_str(), last_.cout);
  sync();
  path_ = path;
}

std::vector<uint8_t> H3Tiny::frame(const std::vector<float>& z, int h, int w) const {
  if (!loaded()) FAIL("the tiny decoder is not loaded");
  const int Z = in_.cin, Zp = in_.cin_p;
  if (z.size() != (size_t)h * w * Z) FAIL("the tiny decoder: %zu values for %d x %d places of %d", z.size(), h, w, Z);
  std::vector<uint16_t> v((size_t)h * w * Zp, 0);
  for (size_t i = 0; i < (size_t)h * w; i++)
    for (int c = 0; c < Z; c++) v[i * Zp + c] = f2bf(3.f * tanhf(z[i * Z + c] / 3.f));
  FMap x;
  x.H = h, x.W = w, x.C = Z, x.Cp = Zp, x.buf = upload(v);
  std::vector<FMap> f;  // the frames so far, in order
  f.push_back(conv(in_, x, true));
  for (const Level& L : l_) {
    for (auto& m : L.mem) {
      std::vector<FMap> y;
      for (size_t i = 0; i < f.size(); i++) {
        FMap u = conv(m[0], beside(f[i], i ? &f[i - 1] : nullptr), true);
        u = conv(m[1], u, true);
        y.push_back(conv(m[2], u, true, false, f[i].p()));
      }
      f = std::move(y);
    }
    std::vector<FMap> y;
    const bool last = &L == &l_[2];
    for (size_t i = 0; i < f.size(); i++) {
      const FMap g = conv(L.grow, f[i], false);  // (1 x 1: before the doubling, which repeats its values)
      for (int t = 0; t < L.times; t++) {
        if (last && (i + 1 < f.size() || t + 1 < L.times)) continue;  // (the last frame alone is shown)
        else if (L.times > 1) y.push_back(conv(L.out, part(g, t * L.grow.cin, L.grow.cin), last, true));
        else y.push_back(conv(L.out, g, last, true));
      }
    }
    f = std::move(y);
  }
  const FMap o = conv(last_, f.back(), false);
  const std::vector<uint16_t> r = download<uint16_t>(o.p(), (size_t)o.px() * o.Cp);
  const int q = patch_ / 2, W = o.W * q;  // (pixels two by two: their mean)
  std::vector<uint8_t> rgb((size_t)o.px() * q * q * 3);
  for (int i = 0; i < o.px(); i++)
    for (int c = 0; c < 3; c++)
      for (int a = 0; a < q; a++)
        for (int b = 0; b < q; b++) {
          float s = 0.f;
          for (int k = 0; k < 4; k++) s += std::clamp(bf2f(r[(size_t)i * o.Cp + c * patch_ * patch_ + (2 * a + k / 2) * patch_ + 2 * b + k % 2]), 0.f, 1.f);
          rgb[((size_t)(i / o.W * q + a) * W + (size_t)(i % o.W) * q + b) * 3 + c] = (uint8_t)(s / 4.f * 255.f + 0.5f);
        }
  return rgb;
}

}  // namespace korat
