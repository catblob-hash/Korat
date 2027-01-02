// Encoders of speech codecs, see codec1d_enc.h.
#include "models/codec1d_enc.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include "runtime/ops.h"
#include "runtime/sched/common.h"

namespace korat {

namespace {
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
Conv1dLayer linear(const SafeTensors& st, const std::string& p) {
  const auto& s = st.info(p + ".weight").shape;
  return make_linear1d(st.to_f32(p + ".weight"), st.has(p + ".bias") ? st.to_f32(p + ".bias") : std::vector<float>(), (int)s[0], (int)s[1]);
}
void norm(const DBuf& x, int C, int T, const DBuf& w, const DBuf& b, float eps, DBuf& y) {
  kern::DwNorm1d d;
  d.x = x.as<float>(); d.T = T; d.C = C; d.taps = 1; d.pad = 0; d.nw = w.as<float>(); d.nb = b.as<float>(); d.eps = eps; d.y = y.as<float>();
  kern::dw_norm1d(d, st_main());
}
}  // namespace

std::vector<float> resample(const std::vector<float>& x, int from, int to) {
  if (from == to || x.empty()) return x;
  const int g = std::gcd(from, to), o = from / g, n = to / g;
  const double base = std::min(o, n) * 0.99;
  const int width = (int)std::ceil(6 * o / base), taps = 2 * width + o;
  std::vector<float> ker((size_t)n * taps);
  for (int p = 0; p < n; p++)
    for (int i = 0; i < taps; i++) {
      float t = -(float)p / (float)n + (float)(i - width) / (float)o;
      t = std::min(6.f, std::max(-6.f, t * (float)base));
      // (sine and cosine in fp64 and rounded once: fp32 ones differ from machine to machine)
      const float w = (float)std::cos((double)(t * (float)M_PI / 6.f / 2.f));
      t *= (float)M_PI;
      ker[(size_t)p * taps + i] = (t == 0.f ? 1.f : (float)std::sin((double)t) / t) * (w * w * (float)(base / o));
    }
  const int64_t L = (int64_t)x.size(), N = (n * L + o - 1) / o;
  std::vector<float> y(N);
  for (int64_t j = 0; j < N; j++) {
    const int64_t at = j / n * o - width;
    const float* k = &ker[(size_t)(j % n) * taps];
    double s = 0;
    for (int64_t i = std::max<int64_t>(0, -at), e = std::min<int64_t>(taps, L - at); i < e; i++) s += (double)k[i] * x[at + i];
    y[j] = (float)s;
  }
  return y;
}

// ---------------- DAC ----------------
void DacEncoder1d::load(const SafeTensors& st, const std::string& p, bool causal, bool bare) {
  *this = DacEncoder1d();
  causal_ = causal;
  bare_ = bare;
  const std::string in = st.has(p + "block.0.conv.bias") ? ".conv" : "";  // (Fish Audio's: every convolution in a causal one)
  const bool hf = st.has(p + "snake1.alpha");
  auto unit = [&](const std::string& b, int u) {
    const std::string q = b + (hf ? strf("res_unit%d.", u + 1) : strf("block.%d.block.", u));
    Unit U;
    U.act1 = load_snake(st, q + (hf ? "snake1.alpha" : "0.alpha"));
    U.c7 = load_conv1d(st, q + (hf ? "conv1" : "1") + in, u == 0 ? 1 : u == 1 ? 3 : 9, causal);
    U.act2 = load_snake(st, q + (hf ? "snake2.alpha" : "2.alpha"));
    U.c1 = load_conv1d(st, q + (hf ? "conv2" : "3") + in);
    return U;
  };
  in_ = load_conv1d(st, p + (hf ? "conv1" : "block.0") + in, 1, causal);
  int n = 0;
  for (;; n++) {
    const std::string b = p + strf("block.%d.", hf ? n : n + 1), act = b + (hf ? "snake1.alpha" : "block.3.alpha"), down = b + (hf ? "conv1" : "block.4") + in;
    if (!st.has(act)) break;
    std::vector<int64_t> sh;
    weight_normed(st, down, sh);
    const int s = (int)sh[2] / 2;
    Block B;
    for (int u = 0; u < 3; u++) B.units.push_back(unit(b, u));
    B.act = load_snake(st, act);
    B.down = causal ? load_sconv1d(st, down, s, s, 0) : load_sconv1d(st, down, s, (s + 1) / 2);
    blocks_.push_back(std::move(B));
  }
  if (blocks_.empty()) FAIL("%s: no DAC encoder at '%s'", st.path().c_str(), p.c_str());
  if (!bare) {
    act_out_ = load_snake(st, p + (hf ? "snake1.alpha" : strf("block.%d.alpha", n + 1)));
    out_ = load_conv1d(st, p + (hf ? "conv2" : strf("block.%d", n + 2)) + in, 1, causal);
  }
  bytes_ = in_.bytes() + out_.bytes() + act_out_.size();
  for (auto& B : blocks_) {
    bytes_ += B.act.size() + B.down.bytes();
    for (auto& U : B.units) bytes_ += U.act1.size() + U.act2.size() + U.c7.bytes() + U.c1.bytes();
  }
}

int DacEncoder1d::out_len(int L) const {
  for (auto& B : blocks_) L = B.down.out_len(L);
  return L;
}

DBuf DacEncoder1d::encode(const float* x, int B, int L) const {
  if (bare_) FAIL("DacEncoder1d::encode of a bare one");
  hipStream_t st = st_main();
  // (the first convolution's weights have zeros for the channels up to 8: so does its input)
  DBuf in = floats((int64_t)B * in_.cin * L);
  in.zero();
  for (int b = 0; b < B; b++) HIP_CHECK(hipMemcpyAsync(in.as<float>() + (size_t)b * in_.cin * L, x + (size_t)b * L, (size_t)L * 4, hipMemcpyDeviceToDevice, st));
  DBuf y = floats((int64_t)B * in_.cout * L), s = floats((int64_t)B * in_.cout * L);
  kern::Conv1dStep c = in_.step(in.as<float>(), B, L);
  c.y = y.as<float>(); c.ab = blocks_[0].units[0].act1.as<float>(); c.sy = s.as<float>();
  run_conv1d(c);
  for (size_t i = 0; i < blocks_.size(); i++) {
    const Block& K = blocks_[i];
    const int C = K.down.cin, N = K.down.out_len(L), C2 = K.down.cout;
    const int64_t n = (int64_t)B * C * L;
    DBuf y2 = floats(n), s2 = floats(n), tmp = floats(n);
    for (size_t u = 0; u < K.units.size(); u++) {
      const Unit& U = K.units[u];
      const bool last = u + 1 == K.units.size();
      kern::ResUnit1d r;
      r.sx = s.as<float>(); r.x = y.as<float>(); r.B = B; r.C = C; r.L = L;
      set_convs(r, U.c7, U.c1);
      r.ab1 = U.act2.as<float>(); r.ab = (last ? K.act : K.units[u + 1].act1).as<float>();
      r.y = last ? nullptr : y2.as<float>(); r.sy = s2.as<float>(); r.tmp = tmp.as<float>();
      kern::res_unit1d(r, st);
      std::swap(y, y2);
      std::swap(s, s2);
    }
    DBuf d = floats((int64_t)B * C2 * N), ds = floats((int64_t)B * C2 * N);
    c = K.down.step(s.as<float>(), B, L);
    c.y = d.as<float>(); c.sy = ds.as<float>();
    c.ab = (i + 1 < blocks_.size() ? blocks_[i + 1].units[0].act1 : act_out_).as<float>();
    run_conv1d(c);
    y = std::move(d);
    s = std::move(ds);
    L = N;
  }
  DBuf o = floats((int64_t)B * out_.cout * L);
  c = out_.step(s.as<float>(), B, L);
  c.y = o.as<float>();
  run_conv1d(c);
  return o;
}

std::vector<Span1d> DacEncoder1d::spans(int64_t total, int64_t l0, int64_t l1, Span1d& in) const {
  const size_t nb = blocks_.size();
  std::vector<int64_t> len(nb + 1);
  len[0] = total;
  for (size_t i = 0; i < nb; i++) len[i + 1] = (len[i] + blocks_[i].down.pads - blocks_[i].down.taps) / blocks_[i].down.stride + 1;
  if (l0 < 0 || l1 <= l0 || l1 > len[nb]) FAIL("latents %lld to %lld of a sound of %lld", (long long)l0, (long long)l1, (long long)len[nb]);
  std::vector<Span1d> made(nb + 1);
  made[nb] = bare_ ? Span1d{l0, l1} : reads(out_, {l0, l1}, len[nb]);
  for (size_t i = nb; i-- > 0;) {
    int64_t m = 0;
    for (auto& U : blocks_[i].units) m += (int64_t)U.c7.dil * (U.c7.taps - 1) / 2;
    const Span1d r = reads(blocks_[i].down, made[i + 1], len[i]);
    made[i] = aligned(causal_ ? Span1d{std::max<int64_t>(0, r.a - 2 * m), r.b} : widened(r, m, len[i]), len[i]);
  }
  in = reads(in_, made[0], total);
  return made;
}

Span1d DacEncoder1d::input(int64_t total, int64_t l0, int64_t l1) const {
  Span1d in;
  spans(total, l0, l1, in);
  return in;
}

DBuf DacEncoder1d::encode_range(const float* x, int channels, int64_t total, int64_t l0, int64_t l1) const {
  hipStream_t st = st_main();
  Span1d in;
  const std::vector<Span1d> made = spans(total, l0, l1, in);
  if (channels > in_.cin) FAIL("a sound of %d channels", channels);
  DBuf xp = floats((int64_t)in_.cin * in.n());  // (zeros in the channels the model has not)
  xp.zero();
  HIP_CHECK(hipMemcpyAsync(xp.get(), x, (size_t)channels * in.n() * 4, hipMemcpyDeviceToDevice, st));
  int64_t N = made[0].n();
  DBuf y = floats(in_.cout * N), s = floats(in_.cout * N);
  kern::Conv1dStep c = piece(in_, xp.as<float>(), in, made[0]);
  c.y = y.as<float>(); c.ab = blocks_[0].units[0].act1.as<float>(); c.sy = s.as<float>();
  run_conv1d(c);
  for (size_t i = 0; i < blocks_.size(); i++) {
    const Block& K = blocks_[i];
    const int C = K.down.cin, C2 = K.down.cout;
    const int64_t n = C * N;
    {
      DBuf y2 = floats(n), s2 = floats(n), tmp = floats(n);
      for (size_t u = 0; u < K.units.size(); u++) {
        const Unit& U = K.units[u];
        const bool last = u + 1 == K.units.size();
        kern::ResUnit1d r;
        r.sx = s.as<float>(); r.x = y.as<float>(); r.B = 1; r.C = C; r.L = (int)N;
        set_convs(r, U.c7, U.c1);
        r.ab1 = U.act2.as<float>(); r.ab = (last ? K.act : K.units[u + 1].act1).as<float>();
        r.y = last ? nullptr : y2.as<float>(); r.sy = s2.as<float>(); r.tmp = tmp.as<float>();
        kern::res_unit1d(r, st);
        std::swap(y, y2);
        std::swap(s, s2);
      }
      y = DBuf();
    }
    N = made[i + 1].n();
    DBuf d = floats(C2 * N);
    c = piece(K.down, s.as<float>(), made[i], made[i + 1]);
    c.y = d.as<float>();
    if (bare_ && i + 1 == blocks_.size()) {
      run_conv1d(c);
      return d;
    }
    DBuf ds = floats(C2 * N);
    c.sy = ds.as<float>();
    c.ab = (i + 1 < blocks_.size() ? blocks_[i + 1].units[0].act1 : act_out_).as<float>();
    run_conv1d(c);
    y = std::move(d);
    s = std::move(ds);
  }
  DBuf o = floats(out_.cout * (l1 - l0));
  c = piece(out_, s.as<float>(), made.back(), {l0, l1});
  c.y = o.as<float>();
  run_conv1d(c);
  return o;
}

// ---------------- HuBERT ----------------
void HubertEncoder::load(const SafeTensors& st, const std::string& p) {
  *this = HubertEncoder();
  auto vec = [&](const std::string& n) {
    std::vector<float> v = st.to_f32(n);
    v.resize(v.size() + kern::kConv1dPad, 0.f);
    bytes_ += v.size() * 4;
    return upload(v, false);
  };
  auto keep = [&](Conv1dLayer c) { bytes_ += c.bytes(); return c; };
  static const int kStride[7] = {5, 2, 2, 2, 2, 2, 2};
  for (int i = 0; st.has(p + strf("feature_extractor.conv_layers.%d.conv.weight", i)); i++) {
    if (i == 7) FAIL("%s: 7 convolutions in front of a HuBERT expected", st.path().c_str());
    conv_.push_back(keep(load_sconv1d(st, p + strf("feature_extractor.conv_layers.%d.conv", i), kStride[i], 0)));
  }
  const std::string gn = p + "feature_extractor.conv_layers.0.layer_norm.", pj = p + "feature_projection.", e = p + "encoder.";
  if (conv_.size() != 7 || !st.has(gn + "weight") || st.has(p + "feature_extractor.conv_layers.1.layer_norm.weight")) FAIL("%s: not a HuBERT with one norm in front", st.path().c_str());
  gw_ = vec(gn + "weight"); gb_ = vec(gn + "bias");
  pw_ = vec(pj + "layer_norm.weight"); pb_ = vec(pj + "layer_norm.bias");
  proj_ = keep(linear(st, pj + "projection"));
  D_ = proj_.cout; H_ = D_ / 64;
  ew_ = vec(e + "layer_norm.weight"); eb_ = vec(e + "layer_norm.bias");
  {  // the positions: a convolution of 128 taps in 16 groups, normed over its taps (weight_norm with dim 2)
    const std::string c = e + "pos_conv_embed.conv.", par = c + "parametrizations.weight.original";
    const bool old = st.has(c + "weight_v");
    const bool whole = !old && !st.has(par + "1");  // (GGUF files have the product)
    const std::string vn = whole ? c + "weight" : old ? c + "weight_v" : par + "1", gname = old ? c + "weight_g" : par + "0";
    const auto& sh = st.info(vn).shape;  // [D][D / groups][taps]
    const int Cg = (int)sh[1], taps = (int)sh[2], G = D_ / Cg;
    std::vector<float> v = st.to_f32(vn);
    const std::vector<float> b = st.to_f32(c + "bias");
    if (!whole) {
      const std::vector<float> g = st.to_f32(gname);
      std::vector<double> sq(taps, 0.0);
      for (size_t i = 0; i < v.size(); i++) sq[i % taps] += (double)v[i] * v[i];
      for (size_t i = 0; i < v.size(); i++) v[i] = (float)(v[i] * (g[i % taps] / std::sqrt(sq[i % taps])));
    }
    const size_t one = (size_t)Cg * Cg * taps;
    for (int k = 0; k < G; k++) {
      Conv1dLayer l = make_conv1d({v.begin() + k * one, v.begin() + (k + 1) * one}, {b.begin() + k * Cg, b.begin() + (k + 1) * Cg}, Cg, Cg, taps);
      l.in_off = -taps / 2;  // (an even kernel's last output is dropped: as long as x)
      pos_.push_back(keep(std::move(l)));
    }
    if (Cg % 8) FAIL("%s: position groups of %d channels", st.path().c_str(), Cg);
  }
  for (int l = 0; st.has(e + strf("layers.%d.attention.q_proj.weight", l)); l++) {
    const std::string q = e + strf("layers.%d.", l), a = q + "attention.";
    Layer L;
    std::vector<float> w, b;
    for (const char* n : {"q_proj", "k_proj", "v_proj"}) {
      const std::vector<float> x = st.to_f32(a + n + ".weight"), y = st.to_f32(a + n + ".bias");
      w.insert(w.end(), x.begin(), x.end());
      b.insert(b.end(), y.begin(), y.end());
    }
    L.qkv = keep(make_linear1d(w, b, 3 * D_, D_));
    L.o = keep(linear(st, a + "out_proj"));
    L.f1 = keep(linear(st, q + "feed_forward.intermediate_dense"));
    L.f2 = keep(linear(st, q + "feed_forward.output_dense"));
    L.n1w = vec(q + "layer_norm.weight"); L.n1b = vec(q + "layer_norm.bias");
    L.n2w = vec(q + "final_layer_norm.weight"); L.n2b = vec(q + "final_layer_norm.bias");
    layers_.push_back(std::move(L));
  }
  if (layers_.empty()) FAIL("%s: no HuBERT at '%s'", st.path().c_str(), p.c_str());
}

int HubertEncoder::out_len(int64_t n) const {
  for (auto& c : conv_) n = n < c.taps ? 0 : (n - c.taps) / c.stride + 1;
  return (int)n;
}

DBuf HubertEncoder::mean_states(const std::vector<float>& in, int& T) const {
  hipStream_t st = st_main();
  T = out_len((int64_t)in.size());
  if (T <= 0) FAIL("a sound of %zu samples is too short for HuBERT", in.size());
  int L = (int)in.size();
  std::vector<float> pad(in);
  pad.resize(in.size() * conv_[0].cin, 0.f);
  DBuf x = upload(pad);
  for (size_t i = 0; i < conv_.size(); i++) {
    kern::Conv1dStep c = conv_[i].step(x.as<float>(), 1, L);
    DBuf y = floats((int64_t)c.N * c.Cout);
    c.act = kern::Act1d::Gelu;
    (i ? c.sy : c.y) = y.as<float>();
    run_conv1d(c);
    if (!i) kern::chan_norm1d(y.as<float>(), c.Cout, c.N, gw_.as<float>(), gb_.as<float>(), 1e-5f, true, y.as<float>(), st);
    x = std::move(y);
    L = c.N;
  }
  const int D = D_, F = layers_[0].f1.cout;
  const int64_t n = (int64_t)D * T;
  DBuf t = floats((int64_t)proj_.cin * T), h = floats(n), h2 = floats(n), sum = floats(n), qkv = floats(3 * n), o = floats(n), f = floats((int64_t)F * T);
  norm(x, proj_.cin, T, pw_, pb_, 1e-5f, t);
  kern::Conv1dStep c = proj_.step(t.as<float>(), 1, T);
  c.y = h.as<float>();
  run_conv1d(c);
  for (size_t g = 0; g < pos_.size(); g++) {
    const size_t at = g * pos_[g].cin * (size_t)T;
    c = pos_[g].step(h.as<float>() + at, 1, T);
    c.act = kern::Act1d::Gelu; c.sy = h2.as<float>() + at;
    run_conv1d(c);
  }
  kern::axpby(h2.as<float>(), 1.f, h.as<float>(), 1.f, n, st);
  norm(h, D, T, ew_, eb_, 1e-5f, h2);
  std::swap(h, h2);
  const float part = 1.f / (float)(layers_.size() + 1);
  sum.zero();
  kern::axpby(h.as<float>(), part, sum.as<float>(), 1.f, n, st);
  for (const Layer& l : layers_) {
    c = l.qkv.step(h.as<float>(), 1, T);
    c.y = qkv.as<float>();
    run_conv1d(c);
    kern::Attn1d a;
    a.q = qkv.as<float>(); a.k = a.q + n; a.v = a.k + n; a.o = o.as<float>(); a.T = T; a.H = H_; a.d = 64; a.scale = 0.125f;
    a.free = sched::free_rounding(sched::Free::Attn);
    kern::attn1d(a, st);
    c = l.o.step(o.as<float>(), 1, T);
    c.resid = h.as<float>(); c.y = h2.as<float>();
    run_conv1d(c);
    norm(h2, D, T, l.n1w, l.n1b, 1e-5f, h);
    c = l.f1.step(h.as<float>(), 1, T);
    c.act = kern::Act1d::Gelu; c.sy = f.as<float>();
    run_conv1d(c);
    c = l.f2.step(f.as<float>(), 1, T);
    c.resid = h.as<float>(); c.y = h2.as<float>();
    run_conv1d(c);
    norm(h2, D, T, l.n2w, l.n2b, 1e-5f, h);
    kern::axpby(h.as<float>(), part, sum.as<float>(), 1.f, n, st);
  }
  return sum;
}

// ---------------- residual quantiser ----------------
void RvqSearch::build(std::vector<std::vector<float>> books, int V, const std::vector<Mat>& in, const std::vector<Mat>& out, bool cosine, const std::vector<std::vector<float>>& tables) {
  *this = RvqSearch();
  Q_ = (int)books.size(); V_ = V; k_ = (int)(books[0].size() / V);
  const bool proj = !in.empty() && in[0].n > 0;
  if (k_ > 256 || Q_ > 64) FAIL("a residual quantiser of %d levels and %d values an entry", Q_, k_);
  std::vector<float> all, half, cross;
  for (auto& b : books) {
    if (b.size() != (size_t)V * k_) FAIL("a residual quantiser whose shapes do not fit");
    for (int c = 0; c < V; c++) {
      double s = 0;
      for (int i = 0; i < k_; i++) s += (double)b[(size_t)c * k_ + i] * b[(size_t)c * k_ + i];
      half.push_back(cosine ? 0.f : (float)(s / 2));
      const double f = cosine ? 1.0 / std::max(std::sqrt(s), 1e-12) : 1.0;
      for (int i = 0; i < k_; i++) all.push_back((float)(b[(size_t)c * k_ + i] * f));
    }
  }
  if (proj) {
    const int D = in[0].k;
    first_.n = Q_ * k_; first_.k = D;
    for (int q = 0; q < Q_; q++) {
      if (in[q].n != k_ || in[q].k != D || (Q_ > 1 && !tables.empty() ? tables.at(q).size() != (size_t)V * D : Q_ > 1 && (out[q].n != D || out[q].k != k_))) FAIL("a residual quantiser whose shapes do not fit");
      first_.w.insert(first_.w.end(), in[q].w.begin(), in[q].w.end());
      std::vector<double> off(k_, 0.0);
      for (int i = 0; i < k_; i++) off[i] = in[q].b.empty() ? 0.0 : in[q].b[i];
      for (int p = 0; p < q && !tables.empty(); p++)
        for (int c = 0; c < V; c++)
          for (int i = 0; i < k_; i++) {
            double s = 0;
            for (int d = 0; d < D; d++) s += (double)in[q].w[(size_t)i * D + d] * tables[p][(size_t)c * D + d];
            cross.push_back((float)s);
          }
      for (int p = 0; p < q && tables.empty(); p++) {
        std::vector<double> m((size_t)k_ * k_, 0.0);  // in_q out_p
        for (int i = 0; i < k_; i++)
          for (int d = 0; d < D; d++) {
            const double a = in[q].w[(size_t)i * D + d];
            for (int j = 0; j < k_; j++) m[(size_t)i * k_ + j] += a * out[p].w[(size_t)d * k_ + j];
            if (!out[p].b.empty()) off[i] -= a * out[p].b[d];
          }
        for (int c = 0; c < V; c++)
          for (int i = 0; i < k_; i++) {
            double s = 0;
            for (int j = 0; j < k_; j++) s += m[(size_t)i * k_ + j] * books[p][(size_t)c * k_ + j];
            cross.push_back((float)s);
          }
      }
      for (double v : off) first_.b.push_back((float)v);
    }
    cross_ = upload(cross, false);
  }
  books_ = upload(all, false);
  half_ = upload(half, false);
}

std::vector<int> RvqSearch::search(const float* y, int T) const {
  DBuf c((size_t)T * Q_ * 4);
  kern::RvqSearch1d a;
  a.y = y; a.books = books_.as<float>(); a.half = half_.as<float>(); a.cross = cross_ ? cross_.as<float>() : nullptr; a.codes = c.as<int>();
  a.T = T; a.Q = Q_; a.V = V_; a.k = k_; a.ys = first_.n ? k_ : 0;
  kern::rvq_search1d(a, st_main());
  return download<int>(c.as<int>(), (size_t)T * Q_);
}

}  // namespace korat
