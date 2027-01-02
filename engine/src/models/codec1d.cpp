// Decoders of speech codecs, see codec1d.h.
#include "models/codec1d.h"
#include <algorithm>
#include <cmath>
#include <thread>
#include "device/gpu.h"
#include "device/path.h"
#include "runtime/ops.h"
#include "runtime/sched/free1d.h"
#include "runtime/sched/kplan.h"

namespace korat {

namespace {
constexpr double kPi = 3.14159265358979323846;
// device-side sizes are asked for in floats
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
// a vector the convolution kernels read by whole groups of channels
DBuf upload_padded(std::vector<float> v) {
  v.resize(v.size() + kern::kConv1dPad, 0.f);
  return upload(v, false);
}
// w [up][Cout][K], for the path that will run
void place(Conv1dLayer& c, const std::vector<float>& w, bool kept = false) {
  const bool nv = device::nvidia();
  if (on_hip(device::Family::Io) && !nv) c.w = upload(w, false);
  else if (const sched::Free1d f = kept ? sched::Free1d() : sched::free1d(c.up, c.cout, c.taps, c.cin, c.stride); f.var) {
    c.wf = upload(kern::free1d_pack(f.var, w.data(), c.up, c.cout, c.taps, c.cin), false);
    c.fv = f.var;
    if (nv || c.cout < 64) c.wp = upload(kern::conv1d_pack(w.data(), c.up, c.cout, c.taps, c.cin), false);  // (a residual unit of so few channels has a launch of its own: set_convs)
  }
  else c.wp = upload(kern::conv1d_pack(w.data(), c.up, c.cout, c.taps, c.cin), false);
}

void plan(kern::Conv1dStep s, int& nt, int& nw, int& np) {
  if (const sched::KKnobs* k = sched::kplan_conv1d(s.N, s.Cout, s.taps * s.Cin, s.up)) { nt = k->var; nw = k->nw; }
  if (nt < 0) return;
  kern::conv1d_rule(s, device::gpu().wgps, nt, nw, np);
}
void plan(int outputs, int Cout, int Cin, int taps, int& nt, int& nw) {  // (no transposed one)
  kern::Conv1dStep s;
  s.N = outputs; s.Cout = Cout; s.Cin = Cin; s.taps = taps;
  int np = 0;
  plan(s, nt, nw, np);
}
void go(kern::Conv1dStep s) {
  plan(s, s.nt, s.nw, s.np);
  kern::conv1d_step(s, st_main());
}
}  // namespace

void run_conv1d(kern::Conv1dStep s) { go(s); }
void plan_unit1d(kern::ResUnit1d& r) {
  if (r.C > 64) {  // (up to there: one launch)
    plan(r.L, r.C, r.C, r.taps, r.nt, r.nw);
    plan(r.L, r.C, r.C, 1, r.nt1, r.nw1);
  } else if (const sched::KKnobs* k = sched::kplan_conv1d(r.L, r.C, r.taps * r.C, 1, true)) {
    r.nt = k->var; r.nw = k->nw;
  }
}
DBuf upload_vec1d(std::vector<float> v) { return upload_padded(std::move(v)); }

std::vector<float> weight_normed(const SafeTensors& st, const std::string& p, std::vector<int64_t>& shape) {
  std::string g = p + ".weight_g", v = p + ".weight_v";
  if (!st.has(v)) { g = p + ".parametrizations.weight.original0"; v = p + ".parametrizations.weight.original1"; }
  // (GGUF files leave out ones in front: a convolution to one channel has two dimensions there)
  auto dims = [&](const std::string& n) {
    shape = st.info(n).shape;
    while (st.is_gguf() && shape.size() < 3) shape.insert(shape.begin(), 1);
  };
  if (!st.has(v)) {
    dims(p + ".weight");
    return st.to_f32(p + ".weight");
  }
  dims(v);
  std::vector<float> w = st.to_f32(v);
  const std::vector<float> s = st.to_f32(g);
  const size_t n = (size_t)shape[0], per = w.size() / n;
  if (s.size() != n) FAIL("%s: a weight norm over another dimension than the first", p.c_str());
  for (size_t i = 0; i < n; i++) {
    double q = 0;
    for (size_t k = 0; k < per; k++) q += (double)w[i * per + k] * w[i * per + k];
    const double f = q > 0 ? s[i] / std::sqrt(q) : 0.0;
    for (size_t k = 0; k < per; k++) w[i * per + k] = (float)(w[i * per + k] * f);
  }
  return w;
}

kern::Conv1dStep Conv1dLayer::step(const float* x, int B, int L) const {
  kern::Conv1dStep s;
  s.x = x; s.B = B; s.Cin = cin; s.L = L; s.w = w ? w.as<float>() : nullptr; s.wp = wp ? wp.as<float>() : nullptr; s.b = b ? b.as<float>() : nullptr;
  if (wf) {
    if (!kern::free1d_ok(fv, up, cout, taps, cin, stride)) FAIL("a convolution %d -> %d of %d taps, stride %d: its weights are laid out for another", cin, cout, taps, stride);
    const sched::Free1d f = sched::free1d_launch(fv, out_len(L), up, cout, taps, cin);
    s.wf = wf.as<uint16_t>(); s.fv = f.var; s.fw = f.wt;
  }
  s.Cout = cout; s.taps = taps; s.dil = dil; s.in_off = in_off; s.up = up; s.stride = stride; s.N = out_len(L);
  return s;
}

void set_convs(kern::ResUnit1d& r, const Conv1dLayer& c, const Conv1dLayer& c1) {
  const kern::Conv1dStep a = c.step(nullptr, 1, 0), b = c1.step(nullptr, 1, 0);
  r.w = a.w; r.wp = a.wp; r.b = a.b; r.taps = a.taps; r.dil = a.dil; r.in_off = a.in_off;
  r.w1 = b.w; r.wp1 = b.wp; r.b1 = b.b;
  if (c.cout < 64) return;  // (one launch as it is: arch/audio1d.h)
  r.wf = a.wf; r.fv = a.fv; r.fw = a.fw; r.wf1 = b.wf; r.fv1 = b.fv; r.fw1 = b.fw;
  if (r.fv1) { const sched::Free1d f = sched::free1d_launch(r.fv1, r.L, 1, c.cout, 1, c.cout); r.fv1 = f.var; r.fw1 = f.wt; }
  r.fu = a.wf && b.wf && c.cin == c.cout ? sched::free1d_unit(c.cout, a.taps) : 0;
}

void set_linears(kern::ConvNeXt1d& k, const Conv1dLayer& l1, const Conv1dLayer& l2) {
  const kern::Conv1dStep a = l1.step(nullptr, 1, 0), b = l2.step(nullptr, 1, 0);
  k.w1 = a.w; k.wp1 = a.wp; k.b1 = a.b; k.I = a.Cout;
  k.w2 = b.w; k.wp2 = b.wp; k.b2 = b.b;
  k.wf1 = a.wf; k.fv1 = a.fv; k.fw1 = a.fw; k.wf2 = b.wf; k.fv2 = b.fv; k.fw2 = b.fw;  // (frames: short launches)
}

Conv1dLayer load_conv1d(const SafeTensors& st, const std::string& p, int dil, bool causal, int stride) {
  std::vector<int64_t> sh;
  const std::vector<float> w = weight_normed(st, p, sh);
  if (sh.size() != 3) FAIL("%s: expected a Conv1d weight", p.c_str());
  Conv1dLayer c = make_conv1d(w, st.has(p + ".bias") ? st.to_f32(p + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1], (int)sh[2], stride);
  c.dil = dil;
  c.in_off = causal ? -dil * (c.taps - 1) : -(dil * (c.taps - 1) / 2);
  if (!causal && dil * (c.taps - 1) % 2) FAIL("%s: 'same' padding of an even kernel", p.c_str());
  return c;
}

Conv1dLayer load_sconv1d(const SafeTensors& st, const std::string& p, int stride, int left, int right, int dil) {
  std::vector<int64_t> sh;
  const std::vector<float> w = weight_normed(st, p, sh);
  if (sh.size() != 3) FAIL("%s: expected a Conv1d weight", p.c_str());
  Conv1dLayer c = make_conv1d(w, st.has(p + ".bias") ? st.to_f32(p + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1], (int)sh[2], stride);
  c.dil = dil; c.in_off = -left; c.pads = left + (right < 0 ? left : right);
  return c;
}

Conv1dLayer make_conv1d(const std::vector<float>& w, const std::vector<float>& b, int cout, int ci, int taps, int stride) {
  Conv1dLayer c;
  c.stride = stride;
  c.cout = cout; c.taps = c.k = taps;
  c.cin = (ci + 7) / 8 * 8;
  if (w.size() != (size_t)cout * ci * taps) FAIL("a convolution of %d x %d x %d with %zu values", cout, ci, taps, w.size());
  std::vector<float> t((size_t)c.cout * c.taps * c.cin, 0.f);  // [Cout][taps][Cin]
  for (int o = 0; o < c.cout; o++)
    for (int i = 0; i < ci; i++)
      for (int j = 0; j < c.taps; j++) t[((size_t)o * c.taps + j) * c.cin + i] = w[((size_t)o * ci + i) * c.taps + j];
  place(c, t);
  if (!b.empty()) c.b = upload_padded(b);
  return c;
}

Conv1dLayer make_linear1d(const std::vector<float>& w, const std::vector<float>& b, int cout, int cin, bool kept) {
  Conv1dLayer c;
  c.cout = cout; c.cin = (cin + 7) / 8 * 8;
  if (w.size() != (size_t)cout * cin) FAIL("a linear of %d x %d with %zu values", cout, cin, w.size());
  std::vector<float> t((size_t)cout * c.cin, 0.f);
  for (int o = 0; o < cout; o++) std::copy_n(&w[(size_t)o * cin], cin, &t[(size_t)o * c.cin]);
  place(c, t, kept);
  if (!b.empty()) c.b = upload_padded(b);
  return c;
}

Conv1dLayer make_tconv1d(const std::vector<float>& w, const std::vector<float>& b, int cin, int cout, int k, int stride, int in_off, int lost) {
  Conv1dLayer c;
  c.cin = (cin + 7) / 8 * 8; c.cout = cout; c.k = k; c.up = stride;
  c.taps = kern::tconv_taps(k, stride);
  c.in_off = in_off;
  c.lost = lost;
  if (w.size() != (size_t)cin * cout * k) FAIL("a transposed convolution of %d x %d x %d with %zu values", cin, cout, k, w.size());
  std::vector<float> t((size_t)stride * cout * c.taps * c.cin, 0.f);
  for (int ph = 0; ph < stride; ph++)
    for (int o = 0; o < cout; o++)
      for (int m = 0; m < c.taps; m++) {
        const int j = ph + m * stride;
        if (j >= k) continue;
        float* d = &t[(((size_t)ph * cout + o) * c.taps + m) * c.cin];
        for (int i = 0; i < cin; i++) d[i] = w[((size_t)i * cout + o) * k + j];
      }
  place(c, t);
  if (!b.empty()) c.b = upload_padded(b);
  return c;
}

Conv1dLayer make_tconv1d(const std::vector<float>& w, int cin, int cout, int k, int stride, int pad, int out_pad) { return make_tconv1d(w, {}, cin, cout, k, stride, pad, 2 * pad - out_pad); }

Conv1dLayer load_tconv1d(const SafeTensors& st, const std::string& p, int stride, int pad, int out_pad, bool causal) {
  std::vector<int64_t> sh;
  const std::vector<float> w = weight_normed(st, p, sh);  // [Cin][Cout][K]
  if (sh.size() != 3) FAIL("%s: expected a ConvTranspose1d weight", p.c_str());
  if (sh[0] % 8 || stride < 2) FAIL("%s: unsupported transposed convolution (%d channels in, stride %d)", p.c_str(), (int)sh[0], stride);
  const int k = (int)sh[2];
  return make_tconv1d(w, st.has(p + ".bias") ? st.to_f32(p + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1], k, stride, causal ? 0 : pad, causal ? k - stride : 2 * pad - out_pad);
}

DBuf load_snake(const SafeTensors& st, const std::string& name) {
  std::vector<float> a = st.to_f32(name), b = a;
  const size_t dot = name.rfind("alpha");
  if (const std::string inv = dot == std::string::npos ? "" : name.substr(0, dot) + "inv_beta"; !inv.empty() && st.has(inv)) {  // (worked out already: speech.cpp's files)
    b = st.to_f32(inv);
    a.insert(a.end(), b.begin(), b.end());
    return upload_padded(std::move(a));
  }
  if (const std::string beta = dot == std::string::npos ? "" : name.substr(0, dot) + "beta"; !beta.empty() && st.has(beta)) {
    b = st.to_f32(beta);
    for (float& v : a) v = std::exp(v);
    for (float& v : b) v = std::exp(v);
  }
  std::vector<float> ab(2 * a.size());
  for (size_t i = 0; i < a.size(); i++) {
    ab[i] = a[i];
    ab[a.size() + i] = 1.f / (b[i] + 1e-9f);
  }
  return upload_padded(std::move(ab));
}

// Conv1d weight [C][1][k] -> [k][C]
DBuf load_depthwise1d(const SafeTensors& st, const std::string& p, int C, int& k) {
  std::vector<int64_t> sh;
  const std::vector<float> w = weight_normed(st, p, sh);
  if (sh.size() != 3 || sh[0] != C || sh[1] != 1) FAIL("%s: expected a depthwise Conv1d", p.c_str());
  k = (int)sh[2];
  std::vector<float> t(w.size());
  for (int c = 0; c < C; c++)
    for (int j = 0; j < k; j++) t[(size_t)j * C + c] = w[(size_t)c * k + j];
  return upload(t, false);
}

// ---------------- DAC ----------------
bool DacDecoder::names_of(const SafeTensors& st, const std::string& p, Names& n) {
  auto any = [&](const std::string& c) {
    return st.has(c + ".weight") || st.has(c + ".weight_v") || st.has(c + ".parametrizations.weight.original1");
  };
  if (any(p + "conv1") && st.has(p + "snake1.alpha")) {
    n = {p + "conv1", p + "snake1.alpha", p + "conv2", p + "block.%d.", "snake1.alpha", "conv_t1", "res_unit%d.", "snake1.alpha", "conv1", "snake2.alpha", "conv2", true};
    return true;
  }
  if (any(p + "model.0.conv") && st.has(p + "model.1.block.0.alpha")) {  // (Fish Audio's: every convolution in a causal one)
    int k = 1;
    while (st.has(p + strf("model.%d.block.0.alpha", k))) k++;
    n = {p + "model.0.conv", p + strf("model.%d.alpha", k), p + strf("model.%d.conv", k + 1), p + "model.%d.", "block.0.alpha", "block.1.conv", "block.%d.block.", "0.alpha", "1.conv", "2.alpha", "3.conv"};
    return true;
  }
  if (any(p + "model.0") && st.has(p + "model.1.block.0.alpha")) {
    int k = 1;
    while (st.has(p + strf("model.%d.block.0.alpha", k))) k++;
    n = {p + "model.0", p + strf("model.%d.alpha", k), p + strf("model.%d", k + 1), p + "model.%d.", "block.0.alpha", "block.1", "block.%d.block.", "0.alpha", "1", "2.alpha", "3"};
    return true;
  }
  if (any(p + "0.conv") && st.has(p + "1.block.0.alpha")) {  // (Qwen3-TTS's: a list of layers)
    int k = 1;
    while (st.has(p + strf("%d.block.0.alpha", k))) k++;
    n = {p + "0.conv", p + strf("%d.alpha", k), p + strf("%d.conv", k + 1), p + "%d.", "block.0.alpha", "block.1.conv", "block.%d.", "act1.alpha", "conv1.conv", "act2.alpha", "conv2.conv"};
    return true;
  }
  return false;
}

void DacDecoder::load(const SafeTensors& st, const std::string& p, bool causal, bool out_pad, std::vector<int> strides) {
  clear();
  Names n;
  if (!names_of(st, p, n)) FAIL("%s: no DAC decoder at '%s'", st.path().c_str(), p.c_str());
  const bool hf = n.hf;
  causal_ = causal;
  in_ = load_conv1d(st, n.conv_in, 1, causal);
  for (int i = 0;; i++) {
    const std::string b = strf(n.block.c_str(), hf ? i : i + 1);
    if (!st.has(b + n.act)) break;
    std::vector<int64_t> sh;
    weight_normed(st, b + n.up, sh);
    const int s = i < (int)strides.size() ? strides[i] : (int)sh[2] / 2;
    Block B;
    B.act = load_snake(st, b + n.act);
    B.up = load_tconv1d(st, b + n.up, s, (s + 1) / 2, out_pad ? s % 2 : 0, causal);
    for (int u = 0; u < 3; u++) {
      const std::string q = b + strf(n.unit.c_str(), hf ? u + 1 : u + 2);
      Unit U;
      U.act1 = load_snake(st, q + n.u_act1);
      U.c7 = load_conv1d(st, q + n.u_conv1, u == 0 ? 1 : u == 1 ? 3 : 9, causal);
      U.act2 = load_snake(st, q + n.u_act2);
      U.c1 = load_conv1d(st, q + n.u_conv2);
      if (U.c7.cin != B.up.cout || U.c7.cout != B.up.cout || U.c1.cin != B.up.cout || U.c1.taps != 1) FAIL("%s: unexpected residual unit", q.c_str());
      B.units.push_back(std::move(U));
    }
    hop_ *= s;
    blocks_.push_back(std::move(B));
  }
  if (blocks_.empty()) FAIL("%s: a DAC decoder without blocks", st.path().c_str());
  act_out_ = load_snake(st, n.act_out);
  out_ = load_conv1d(st, n.conv_out, 1, causal);
  bytes_ = in_.bytes() + out_.bytes() + act_out_.size();
  for (auto& B : blocks_) {
    bytes_ += B.act.size() + B.up.bytes();
    for (auto& U : B.units) bytes_ += U.act1.size() + U.act2.size() + U.c7.bytes() + U.c1.bytes();
  }
}

int DacDecoder::out_len(int L) const {
  for (auto& B : blocks_) L = B.up.out_len(L);
  return L;
}

DBuf DacDecoder::decode(const float* x, int B, int L, bool tanh_out) const {
  hipStream_t st = st_main();
  // the Snake in front of every convolution goes out with the one before it
  DBuf s = floats((int64_t)B * in_.cout * L);
  kern::Conv1dStep c = in_.step(x, B, L);
  c.ab = blocks_[0].act.as<float>(); c.sy = s.as<float>();
  go(c);
  for (size_t i = 0; i < blocks_.size(); i++) {
    const Block& K = blocks_[i];
    const int C = K.up.cout, N = K.up.out_len(L);
    const int64_t n = (int64_t)B * C * N;
    DBuf y = floats(n), sy = floats(n), y2 = floats(n), sy2 = floats(n), tmp = floats(n);
    c = K.up.step(s.as<float>(), B, L);
    c.ab = K.units[0].act1.as<float>(); c.y = y.as<float>(); c.sy = sy.as<float>();
    go(c);
    for (size_t u = 0; u < K.units.size(); u++) {
      const Unit& U = K.units[u];
      const bool last = u + 1 == K.units.size();
      kern::ResUnit1d r;
      r.sx = sy.as<float>(); r.x = y.as<float>(); r.B = B; r.C = C; r.L = N;
      set_convs(r, U.c7, U.c1);
      r.ab1 = U.act2.as<float>();
      r.ab = (!last ? K.units[u + 1].act1 : i + 1 < blocks_.size() ? blocks_[i + 1].act : act_out_).as<float>();
      r.y = last ? nullptr : y2.as<float>(); r.sy = sy2.as<float>(); r.tmp = tmp.as<float>();
      if (C > 64) {  // (up to there: one launch)
        plan(N, C, C, r.taps, r.nt, r.nw);
        plan(N, C, C, 1, r.nt1, r.nw1);
      } else if (const sched::KKnobs* k = sched::kplan_conv1d(N, C, r.taps * C, 1, true)) {
        r.nt = k->var; r.nw = k->nw;
      }
      kern::res_unit1d(r, st);
      std::swap(y, y2);
      std::swap(sy, sy2);
    }
    s = std::move(sy);
    L = N;
  }
  DBuf o = floats((int64_t)B * out_.cout * L);
  c = out_.step(s.as<float>(), B, L);
  if (tanh_out) { c.act = kern::Act1d::Tanh; c.sy = o.as<float>(); }
  else c.y = o.as<float>();
  go(c);
  return o;
}

Span1d widened(Span1d s, int64_t by, int64_t len) { return {std::max<int64_t>(0, s.a - by), std::min(len, s.b + by)}; }
Span1d aligned(Span1d s, int64_t len) { return device::nvidia() ? Span1d{s.a / 4 * 4, std::min(len, (s.b + 3) / 4 * 4)} : s; }
kern::Conv1dStep piece(const Conv1dLayer& c, const float* x, Span1d in, Span1d out) {
  kern::Conv1dStep s = c.step(x, 1, (int)in.n());
  s.in_off = (int)(c.up > 1 ? out.a + c.in_off - in.a * c.up : out.a * c.stride + c.in_off - in.a);
  s.N = (int)out.n();
  return s;
}
Span1d reads(const Conv1dLayer& c, Span1d out, int64_t len) {
  if (c.up > 1) return {std::max<int64_t>(0, (out.a + c.in_off) / c.up - (c.taps - 1)), std::min(len, (out.b - 1 + c.in_off) / c.up + 1)};
  const int64_t a = out.a * c.stride + c.in_off;
  return {std::max<int64_t>(0, a), std::min(len, (out.b - 1) * c.stride + c.in_off + (int64_t)c.dil * (c.taps - 1) + 1)};
}

Span1d DacDecoder::spans(int L, int64_t n0, int64_t n1, std::vector<Span1d>& made) const {
  const size_t nb = blocks_.size();
  // backwards: what every layer has to make. len[i], want[i]: block i's output (before the margin its own units need: made)
  std::vector<int64_t> len(nb);
  for (size_t i = 0, l = L; i < nb; i++) len[i] = l = blocks_[i].up.out_len((int)l);
  if (n0 < 0 || n1 <= n0 || n1 > len[nb - 1]) FAIL("samples %lld to %lld of a sound of %lld", (long long)n0, (long long)n1, (long long)len[nb - 1]);
  made.resize(nb);
  Span1d want = reads(out_, {n0, n1}, len[nb - 1]);
  for (size_t i = nb; i-- > 0;) {
    int64_t m = 0;
    for (auto& U : blocks_[i].units) m += (int64_t)U.c7.dil * (U.c7.taps - 1) / 2;
    made[i] = aligned(causal_ ? Span1d{std::max<int64_t>(0, want.a - 2 * m), want.b} : widened(want, m, len[i]), len[i]);
    want = reads(blocks_[i].up, made[i], i ? len[i - 1] : L);
  }
  return aligned(want, L);
}

Span1d DacDecoder::input(int L, int64_t n0, int64_t n1) const {
  std::vector<Span1d> made;
  return reads(in_, spans(L, n0, n1, made), L);
}

DBuf DacDecoder::decode_range(const float* x, int L, int64_t n0, int64_t n1, bool tanh_out) const {
  hipStream_t st = st_main();
  const size_t nb = blocks_.size();
  std::vector<Span1d> made;
  const Span1d want = spans(L, n0, n1, made);
  DBuf s = floats((int64_t)in_.cout * want.n());
  kern::Conv1dStep c = piece(in_, x, {0, L}, want);
  c.ab = blocks_[0].act.as<float>(); c.sy = s.as<float>();
  go(c);
  Span1d have = want;
  for (size_t i = 0; i < nb; i++) {
    const Block& K = blocks_[i];
    const int C = K.up.cout, N = (int)made[i].n();
    const int64_t n = (int64_t)C * N;
    DBuf y = floats(n), sy = floats(n), y2, sy2 = floats(n), tmp;
    if (on_hip(device::Family::Io) || C > 64) tmp = floats(n);  // (between the unit's launches)
    c = piece(K.up, s.as<float>(), have, made[i]);
    c.ab = K.units[0].act1.as<float>(); c.y = y.as<float>(); c.sy = sy.as<float>();
    go(c);
    s = DBuf();
    y2 = floats(n);
    for (size_t u = 0; u < K.units.size(); u++) {
      const Unit& U = K.units[u];
      const bool last = u + 1 == K.units.size();
      kern::ResUnit1d r;
      r.sx = sy.as<float>(); r.x = y.as<float>(); r.B = 1; r.C = C; r.L = N;
      set_convs(r, U.c7, U.c1);
      r.ab1 = U.act2.as<float>();
      r.ab = (!last ? K.units[u + 1].act1 : i + 1 < nb ? blocks_[i + 1].act : act_out_).as<float>();
      r.y = last ? nullptr : y2.as<float>(); r.sy = sy2.as<float>(); r.tmp = tmp ? tmp.as<float>() : nullptr;
      if (C > 64) {
        plan(N, C, C, r.taps, r.nt, r.nw);
        plan(N, C, C, 1, r.nt1, r.nw1);
      } else if (const sched::KKnobs* k = sched::kplan_conv1d(N, C, r.taps * C, 1, true)) {
        r.nt = k->var; r.nw = k->nw;
      }
      kern::res_unit1d(r, st);
      std::swap(y, y2);
      std::swap(sy, sy2);
    }
    s = std::move(sy);
    have = made[i];
  }
  DBuf o = floats((int64_t)out_.cout * (n1 - n0));
  c = piece(out_, s.as<float>(), have, {n0, n1});
  if (tanh_out) { c.act = kern::Act1d::Tanh; c.sy = o.as<float>(); }
  else c.y = o.as<float>();
  go(c);
  return o;
}

size_t DacDecoder::range_bytes(int64_t samples) const {
  size_t most = 0;
  int64_t n = samples;
  for (size_t i = blocks_.size(); i-- > 0;) {  // five planes of a block's length and the one before it
    n += 128;
    const Block& K = blocks_[i];
    most = std::max(most, (size_t)(5 * n * K.up.cout + (n / K.up.up + 2) * K.up.cin) * 4);
    n = n / K.up.up + 2;
  }
  return most;
}

// ---------------- codebooks ----------------
void RvqTable::build(const std::vector<std::vector<float>>& books, int v, const std::vector<Mat>& proj, const Mat& post) {
  Q = (int)books.size(); V = v;
  const int K0 = (int)(books[0].size() / V);
  const int P = proj.empty() || proj[0].n == 0 ? K0 : proj[0].n;
  D = post.n ? post.n : P;
  std::vector<float> t((size_t)Q * V * D);
  std::vector<double> bias0(D, 0.0), pb(P, 0.0);
  for (int q = 0; q < Q; q++) {
    if ((int)(books[q].size() / V) != K0 || (!proj.empty() && proj[0].n && (proj[q].n != P || proj[q].k != K0)) || (post.n && post.k != P)) FAIL("a residual quantiser whose shapes do not fit");
  }
  std::vector<std::thread> each;
  for (int q = 0; q < Q; q++) {
    const Mat* p = proj.empty() || proj[0].n == 0 ? nullptr : &proj[q];
    // m = post p, [D][K0]
    std::vector<double> m((size_t)D * K0, 0.0);
    if (post.n && p) {
      for (int d = 0; d < D; d++)
        for (int j = 0; j < P; j++) {
          const double a = post.w[(size_t)d * P + j];
          for (int k = 0; k < K0; k++) m[(size_t)d * K0 + k] += a * p->w[(size_t)j * K0 + k];
        }
    } else if (post.n || p) {
      const std::vector<float>& w = post.n ? post.w : p->w;
      for (size_t i = 0; i < m.size(); i++) m[i] = w[i];
    } else {
      for (int k = 0; k < K0; k++) m[(size_t)k * K0 + k] = 1.0;
    }
    if (p && !p->b.empty())
      for (int j = 0; j < P; j++) pb[j] += p->b[j];
    if (!post.n && !p) {  // (entries as they are)
      std::copy(books[q].begin(), books[q].end(), t.begin() + (size_t)q * V * D);
      continue;
    }
    each.emplace_back([&, q, m = std::move(m)] {  // (16 levels of 2048 entries through 512 x 256: 4 s one after the other)
      for (int c = 0; c < V; c++) {
        const float* e = books[q].data() + (size_t)c * K0;
        float* o = t.data() + ((size_t)q * V + c) * D;
        for (int d = 0; d < D; d++) {
          double s = 0;
          for (int k = 0; k < K0; k++) s += m[(size_t)d * K0 + k] * e[k];
          o[d] = (float)s;
        }
      }
    });
  }
  for (std::thread& x : each) x.join();
  for (int d = 0; d < D; d++) {
    if (post.n) {
      for (int j = 0; j < P; j++) bias0[d] += (double)post.w[(size_t)d * P + j] * pb[j];
      if (!post.b.empty()) bias0[d] += post.b[d];
    } else {
      bias0[d] = pb[d];
    }
  }
  table = upload(t, false);
  bias = upload(std::vector<float>(bias0.begin(), bias0.end()), false);
}

DBuf RvqTable::sum(const int* codes, int T, bool planes) const {
  DBuf o = floats((int64_t)T * D);
  kern::CodeSum c;
  c.codes = codes; c.T = T; c.Q = Q; c.table = table.as<float>(); c.V = V; c.D = D; c.bias = bias.as<float>();
  c.out = o.as<float>(); c.planes = planes; c.ldo = planes ? T : D;
  kern::code_sum(c, st_main());
  return o;
}

// ---------------- inverse STFT ----------------
std::vector<float> hann_window(int n) {
  std::vector<float> w(n);
  for (int i = 0; i < n; i++) w[i] = (float)(0.5 - 0.5 * std::cos(2 * kPi * i / n));
  return w;
}

void InverseStft::build(int n, int h, const std::vector<float>& win, bool sm, bool zero_ends) {
  if (n % 2 || h < 1 || h > n || (int)win.size() != n) FAIL("inverse STFT of %d values, hop %d, with a window of %zu", n, h, win.size());
  n_fft = n; hop = h; same = sm;
  const int F = n / 2 + 1, trim = same ? (n - h) / 2 : n / 2;
  K = (2 * F + 7) / 8 * 8;
  // sample q hop + o lies at p = (q + a) hop + (o + b) of the untrimmed sum; tap m of it is frame q + a + 1 - m at o + b + (m - 1) hop
  a_ = trim / h; b_ = trim % h; m0_ = b_ ? 0 : 1;  // (b 0: tap 0 lies in front of every frame)
  const int taps = (n - b_ + h - 1) / h + 1 - m0_;
  wsq_.resize(n);
  for (int i = 0; i < n; i++) wsq_[i] = win[i] * win[i];
  std::vector<double> cs(n), sn(n);
  for (int i = 0; i < n; i++) { cs[i] = std::cos(2 * kPi * i / n); sn[i] = std::sin(2 * kPi * i / n); }
  std::vector<float> w((size_t)h * taps * K, 0.f);
  for (int o = 0; o < h; o++) {
    double env = 0;
    for (int m = 0; m < taps; m++) {
      const int i = o + b_ + (m + m0_ - 1) * h;
      if (i >= 0 && i < n) env += (double)win[i] * win[i];
    }
    for (int m = 0; m < taps; m++) {
      const int i = o + b_ + (m + m0_ - 1) * h;
      if (i < 0 || i >= n) continue;
      float* d = &w[((size_t)o * taps + m) * K];
      for (int f = 0; f < F; f++) {
        const bool end = f == 0 || f == n / 2;  // (their imaginary parts do not count)
        if (end && zero_ends) continue;
        const int a = (int)((int64_t)i * f % n);
        const double g = (end ? 1.0 : 2.0) / n * win[i] / env;
        d[2 * f] = (float)(g * cs[a]);
        if (!end) d[2 * f + 1] = (float)(-g * sn[a]);
      }
    }
  }
  c_ = Conv1dLayer();
  c_.cin = K; c_.cout = h; c_.taps = taps; c_.dil = -1; c_.in_off = a_ + 1 - m0_;
  place(c_, w);
  ends_ = upload(ends(4 * taps, taps, taps), false);  // (what they are for any T of twice the taps and more)
}

// envelope of all frames over that of the frames there are, for the first `head` and the last `tail` rows of samples
std::vector<float> InverseStft::ends(int T, int head, int tail) const {
  const int Q = (int)(out_len(T) / hop);
  std::vector<float> f;
  f.reserve((size_t)(head + tail) * hop);
  for (int j = 0; j < head + tail; j++) {
    const int q = j < head ? j : Q - tail + (j - head);
    for (int o = 0; o < hop; o++) {
      double all = 0, there = 0;
      for (int m = 0; m < c_.taps; m++) {
        const int i = o + b_ + (m + m0_ - 1) * hop, t = q + a_ + 1 - m - m0_;
        if (i < 0 || i >= n_fft) continue;
        all += wsq_[i];
        if (t >= 0 && t < T) there += wsq_[i];
      }
      f.push_back((float)(all / there));
    }
  }
  return f;
}

DBuf InverseStft::run(const float* spec, int T) const {
  const int Q = (int)(out_len(T) / hop), R = c_.taps;
  DBuf y = floats(std::max<int64_t>(out_len(T), 1));
  if (Q <= 0) return y;
  kern::Conv1dStep s = c_.step(spec, 1, T);
  s.N = Q; s.y = y.as<float>(); s.rows = true;
  go(s);
  if (T >= 2 * R + 2 && Q >= 2 * R) {
    kern::mul_ends1d(y.as<float>(), out_len(T), R * hop, R * hop, ends_.as<float>(), st_main());
  } else {
    DBuf f = upload(ends(T, Q, 0), true);
    kern::mul_ends1d(y.as<float>(), out_len(T), Q * hop, 0, f.as<float>(), st_main());
  }
  return y;
}

// ---------------- Vocos ----------------

void VocosDecoder::load(const SafeTensors& st, const std::string& p, const std::string& h, const Cfg& c) {
  cfg_ = c;
  blocks_.clear();
  auto vec = [&](const std::string& n) { return upload(st.to_f32(n), false); };
  auto lin = [&](const std::string& n) {
    const auto& sh = st.info(n + ".weight").shape;
    return make_linear1d(st.to_f32(n + ".weight"), st.has(n + ".bias") ? st.to_f32(n + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1]);
  };
  std::vector<int64_t> sh;
  weight_normed(st, p + "embed", sh);
  C_ = (int)sh[0]; cin_ = (int)sh[1];
  if (C_ % 8) FAIL("%s: a width of %d", p.c_str(), C_);
  embed_ = load_conv1d(st, p + "embed", 1, c.causal);
  n1w_ = vec(p + "norm.weight"); n1b_ = vec(p + "norm.bias");
  n2w_ = vec(p + "final_layer_norm.weight"); n2b_ = vec(p + "final_layer_norm.bias");
  for (int i = 0; st.has(p + strf("convnext.%d.pwconv1.weight", i)); i++) {
    const std::string q = p + strf("convnext.%d.", i);
    Block B;
    int k = 0;
    B.dw = load_depthwise1d(st, q + "dwconv", C_, k);
    if (i && k != taps_) FAIL("%s: ConvNeXt blocks of several kernels", p.c_str());
    taps_ = k;
    B.dwb = vec(q + "dwconv.bias"); B.nw = vec(q + "norm.weight"); B.nb = vec(q + "norm.bias");
    B.l1 = lin(q + "pwconv1"); B.l2 = lin(q + "pwconv2");
    if (st.has(q + "gamma")) B.g = upload_padded(st.to_f32(q + "gamma"));
    blocks_.push_back(std::move(B));
  }
  // the head's rows [log magnitudes, phases] by turns, and rows of zeros up to the spectrum's K
  const std::vector<float> hw = st.to_f32(h + "out.weight"), hb = st.to_f32(h + "out.bias");
  const int n = c.n_fft ? c.n_fft : (int)st.info(h + "out.weight").shape[0] - 2, F = n / 2 + 1;
  if ((int)st.info(h + "out.weight").shape[0] != n + 2) FAIL("%s: a head of another width than n_fft %d", h.c_str(), n);
  istft_.build(n, c.hop ? c.hop : n / 4, st.has(h + "istft.window") ? st.to_f32(h + "istft.window") : hann_window(n), c.same, c.zero_ends);
  std::vector<float> w((size_t)istft_.K * C_, 0.f), b(istft_.K, 0.f);
  for (int f = 0; f < F; f++)
    for (int s = 0; s < 2; s++) {
      std::copy_n(&hw[(size_t)(s * F + f) * C_], C_, &w[(size_t)(2 * f + s) * C_]);
      b[2 * f + s] = hb[s * F + f];
    }
  head_ = make_linear1d(w, b, istft_.K, C_);
  bytes_ = embed_.bytes() + head_.bytes() + istft_.bytes();
  for (auto& B : blocks_) bytes_ += B.dw.size() + B.l1.bytes() + B.l2.bytes();
}

DBuf VocosDecoder::decode(const float* x, int T0, int64_t& n) const {
  hipStream_t st = st_main();
  const int T = cfg_.upsample > 1 ? cfg_.upsample * (T0 - 1) + 1 : T0, C = C_;
  DBuf in, h = floats((int64_t)T * C), y = floats((int64_t)T * C), dn = floats((int64_t)T * C), m = floats((int64_t)T * blocks_[0].l1.cout);
  if (T != T0 || cin_ != embed_.cin) {
    in = floats((int64_t)T * embed_.cin);
    if (cin_ != embed_.cin) HIP_CHECK(hipMemsetAsync(in.as<float>() + (size_t)T * cin_, 0, (size_t)T * (embed_.cin - cin_) * 4, st));
    kern::lerp1d(x, cin_, T0, cfg_.upsample, in.as<float>(), st);
    x = in.as<float>();
  }
  kern::Conv1dStep e = embed_.step(x, 1, T);
  e.y = y.as<float>();
  go(e);
  auto norm = [&](const DBuf& w, const DBuf& b) {
    kern::DwNorm1d d;
    d.x = y.as<float>(); d.T = T; d.C = C; d.w = nullptr; d.taps = 1; d.pad = 0; d.nw = w.as<float>(); d.nb = b.as<float>(); d.eps = cfg_.eps;
    d.y = h.as<float>();
    kern::dw_norm1d(d, st);
    std::swap(y, h);
  };
  norm(n1w_, n1b_);
  for (const Block& B : blocks_) {
    kern::ConvNeXt1d k;
    k.dw.x = y.as<float>(); k.dw.T = T; k.dw.C = C; k.dw.w = B.dw.as<float>(); k.dw.b = B.dwb.as<float>(); k.dw.taps = taps_;
    k.dw.pad = cfg_.causal ? taps_ - 1 : taps_ / 2; k.dw.nw = B.nw.as<float>(); k.dw.nb = B.nb.as<float>(); k.dw.eps = cfg_.eps;
    set_linears(k, B.l1, B.l2);
    k.gamma = B.g ? B.g.as<float>() : nullptr; k.y = h.as<float>(); k.h = dn.as<float>(); k.m = m.as<float>();
    plan(T, k.I, C, 1, k.nt1, k.nw1);
    plan(T, C, k.I, 1, k.nt2, k.nw2);
    kern::convnext1d(k, st);
    std::swap(y, h);
  }
  norm(n2w_, n2b_);
  DBuf s = floats((int64_t)T * istft_.K);
  kern::Conv1dStep o = head_.step(y.as<float>(), 1, T);
  o.act = kern::Act1d::Polar; o.cap = cfg_.cap; o.sy = s.as<float>();
  go(o);
  n = istft_.out_len(T);
  return istft_.run(s.as<float>(), T);
}

}  // namespace korat
