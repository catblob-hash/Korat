#include "models/voxcpm_vae.h"
#include <algorithm>
#include <cmath>
#include "core/common.h"
#include "runtime/ops.h"

namespace korat {

namespace {
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
// [C][kChan]: weights [C][taps] (empty: 1), scale (empty: 1), shift (empty: 0), alpha (empty: no Snake)
DBuf chan(int C, int taps, const std::vector<float>& w, const std::vector<float>& s, const std::vector<float>& t, const std::vector<float>& alpha) {
  if (taps > 8 || (!w.empty() && w.size() != (size_t)C * taps) || (!s.empty() && (int)s.size() != C) || (!t.empty() && (int)t.size() != C) || (!alpha.empty() && (int)alpha.size() != C))
    FAIL("a channel step of %d channels with %zu weights, %zu shifts", C, w.size(), t.size());
  std::vector<float> k((size_t)C * kern::kChan, 0.f);
  for (int c = 0; c < C; c++) {
    float* o = &k[(size_t)c * kern::kChan];
    for (int j = 0; j < taps; j++) o[j] = w.empty() ? 1.f : w[(size_t)c * taps + j];
    o[8] = s.empty() ? 1.f : s[c];
    o[9] = t.empty() ? 0.f : t[c];
    if (!alpha.empty()) o[10] = alpha[c], o[11] = 1.f / (alpha[c] + 1e-9f);
  }
  return upload(k, false);
}
void go(const float* x, float* y, const DBuf& k, int taps, int dil, int B, int C, int L, int N, int in_off) {
  kern::ChanStep s;
  s.x = x; s.y = y; s.k = k.as<float>(); s.C = C; s.L = L; s.N = N; s.in_off = in_off; s.dil = dil; s.taps = taps; s.B = B;
  kern::chan_step(s, st_main());
}
constexpr int kDil[3] = {1, 3, 9};
std::vector<int> whole(const SafeTensors& st, const std::string& name) {
  const TInfo& t = st.info(name);
  std::vector<int> v;
  for (int64_t i = 0; i < t.numel(); i++) {
    if (t.dt == DT::F32 || t.dt == DT::F16) v.push_back((int)st.to_f32(name)[i]);  // (GGUF files)
    else if (t.dt == DT::I32) v.push_back(((const int32_t*)st.data(t))[i]);
    else if (t.dt == DT::I64) v.push_back((int)((const int64_t*)st.data(t))[i]);
    else FAIL("%s: %s holds no whole numbers", st.path().c_str(), name.c_str());
  }
  return v;
}
}  // namespace

// (V2 is told by the rates its decoder can be asked for; the first one has none)
bool VoxVae::is_vae(const SafeTensors& st) {
  return st.has("decoder.model.2.block.0.alpha") && st.has("decoder.model.2.block.2.block.0.alpha") && (st.has("encoder.fc_mu.weight_v") || st.has("encoder.fc_mu.weight") || st.has("encoder.fc_mu.parametrizations.weight.original1"));
}

VoxVae::Unit VoxVae::unit(const SafeTensors& st, const std::string& p, int dil, int C, size_t& bytes) const {
  Unit u;
  std::vector<int64_t> sh;
  const std::vector<float> w = weight_normed(st, p + "block.1", sh);
  if (sh.size() != 3 || sh[0] != C || sh[1] != 1 || sh[2] != 7) FAIL("%s: %s is no depthwise convolution of 7 taps over %d channels", st.path().c_str(), p.c_str(), C);
  u.act1 = load_snake(st, p + "block.0.alpha");
  u.c7.taps = 7; u.c7.dil = dil;
  u.c7.k = chan(C, 7, w, {}, st.to_f32(p + "block.1.bias"), st.to_f32(p + "block.2.alpha"));
  u.c1 = load_conv1d(st, p + "block.3");
  if (u.c1.cin != C || u.c1.cout != C || u.c1.taps != 1) FAIL("%s: unexpected residual unit %s", st.path().c_str(), p.c_str());
  bytes += u.act1.size() + u.c7.k.size() + u.c1.bytes();
  return u;
}

void VoxVae::load(const std::string& path, bool encoder, bool decoder) {
  const SafeTensors st(path);
  if (!is_vae(st)) FAIL("%s is not VoxCPM's audio VAE", path.c_str());
  const bool two = st.has("decoder.sr_cond_model.2.scale_embed.weight") || st.has("decoder.sr_cond_model.2.scale");
  auto taps = [&](const std::string& p) {
    std::vector<int64_t> sh;
    for (const char* k : {".weight_v", ".weight", ".parametrizations.weight.original1"})
      if (st.has(p + k)) return (int)st.info(p + k).shape[2];
    FAIL("%s: no %s", path.c_str(), p.c_str());
  };
  chunk_ = 1;
  for (int n = 1; st.has(strf("encoder.block.%d.block.3.alpha", n)); n++) chunk_ *= taps(strf("encoder.block.%d.block.4", n)) / 2;
  if (encoder && !has_encoder()) {
    Encoder E;
    E.in = load_conv1d(st, "encoder.block.0", 1, true);
    int C = E.in.cout, n = 1;
    for (;; n++) {
      const std::string b = strf("encoder.block.%d.", n);
      if (!st.has(b + "block.3.alpha")) break;
      Encoder::Block B;
      for (int u = 0; u < 3; u++) B.units.push_back(unit(st, b + strf("block.%d.", u), kDil[u], C, E.bytes));
      B.act = load_snake(st, b + "block.3.alpha");
      std::vector<int64_t> sh;
      weight_normed(st, b + "block.4", sh);
      const int s = (int)sh[2] / 2;
      B.down = load_sconv1d(st, b + "block.4", s, two ? s : s + s % 2, 0);  // (an odd stride's window lies a sample earlier in the first one)
      if (B.down.cin != C) FAIL("%s: %s reads %d channels, not %d", path.c_str(), b.c_str(), B.down.cin, C);
      C = B.down.cout;
      E.bytes += B.act.size() + B.down.bytes();
      E.blocks.push_back(std::move(B));
    }
    if (E.blocks.empty()) FAIL("%s: an encoder without blocks", path.c_str());
    E.mu = load_conv1d(st, "encoder.fc_mu", 1, true);
    E.bytes += E.in.bytes() + E.mu.bytes();
    zc_ = E.mu.cout;
    enc_ = std::move(E);
  }
  if (decoder && !has_decoder()) {
    Decoder D;
    std::vector<int64_t> sh;
    const std::vector<float> w = weight_normed(st, "decoder.model.0", sh);
    if (sh.size() != 3 || sh[1] != 1 || sh[2] != 7) FAIL("%s: the decoder begins with no depthwise convolution of 7 taps", path.c_str());
    zc_ = (int)sh[0];
    D.in.taps = 7;
    D.in.k = chan(zc_, 7, w, {}, st.to_f32("decoder.model.0.bias"), {});
    D.in1 = load_conv1d(st, "decoder.model.1");
    // the bin of the rate it is asked for, as torch.bucketize puts it
    int bin = 0;
    if (!two)
      bin = -1;
    else if (st.has("decoder.sr_bin_boundaries"))
      for (int v : whole(st, "decoder.sr_bin_boundaries")) bin += v < kOut;
    else
      bin = 3;
    int C = D.in1.cout, n = 2;
    hop_ = 1;
    for (;; n++) {
      const std::string b = strf("decoder.model.%d.", n), q = strf("decoder.sr_cond_model.%d.", n);
      if (!st.has(b + "block.0.alpha")) break;
      Decoder::Block B;
      auto row = [&](const std::string& name) {  // (llama.cpp's file has the row of 48 kHz alone)
        if (bin < 0) return std::vector<float>();
        if (!st.has(name)) return st.to_f32(name.substr(0, name.find("_embed")));
        const std::vector<float> e = st.to_f32(name);
        if (e.size() < (size_t)(bin + 1) * C) FAIL("%s: %s has %zu values", path.c_str(), name.c_str(), e.size());
        return std::vector<float>(e.begin() + (size_t)bin * C, e.begin() + (size_t)(bin + 1) * C);
      };
      B.cond.k = chan(C, 1, {}, row(q + "scale_embed.weight"), row(q + "bias_embed.weight"), st.to_f32(b + "block.0.alpha"));
      weight_normed(st, b + "block.1", sh);
      const int s = (int)sh[2] / 2;
      B.up = load_tconv1d(st, b + "block.1", s, 0, 0, true);
      if (B.up.cin != C) FAIL("%s: %s reads %d channels, not %d", path.c_str(), b.c_str(), B.up.cin, C);
      C = B.up.cout;
      for (int u = 0; u < 3; u++) B.units.push_back(unit(st, b + strf("block.%d.", u + 2), kDil[u], C, D.bytes));
      hop_ *= s;
      D.bytes += B.cond.k.size() + B.up.bytes();
      D.blocks.push_back(std::move(B));
    }
    if (D.blocks.empty()) FAIL("%s: a decoder without blocks", path.c_str());
    D.act_out = load_snake(st, strf("decoder.model.%d.alpha", n));
    D.out = load_conv1d(st, strf("decoder.model.%d", n + 1), 1, true);
    if (D.out.cout != 1) FAIL("%s: a decoder of %d channels of sound", path.c_str(), D.out.cout);
    D.bytes += D.in.k.size() + D.in1.bytes() + D.act_out.size() + D.out.bytes();
    dec_ = std::move(D);
  }
  sync();
}

// y and its Snake sy, both [B][C][N] -> behind the units; the unit's 1 x 1 takes the next Snake along
void VoxVae::units(const std::vector<Unit>& us, DBuf& y, DBuf& sy, int B, int C, int N, const DBuf* act) const {
  const int64_t n = (int64_t)B * C * N;
  DBuf y2 = floats(n), sy2 = floats(n), h = floats(n);
  for (size_t u = 0; u < us.size(); u++) {
    const Unit& U = us[u];
    const bool last = u + 1 == us.size();
    go(sy.as<float>(), h.as<float>(), U.c7.k, 7, U.c7.dil, B, C, N, N, -6 * U.c7.dil);
    kern::Conv1dStep s = U.c1.step(h.as<float>(), B, N);
    s.resid = y.as<float>();
    const DBuf* a = last ? act : &us[u + 1].act1;
    if (!last || !act) s.y = y2.as<float>();
    if (a) s.ab = a->as<float>(), s.sy = sy2.as<float>();
    run_conv1d(s);
    std::swap(y, y2);
    std::swap(sy, sy2);
  }
}

// ---------------- decoder ----------------
std::vector<Span1d> VoxVae::spans(int64_t L, int64_t n0, int64_t n1, Span1d& in) const {
  const size_t nb = dec_.blocks.size();
  std::vector<int64_t> len(nb + 1);
  len[0] = L;
  for (size_t i = 0; i < nb; i++) len[i + 1] = len[i] * dec_.blocks[i].up.up;
  if (n0 < 0 || n1 <= n0 || n1 > len[nb]) FAIL("samples %lld to %lld of a sound of %lld", (long long)n0, (long long)n1, (long long)len[nb]);
  // made[0]: what the first block reads; made[i + 1]: what block i makes, with the values its units need to the left
  std::vector<Span1d> made(nb + 1);
  Span1d want = reads(dec_.out, {n0, n1}, len[nb]);
  for (size_t i = nb; i-- > 0;) {
    made[i + 1] = aligned({std::max<int64_t>(0, want.a - 6 * (kDil[0] + kDil[1] + kDil[2])), want.b}, len[i + 1]);
    want = reads(dec_.blocks[i].up, made[i + 1], len[i]);
  }
  made[0] = want = aligned(want, L);
  in = {std::max<int64_t>(0, want.a - 6), want.b};
  return made;
}

DBuf VoxVae::decode_range(const float* z, int B, Span1d have, int64_t L, int64_t n0, int64_t n1) const {
  Span1d in;
  const std::vector<Span1d> made = spans(L, n0, n1, in);
  auto cut = [&](const Conv1dLayer& c, const float* x, Span1d from, Span1d to) {
    kern::Conv1dStep s = piece(c, x, from, to);
    s.B = B;
    return s;
  };
  int64_t N = made[0].n();
  DBuf y;
  {
    DBuf h = floats((int64_t)B * zc_ * N);
    go(z, h.as<float>(), dec_.in.k, 7, 1, B, zc_, (int)have.n(), (int)N, (int)(made[0].a - have.a) - 6);
    y = floats((int64_t)B * dec_.in1.cout * N);
    kern::Conv1dStep s = cut(dec_.in1, h.as<float>(), made[0], made[0]);
    s.y = y.as<float>();
    run_conv1d(s);
    if (tap) tap("d0", download<float>(y.get(), y.size() / 4).data(), dec_.in1.cout, (int)N);
  }
  DBuf sy;
  for (size_t i = 0; i < dec_.blocks.size(); i++) {
    const Decoder::Block& K = dec_.blocks[i];
    const bool last = i + 1 == dec_.blocks.size();
    DBuf h = floats((int64_t)B * K.up.cin * N);
    go(y.as<float>(), h.as<float>(), K.cond.k, 1, 1, B, K.up.cin, (int)N, (int)N, 0);
    N = made[i + 1].n();
    const int C = K.up.cout;
    y = floats((int64_t)B * C * N);
    sy = floats((int64_t)B * C * N);
    kern::Conv1dStep s = cut(K.up, h.as<float>(), made[i], made[i + 1]);
    s.y = y.as<float>(); s.sy = sy.as<float>(); s.ab = K.units[0].act1.as<float>();
    run_conv1d(s);
    h = DBuf();
    units(K.units, y, sy, B, C, (int)N, last ? &dec_.act_out : nullptr);
    if (tap && !last) tap(strf("d%zu", i + 1).c_str(), download<float>(y.get(), (size_t)B * C * N).data(), C, (int)N);
  }
  DBuf o = floats((int64_t)B * (n1 - n0));
  kern::Conv1dStep s = cut(dec_.out, sy.as<float>(), made.back(), {n0, n1});
  s.act = kern::Act1d::Tanh; s.sy = o.as<float>();
  run_conv1d(s);
  return o;
}

std::vector<std::vector<float>> VoxVae::decode(const std::vector<const float*>& z, int f0, int f1) const {
  const int B = (int)z.size();
  Span1d in;
  spans(f1, (int64_t)f0 * hop_, (int64_t)f1 * hop_, in);
  const int T = (int)in.n();
  std::vector<float> p((size_t)B * zc_ * T);  // planes
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++)
      for (int c = 0; c < zc_; c++) p[((size_t)b * zc_ + c) * T + t] = z[b][(size_t)(in.a + t) * zc_ + c];
  const DBuf d = upload(p);
  const DBuf o = decode_range(d.as<float>(), B, in, f1, (int64_t)f0 * hop_, (int64_t)f1 * hop_);
  const size_t n = (size_t)(f1 - f0) * hop_;
  const std::vector<float> all = download<float>(o.get(), B * n);
  std::vector<std::vector<float>> r;
  for (int b = 0; b < B; b++) r.emplace_back(all.begin() + b * n, all.begin() + (b + 1) * n);
  return r;
}

std::vector<float> VoxVae::decode(const std::vector<float>& z) const {
  const int T = (int)(z.size() / zc_);
  constexpr int kPiece = 250;
  std::vector<float> x;
  for (int f = 0; f < T; f += kPiece) {
    const std::vector<std::vector<float>> p = decode({z.data()}, f, std::min(T, f + kPiece));
    x.insert(x.end(), p[0].begin(), p[0].end());
  }
  return x;
}

// ---------------- encoder ----------------
std::vector<float> VoxVae::encode(const std::vector<float>& x) const {
  if (!has_encoder()) FAIL("the audio VAE has no encoder loaded");
  const int64_t T = ((int64_t)x.size() + chunk_ - 1) / chunk_, total = T * chunk_;
  const size_t nb = enc_.blocks.size();
  std::vector<int64_t> len(nb + 1);
  len[0] = total;
  for (size_t i = 0; i < nb; i++) len[i + 1] = len[i] / enc_.blocks[i].down.stride;
  std::vector<float> rows((size_t)T * zc_);
  constexpr int kPiece = 250;  // (10 s: its first planes are 128 channels at the full rate, 82 MB each)
  for (int64_t t0 = 0; t0 < T; t0 += kPiece) {
    const int64_t t1 = std::min<int64_t>(T, t0 + kPiece);
    std::vector<Span1d> made(nb + 1);  // made[i]: what block i reads, its units' values to the left with them
    made[nb] = reads(enc_.mu, {t0, t1}, len[nb]);
    for (size_t i = nb; i-- > 0;) {
      const Span1d w = reads(enc_.blocks[i].down, made[i + 1], len[i]);
      made[i] = {std::max<int64_t>(0, w.a - 6 * (kDil[0] + kDil[1] + kDil[2])), w.b};
    }
    const Span1d in = reads(enc_.in, made[0], total);
    std::vector<float> p((size_t)enc_.in.cin * in.n(), 0.f);  // (zeros in the channels the sound has not, and behind its end)
    for (int64_t t = in.a; t < std::min<int64_t>(in.b, (int64_t)x.size()); t++) p[(size_t)(t - in.a)] = x[(size_t)t];
    const DBuf d = upload(p);
    int64_t N = made[0].n();
    DBuf y = floats(enc_.in.cout * N), sy = floats(enc_.in.cout * N);
    kern::Conv1dStep s = piece(enc_.in, d.as<float>(), in, made[0]);
    s.y = y.as<float>(); s.sy = sy.as<float>(); s.ab = enc_.blocks[0].units[0].act1.as<float>();
    run_conv1d(s);
    for (size_t i = 0; i < nb; i++) {
      const Encoder::Block& K = enc_.blocks[i];
      units(K.units, y, sy, 1, K.down.cin, (int)N, &K.act);
      N = made[i + 1].n();
      DBuf v = floats(K.down.cout * N), sv;
      s = piece(K.down, sy.as<float>(), made[i], made[i + 1]);
      s.y = v.as<float>();
      if (i + 1 < nb) sv = floats(K.down.cout * N), s.sy = sv.as<float>(), s.ab = enc_.blocks[i + 1].units[0].act1.as<float>();
      run_conv1d(s);
      if (tap) tap(strf("e%zu", i).c_str(), download<float>(v.get(), v.size() / 4).data(), K.down.cout, (int)N);
      y = std::move(v);
      sy = std::move(sv);
    }
    DBuf o = floats(zc_ * (t1 - t0));
    s = piece(enc_.mu, y.as<float>(), made[nb], {t0, t1});
    s.y = o.as<float>(); s.rows = true;
    run_conv1d(s);
    const std::vector<float> r = download<float>(o.get(), (size_t)zc_ * (t1 - t0));
    std::copy(r.begin(), r.end(), rows.begin() + (size_t)t0 * zc_);
  }
  return rows;
}

}  // namespace korat
