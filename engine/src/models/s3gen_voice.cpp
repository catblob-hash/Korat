// What S3Gen and T3 are given of a recording: the S3 tokenizer, CAMPPlus, the voice encoder. See s3gen.h.
#include <cmath>
#include "models/chatter_files.h"
#include "models/s3_sound.h"
#include "models/s3gen_parts.h"
#include "models/speech_mel.h"
#include "runtime/sched/recur.h"

namespace korat {
using namespace s3;

// ---------------- the S3 tokenizer, version 2 at 25 Hz ----------------
void S3Tokenizer::load(const SafeTensors& st, const std::string& p) {
  *this = S3Tokenizer();
  auto keep = [&](auto x) { bytes_ += x.bytes(); return x; };
  const std::string e = p + "encoder.";
  c1_ = keep(load_sconv1d(st, e + "conv1", 2, 1)); c2_ = keep(load_sconv1d(st, e + "conv2", 2, 1));
  M_ = c1_.cin; D_ = c1_.cout; H_ = D_ / 64;
  for (int i = 0; st.has(e + strf("blocks.%d.attn_ln.weight", i)); i++) {
    const std::string b = e + strf("blocks.%d.", i);
    Block k;
    k.n1 = keep(norm(st, b + "attn_ln", 1e-5f)); k.n2 = keep(norm(st, b + "mlp_ln", 1e-5f));
    k.qkv = keep(linears(st, {b + "attn.query", b + "attn.key", b + "attn.value"})); k.out = keep(linear(st, b + "attn.out"));
    k.f1 = keep(linear(st, b + "mlp.0")); k.f2 = keep(linear(st, b + "mlp.2"));
    k.mem = load_depthwise1d(st, b + "attn.fsmn_block", D_, taps_);
    bytes_ += k.mem.size();
    blocks_.push_back(std::move(k));
  }
  down_ = keep(linear(st, p + "quantizer._codebook.project_down"));
  if (blocks_.empty() || down_.cout != 8 || D_ % 64) FAIL("%s: not the S3 tokenizer of version 2", st.path().c_str());
}

std::vector<int> S3Tokenizer::piece(const float* mel, int F) const {
  hipStream_t st = st_main();
  std::vector<float> m((size_t)M_ * F);
  for (int t = 0; t < F; t++) for (int c = 0; c < M_; c++) m[(size_t)c * F + t] = mel[(size_t)t * M_ + c];
  DBuf in = upload(m);
  const int T1 = c1_.out_len(F), T = c2_.out_len(T1);
  const int64_t n = (int64_t)D_ * T;
  DBuf a = floats((int64_t)D_ * T1), x = floats(n), h = floats(n), y = floats(n), qkv = floats(3 * n + 16), f = floats((int64_t)blocks_[0].f1.cout * T);
  HIP_CHECK(hipMemsetAsync(qkv.as<float>() + 3 * n, 0, 64, st));  // (read, times 0)
  s3::run(c1_, in.as<float>(), 1, F, a.as<float>(), kern::Act1d::Gelu);
  s3::run(c2_, a.as<float>(), 1, T1, x.as<float>(), kern::Act1d::Gelu);
  std::vector<float> cs((size_t)64 * T);
  for (int i = 0; i < 32; i++)
    for (int t = 0; t < T; t++) {
      const double v = t / std::pow(10000.0, 2.0 * i / 64);
      cs[(size_t)i * T + t] = (float)std::cos(v); cs[(size_t)(32 + i) * T + t] = (float)std::sin(v);
    }
  const DBuf turns = upload(cs);
  for (const Block& b : blocks_) {
    layer_norm(b.n1, x.as<float>(), 1, T, h.as<float>());
    s3::run(b.qkv, h.as<float>(), 1, T, qkv.as<float>());
    kern::rope1d(qkv.as<float>(), 2 * H_, 64, T, turns.as<float>(), st);
    kern::HeadAttn1d q;
    q.qkv = qkv.as<float>(); q.o = h.as<float>(); q.H = H_; q.T = q.n = T;
    kern::head_attn1d(q, st);
    // the memory: the values and what a convolution of 31 taps makes of each channel of them
    const float* v = qkv.as<float>() + 2 * n;
    kern::DwNorm1d d;
    d.x = v; d.T = T; d.C = D_; d.w = b.mem.as<float>(); d.taps = taps_; d.pad = (taps_ - 1) / 2; d.norm = false; d.y = y.as<float>();
    kern::dw_norm1d(d, st);
    kern::sum3_leaky1d(x.as<float>(), v, y.as<float>(), 1.f, x.as<float>(), n, st);
    s3::run(b.out, h.as<float>(), 1, T, y.as<float>(), x.as<float>());
    layer_norm(b.n2, y.as<float>(), 1, T, h.as<float>());
    s3::run(b.f1, h.as<float>(), 1, T, f.as<float>(), kern::Act1d::Gelu);
    s3::run(b.f2, f.as<float>(), 1, T, x.as<float>(), y.as<float>());
  }
  if (tap) tap("tok_h", x.as<float>(), D_, T, T);
  DBuf z = floats(8 * T);
  s3::run(down_, x.as<float>(), 1, T, z.as<float>());
  const std::vector<float> v = download<float>(z.as<float>(), (size_t)8 * T);
  std::vector<int> code(T, 0);
  for (int t = 0; t < T; t++)
    for (int i = 7; i >= 0; i--) code[t] = code[t] * 3 + (int)std::nearbyint(std::tanh((double)v[(size_t)i * T + t]) * 0.9990000128746033) + 1;
  return code;
}

std::vector<int> S3Tokenizer::tokens(const std::vector<float>& wav, int most) const {
  if (!loaded()) FAIL("the S3 tokenizer is not loaded");
  std::vector<float> mel = mel_rows(wav.data(), wav.size(), MelSpec::whisper(M_));
  int F = (int)(mel.size() / M_);
  if (tap && F) {
    std::vector<float> m((size_t)M_ * F);
    for (int t = 0; t < F; t++) for (int c = 0; c < M_; c++) m[(size_t)c * F + t] = mel[(size_t)t * M_ + c];
    DBuf d = upload(m);
    tap("tok_mel", d.as<float>(), M_, F, F);
  }
  if (most > 0) F = std::min(F, 4 * most);
  if (F < 1) return {};
  if (F <= 3000) return piece(mel.data(), F);
  std::vector<int> out;
  for (int a = 0; a < F; a += 2600) {  // 30 s every 26: of what two pieces share each gives a half
    const std::vector<int> t = piece(mel.data() + (size_t)a * M_, std::min(3000, F - a));
    const int from = a ? 50 : 0, to = a + 2600 < F ? (int)t.size() - 50 : (int)t.size();
    for (int i = from; i < to; i++) out.push_back(t[i]);
  }
  return out;
}

// ---------------- CAMPPlus ----------------
// The 2-D part as 1-D convolutions over time: planes [frequency + 2][32][T], zeros at both ends, so that what a frequency reads of its neighbours lies side by side
struct CamPlus::Loader {
  const SafeTensors& st;
  CamPlus& c;
  // a batch norm as factor and constant
  void bn(const std::string& n, std::vector<float>& f, std::vector<float>& b) const {
    const std::vector<float> m = st.to_f32(n + ".running_mean"), v = st.to_f32(n + ".running_var");
    const bool own = st.has(n + ".weight");
    const std::vector<float> w = own ? st.to_f32(n + ".weight") : std::vector<float>(m.size(), 1.f), a = own ? st.to_f32(n + ".bias") : std::vector<float>(m.size(), 0.f);
    f.resize(m.size()); b.resize(m.size());
    for (size_t i = 0; i < m.size(); i++) {
      const double s = w[i] / std::sqrt((double)v[i] + 1e-5);
      f[i] = (float)s; b[i] = (float)(a[i] - m[i] * s);
    }
  }
  Conv1dLayer keep(Conv1dLayer l) const { c.bytes_ += l.bytes(); return l; }
  // a convolution without a bias and the norm behind it, w [o][i][k]
  Conv1dLayer with(std::vector<float> w, int o, int i, int k, const std::string& norm, int stride = 1) const {
    std::vector<float> f, b;
    bn(norm, f, b);
    if ((int)f.size() != o) FAIL("%s: a norm of %zu channels behind %d", norm.c_str(), f.size(), o);
    for (size_t j = 0; j < w.size(); j++) w[j] *= f[j / ((size_t)i * k)];
    return make_conv1d(w, b, o, i, k, stride);
  }
  Conv1dLayer conv1(const std::string& n, const std::string& norm, int stride, int dil) const {
    const auto& sh = st.info(n + ".weight").shape;
    const int k = (int)sh[2];
    Conv1dLayer l = with(st.to_f32(n + ".weight"), (int)sh[0], (int)sh[1], k, norm, stride);
    l.dil = dil; l.in_off = -dil * (k - 1) / 2; l.pads = stride == 1 ? -1 : dil * (k - 1);
    return keep(std::move(l));
  }
  // [o][i][kf][kt] -> a 1-D one of i kf channels
  Conv1dLayer conv2(const std::string& n, const std::string& norm) const {
    const auto& sh = st.info(n + ".weight").shape;
    const int o = (int)sh[0], i = (int)sh[1], kf = (int)sh[2], kt = (int)sh[3];
    const std::vector<float> w = st.to_f32(n + ".weight");
    std::vector<float> t(w.size());
    for (int a = 0; a < o; a++) for (int b = 0; b < i; b++) for (int f = 0; f < kf; f++) for (int k = 0; k < kt; k++) t[(((size_t)a * kf + f) * i + b) * kt + k] = w[(((size_t)a * i + b) * kf + f) * kt + k];
    Conv1dLayer l = with(std::move(t), o, i * kf, kt, norm);
    l.in_off = -(kt - 1) / 2;
    return keep(std::move(l));
  }
  Pre pre(const std::string& n) const {
    Pre p;
    std::vector<float> f, b;
    bn(n, f, b);
    p.C = (int)f.size();
    p.w = vec(f); p.b = vec(b);
    c.bytes_ += p.w.size() + p.b.size();
    return p;
  }
};

void CamPlus::load(const SafeTensors& st, const std::string& p) {
  *this = CamPlus();
  const Loader l{st, *this};
  const std::string h = p + "head.", x = p + "xvector.";
  first_ = l.conv2(h + "conv1", h + "bn1"); last_ = l.conv2(h + "conv2", h + "bn2");
  W_ = first_.cout;
  for (int i = 1; i <= 2; i++)
    for (int j = 0; st.has(h + strf("layer%d.%d.conv1.weight", i, j)); j++) {
      const std::string b = h + strf("layer%d.%d.", i, j);
      Two t;
      t.stride = j ? 1 : 2;
      t.c1 = l.conv2(b + "conv1", b + "bn1"); t.c2 = l.conv2(b + "conv2", b + "bn2");
      if (st.has(b + "shortcut.0.weight")) t.sc = l.conv2(b + "shortcut.0", b + "shortcut.1");
      two_.push_back(std::move(t));
    }
  {  // its input channel is 10 c + f there, W f + c here
    const std::string n = x + "tdnn.linear";
    const auto& sh = st.info(n + ".weight").shape;
    const int o = (int)sh[0], i = (int)sh[1], k = (int)sh[2], F = i / W_;
    const std::vector<float> w = st.to_f32(n + ".weight");
    std::vector<float> t(w.size());
    for (int a = 0; a < o; a++) for (int c = 0; c < W_; c++) for (int f = 0; f < F; f++) std::copy_n(&w[((size_t)a * i + c * F + f) * k], k, &t[((size_t)a * i + f * W_ + c) * k]);
    tdnn_ = l.with(std::move(t), o, i, k, x + "tdnn.nonlinear.batchnorm", 2);
    tdnn_.in_off = -(k - 1) / 2; tdnn_.pads = k - 1;
    tdnn_ = l.keep(std::move(tdnn_));
  }
  for (int g = 1; st.has(x + strf("transit%d.linear.weight", g)); g++) {
    Group G;
    for (int i = 1; st.has(x + strf("block%d.tdnnd%d.linear1.weight", g, i)); i++) {
      const std::string b = x + strf("block%d.tdnnd%d.", g, i), c = b + "cam_layer.";
      Dense d;
      d.n = l.pre(b + "nonlinear1.batchnorm");
      d.in = l.conv1(b + "linear1", b + "nonlinear2.batchnorm", 1, 1);
      d.local = l.keep(load_conv1d(st, c + "linear_local", g == 1 ? 1 : 2));
      d.c1 = l.keep(load_conv1d(st, c + "linear1")); d.c2 = l.keep(load_conv1d(st, c + "linear2"));
      G.l.push_back(std::move(d));
    }
    G.n = l.pre(x + strf("transit%d.nonlinear.batchnorm", g));
    G.out = l.keep(load_conv1d(st, x + strf("transit%d.linear", g)));
    blocks_.push_back(std::move(G));
  }
  out_ = l.pre(x + "out_nonlinear.batchnorm");
  dw_ = st.to_f32(x + "dense.linear.weight");
  l.bn(x + "dense.nonlinear.batchnorm", ds_, dm_);
  if (blocks_.empty()) FAIL("%s: no CAMPPlus", st.path().c_str());
}

std::vector<float> CamPlus::embed(const std::vector<float>& wav) const {
  if (!loaded()) FAIL("CAMPPlus is not loaded");
  hipStream_t st = st_main();
  constexpr kern::Act1d Relu = kern::Act1d::Leaky;  // of slope 0
  int T = 0;
  std::vector<float> bank = kaldi_bank(wav, T);
  if (tap) { DBuf d = upload(bank); tap("fbank", d.as<float>(), 80, T, T); }
  // ---- over (frequency, time) ----
  int F = 80;
  std::vector<float> pad((size_t)(F + 10) * T, 0.f);
  std::copy(bank.begin(), bank.end(), pad.begin() + T);
  DBuf x = upload(pad);
  const int64_t w = (int64_t)W_ * T;
  auto planes = [&](int f) {
    DBuf b = floats((f + 2) * w);
    HIP_CHECK(hipMemsetAsync(b.get(), 0, (size_t)w * 4, st));
    HIP_CHECK(hipMemsetAsync(b.as<float>() + (f + 1) * w, 0, (size_t)w * 4, st));
    return b;
  };
  {
    DBuf y = planes(F);
    for (int f = 0; f < F; f++) s3::run(first_, x.as<float>() + (int64_t)f * T, 1, T, y.as<float>() + (f + 1) * w, Relu);
    x = std::move(y);
  }
  for (const Two& t : two_) {
    const int G = (F + t.stride - 1) / t.stride;
    DBuf h = planes(G), y = planes(G), s = floats(w);
    for (int f = 0; f < G; f++) s3::run(t.c1, x.as<float>() + (int64_t)f * t.stride * w, 1, T, h.as<float>() + (f + 1) * w, Relu);
    for (int f = 0; f < G; f++) {
      const float* r = x.as<float>() + ((int64_t)f * t.stride + 1) * w;
      if (t.sc.cout) { s3::run(t.sc, r, 1, T, s.as<float>()); r = s.as<float>(); }
      s3::run(t.c2, h.as<float>() + f * w, 1, T, y.as<float>() + (f + 1) * w, Relu, 0.f, r);
    }
    x = std::move(y);
    F = G;
  }
  {
    const int G = (F + 1) / 2;
    DBuf y = floats(G * w);
    for (int f = 0; f < G; f++) s3::run(last_, x.as<float>() + 2ll * f * w, 1, T, y.as<float>() + f * w, Relu);
    x = std::move(y);
    F = G;
  }
  if (tap) {  // (channel by channel there)
    const std::vector<float> v = download<float>(x.as<float>(), (size_t)(F * w));
    std::vector<float> u(v.size());
    for (int f = 0; f < F; f++) for (int c = 0; c < W_; c++) std::copy_n(&v[(size_t)(f * W_ + c) * T], T, &u[(size_t)(c * F + f) * T]);
    DBuf d = upload(u);
    tap("xv_head", d.as<float>(), F * W_, T, T);
  }
  // ---- over time ----
  if (tdnn_.cin != F * W_) FAIL("CAMPPlus: %d channels for %d", F * W_, tdnn_.cin);
  const int L = tdnn_.out_len(T), S = (L + 99) / 100;
  int C = tdnn_.cout;
  auto normed = [&](const Pre& p, const float* from, float* to) {  // relu(norm(x))
    kern::DwNorm1d d;
    d.x = from; d.T = L; d.C = p.C; d.w = p.w.as<float>(); d.b = p.b.as<float>(); d.taps = 1; d.pad = 0; d.norm = false; d.y = to;
    kern::dw_norm1d(d, st);
    kern::point1d(kern::Point1d::Leaky, 0.f, to, to, (int64_t)p.C * L, st);
  };
  DBuf y;
  bool first = true;
  for (const Group& g : blocks_) {
    const int G = g.l[0].local.cout, B = g.l[0].in.cout, most = C + G * (int)g.l.size();
    DBuf all = floats((int64_t)most * L), h = floats((int64_t)most * L), b = floats((int64_t)B * L), v = floats((int64_t)G * L), c = floats((int64_t)B * S), d = floats((int64_t)B * S), m = floats((int64_t)G * S);
    // (what goes into a group is made where the group's own channels follow it)
    if (first) s3::run(tdnn_, x.as<float>(), 1, T, all.as<float>(), Relu);
    else s3::copy(all.as<float>(), y.as<float>(), (int64_t)C * L);
    first = false;
    for (const Dense& k : g.l) {
      if (k.n.C != C) FAIL("CAMPPlus: a layer of %d channels gets %d", k.n.C, C);
      normed(k.n, all.as<float>(), h.as<float>());
      s3::run(k.in, h.as<float>(), 1, L, b.as<float>(), Relu);
      s3::run(k.local, b.as<float>(), 1, L, v.as<float>());
      kern::cam_context1d(b.as<float>(), B, L, 100, c.as<float>(), st);
      s3::run(k.c1, c.as<float>(), 1, S, d.as<float>(), Relu);
      s3::run(k.c2, d.as<float>(), 1, S, m.as<float>());
      kern::cam_gate1d(v.as<float>(), m.as<float>(), G, L, 100, all.as<float>() + (int64_t)C * L, st);
      C += G;
    }
    normed(g.n, all.as<float>(), h.as<float>());
    C = g.out.cout;
    y = floats((int64_t)C * L);
    s3::run(g.out, h.as<float>(), 1, L, y.as<float>());
    if (tap && &g == &blocks_[0]) tap("xv_t1", y.as<float>(), C, L, L);
  }
  DBuf h = floats((int64_t)C * L), ms = floats(2 * C);
  normed(out_, y.as<float>(), h.as<float>());
  kern::chan_stats1d(h.as<float>(), nullptr, C, L, ms.as<float>(), st);
  std::vector<float> v = download<float>(ms.as<float>(), 2 * C);
  for (int i = 0; i < C; i++) v[C + i] = (float)(v[C + i] * std::sqrt((double)L / std::max(1, L - 1)));
  v = times(dw_, {}, v);
  for (size_t i = 0; i < v.size(); i++) v[i] = (float)((double)v[i] * ds_[i] + dm_[i]);
  if (tap) { DBuf d = upload(v); tap("xvector", d.as<float>(), (int)v.size(), 1, 1); }
  return v;
}

// ---------------- the voice encoder ----------------
bool VoiceEncoder::is_voice_encoder(const SafeTensors& st) { return st.has("lstm.weight_ih_l0") && st.has("lstm.weight_hh_l2") && st.has("proj.weight") && st.has("similarity_weight"); }

void VoiceEncoder::load(const std::string& path) {
  *this = VoiceEncoder();
  SafeTensors st(path);
  chatter_names(st);
  if (!is_voice_encoder(st)) FAIL("%s is not Chatterbox's voice encoder", path.c_str());
  for (int i = 0; st.has(strf("lstm.weight_ih_l%d", i)); i++) {
    Lstm l;
    std::vector<float> b = st.to_f32(strf("lstm.bias_ih_l%d", i));
    const std::vector<float> h = st.to_f32(strf("lstm.bias_hh_l%d", i));
    const auto& sh = st.info(strf("lstm.weight_ih_l%d", i)).shape;
    for (size_t k = 0; k < b.size(); k++) b[k] += h[k];
    l.in = make_linear1d(st.to_f32(strf("lstm.weight_ih_l%d", i)), b, (int)sh[0], (int)sh[1]);
    l.w = upload(st.to_f32(strf("lstm.weight_hh_l%d", i)), false);
    H_ = (int)sh[0] / 4;
    if (!i) M_ = (int)sh[1];
    bytes_ += l.in.bytes() + l.w.size();
    l_.push_back(std::move(l));
  }
  pw_ = st.to_f32("proj.weight"); pb_ = st.to_f32("proj.bias");
  E_ = (int)pb_.size();
  if (M_ != 40) FAIL("%s: a voice encoder of %d mel bands", path.c_str(), M_);
}

std::vector<float> VoiceEncoder::embed(const std::vector<float>& wav) const {
  if (!loaded()) FAIL("Chatterbox's voice encoder is not loaded");
  constexpr int P = 160, STEP = 77;  // a piece's frames; 16000 / 1.3 / 160
  int F = 0;
  const std::vector<float> mel = power_mel40(trim_silence(wav, 20), F);
  int n = std::max(F - P + STEP, 0) / STEP;
  if (n == 0 || (std::max(F - P + STEP, 0) % STEP + (P - STEP)) / (double)P >= 0.8) n++;
  const int T = n * P;
  std::vector<float> in((size_t)M_ * T, 0.f);  // the pieces one behind the other, silence behind the sound
  for (int k = 0; k < n; k++) for (int t = 0; t < P && k * STEP + t < F; t++) for (int c = 0; c < M_; c++) in[(size_t)c * T + k * P + t] = mel[(size_t)(k * STEP + t) * M_ + c];
  if (tap) {
    std::vector<float> m((size_t)M_ * F);
    for (int t = 0; t < F; t++) for (int c = 0; c < M_; c++) m[(size_t)c * F + t] = mel[(size_t)t * M_ + c];
    DBuf d = upload(m);
    tap("ve_mel", d.as<float>(), M_, F, F);
  }
  DBuf x = upload(in), y = floats((int64_t)H_ * T), g = floats((int64_t)4 * H_ * T);
  std::vector<kern::LstmUnit> u;
  for (int k = 0; k < n; k++) u.push_back({k * P, P, 0, 0, (int64_t)k * P, T});
  const DBuf units = upload(u);
  for (const Lstm& l : l_) {
    kern::Conv1dStep c = l.in.step(x.as<float>(), 1, T);
    c.rows = true; c.y = g.as<float>();
    run_conv1d(c);
    kern::Lstm1d a;
    a.g = g.as<float>(); a.ldg = 4 * H_; a.w = l.w.as<float>(); a.units = units.as<kern::LstmUnit>(); a.U = n; a.H = H_; a.rows = T; a.y = y.as<float>();
    DBuf h(kern::lstm_scratch(a));
    a.h = h.as<float>();
    sched::recur_plan(a);
    kern::lstm1d(a, st_main());
    if (&l == &l_[0]) x = floats((int64_t)H_ * T);
    std::swap(x, y);
  }
  std::vector<int> at(n);
  for (int k = 0; k < n; k++) at[k] = k * P + P - 1;
  const DBuf idx = upload(at);
  DBuf z = floats((int64_t)H_ * n);
  kern::take1d(x.as<float>(), H_, T, idx.as<int>(), n, z.as<float>(), st_main());
  const std::vector<float> last = download<float>(z.as<float>(), (size_t)H_ * n);
  std::vector<double> sum(E_, 0.0);
  for (int k = 0; k < n; k++) {
    std::vector<float> h(H_);
    for (int i = 0; i < H_; i++) h[i] = last[(size_t)i * n + k];
    const std::vector<float> e = times(pw_, pb_, h);
    double q = 0;
    for (float v : e) if (v > 0) q += (double)v * v;
    for (int i = 0; i < E_; i++) if (e[i] > 0) sum[i] += e[i] / std::sqrt(q);
  }
  double q = 0;
  for (double v : sum) q += v * v;
  std::vector<float> out(E_);
  for (int i = 0; i < E_; i++) out[i] = (float)(sum[i] / std::sqrt(q));
  if (tap) { DBuf d = upload(out); tap("ve", d.as<float>(), E_, 1, 1); }
  return out;
}

}  // namespace korat
