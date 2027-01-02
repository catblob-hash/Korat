// The sound side of Qwen3-TTS, see qwen_tts_codec.h.
#include "models/qwen_files.h"
#include "models/qwen_tts_codec.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include "core/os.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"

namespace korat {

namespace {
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
using Mat = RvqTable::Mat;
Mat mat(const SafeTensors& st, const std::string& p) {
  Mat m;
  const auto& s = st.info(p + ".weight").shape;
  m.n = (int)s[0]; m.k = (int)s[1];
  if (s.size() > 2 && s[2] != 1) FAIL("%s: a convolution of one tap expected", p.c_str());
  m.w = st.to_f32(p + ".weight");
  if (st.has(p + ".bias")) m.b = st.to_f32(p + ".bias");
  return m;
}
Conv1dLayer linear(const SafeTensors& st, const std::string& p) {
  const Mat m = mat(st, p);
  return make_linear1d(m.w, m.b, m.n, m.k);
}
// m x + b
std::vector<float> times(const Mat& m, const std::vector<float>& x, bool bias = true) {
  std::vector<float> y(m.n);
  for (int i = 0; i < m.n; i++) {
    double s = bias && !m.b.empty() ? m.b[i] : 0.0;
    for (int k = 0; k < m.k; k++) s += (double)m.w[(size_t)i * m.k + k] * x[k];
    y[i] = (float)s;
  }
  return y;
}
void norm(const DBuf& x, int C, int T, const DBuf& w, const DBuf& b, float eps, bool rms, DBuf& y) {
  kern::DwNorm1d d;
  d.x = x.as<float>(); d.T = T; d.C = C; d.taps = 1; d.pad = 0; d.nw = w.as<float>(); d.nb = b ? b.as<float>() : nullptr; d.eps = eps; d.rms = rms; d.y = y.as<float>();
  kern::dw_norm1d(d, st_main());
}
void act(kern::Conv1dStep& c, kern::Act1d f, float a, DBuf& to) { c.act = f; c.cap = a; c.sy = to.as<float>(); }
// entries of a codebook kept as sums and counts (a GGUF file has them divided already: `whole`)
std::vector<float> book_of(const SafeTensors& st, const std::string& sum, const std::string& count, const std::string& whole) {
  if (st.has(whole)) return st.to_f32(whole);
  std::vector<float> e = st.to_f32(sum);
  const std::vector<float> n = st.to_f32(count);
  const size_t k = e.size() / n.size();
  for (size_t i = 0; i < e.size(); i++) e[i] /= std::max(n[i / k], 1e-5f);
  return e;
}
void stage(const std::function<void(const char*, const float*, int, int)>& tap, const char* n, const DBuf& v, int C, int L) {
  if (tap) tap(n, download<float>(v.as<float>(), (size_t)C * L).data(), C, L);
}
}  // namespace

// ---------------- transformer ----------------
void CausalSeq1d::load(const SafeTensors& st, const std::string& p, const Cfg& cfg) {
  *this = CausalSeq1d();
  c_ = cfg;
  auto vec = [&](const std::string& n) {
    DBuf b = upload_vec1d(st.to_f32(n));
    bytes_ += b.size();
    return b;
  };
  auto keep = [&](Conv1dLayer l) { bytes_ += l.bytes(); return l; };
  auto joined = [&](const std::vector<std::string>& names) {  // several linears of one input as one
    std::vector<float> w, b;
    int n = 0, k = 0;
    for (auto& s : names) {
      const Mat m = mat(st, s);
      w.insert(w.end(), m.w.begin(), m.w.end());
      b.insert(b.end(), m.b.begin(), m.b.end());
      n += m.n; k = m.k;
    }
    if (!b.empty() && (int)b.size() != n) FAIL("%s: a bias on some of its linears", names[0].c_str());
    return keep(make_linear1d(w, b, n, k));
  };
  for (int i = 0; st.has(p + strf("layers.%d.attention.wqkv.weight", i)); i++) {
    const std::string q = p + strf("layers.%d.", i);
    Layer L;
    Mat m = mat(st, q + "attention.wqkv");
    std::vector<float> w(m.w.size());
    const int W = c_.H * c_.d;
    for (int r = 0; r < m.n; r++) {  // (a pair's two rows half a head apart)
      const int at = r % c_.d, to = r < 2 * W ? r - at + at / 2 + (at & 1) * (c_.d / 2) : r;
      std::copy_n(&m.w[(size_t)r * m.k], m.k, &w[(size_t)to * m.k]);
    }
    L.qkv = keep(make_linear1d(w, m.b, m.n, m.k));
    L.o = keep(linear(st, q + "attention.wo"));
    L.f1 = joined({q + "feed_forward.w1", q + "feed_forward.w3"});
    L.f2 = keep(linear(st, q + "feed_forward.w2"));
    L.n1w = vec(q + "attention_norm.weight"); L.n2w = vec(q + "ffn_norm.weight");
    L.s1 = vec(q + "attention_layer_scale.gamma"); L.s2 = vec(q + "ffn_layer_scale.gamma");
    if (!c_.rms || L.qkv.cin != c_.D || L.qkv.cout != 3 * W) FAIL("%s: attention of %d x %d expected", q.c_str(), c_.H, c_.d);
    layers_.push_back(std::move(L));
  }
  for (int i = 0; st.has(p + strf("layers.%d.self_attn.q_proj.weight", i)); i++) {
    const std::string q = p + strf("layers.%d.", i), a = q + "self_attn.", m = q + "mlp.";
    Layer L;
    L.qkv = joined({a + "q_proj", a + "k_proj", a + "v_proj"});
    L.o = keep(linear(st, a + "o_proj"));
    if (c_.rms) {
      L.f1 = joined({m + "gate_proj", m + "up_proj"});
      L.f2 = keep(linear(st, m + "down_proj"));
    } else {
      L.f1 = keep(linear(st, m + "fc1"));
      L.f2 = keep(linear(st, m + "fc2"));
    }
    L.n1w = vec(q + "input_layernorm.weight"); L.n2w = vec(q + "post_attention_layernorm.weight");
    if (!c_.rms) { L.n1b = vec(q + "input_layernorm.bias"); L.n2b = vec(q + "post_attention_layernorm.bias"); }
    L.s1 = vec(q + "self_attn_layer_scale.scale"); L.s2 = vec(q + "mlp_layer_scale.scale");
    if (L.qkv.cin != c_.D || L.qkv.cout != 3 * c_.H * c_.d) FAIL("%s: attention of %d x %d expected", a.c_str(), c_.H, c_.d);
    layers_.push_back(std::move(L));
  }
  if (layers_.empty()) FAIL("%s: no transformer at '%s'", st.path().c_str(), p.c_str());
}

void CausalSeq1d::run(DBuf& x, int T, int pos0) const {
  hipStream_t st = st_main();
  const int D = c_.D, W = c_.H * c_.d, F = layers_[0].f1.cout, h = c_.d / 2;
  std::vector<float> cs((size_t)c_.d * T);
  for (int i = 0; i < h; i++) {
    const float f = 1.f / std::pow(c_.theta, (float)(2 * i) / (float)c_.d);  // (fp32 throughout, as there)
    for (int t = 0; t < T; t++) {
      const float a = f * (float)(pos0 + t), c = (float)std::cos((double)a), s = (float)std::sin((double)a);  // (a C library's cosf is not the same everywhere)
      cs[(size_t)i * T + t] = c_.turn16 ? bf2f(f2bf(c)) : c;
      cs[(size_t)(h + i) * T + t] = c_.turn16 ? bf2f(f2bf(s)) : s;
    }
  }
  DBuf rot = upload(cs), y = floats((int64_t)D * T), n = floats((int64_t)D * T), qkv = floats((int64_t)3 * W * T), o = floats((int64_t)W * T), f = floats((int64_t)F * T),
       g = c_.rms ? floats((int64_t)F / 2 * T) : DBuf();
  for (const Layer& L : layers_) {
    norm(x, D, T, L.n1w, L.n1b, c_.eps, c_.rms, n);
    kern::Conv1dStep c = L.qkv.step(n.as<float>(), 1, T);
    c.y = qkv.as<float>();
    run_conv1d(c);
    kern::rope1d(qkv.as<float>(), 2 * c_.H, c_.d, T, rot.as<float>(), st);
    kern::Attn1d a;
    a.q = qkv.as<float>(); a.k = a.q + (int64_t)W * T; a.v = a.k + (int64_t)W * T; a.o = o.as<float>();
    a.T = T; a.H = c_.H; a.d = c_.d; a.back = c_.window - 1; a.ahead = 0; a.scale = 1.f / std::sqrt((float)c_.d);
    a.free = sched::free_rounding(sched::Free::Attn);
    kern::attn1d(a, st);
    c = L.o.step(o.as<float>(), 1, T);
    c.resid = x.as<float>(); c.gamma = L.s1.as<float>(); c.y = y.as<float>();
    run_conv1d(c);
    norm(y, D, T, L.n2w, L.n2b, c_.eps, c_.rms, n);
    c = L.f1.step(n.as<float>(), 1, T);
    if (c_.rms) c.y = f.as<float>();
    else act(c, kern::Act1d::Gelu, 0.f, f);
    run_conv1d(c);
    if (c_.rms) kern::swiglu1d(f.as<float>(), F / 2, T, g.as<float>(), st);
    c = L.f2.step((c_.rms ? g : f).as<float>(), 1, T);
    c.resid = y.as<float>(); c.gamma = L.s2.as<float>(); c.y = x.as<float>();
    run_conv1d(c);
  }
}

// ---------------- decoder ----------------
bool QwenTtsDecoder::is_decoder(const SafeTensors& st) {
  return st.has("decoder.pre_transformer.input_proj.weight") && st.has("decoder.quantizer.rvq_first.output_proj.weight") && st.has("decoder.pre_conv.conv.weight");
}

void QwenTtsDecoder::load(const std::string& path) {
  unload();
  Timer t;
  SafeTensors st(path);
  qwen_names(st);
  if (!is_decoder(st)) FAIL("%s is not Qwen3-TTS's tokenizer", path.c_str());
  const std::string d = "decoder.", q = d + "quantizer.";
  std::vector<std::vector<float>> books;
  std::vector<Mat> proj;
  int V = 0;
  for (const char* part : {"rvq_first.", "rvq_rest."}) {
    const Mat out = mat(st, q + part + "output_proj");
    for (int i = 0;; i++) {
      const std::string b = q + part + strf("vq.layers.%d._codebook.", i);
      const bool whole = st.has(b + "embedding");
      if (!whole && !st.has(b + "embedding_sum")) break;
      const int v = (int)(whole ? st.info(b + "embedding").shape[0] : st.info(b + "cluster_usage").numel());
      if (V && v != V) FAIL("%s: codebooks of %d and %d entries", path.c_str(), V, v);
      V = v;
      books.push_back(book_of(st, b + "embedding_sum", b + "cluster_usage", b + "embedding"));
      proj.push_back(out);
    }
  }
  rvq_.build(books, V, proj, Mat{});
  pre_ = load_conv1d(st, d + "pre_conv.conv", 1, true);
  const std::string tr = d + "pre_transformer.";
  in_ = linear(st, tr + "input_proj");
  out_ = linear(st, tr + "output_proj");
  norm_ = upload_vec1d(st.to_f32(tr + "norm.weight"));
  CausalSeq1d::Cfg c;
  c.D = in_.cout; c.H = (int)st.info(tr + "layers.0.self_attn.q_proj.weight").shape[0] / c.d; c.window = 72;
  seq_.load(st, tr, c);
  hop_ = 1;
  for (int i = 0; st.has(d + strf("upsample.%d.0.conv.weight", i)); i++) {
    const std::string u = d + strf("upsample.%d.", i), n = u + "1.";
    Up U;
    const auto& sh = st.info(u + "0.conv.weight").shape;
    const int C = (int)sh[1], f = (int)sh[2];
    U.up = load_tconv1d(st, u + "0.conv", f, 0, 0, true);
    int k = 0;
    U.dw = load_depthwise1d(st, n + "dwconv.conv", C, k);
    if (k != 7) FAIL("%s: a depthwise convolution of %d taps", path.c_str(), k);
    U.dwb = upload_vec1d(st.to_f32(n + "dwconv.conv.bias"));
    U.nw = upload_vec1d(st.to_f32(n + "norm.weight")); U.nb = upload_vec1d(st.to_f32(n + "norm.bias"));
    U.l1 = linear(st, n + "pwconv1"); U.l2 = linear(st, n + "pwconv2");
    U.g = upload_vec1d(st.to_f32(n + "gamma"));
    bytes_ += U.up.bytes() + U.l1.bytes() + U.l2.bytes() + U.dw.size();
    hop_ *= f;
    ups_.push_back(std::move(U));
  }
  dac_.load(st, d + "decoder.", true);
  hop_ *= dac_.hop();
  if (pre_.cin != rvq_.D || in_.cin != pre_.cout || dac_.in_channels() != out_.cout) FAIL("%s: layers whose widths do not fit", path.c_str());
  sync();
  bytes_ += dac_.bytes() + rvq_.table.size() + pre_.bytes() + in_.bytes() + out_.bytes() + seq_.bytes();
  LOGI("Qwen3-TTS decoder loaded from %s: %d codebooks of %d, %d samples a frame, %.0f MB, %.0f ms", path.c_str(), rvq_.Q, V, hop_, bytes_ / 1048576.0, t.ms());
}

std::vector<float> QwenTtsDecoder::pass(const int* codes, int T, int skip) const {
  if (!loaded()) FAIL("Qwen3-TTS's decoder is not loaded");
  if (T <= 0 || skip < 0 || skip >= T) FAIL("%d frames of which %d are left out", T, skip);
  std::vector<int> cd(codes, codes + (size_t)T * rvq_.Q);
  for (int& c : cd) {
    if (c >= rvq_.V) FAIL("audio code %d outside the codebook", c);
    c = std::max(c, 0);
  }
  hipStream_t st = st_main();
  DBuf ids = upload(cd), z = rvq_.sum(ids.as<int>(), T, true);
  stage(tap, "sum", z, rvq_.D, T);
  const int C = pre_.cout, D = in_.cout;
  DBuf a = floats((int64_t)C * T), h = floats((int64_t)D * T), n = floats((int64_t)D * T);
  kern::Conv1dStep c = pre_.step(z.as<float>(), 1, T);
  c.y = a.as<float>();
  run_conv1d(c);
  c = in_.step(a.as<float>(), 1, T);
  c.y = h.as<float>();
  run_conv1d(c);
  seq_.run(h, T);
  norm(h, D, T, norm_, DBuf(), 1e-5f, true, n);
  c = out_.step(n.as<float>(), 1, T);
  c.y = a.as<float>();
  run_conv1d(c);
  stage(tap, "transformer", a, C, T);
  int L = T;
  for (const Up& U : ups_) {
    const int N = U.up.out_len(L), I = U.l1.cout;
    DBuf x = floats((int64_t)C * N), y = floats((int64_t)C * N), dn = floats((int64_t)C * N), m = floats((int64_t)I * N);
    c = U.up.step(a.as<float>(), 1, L);
    c.y = x.as<float>();
    run_conv1d(c);
    kern::ConvNeXt1d k;
    k.dw.x = x.as<float>(); k.dw.T = N; k.dw.C = C; k.dw.w = U.dw.as<float>(); k.dw.b = U.dwb.as<float>(); k.dw.taps = 7; k.dw.pad = 6;
    k.dw.nw = U.nw.as<float>(); k.dw.nb = U.nb.as<float>(); k.dw.eps = 1e-6f;
    set_linears(k, U.l1, U.l2);
    k.gamma = U.g.as<float>(); k.y = y.as<float>(); k.h = dn.as<float>(); k.m = m.as<float>();
    kern::convnext1d(k, st);
    a = std::move(y);
    L = N;
  }
  stage(tap, "upsampled", a, C, L);
  DBuf w = dac_.decode(a.as<float>(), 1, L, false);
  const int N = dac_.out_len(L);
  if (N != T * hop_) FAIL("%d samples of %d frames", N, T);
  std::vector<float> s = download<float>(w.as<float>() + (size_t)skip * hop_, (size_t)(T - skip) * hop_);
  for (float& v : s) v = std::min(1.f, std::max(-1.f, v));
  return s;
}

std::vector<float> QwenTtsDecoder::decode(const std::vector<int>& codes, int T) const {
  if (T <= 0 || codes.size() != (size_t)T * rvq_.Q) FAIL("%zu codes for %d frames of %d", codes.size(), T, rvq_.Q);
  constexpr int kPass = 300, kBefore = 25;
  std::vector<float> out;
  out.reserve((size_t)T * hop_);
  for (int at = 0; at < T; at += kPass) {
    const int end = std::min(at + kPass, T), before = at > kBefore ? kBefore : at;
    const std::vector<float> s = pass(&codes[(size_t)(at - before) * rvq_.Q], end - at + before, before);
    out.insert(out.end(), s.begin(), s.end());
  }
  return out;
}

// ---------------- encoder ----------------
bool QwenTtsEncoder::is_encoder(const SafeTensors& st) {
  return st.has("encoder.encoder.layers.0.conv.weight") && st.has("encoder.downsample.conv.weight") && st.has("encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight");
}

void QwenTtsEncoder::load(const std::string& path, int books) {
  unload();
  Timer t;
  SafeTensors st(path);
  if (!is_encoder(st)) FAIL("%s has no encoder of Qwen3-TTS's tokenizer: a recording cannot be read", path.c_str());
  const std::string e = "encoder.encoder.layers.", q = "encoder.quantizer.";
  in_ = load_conv1d(st, e + "0.conv", 1, true);
  int i = 1;
  for (; st.has(e + strf("%d.block.1.conv.weight", i)); i += 3) {  // a residual unit, ELU, a convolution that halves (or more)
    Block B;
    B.c1 = load_conv1d(st, e + strf("%d.block.1.conv", i), 1, true);
    B.c2 = load_conv1d(st, e + strf("%d.block.3.conv", i), 1, true);
    const std::string d = e + strf("%d.conv", i + 2);
    const int s = (int)st.info(d + ".weight").shape[2] / 2;
    B.down = load_sconv1d(st, d, s, s);  // (its zeros behind the sound: as many as there have to be)
    blocks_.push_back(std::move(B));
  }
  if (blocks_.empty() || !st.has(e + strf("%d.conv.weight", i + 1))) FAIL("%s: unexpected layers in the encoder", path.c_str());
  out_ = load_conv1d(st, e + strf("%d.conv", i + 1), 1, true);
  CausalSeq1d::Cfg c;
  c.D = out_.cout; c.window = 250; c.rms = false;
  c.H = (int)st.info("encoder.encoder_transformer.layers.0.self_attn.q_proj.weight").shape[0] / c.d;
  seq_.load(st, "encoder.encoder_transformer.", c);
  half_ = load_sconv1d(st, "encoder.downsample.conv", 2, 0, 0);
  auto levels = [&](const std::string& p, int most, RvqSearch& s) {
    std::vector<std::vector<float>> b;
    int V = 0;
    for (int k = 0; k < most; k++) {
      const std::string l = p + strf("layers.%d.codebook.", k);
      const bool whole = st.has(l + "embed");
      if (!whole && !st.has(l + "embed_sum")) break;
      V = (int)(whole ? st.info(l + "embed").shape[0] : st.info(l + "cluster_usage").numel());
      b.push_back(book_of(st, l + "embed_sum", l + "cluster_usage", l + "embed"));
    }
    if (b.empty()) FAIL("%s: no codebooks at %s", path.c_str(), p.c_str());
    s.build(std::move(b), V, {}, {});
  };
  const std::string s1 = q + "semantic_residual_vector_quantizer.", s2 = q + "acoustic_residual_vector_quantizer.";
  levels(s1, 1, first_);
  levels(s2, books - 1, rest_);
  p1_ = linear(st, s1 + "input_proj");
  p2_ = linear(st, s2 + "input_proj");
  sync();
  bytes_ = in_.bytes() + out_.bytes() + half_.bytes() + p1_.bytes() + p2_.bytes() + seq_.bytes() + first_.bytes() + rest_.bytes();
  for (auto& B : blocks_) bytes_ += B.c1.bytes() + B.c2.bytes() + B.down.bytes();
  LOGI("Qwen3-TTS encoder loaded from %s: %d codebooks, %.0f MB, %.0f ms", path.c_str(), this->books(), bytes_ / 1048576.0, t.ms());
}

std::vector<int> QwenTtsEncoder::encode(const std::vector<float>& x, int& T) const {
  if (!loaded()) FAIL("Qwen3-TTS's encoder is not loaded");
  if (x.empty()) FAIL("an empty sound");
  int L = (int)x.size();
  std::vector<float> pad(x);
  pad.resize((size_t)L * in_.cin, 0.f);
  DBuf s;
  DBuf y = floats((int64_t)in_.cout * L);
  {
    DBuf in = upload(pad);
    s = floats((int64_t)in_.cout * L);
    kern::Conv1dStep c = in_.step(in.as<float>(), 1, L);
    c.y = y.as<float>();
    act(c, kern::Act1d::Elu, 1.f, s);
    run_conv1d(c);
  }
  for (const Block& B : blocks_) {
    const int C = B.c1.cin, H = B.c1.cout, C2 = B.down.cout, N = (L + B.down.stride - 1) / B.down.stride;
    DBuf m = floats((int64_t)H * L), u = floats((int64_t)C * L);
    kern::Conv1dStep c = B.c1.step(s.as<float>(), 1, L);
    act(c, kern::Act1d::Elu, 1.f, m);
    run_conv1d(c);
    c = B.c2.step(m.as<float>(), 1, L);
    c.resid = y.as<float>();
    act(c, kern::Act1d::Elu, 1.f, u);
    run_conv1d(c);
    y = floats((int64_t)C2 * N);
    s = floats((int64_t)C2 * N);
    c = B.down.step(u.as<float>(), 1, L);
    c.N = N;
    c.y = y.as<float>();
    act(c, kern::Act1d::Elu, 1.f, s);
    run_conv1d(c);
    L = N;
  }
  const int D = out_.cout;
  DBuf h = floats((int64_t)D * L);
  kern::Conv1dStep c = out_.step(s.as<float>(), 1, L);
  c.y = h.as<float>();
  run_conv1d(c);
  stage(tap, "convolved", h, D, L);
  seq_.run(h, L);
  stage(tap, "encoded", h, D, L);
  // the halving: four taps, two values before the first and what is missing behind the last repeated
  T = (L + 1) / 2;
  DBuf p = floats((int64_t)D * (2 * T + 2)), z = floats((int64_t)D * T);
  kern::pad1d(h.as<float>(), D, L, 2, 2 * T - L, false, p.as<float>(), st_main());
  c = half_.step(p.as<float>(), 1, 2 * T + 2);
  if (c.N != T) FAIL("%d frames, not %d", c.N, T);
  c.y = z.as<float>();
  run_conv1d(c);
  stage(tap, "halved", z, D, T);
  std::vector<int> codes((size_t)T * books());
  int at = 0;
  for (auto [proj, search] : {std::pair{&p1_, &first_}, std::pair{&p2_, &rest_}}) {
    const int K = proj->cout, Q = search->levels();
    DBuf v = floats((int64_t)K * T);
    c = proj->step(z.as<float>(), 1, T);
    c.y = v.as<float>();
    run_conv1d(c);
    const std::vector<int> cd = search->search(v.as<float>(), T);
    for (int f = 0; f < T; f++)
      for (int l = 0; l < Q; l++) codes[(size_t)f * books() + at + l] = cd[(size_t)f * Q + l];
    at += Q;
  }
  return codes;
}

// ---------------- speaker ----------------
namespace {
constexpr int kFft = 1024, kHop = 256, kMel = 128;
// librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000): triangles on Slaney's scale, each of area 2 / width
std::vector<float> mel_filters() {
  auto hz = [](double m) { return m < 15.0 ? m * 200.0 / 3 : 1000.0 * std::exp((m - 15.0) * std::log(6.4) / 27.0); };
  const double top = 15.0 + std::log(12.0) * 27.0 / std::log(6.4);
  std::vector<double> f(kMel + 2);
  for (int i = 0; i < kMel + 2; i++) f[i] = hz(top * i / (kMel + 1));
  std::vector<float> w((size_t)kMel * (kFft / 2 + 1));
  for (int m = 0; m < kMel; m++)
    for (int k = 0; k <= kFft / 2; k++) {
      const double x = 24000.0 * k / kFft, v = std::min((x - f[m]) / (f[m + 1] - f[m]), (f[m + 2] - x) / (f[m + 2] - f[m + 1]));
      w[(size_t)m * (kFft / 2 + 1) + k] = (float)((float)std::max(0.0, v) * (2.0 / (f[m + 2] - f[m])));
    }
  return w;
}
}  // namespace

std::vector<float> qwen_tts_mel(const std::vector<float>& x, int& T) {
  constexpr int P = (kFft - kHop) / 2, B = kFft / 2 + 1;
  const int L = (int)x.size();
  if (L <= P) FAIL("a sound of %d samples is too short for a voice", L);
  T = (L + 2 * P - kFft) / kHop + 1;
  static const std::vector<float> filt = mel_filters();
  std::vector<std::pair<int, int>> span(kMel);  // (a triangle covers a few of the bins)
  for (int m = 0; m < kMel; m++) {
    int a = 0, b = B;
    while (a < B && filt[(size_t)m * B + a] == 0.f) a++;
    while (b > a && filt[(size_t)m * B + b - 1] == 0.f) b--;
    span[m] = {a, b};
  }
  std::vector<std::complex<double>> tw(kFft / 2), a(kFft);
  for (int i = 0; i < kFft / 2; i++) tw[i] = std::polar(1.0, -2 * M_PI * i / kFft);
  std::vector<float> win = hann_window(kFft), out((size_t)kMel * T), mag(B);
  auto at = [&](int i) { return x[i < 0 ? -i : i >= L ? 2 * (L - 1) - i : i]; };
  for (int t = 0; t < T; t++) {
    for (int i = 0, r = 0; i < kFft; i++) {
      a[r] = (double)(at(t * kHop + i - P) * win[i]);
      int b = kFft >> 1;  // (bits of the next index, reversed)
      for (; r & b; b >>= 1) r ^= b;
      r |= b;
    }
    for (int n = 2; n <= kFft; n *= 2)
      for (int i = 0; i < kFft; i += n)
        for (int k = 0; k < n / 2; k++) {
          const std::complex<double> v = a[i + k + n / 2] * tw[k * (kFft / n)], u = a[i + k];
          a[i + k] = u + v;
          a[i + k + n / 2] = u - v;
        }
    for (int k = 0; k < B; k++) mag[k] = (float)std::sqrt(std::norm(a[k]) + 1e-9);
    for (int m = 0; m < kMel; m++) {
      const float* f = &filt[(size_t)m * B];
      double s = 0;
      for (int k = span[m].first; k < span[m].second; k++) s += (double)f[k] * mag[k];
      out[(size_t)m * T + t] = (float)std::log(std::max(s, 1e-5));
    }
  }
  return out;
}

bool QwenTtsSpeaker::is_speaker(const SafeTensors& st) { return st.has("speaker_encoder.asp.tdnn.conv.weight") && st.has("speaker_encoder.fc.weight"); }

void QwenTtsSpeaker::load(const SafeTensors& st, const std::string& p) {
  *this = QwenTtsSpeaker();
  auto conv = [&](const std::string& n, int dil = 1) {
    Conv1dLayer c = load_conv1d(st, n, dil);
    c.in_off = 0;  // (its input is padded beforehand)
    c.pads = 0;
    bytes_ += c.bytes();
    return c;
  };
  first_ = conv(p + "blocks.0.conv");
  for (int i = 1; st.has(p + strf("blocks.%d.tdnn1.conv.weight", i)); i++) {
    const std::string b = p + strf("blocks.%d.", i);
    Block B;
    B.in = conv(b + "tdnn1.conv");
    B.out = conv(b + "tdnn2.conv");
    for (int k = 0; st.has(b + strf("res2net_block.blocks.%d.conv.weight", k)); k++) B.part.push_back(conv(b + strf("res2net_block.blocks.%d.conv", k), i + 1));
    B.se1 = mat(st, b + "se_block.conv1"); B.se2 = mat(st, b + "se_block.conv2");
    blocks_.push_back(std::move(B));
  }
  if (blocks_.empty()) FAIL("%s: no speaker encoder at '%s'", st.path().c_str(), p.c_str());
  C_ = first_.cout;
  mfa_ = conv(p + "mfa.conv");
  M_ = mfa_.cout;
  // the first layer of the pooling reads the frames, and their mean and deviation over all times: the latter two are a bias of the sound
  const Mat a = mat(st, p + "asp.tdnn.conv");
  if (a.k != 3 * M_ || mfa_.cin != C_ * (int)blocks_.size()) FAIL("%s: a speaker encoder whose widths do not fit", st.path().c_str());
  std::vector<float> w((size_t)a.n * M_);
  stat_.n = a.n; stat_.k = 2 * M_; stat_.b = a.b;
  stat_.w.resize((size_t)a.n * 2 * M_);
  for (int i = 0; i < a.n; i++) {
    std::copy_n(&a.w[(size_t)i * a.k], M_, &w[(size_t)i * M_]);
    std::copy_n(&a.w[(size_t)i * a.k + M_], 2 * M_, &stat_.w[(size_t)i * 2 * M_]);
  }
  att1_ = make_linear1d(w, {}, a.n, M_);
  att2_ = conv(p + "asp.conv");
  fc_ = mat(st, p + "fc");
  fc_n_ = fc_.n;
  bytes_ += att1_.bytes();
  sync();
}

std::vector<float> QwenTtsSpeaker::embed(const std::vector<float>& x) const {
  int T = 0;
  const std::vector<float> m = qwen_tts_mel(x, T);
  return embed_mel(m, T);
}

std::vector<float> QwenTtsSpeaker::embed_mel(const std::vector<float>& mel, int T) const {
  if (!loaded()) FAIL("Qwen3-TTS's speaker encoder is not loaded");
  if (T < 5 || mel.size() != (size_t)first_.cin * T) FAIL("a voice of %d mel rows (%zu values)", T, mel.size());
  hipStream_t st = st_main();
  // conv, with its input's ends mirrored, then ReLU
  auto tdnn = [&](const Conv1dLayer& l, const float* x, float* y) {
    const int pad = l.dil * (l.taps - 1) / 2;
    DBuf p;
    if (pad) {
      p = floats((int64_t)l.cin * (T + 2 * pad));
      kern::pad1d(x, l.cin, T, pad, pad, true, p.as<float>(), st);
      x = p.as<float>();
    }
    kern::Conv1dStep c = l.step(x, 1, T + 2 * pad);
    c.act = kern::Act1d::Leaky; c.cap = 0.f; c.sy = y;
    run_conv1d(c);
  };
  const int C = C_, S = (int)blocks_.size();
  DBuf in = upload(mel), h = floats((int64_t)C * T), all = floats((int64_t)S * C * T);
  tdnn(first_, in.as<float>(), h.as<float>());
  DBuf a = floats((int64_t)C * T), b = floats((int64_t)C * T), o = floats((int64_t)C * T);
  const float* x = h.as<float>();
  for (int i = 0; i < S; i++) {
    const Block& B = blocks_[i];
    tdnn(B.in, x, a.as<float>());
    const int W = C / (int)(B.part.size() + 1);
    const int64_t n = (int64_t)W * T;
    HIP_CHECK(hipMemcpyAsync(b.get(), a.get(), (size_t)n * 4, hipMemcpyDeviceToDevice, st));
    for (size_t k = 0; k < B.part.size(); k++) {  // each part with the one before it added, but the first
      float* part = a.as<float>() + (k + 1) * n;
      if (k) kern::axpby(b.as<float>() + k * n, 1.f, part, 1.f, n, st);
      tdnn(B.part[k], part, b.as<float>() + (k + 1) * n);
    }
    tdnn(B.out, b.as<float>(), a.as<float>());
    DBuf ms = floats(2 * C);
    kern::chan_stats1d(a.as<float>(), nullptr, C, T, ms.as<float>(), st);
    std::vector<float> s = times(B.se1, download<float>(ms.as<float>(), C));
    for (float& v : s) v = std::max(v, 0.f);
    s = times(B.se2, s);
    for (float& v : s) v = 1.f / (1.f + (float)std::exp(-(double)v));  // (fp64, rounded once: expf rounds otherwise from one C library to the next)
    DBuf sd = upload(s);
    float* y = all.as<float>() + (int64_t)i * C * T;
    kern::chan_scale1d(a.as<float>(), sd.as<float>(), x, C, T, y, st);
    x = y;
  }
  stage(tap, "blocks", all, S * C, T);
  const int M = M_;
  DBuf m = floats((int64_t)M * T), ms = floats(2 * M), t1 = floats((int64_t)att1_.cout * T), w = floats((int64_t)M * T);
  tdnn(mfa_, all.as<float>(), m.as<float>());
  kern::chan_stats1d(m.as<float>(), nullptr, M, T, ms.as<float>(), st);
  DBuf bias = upload_vec1d(times(stat_, download<float>(ms.as<float>(), 2 * M)));
  kern::Conv1dStep c = att1_.step(m.as<float>(), 1, T);
  c.b = bias.as<float>(); c.act = kern::Act1d::Leaky; c.cap = 0.f; c.sy = t1.as<float>();
  run_conv1d(c);
  kern::point1d(kern::Point1d::Tanh, 0.f, t1.as<float>(), t1.as<float>(), (int64_t)att1_.cout * T, st);
  c = att2_.step(t1.as<float>(), 1, T);
  c.y = w.as<float>();
  run_conv1d(c);
  stage(tap, "attention", w, M, T);
  kern::chan_stats1d(m.as<float>(), w.as<float>(), M, T, ms.as<float>(), st);
  stage(tap, "pooled", ms, 2 * M, 1);
  return times(fc_, download<float>(ms.as<float>(), 2 * M));
}

}  // namespace korat
