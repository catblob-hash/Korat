// Kokoro-82M, see kokoro.h.
#include "models/kokoro.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "runtime/ops.h"
#include "runtime/sched/recur.h"
#include "runtime/sched/common.h"

namespace korat {

using json = nlohmann::json;

namespace {
constexpr float kHalf = 0.70710677f;  // torch.rsqrt(2)
constexpr double kPi = 3.14159265358979323846;
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
int pad8(int c) { return (c + 7) / 8 * 8; }
// planes of C channels in a buffer of whole eights of them: what lies behind is read (times 0)
DBuf planes(int C, int64_t T) {
  DBuf b = floats((int64_t)pad8(C) * T);
  if (pad8(C) > C) hipMemsetAsync(b.as<float>() + (int64_t)C * T, 0, (size_t)(pad8(C) - C) * T * 4, st_main());
  return b;
}
void scale(std::vector<float>& v, float s) { for (float& x : v) x *= s; }
void layer_norm(const float* x, int C, int T, const float* w, const float* b, float eps, float* y) {
  kern::DwNorm1d d;
  d.x = x; d.T = T; d.C = C; d.taps = 1; d.pad = 0; d.nw = w; d.nb = b; d.eps = eps; d.y = y;
  kern::dw_norm1d(d, st_main());
}
}  // namespace

void kokoro_names(SafeTensors& st, const std::string& beside) {
  auto starts = [](const std::string& s, const char* p) { return s.rfind(p, 0) == 0; };
  if (st.is_gguf()) {
    if (!st.has("token_embd_proj.weight")) return;
    if (beside.empty()) FAIL("%s is Kokoro's PL-BERT alone: the file beside it (mmproj-Kokoro-..) is needed", st.path().c_str());
    st.overlay(beside, [&](const std::string& n) -> std::string {
      for (const auto& [from, to] : {std::pair{"a.gen.bert_enc.", "bert_encoder."}, {"a.gen.pred.", "predictor."}, {"a.gen.text.", "text_encoder."}, {"a.gen.dec.", "decoder."}})
        if (starts(n, from)) return to + n.substr(strlen(from));
      return "";
    });
    const std::string l = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    st.alias("bert.embeddings.word_embeddings.weight", "token_embd.weight");
    st.alias("bert.embeddings.position_embeddings.weight", "position_embd.weight");
    for (const char* e : {".weight", ".bias"})
      for (const auto& [to, from] : {std::pair<std::string, const char*>{"bert.embeddings.LayerNorm", "token_embd_norm"}, {"bert.encoder.embedding_hidden_mapping_in", "token_embd_proj"}, {l + "attention.query", "blk.0.attn_q"},
                                     {l + "attention.key", "blk.0.attn_k"}, {l + "attention.value", "blk.0.attn_v"}, {l + "attention.dense", "blk.0.attn_output"}, {l + "attention.LayerNorm", "blk.0.attn_output_norm"},
                                     {l + "ffn", "blk.0.ffn_up"}, {l + "ffn_output", "blk.0.ffn_down"}, {l + "full_layer_layer_norm", "blk.0.layer_output_norm"}})
        st.alias(to + e, from + std::string(e));
    return;
  }
  const bool onnx = st.path().size() > 5 && st.path().compare(st.path().size() - 5, 5, ".onnx") == 0;
  if (!onnx) return;
  auto known = [&](const std::string& s) { for (const char* p : {"bert.", "bert_encoder.", "predictor.", "text_encoder.", "decoder."}) if (starts(s, p)) return true; return false; };
  std::vector<std::pair<std::string, std::string>> as;
  for (auto& [name, t] : st.all()) {
    std::string s = name;
    if (starts(s, "kmodel.")) s = s.substr(7);
    if (starts(s, "encoder.") || starts(s, "decoder.")) {
      const std::string r = s.substr(8);
      if (known(r)) s = r;
      else if (s[0] == 'e') for (const char* p : {"F0.", "N.", "F0_proj.", "N_proj.", "shared.", "lstm.", "duration_proj."}) if (starts(r, p)) { s = "predictor." + r; break; }
    }
    if (s != name && known(s)) as.push_back({s, name});
  }
  for (auto& [s, name] : as) if (!st.has(s)) st.alias(s, name);
}

// the tensors by their names in the official classes: the published file has a dict for each part ("bert") whose names begin with "module."
struct Kokoro::Loader {
  const SafeTensors& st;
  Kokoro& k;
  std::string name(const std::string& part, const std::string& n) const { return st.has(part + ".module." + n) || st.has(part + ".module." + n + "_v") || st.has(part + ".module." + n + "_g") ? part + ".module." + n : part + "." + n; }
  std::vector<float> f(const std::string& part, const std::string& n) const { return st.to_f32(name(part, n)); }
  DBuf vec(const std::string& part, const std::string& n) const {
    DBuf d = upload_vec1d(f(part, n));
    k.bytes_ += d.size();
    return d;
  }
  Conv1dLayer keep(Conv1dLayer c) const { k.bytes_ += c.bytes(); return c; }
  std::string stem(const std::string& part, const std::string& n) const { const std::string w = name(part, n + ".weight"); return w.substr(0, w.size() - 7); }
  Conv1dLayer linear(const std::string& part, const std::string& n) const {
    const std::string s = stem(part, n);
    const auto& sh = st.info(s + ".weight").shape;
    return keep(make_linear1d(st.to_f32(s + ".weight"), st.has(s + ".bias") ? st.to_f32(s + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1]));
  }
  // a Conv1d with zeros on both sides (same length, or a stride), its result times `by`; or (of) its input
  Conv1dLayer conv(const std::string& part, const std::string& n, int dil = 1, float by = 1.f, float of = 1.f, int stride = 1, int pad = -1) const {
    const std::string s = stem(part, n);
    std::vector<int64_t> sh;
    std::vector<float> w = weight_normed(st, s, sh), b = st.has(s + ".bias") ? st.to_f32(s + ".bias") : std::vector<float>();
    if (sh.size() != 3) FAIL("%s: expected a Conv1d", s.c_str());
    if (by * of != 1.f) scale(w, by * of);
    if (by != 1.f) scale(b, by);
    Conv1dLayer c = make_conv1d(w, b, (int)sh[0], (int)sh[1], (int)sh[2], stride);
    const int p = pad < 0 ? dil * ((int)sh[2] - 1) / 2 : pad;
    c.dil = dil; c.in_off = -p; c.pads = stride == 1 && pad < 0 ? -1 : 2 * p;
    return keep(std::move(c));
  }
  Fc fc(const std::string& part, const std::string& n) const {
    Fc x;
    x.w = f(part, n + ".weight");
    x.b = f(part, n + ".bias");
    x.n = (int)x.b.size();
    if (x.w.size() != (size_t)x.n * k.S_) FAIL("%s.%s: %zu values for a style of %d", part.c_str(), n.c_str(), x.w.size(), k.S_);
    x.at = k.numbers_;
    k.numbers_ += ((size_t)x.n / 2 + kern::kConv1dPad + 15) / 16 * 16 * 2;
    return x;
  }
  Styled styled(const std::string& part, const std::string& n, float in = 1.f) const {
    Styled s;
    s.fc = fc(part, n + ".fc");
    s.C = s.fc.n / 2;
    s.eps = (float)(1e-5 / ((double)in * in));
    return s;
  }
  // in: what the block's input has still to be multiplied by; -> the same of its output
  float block(Block& b, const std::string& part, const std::string& n, bool up, float in = 1.f) const {
    b.n1 = styled(part, n + "norm1", in);
    b.n2 = styled(part, n + "norm2");
    b.up = up;
    const bool learned = b.n1.C != b.n2.C;
    if (!learned && (up || in != 1.f)) FAIL("%s.%s: a block of a kind Kokoro has not", part.c_str(), n.c_str());
    b.c1 = conv(part, n + "conv1");
    b.c2 = conv(part, n + "conv2", 1, learned ? kHalf : 1.f);
    if (learned && !up) b.sc = conv(part, n + "conv1x1", 1, kHalf, in);
    if (up) {
      std::vector<int64_t> sh;
      std::vector<float> w = weight_normed(st, stem(part, n + "conv1x1"), sh), t((size_t)sh[0] * sh[1] * 2);
      for (int64_t o = 0; o < sh[0]; o++)
        for (int64_t i = 0; i < sh[1]; i++) t[(size_t)(i * sh[0] + o) * 2] = t[(size_t)(i * sh[0] + o) * 2 + 1] = w[(size_t)(o * sh[1] + i)] * (kHalf * in);
      b.sc = keep(make_tconv1d(t, {}, (int)sh[1], (int)sh[0], 2, 2, 0, 0));
      w = weight_normed(st, stem(part, n + "pool"), sh);  // [C][1][3]
      if (st.is_gguf() && sh.size() == 3 && sh[0] == 1 && sh[1] == 3) {  // (by the tap)
        const std::vector<float> x = w;
        const size_t C = (size_t)sh[2];
        for (size_t c = 0; c < C; c++) for (size_t i = 0; i < 3; i++) w[c * 3 + i] = x[i * C + c];
        sh = {(int64_t)C, 1, 3};
      }
      if (sh.size() != 3 || sh[1] != 1 || sh[2] != 3) FAIL("%s.%spool: expected 3 taps a channel", part.c_str(), n.c_str());
      b.pw = upload(w, false);
      b.pb = vec(part, n + "pool.bias");
      k.bytes_ += b.pw.size();
    }
    return learned ? 1.f : kHalf;
  }
  Res res(const std::string& n, const std::vector<int>& dils) const {
    const std::string d = "decoder";
    Res r;
    for (size_t i = 0; i < dils.size(); i++) {
      Unit u;
      const std::string s = std::to_string(i);
      u.n1 = styled(d, n + "adain1." + s);
      u.n2 = styled(d, n + "adain2." + s);
      u.c1 = conv(d, n + "convs1." + s, dils[i]);
      u.c2 = conv(d, n + "convs2." + s);
      for (int j = 0; j < 2; j++) {
        std::vector<float> a = f(d, n + (j ? "alpha2." : "alpha1.") + s), ab(a);
        for (float v : a) ab.push_back(1.f / v);
        DBuf& to = j ? u.a2 : u.a1;
        to = upload_vec1d(ab);
        k.bytes_ += to.size();
      }
      r.u.push_back(std::move(u));
    }
    return r;
  }
  // a tensor of an LSTM; ONNX has both directions in one, the gates in the order i o f c (torch: i f c o), the two biases side by side
  std::vector<float> onnx_lstm(const std::string& part, const std::string& n, const std::string& q, bool back) const {
    const std::string end = back ? "_l0_reverse" : "_l0";
    // (GGUF: the sum of both)
    if (q[0] == 'b' && st.has(part + "." + n + "bias" + end)) return q == "bias_ih" ? st.to_f32(part + "." + n + "bias" + end) : std::vector<float>(st.info(part + "." + n + "bias" + end).numel(), 0.f);
    if (!st.has(name(part, n + "onnx_W"))) return f(part, n + q + end);
    const bool in = q.size() > 3 && q.compare(q.size() - 3, 3, "_ih") == 0, bias = q[0] == 'b';
    const std::string t = name(part, n + (bias ? "onnx_B" : in ? "onnx_W" : "onnx_R"));
    const std::vector<float> v = st.to_f32(t);
    const auto& sh = st.info(t).shape;
    const size_t each = v.size() / 2, H4 = bias ? each / 2 : (size_t)sh.at(1), H = H4 / 4, K = bias ? 1 : (size_t)sh.at(2);
    const float* p = v.data() + (back ? each : 0) + (bias && !in ? H4 : 0);
    std::vector<float> o;
    for (int g : {0, 2, 3, 1}) o.insert(o.end(), p + g * H * K, p + (g + 1) * H * K);
    return o;
  }
  // of both directions; the last `S` inputs of one with a style are the style
  Lstm lstm(const std::string& part, const std::string& n, bool styled) const {
    Lstm l;
    std::vector<float> in, w, st4;
    int I = 0;
    for (const char* dir : {"", "_reverse"}) {
      auto of = [&](const char* q) { return onnx_lstm(part, n, q, *dir != 0); };
      const std::vector<float> ih = of("weight_ih"), hh = of("weight_hh"), bi = of("bias_ih"), bh = of("bias_hh");
      const int H = (int)(bi.size() / 4);
      I = (int)(ih.size() / bi.size());
      const int X = styled ? I - k.S_ : I;
      if (l.H && l.H != H) FAIL("%s.%s: two directions of different widths", part.c_str(), n.c_str());
      l.H = H;
      // torch's gates stand i, f, g, o
      for (int r = 0; r < 4 * H; r++) {
        in.insert(in.end(), ih.begin() + (size_t)r * I, ih.begin() + (size_t)r * I + X);
        if (styled) st4.insert(st4.end(), ih.begin() + (size_t)r * I + X, ih.begin() + (size_t)(r + 1) * I);
        l.b.push_back(bi[r] + bh[r]);
      }
      w.insert(w.end(), hh.begin(), hh.end());
    }
    l.in = keep(make_linear1d(in, std::vector<float>(l.b.size(), 0.f), (int)l.b.size(), (int)(in.size() / l.b.size())));
    l.w = upload(w, false);
    k.bytes_ += l.w.size();
    if (styled) { l.style.w = std::move(st4); l.style.n = (int)l.b.size(); }
    l.at = k.biases_;
    k.biases_ += l.b.size() + kern::kConv1dPad;
    return l;
  }
};

bool Kokoro::is_kokoro(const SafeTensors& st) {
  if (st.is_gguf() && st.meta("general.architecture") == "kokoro") return true;  // (the first of llama.cpp's two files)
  auto has = [&](const char* part, const char* n) { return st.has(std::string(part) + ".module." + n) || st.has(std::string(part) + "." + n) || st.has("encoder." + std::string(part) + "." + n) || st.has("decoder." + std::string(part) + "." + n) || st.has("kmodel." + std::string(part) + "." + n); };
  return (has("predictor", "text_encoder.lstms.0.weight_ih_l0") || has("predictor", "text_encoder.lstms.0.onnx_W")) && has("decoder", "generator.m_source.l_linear.weight") && has("bert", "encoder.embedding_hidden_mapping_in.weight") &&
         has("text_encoder", "embedding.weight");
}

void Kokoro::load(const std::string& path, const std::string& beside) {
  *this = Kokoro();
  SafeTensors st(path);
  kokoro_names(st, beside);
  if (!is_kokoro(st)) FAIL("%s is not Kokoro", path.c_str());
  json c = json::object();
  const auto cfg = std::filesystem::u8path(path).parent_path() / "config.json";
  if (std::filesystem::exists(cfg)) {
    std::ifstream f(cfg);
    c = json::parse(f, nullptr, false);
    if (!c.is_object()) FAIL("%s is no JSON", cfg.string().c_str());
  }
  if (const std::string own = st.meta("audiocpp.file.config.json"); !own.empty()) c = json::parse(own);  // (audio.cpp's package)
  const json pb = c.value("plbert", json::object()), is = c.value("istftnet", json::object());
  max_dur_ = c.value("max_dur", 50);
  layers_ = pb.value("num_hidden_layers", 12);
  A_ = pb.value("num_attention_heads", 12);
  const std::vector<int> rates = is.value("upsample_rates", std::vector<int>{10, 6}), ks = is.value("upsample_kernel_sizes", std::vector<int>{20, 12});
  const std::vector<int> rk = is.value("resblock_kernel_sizes", std::vector<int>{3, 7, 11});
  const auto rd = is.value("resblock_dilation_sizes", std::vector<std::vector<int>>{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}});
  const int n_fft = is.value("gen_istft_n_fft", 20), hop = is.value("gen_istft_hop_size", 5);
  Loader l{st, *this};

  // ---- PL-BERT ----
  const std::string al = "encoder.albert_layer_groups.0.albert_layers.0.";
  const auto& es = st.info(l.name("bert", "embeddings.word_embeddings.weight")).shape;
  n_token_ = (int)es[0]; E_ = (int)st.info(l.name("bert", "embeddings.position_embeddings.weight")).shape[1];
  emb_ = l.f("bert", "embeddings.word_embeddings.weight");
  if (es[1] != E_) {  // (GGUF: rows filled up)
    if (es[1] < E_) FAIL("%s: rows of %lld in the table of symbols, of %d in the one of places", path.c_str(), (long long)es[1], E_);
    for (int r = 0; r < n_token_; r++) std::copy_n(emb_.begin() + (size_t)r * es[1], E_, emb_.begin() + (size_t)r * E_);
    emb_.resize((size_t)n_token_ * E_);
  }
  pos_ = l.f("bert", "embeddings.position_embeddings.weight");
  max_pos_ = (int)(pos_.size() / E_);
  const bool typed = !st.is_gguf() || st.has("bert.embeddings.token_type_embeddings.weight");
  const std::vector<float> type = typed ? l.f("bert", "embeddings.token_type_embeddings.weight") : std::vector<float>(E_, 0.f);
  for (size_t i = 0; i < pos_.size(); i++) pos_[i] += type[i % E_];
  en_w_ = l.f("bert", "embeddings.LayerNorm.weight"); en_b_ = l.f("bert", "embeddings.LayerNorm.bias");
  map_ = l.linear("bert", "encoder.embedding_hidden_mapping_in");
  if (map_.cout != 64 * A_) FAIL("%s: heads of %d values in PL-BERT (64 expected)", path.c_str(), map_.cout / std::max(A_, 1));
  {
    std::vector<float> w, b;
    for (const char* n : {"attention.query", "attention.key", "attention.value"}) {
      const std::vector<float> x = l.f("bert", al + n + ".weight"), y = l.f("bert", al + n + ".bias");
      w.insert(w.end(), x.begin(), x.end());
      b.insert(b.end(), y.begin(), y.end());
    }
    qkv_ = l.keep(make_linear1d(w, b, 3 * map_.cout, map_.cout));
  }
  o_ = l.linear("bert", al + "attention.dense");
  f1_ = l.linear("bert", al + "ffn");
  f2_ = l.linear("bert", al + "ffn_output");
  n1w_ = l.vec("bert", al + "attention.LayerNorm.weight"); n1b_ = l.vec("bert", al + "attention.LayerNorm.bias");
  n2w_ = l.vec("bert", al + "full_layer_layer_norm.weight"); n2b_ = l.vec("bert", al + "full_layer_layer_norm.bias");
  out_ = l.keep([&] {
    const std::string s = st.has("bert_encoder.module.weight") ? "bert_encoder.module" : "bert_encoder";
    const auto& sh = st.info(s + ".weight").shape;
    return make_linear1d(st.to_f32(s + ".weight"), st.to_f32(s + ".bias"), (int)sh[0], (int)sh[1]);
  }());
  D_ = out_.cout;

  // ---- prosody ----
  const std::string p = "predictor";
  S_ = (int)st.info(l.name(p, "text_encoder.lstms.1.fc.weight")).shape[1];
  for (int i = 0;; i++) {
    const std::string n = "text_encoder.lstms." + std::to_string(2 * i);
    if (!st.has(l.name(p, n + ".weight_ih_l0")) && !st.has(l.name(p, n + ".onnx_W"))) break;
    dur_.push_back(l.lstm(p, n + ".", true));
    dnorm_.push_back(l.styled(p, "text_encoder.lstms." + std::to_string(2 * i + 1)));
  }
  dur_.push_back(l.lstm(p, "lstm.", true));
  shared_ = l.lstm(p, "shared.", true);
  dproj_ = l.linear(p, "duration_proj.linear_layer");
  for (auto* s : {&f0_, &loud_}) {
    const std::string n = s == &f0_ ? "F0" : "N";
    float in = 1.f;
    s->resize(3);
    for (int i = 0; i < 3; i++) in = l.block((*s)[i], p, n + "." + std::to_string(i) + ".", i == 1, in);
    (s == &f0_ ? f0_proj_ : n_proj_) = l.conv(p, n + "_proj", 1, 1.f, in);
  }

  // ---- the words ----
  const std::string t = "text_encoder";
  sym_ = l.f(t, "embedding.weight");
  for (int i = 0; st.has(l.name(t, strf("cnn.%d.1.gamma", i))); i++) {
    Text x;
    x.c = l.conv(t, strf("cnn.%d.0", i));
    x.w = l.vec(t, strf("cnn.%d.1.gamma", i)); x.b = l.vec(t, strf("cnn.%d.1.beta", i));
    text_.push_back(std::move(x));
  }
  words_ = l.lstm(t, "lstm.", false);

  // ---- decoder ----
  const std::string d = "decoder", g = "generator.";
  for (auto* v : {&f0c_, &nc_}) {
    const std::string s = l.stem(d, v == &f0c_ ? "F0_conv" : "N_conv");
    std::vector<int64_t> sh;
    *v = weight_normed(st, s, sh);
    v->push_back(st.to_f32(s + ".bias")[0]);
    if (v->size() != 4) FAIL("%s: 3 taps expected", s.c_str());
  }
  asr_ = l.conv(d, "asr_res.0");
  dec_.resize(5);
  l.block(dec_[0], d, "encode.", false);
  for (int i = 0; i < 4; i++) l.block(dec_[i + 1], d, "decode." + std::to_string(i) + ".", i == 3);
  R_ = (int)rk.size();
  const int U = (int)rates.size();
  if (U != 2 || R_ != 3 || (int)ks.size() != U || (int)rd.size() != R_ || n_fft != kern::kSrcTaps || hop != kern::kSrcHop) FAIL("%s: an iSTFTNet of another shape than Kokoro's", path.c_str());
  scale_ = hop;
  for (int r : rates) scale_ *= r;
  for (int i = 0; i < U; i++) {
    int s = 1;
    for (int j = i + 1; j < U; j++) s *= rates[j];
    const std::string n = std::to_string(i);
    nconv_.push_back(l.conv(d, g + "noise_convs." + n, 1, 1.f, 1.f, s, s > 1 ? (s + 1) / 2 : 0));
    nres_.push_back(l.res(g + "noise_res." + n + ".", {1, 3, 5}));
    // (behind the first stage: its input is the sum of three)
    const std::string up = l.stem(d, g + "ups." + n);
    std::vector<int64_t> sh;
    std::vector<float> w = weight_normed(st, up, sh);
    if (i) scale(w, 1.f / (float)R_);
    ups_.push_back(l.keep(make_tconv1d(w, st.to_f32(up + ".bias"), (int)sh[0], (int)sh[1], (int)sh[2], rates[i], (ks[i] - rates[i]) / 2, (ks[i] - rates[i]) / 2 * 2)));
    for (int j = 0; j < R_; j++) rb_.push_back(l.res(g + "resblocks." + std::to_string(i * R_ + j) + ".", rd[j]));
  }
  post_ = l.conv(d, g + "conv_post", 1, 1.f, 1.f / (float)R_);
  src_w_ = l.f(d, g + "m_source.l_linear.weight");
  src_b_ = l.f(d, g + "m_source.l_linear.bias")[0];
  if (src_w_.size() != (size_t)kern::kSrcH) FAIL("%s: a source of %zu harmonics", path.c_str(), src_w_.size());
  const std::vector<float> h = hann_window(n_fft);
  std::vector<float> win((size_t)2 * kern::kSrcBins * n_fft);
  for (int k = 0; k < kern::kSrcBins; k++)
    for (int i = 0; i < n_fft; i++) {
      win[(size_t)k * n_fft + i] = (float)(h[i] * std::cos(2 * kPi * k * i / n_fft));
      win[(size_t)(kern::kSrcBins + k) * n_fft + i] = (float)(-h[i] * std::sin(2 * kPi * k * i / n_fft));
    }
  win_ = upload(win, false);
  // the inverse: the window, the transform and the envelope of a place in the middle in one table; at both ends three frames of four reach
  std::vector<float> inv((size_t)n_fft * n_fft), ends(2 * hop);
  auto env = [&](int r, int from, int to) { double s = 0; for (int f = from; f < to; f++) s += (double)h[r + f * hop] * h[r + f * hop]; return s; };
  for (int i = 0; i < n_fft; i++) {
    const double e = h[i] / (n_fft * env(i % hop, 0, 4));
    for (int k = 0; k < kern::kSrcBins; k++) inv[(size_t)i * n_fft + k] = (float)(e * (k == 0 || k == n_fft / 2 ? 1 : 2) * std::cos(2 * kPi * k * i / n_fft));
    for (int k = 1; k < kern::kSrcBins - 1; k++) inv[(size_t)i * n_fft + kern::kSrcBins + k - 1] = (float)(-2 * e * std::sin(2 * kPi * k * i / n_fft));
  }
  for (int j = 0; j < hop; j++) {
    ends[j] = (float)(env(j, 0, 4) / env(j, 0, 3));         // (the frame before the first would have had places 15 .. 19)
    ends[hop + j] = (float)(env(j, 0, 4) / env(j, 1, 4));
  }
  itab_ = upload(inv, false);
  iends_ = upload(ends, false);
  bytes_ += win_.size() + itab_.size() + iends_.size();
}

// ---------------- what a style makes ----------------
struct Kokoro::Numbers {
  DBuf dev;
  size_t each = 0, bias = 0;
  const float* of(int k, const Fc& f) const { return dev.as<float>() + (size_t)k * each + f.at; }
  const float* biases(int k, const Lstm& l) const { return dev.as<float>() + (size_t)k * each + bias + l.at; }
};

Kokoro::Numbers Kokoro::numbers(const std::vector<const float*>& styles) const {
  Numbers n;
  n.bias = numbers_;
  n.each = (numbers_ + biases_ + 63) / 64 * 64;
  std::vector<float> v(n.each * styles.size(), 0.f);
  auto rows = [&](const Fc& f, const float* s, int from, int to, const float* b, float* y) {
    for (int r = from; r < to; r++) {
      const float* w = &f.w[(size_t)r * S_];
      float a[8] = {};
      for (int i = 0; i + 8 <= S_; i += 8)
        for (int j = 0; j < 8; j++) a[j] += w[i + j] * s[i + j];
      float q = 0;
      for (int i = S_ / 8 * 8; i < S_; i++) q += w[i] * s[i];
      y[r - from] = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7])) + q + b[r];
    }
  };
  for (size_t k = 0; k < styles.size(); k++) {
    float* to = v.data() + k * n.each;
    const float *dec = styles[k], *pro = dec + S_;
    auto styled = [&](const Styled& x, const float* s) {  // [1 + gamma | beta]
      const int C = x.C;
      float *g = to + x.fc.at, *b = g + ((size_t)C + kern::kConv1dPad + 15) / 16 * 16;
      rows(x.fc, s, 0, C, x.fc.b.data(), g);
      for (int i = 0; i < C; i++) g[i] += 1.f;
      rows(x.fc, s, C, 2 * C, x.fc.b.data(), b);
    };
    for (auto& x : dnorm_) styled(x, pro);
    for (auto* s : {&f0_, &loud_}) for (auto& b : *s) styled(b.n1, pro), styled(b.n2, pro);
    for (auto& b : dec_) styled(b.n1, dec), styled(b.n2, dec);
    for (auto* s : {&nres_, &rb_}) for (auto& r : *s) for (auto& u : r.u) styled(u.n1, dec), styled(u.n2, dec);
    auto lstm = [&](const Lstm& l) {
      float* b = to + numbers_ + l.at;
      if (l.style.n) rows(l.style, pro, 0, l.style.n, l.b.data(), b);
      else std::copy(l.b.begin(), l.b.end(), b);
    };
    for (auto& l : dur_) lstm(l);
    lstm(shared_);
    lstm(words_);
  }
  n.dev = upload(v);
  return n;
}

// ---------------- pieces ----------------
void Kokoro::bert(const std::vector<int>& ids, float* out) const {
  hipStream_t st = st_main();
  const int T = (int)ids.size(), D = map_.cout, F = f1_.cout;
  const int64_t n = (int64_t)D * T;
  std::vector<float> e((size_t)map_.cin * T, 0.f);
  for (int i = 0; i < T; i++) {
    std::vector<double> v(E_);
    double m = 0, q = 0;
    for (int c = 0; c < E_; c++) m += v[c] = emb_[(size_t)ids[i] * E_ + c] + pos_[(size_t)i * E_ + c];
    m /= E_;
    for (double x : v) q += (x - m) * (x - m);
    const double s = 1.0 / std::sqrt(q / E_ + 1e-12);
    for (int c = 0; c < E_; c++) e[(size_t)c * T + i] = (float)((v[c] - m) * s * en_w_[c] + en_b_[c]);
  }
  DBuf x = upload(e), h = floats(n), h2 = floats(n), qkv = floats(3 * n), o = floats(n), f = floats((int64_t)F * T);
  kern::Conv1dStep c = map_.step(x.as<float>(), 1, T);
  c.y = h.as<float>();
  run_conv1d(c);
  for (int l = 0; l < layers_; l++) {
    c = qkv_.step(h.as<float>(), 1, T);
    c.y = qkv.as<float>();
    run_conv1d(c);
    kern::Attn1d a;
    a.q = qkv.as<float>(); a.k = a.q + n; a.v = a.k + n; a.o = o.as<float>(); a.T = T; a.H = A_; a.d = 64; a.scale = 0.125f;
    a.free = sched::free_rounding(sched::Free::Attn);
    kern::attn1d(a, st);
    c = o_.step(o.as<float>(), 1, T);
    c.resid = h.as<float>(); c.y = h2.as<float>();
    run_conv1d(c);
    layer_norm(h2.as<float>(), D, T, n1w_.as<float>(), n1b_.as<float>(), 1e-12f, h.as<float>());
    c = f1_.step(h.as<float>(), 1, T);
    c.y = f.as<float>();
    run_conv1d(c);
    kern::gelu_tanh1d(f.as<float>(), f.as<float>(), (int64_t)F * T, st);
    c = f2_.step(f.as<float>(), 1, T);
    c.resid = h.as<float>(); c.y = h2.as<float>();
    run_conv1d(c);
    layer_norm(h2.as<float>(), D, T, n2w_.as<float>(), n2b_.as<float>(), 1e-12f, h.as<float>());
  }
  t("bert", h.as<float>(), n);
  c = out_.step(h.as<float>(), 1, T);
  c.y = out;
  run_conv1d(c);
}

// x[k] [in.cin][T[k]] -> y[k] [2 H][T[k]]
void Kokoro::lstm(const Lstm& l, const std::vector<const float*>& x, const std::vector<int>& T, const Numbers& num, const std::vector<float*>& y) const {
  const int H = l.H, W = 8 * H;
  int rows = 0;
  for (int v : T) rows += v;
  DBuf g = floats((int64_t)rows * W);
  std::vector<kern::LstmUnit> u;
  int at = 0;
  float* base = y[0];
  for (float* p : y) base = std::min(base, p);
  for (size_t k = 0; k < x.size(); at += T[k++]) {
    kern::Conv1dStep c = l.in.step(x[k], 1, T[k]);
    c.b = num.biases((int)k, l); c.rows = true; c.y = g.as<float>() + (int64_t)at * W;
    run_conv1d(c);
    for (int d = 0; d < 2; d++) u.push_back({at, T[k], d, d, (int64_t)(y[k] - base) + (int64_t)d * H * T[k], T[k]});
  }
  DBuf units = upload(u);
  kern::Lstm1d a;
  a.g = g.as<float>(); a.ldg = W; a.w = l.w.as<float>();
  a.units = units.as<kern::LstmUnit>(); a.U = (int)u.size(); a.H = H; a.rows = rows; a.y = base;
  DBuf h(kern::lstm_scratch(a));
  a.h = h.as<float>();
  sched::recur_plan(a);
  kern::lstm1d(a, st_main());
}

void Kokoro::norm(const Styled& s, const float* gb, const float* x, int T, float* y, kern::StyleAct act, const DBuf* ab, float slope) const {
  kern::StyleNorm1d a;
  a.x = x; a.y = y; a.C = s.C; a.T = T; a.eps = s.eps; a.act = (int)act; a.a = slope; a.ab = ab ? ab->as<float>() : nullptr;
  a.g = gb + s.fc.at; a.b = a.g + ((size_t)s.C + kern::kConv1dPad + 15) / 16 * 16;
  kern::style_norm1d(a, st_main());
}

DBuf Kokoro::block(const Block& b, const float* gb, const float* x, int T, float leak) const {
  hipStream_t st = st_main();
  const int I = b.n1.C, O = b.n2.C, N = b.up ? 2 * T : T;
  DBuf a = planes(I, T), h = planes(O, N), h2 = planes(O, N), s, y = planes(O, N);
  norm(b.n1, gb, x, T, a.as<float>(), kern::StyleAct::Leaky, nullptr, 0.2f);
  if (b.up) {
    DBuf up = planes(I, N);
    kern::dw_up2(a.as<float>(), I, T, b.pw.as<float>(), b.pb.as<float>(), up.as<float>(), st);
    a = std::move(up);
  }
  kern::Conv1dStep c = b.c1.step(a.as<float>(), 1, N);
  c.y = h.as<float>();
  run_conv1d(c);
  norm(b.n2, gb, h.as<float>(), N, h2.as<float>(), kern::StyleAct::Leaky, nullptr, 0.2f);
  const float* resid = x;
  if (b.sc.cout) {
    s = floats((int64_t)O * N);
    c = b.sc.step(x, 1, T);
    c.y = s.as<float>();
    run_conv1d(c);
    resid = s.as<float>();
  }
  c = b.c2.step(h2.as<float>(), 1, N);
  c.resid = resid;
  if (leak) { c.act = kern::Act1d::Leaky; c.cap = leak; c.sy = y.as<float>(); }
  else c.y = y.as<float>();
  run_conv1d(c);
  return y;
}

DBuf Kokoro::res(const Res& r, const float* gb, const float* in, int T) const {
  const int C = r.u[0].n1.C;
  const int64_t n = (int64_t)C * T;
  DBuf a = floats(n), h = floats(n), y = floats(n), y2 = floats(n);
  const float* x = in;
  for (const Unit& u : r.u) {
    norm(u.n1, gb, x, T, a.as<float>(), kern::StyleAct::Snake, &u.a1);
    kern::Conv1dStep c = u.c1.step(a.as<float>(), 1, T);
    c.y = h.as<float>();
    run_conv1d(c);
    norm(u.n2, gb, h.as<float>(), T, a.as<float>(), kern::StyleAct::Snake, &u.a2);
    c = u.c2.step(a.as<float>(), 1, T);
    c.resid = x; c.y = y.as<float>();
    run_conv1d(c);
    x = y.as<float>();
    std::swap(y, y2);
  }
  return y2;
}

std::vector<float> Kokoro::curve(const std::vector<Block>& b, const Conv1dLayer& proj, const float* gb, const float* x, int F) const {
  DBuf h = block(b[0], gb, x, F);
  h = block(b[1], gb, h.as<float>(), F);
  h = block(b[2], gb, h.as<float>(), 2 * F);
  DBuf y = floats(2 * F);
  kern::Conv1dStep c = proj.step(h.as<float>(), 1, 2 * F);
  c.y = y.as<float>();
  run_conv1d(c);
  return download<float>(y.as<float>(), 2 * F);
}

size_t Kokoro::work(int frames) const {
  // the second stage: seven planes of its width (a residual block's four, the sums before it), two of the first's
  const int64_t T = (int64_t)frames * scale_ * 2 / kern::kSrcHop + 1, T0 = T / 6;
  return (size_t)(4 * (T * ups_[1].cout * 9 + T0 * ups_[0].cout * 6)) + (64ull << 20);
}

void Kokoro::speak(const std::vector<Request>& q, const On& on) const {
  hipStream_t st = st_main();
  const int n = (int)q.size();
  std::vector<int> T;
  std::vector<const float*> styles;
  int rows = 0;
  for (auto& r : q) {
    if (r.ids.size() < 2 || (int)r.ids.size() > max_pos_) FAIL("%zu phonemes: Kokoro takes up to %d at once", r.ids.size() - std::min<size_t>(2, r.ids.size()), max_pos_ - 2);
    for (int i : r.ids) if (i < 0 || i >= n_token_) FAIL("phoneme %d of a table of %d", i, n_token_);
    if ((int)r.style.size() != 2 * S_) FAIL("a voice of %zu values, the model reads %d", r.style.size(), 2 * S_);
    if (!(r.speed > 0)) FAIL("a speed above 0 expected");
    T.push_back((int)r.ids.size());
    styles.push_back(r.style.data());
    rows += T.back();
  }
  const Numbers num = numbers(styles);
  // planes of all requests one behind the other
  auto split = [&](DBuf& b, int C, const std::vector<int>& L) {
    std::vector<float*> p;
    int64_t at = 0;
    for (int l : L) { p.push_back(b.as<float>() + at * C); at += l; }
    return p;
  };
  auto as_in = [](const std::vector<float*>& p) { return std::vector<const float*>(p.begin(), p.end()); };
  DBuf x = floats((int64_t)D_ * rows), y = floats((int64_t)D_ * rows);
  auto px = split(x, D_, T), py = split(y, D_, T);
  for (int k = 0; k < n; k++) { bert(q[k].ids, px[k]); t("d_en", px[k], (size_t)D_ * T[k]); }
  for (size_t l = 0; l + 1 < dur_.size(); l++) {
    lstm(dur_[l], as_in(px), T, num, py);
    for (int k = 0; k < n; k++) {
      const float* g = num.of(k, dnorm_[l].fc);
      layer_norm(py[k], D_, T[k], g, g + ((size_t)D_ + kern::kConv1dPad + 15) / 16 * 16, 1e-5f, px[k]);
    }
  }
  for (int k = 0; k < n; k++) t("d", px[k], (size_t)D_ * T[k]);
  lstm(dur_.back(), as_in(px), T, num, py);
  DBuf dp = floats((int64_t)rows * dproj_.cout);
  for (int k = 0, at = 0; k < n; at += T[k++]) {
    kern::Conv1dStep c = dproj_.step(py[k], 1, T[k]);
    c.y = dp.as<float>() + (int64_t)at * dproj_.cout;
    run_conv1d(c);
  }
  const std::vector<float> dl = download<float>(dp.as<float>(), (size_t)rows * dproj_.cout);
  std::vector<Speech> out(n);
  std::vector<int> F(n, 0), idx;
  int frames = 0;
  for (int k = 0, at = 0; k < n; at += T[k++]) {
    for (int i = 0; i < T[k]; i++) {
      double s = 0;
      for (int j = 0; j < dproj_.cout; j++) s += 1.0 / (1.0 + std::exp(-(double)dl[(size_t)at * dproj_.cout + (size_t)j * T[k] + i]));
      const int d = std::max(1, (int)std::nearbyint((double)((float)s / q[k].speed)));
      out[k].frames.push_back(d);
      idx.insert(idx.end(), d, i);
      F[k] += d;
    }
    frames += F[k];
  }
  DBuf di = upload(idx);
  // the prosody of every frame
  DBuf en = floats((int64_t)D_ * frames), ph = floats((int64_t)D_ * frames);
  auto pe = split(en, D_, F), pp = split(ph, D_, F);
  for (int k = 0, at = 0; k < n; at += F[k++]) kern::take1d(px[k], D_, T[k], di.as<int>() + at, F[k], pe[k], st);
  lstm(shared_, as_in(pe), F, num, pp);
  // the words
  for (int k = 0; k < n; k++) {
    std::vector<float> e((size_t)D_ * T[k]);
    for (int i = 0; i < T[k]; i++)
      for (int c = 0; c < D_; c++) e[(size_t)c * T[k] + i] = sym_[(size_t)q[k].ids[i] * D_ + c];
    DBuf h = upload(e), h2 = floats((int64_t)D_ * T[k]);
    for (size_t l = 0; l < text_.size(); l++) {
      kern::Conv1dStep c = text_[l].c.step(h.as<float>(), 1, T[k]);
      c.y = h2.as<float>();
      run_conv1d(c);
      layer_norm(h2.as<float>(), D_, T[k], text_[l].w.as<float>(), text_[l].b.as<float>(), 1e-5f, h.as<float>());
      kern::point1d(kern::Point1d::Leaky, 0.2f, h.as<float>(), l + 1 == text_.size() ? px[k] : h.as<float>(), (int64_t)D_ * T[k], st);
    }
  }
  lstm(words_, as_in(px), T, num, py);

  for (int k = 0, at = 0; k < n; at += F[k++]) {
    const float* gb = num.of(k, Fc());
    const int f = F[k];
    t("prosody", pp[k], (size_t)D_ * f);
    std::vector<float> f0 = curve(f0_, f0_proj_, gb, pp[k], f);
    const std::vector<float> loud = curve(loud_, n_proj_, gb, pp[k], f);
    if (tap) { DBuf a = upload(f0), b = upload(loud); t("f0", a.as<float>(), f0.size()); t("n", b.as<float>(), loud.size()); }
    if (q[k].pitch) {
      if (q[k].pitch->size() != f0.size()) FAIL("a pitch of %zu values for %zu", q[k].pitch->size(), f0.size());
      f0 = *q[k].pitch;
    }
    // what the decoder reads of both, a value a frame
    std::vector<float> two((size_t)2 * f);
    for (int j = 0; j < 2; j++) {
      const std::vector<float>&w = j ? nc_ : f0c_, &v = j ? loud : f0;
      for (int i = 0; i < f; i++) {
        double s = w[3];
        for (int m = 0; m < 3; m++) if (const int a = 2 * i - 1 + m; a >= 0 && a < 2 * f) s += (double)w[m] * v[a];
        two[(size_t)j * f + i] = (float)s;
      }
    }
    DBuf d2 = upload(two), h = planes(D_ + 2, f);
    kern::take1d(py[k], D_, T[k], di.as<int>() + at, f, h.as<float>(), st);
    t("asr", h.as<float>(), (size_t)D_ * f);
    auto beside = [&](DBuf& b, int C) { hipMemcpyAsync(b.as<float>() + (int64_t)C * f, d2.get(), (size_t)2 * f * 4, hipMemcpyDeviceToDevice, st); };
    beside(h, D_);
    const int A = asr_.cout;
    DBuf words = floats((int64_t)A * f);
    kern::Conv1dStep c = asr_.step(h.as<float>(), 1, f);
    c.y = words.as<float>();
    run_conv1d(c);
    h = block(dec_[0], gb, h.as<float>(), f);
    t("dec0", h.as<float>(), (size_t)dec_[0].n2.C * f);
    for (int i = 1; i < 5; i++) {
      const int C = dec_[i - 1].n2.C;
      DBuf in = planes(C + A + 2, f);
      hipMemcpyAsync(in.get(), h.get(), (size_t)C * f * 4, hipMemcpyDeviceToDevice, st);
      hipMemcpyAsync(in.as<float>() + (int64_t)C * f, words.get(), (size_t)A * f * 4, hipMemcpyDeviceToDevice, st);
      beside(in, C + A);
      h = block(dec_[i], gb, in.as<float>(), f, i == 4 ? 0.1f : 0.f);
    }
    t("dec4", h.as<float>(), (size_t)dec_[4].n2.C * 2 * f);

    // ---- the source: its phase as turns, kept exactly on the host ----
    const int Q = 2 * f;
    std::vector<float> tab((size_t)(Q + 1) * kern::kSrcRow, 0.f);
    double turn[kern::kSrcH] = {};
    for (int i = 0; i <= Q; i++) {
      float* r = &tab[(size_t)i * kern::kSrcRow];
      for (int m = 0; m < kern::kSrcH; m++) {
        double rad = 0;
        if (i < Q) {
          rad = (double)(f0[i] * (float)(m + 1)) / kRate;
          rad -= std::floor(rad);
        }
        if (i == 0) turn[m] = rad;  // (up to the middle of the first frame: its own phase)
        const double base = turn[m] * scale_;
        r[m] = (float)(base - std::rint(base));
        r[10 + m] = i == 0 || i == Q ? 0.f : (float)rad;
        if (i > 0) { turn[m] += rad; turn[m] -= std::floor(turn[m]); }
      }
      r[19] = i < Q && f0[i] > 10.f ? 1.f : 0.f;
    }
    DBuf dt = upload(tab), dz;
    kern::HarmonicSource s;
    s.p = dt.as<float>(); s.win = win_.as<float>(); s.bias = src_b_; s.F = Q; s.hop = scale_;
    double ww = 0;
    for (int m = 0; m < kern::kSrcH; m++) { s.w[m] = 0.1f * src_w_[m]; ww += (double)src_w_[m] * src_w_[m]; }
    s.s1 = (float)(0.003 * std::sqrt(ww)); s.s0 = (float)(0.1 / 3 * std::sqrt(ww));
    s.seed[0] = (uint32_t)q[k].seed; s.seed[1] = (uint32_t)(q[k].seed >> 32);  // (never the place in the batch: a piece sounds the same alone)
    if (q[k].noise) {
      if (q[k].noise->size() != (size_t)Q * scale_) FAIL("noise of %zu samples for %d", q[k].noise->size(), Q * scale_);
      dz = upload(*q[k].noise);
      s.z = dz.as<float>();
    }
    const int L2 = Q * scale_ / kern::kSrcHop + 1;
    DBuf har = planes(2 * kern::kSrcBins, L2);
    s.y = har.as<float>(); s.ldy = L2;
    kern::harmonic_source(s, st);
    t("har", har.as<float>(), (size_t)2 * kern::kSrcBins * L2);
    if (q[k].source) {
      if (q[k].source->size() != (size_t)2 * kern::kSrcBins * L2) FAIL("a source of %zu values", q[k].source->size());
      h2d(har.get(), q[k].source->data(), q[k].source->size() * 4);
    }

    // ---- iSTFTNet ----
    int L = Q;
    for (size_t i = 0; i < ups_.size(); i++) {
      const bool last = i + 1 == ups_.size();
      const int C = ups_[i].cout, N = ups_[i].out_len(L) + (last ? 1 : 0);
      const int64_t m = (int64_t)C * N;
      DBuf src = floats(m), sum = floats(m);
      c = nconv_[i].step(har.as<float>(), 1, L2);
      if (c.N != N) FAIL("Kokoro's source has %d places for %d", c.N, N);
      c.y = src.as<float>();
      run_conv1d(c);
      src = res(nres_[i], gb, src.as<float>(), N);
      c = ups_[i].step(h.as<float>(), 1, L);
      if (last) {
        DBuf v = floats((int64_t)C * (N - 1));
        c.y = v.as<float>();
        run_conv1d(c);
        kern::mirror_add1d(v.as<float>(), src.as<float>(), C, N - 1, sum.as<float>(), st);
      } else {
        c.resid = src.as<float>(); c.y = sum.as<float>();
        run_conv1d(c);
      }
      src.reset();
      t(i ? "up1" : "up0", sum.as<float>(), m);
      DBuf r0 = res(rb_[i * R_], gb, sum.as<float>(), N), r1 = res(rb_[i * R_ + 1], gb, sum.as<float>(), N), r2 = res(rb_[i * R_ + 2], gb, sum.as<float>(), N);
      kern::sum3_leaky1d(r0.as<float>(), r1.as<float>(), r2.as<float>(), last ? 0.01f : 0.1f, sum.as<float>(), m, st);
      h = std::move(sum);
      L = N;
    }
    DBuf p = floats((int64_t)post_.cout * L), wav = floats((int64_t)Q * scale_);
    c = post_.step(h.as<float>(), 1, L);
    c.y = p.as<float>();
    run_conv1d(c);
    t("post", p.as<float>(), (size_t)post_.cout * L);
    kern::sine_istft1d({p.as<float>(), L, itab_.as<float>(), iends_.as<float>(), wav.as<float>()}, st);
    out[k].samples = download<float>(wav.as<float>(), (size_t)Q * scale_);
    if (on && !on(k, out[k])) return;
    out[k] = Speech();
  }
}

}  // namespace korat
