// OmniVoice, see omnivoice.h.
#include "models/omnivoice.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include "core/os.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ops.h"

namespace korat {

namespace {
constexpr int HD = 128;
int up16(int n) { return (n + 15) / 16 * 16; }
}  // namespace

// ---------------- codec ----------------
bool HiggsAudioDecoder::is_higgs(const SafeTensors& st) {
  DacDecoder::Names n;
  return st.has("quantizer.quantizers.0.codebook.embed") && st.has("fc2.weight") && DacDecoder::names_of(st, "acoustic_decoder.", n);
}

void HiggsAudioDecoder::load(const std::string& path) {
  unload();
  Timer t;
  SafeTensors st(path);
  if (!is_higgs(st)) FAIL("%s is not a Higgs audio tokenizer v2", path.c_str());
  std::vector<std::vector<float>> books;
  std::vector<RvqTable::Mat> proj;
  auto mat = [&](const std::string& p) {
    RvqTable::Mat m;
    const TInfo& ti = st.info(p + ".weight");
    m.n = (int)ti.shape[0]; m.k = (int)ti.shape[1];
    m.w = st.to_f32(p + ".weight");
    if (st.has(p + ".bias")) m.b = st.to_f32(p + ".bias");
    return m;
  };
  int V = 0;
  for (int q = 0;; q++) {
    const std::string p = strf("quantizer.quantizers.%d.", q);
    if (!st.has(p + "codebook.embed")) break;
    V = (int)st.info(p + "codebook.embed").shape[0];
    books.push_back(st.to_f32(p + "codebook.embed"));
    proj.push_back(st.has(p + "project_out.weight") ? mat(p + "project_out") : RvqTable::Mat{});
  }
  rvq_.build(books, V, proj, mat("fc2"));
  dac_.load(st, "acoustic_decoder.", false, true);
  if (dac_.in_channels() != rvq_.D) FAIL("%s: codebooks of width %d before a decoder of %d", path.c_str(), rvq_.D, dac_.in_channels());
  sync();
  bytes_ = dac_.bytes() + rvq_.table.size();
  LOGI("Higgs audio decoder loaded from %s: %d codebooks of %d, %d samples a frame, %.0f MB, %.0f ms", path.c_str(), rvq_.Q, V, dac_.hop(),
       bytes_ / 1048576.0, t.ms());
}

std::vector<float> HiggsAudioDecoder::decode(const std::vector<int>& codes, int T) const {
  if (!loaded()) FAIL("the audio decoder is not loaded");
  if (T <= 0 || codes.size() != (size_t)T * rvq_.Q) FAIL("%zu codes for %d frames of %d", codes.size(), T, rvq_.Q);
  for (int c : codes)
    if (c < 0 || c >= rvq_.V) FAIL("audio code %d outside the codebook", c);
  DBuf c = upload(codes);
  DBuf z = rvq_.sum(c.as<int>(), T, true);
  DBuf y = dac_.decode(z.as<float>(), 1, T, false);
  return download<float>(y.get(), dac_.out_len(T));
}

// ---------------- LM ----------------
bool OmniVoice::is_omnivoice(const SafeTensors& st) {
  return st.has("audio_embeddings.weight") && st.has("audio_heads.weight") && st.has("llm.embed_tokens.weight");
}

void OmniVoice::load(const std::string& path0, const WConv& conv, size_t budget, const std::string& codec, const std::vector<LoraSpec>& loras) {
  unload();
  Timer t;
  const std::string path = os::is_dir(path0) ? path0 + "/model.safetensors" : path0;
  auto stp = std::make_shared<SafeTensors>(path);
  const SafeTensors& st = *stp;
  if (!is_omnivoice(st)) FAIL("%s is not OmniVoice", path.c_str());
  add_speech_loras(*stp, loras, {""});
  auto pre = [](int i) { return strf("llm.layers.%d.", i); };
  emb_.open(st, "llm.embed_tokens.weight");
  D_ = emb_.cols;
  int n = 0;
  while (st.has(pre(n) + "input_layernorm.weight")) n++;
  H_ = linear_nk(st, pre(0) + "self_attn.q_proj").first / HD;
  HK_ = linear_nk(st, pre(0) + "self_attn.k_proj").first / HD;
  F_ = linear_nk(st, pre(0) + "mlp.up_proj").first;
  if (H_ % 2 || HK_ % 2 || H_ % HK_) FAIL("%s: %d query heads with %d key-value heads of %d", path.c_str(), H_, HK_, HD);
  const int cells = (int)st.info("audio_embeddings.weight").shape[0];
  Q_ = st.has("codebook_layer_offsets") ? (int)st.info("codebook_layer_offsets").numel() : 8;
  V_ = cells / Q_;
  if (Q_ * V_ != cells) FAIL("%s: %d audio embeddings for %d codebooks", path.c_str(), cells, Q_);
  conv_ = conv;
  layers_.resize(n);

  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = budget;
  if (budget == 0) fit.force = n;
  fit.what = "OmniVoice";
  RowPlace qkv, glu, any;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::Swiglu;
  std::vector<std::vector<LinearSpec>> specs;
  std::vector<std::vector<Linear*>> lins;
  for (int i = 0; i < n; i++) {
    Layer& L = layers_[i];
    const std::string a = pre(i) + "self_attn.", m = pre(i) + "mlp.";
    specs.push_back({{{a + "q_proj", a + "k_proj", a + "v_proj"}, false, qkv}, {{a + "o_proj"}, false, any}, {{m + "gate_proj", m + "up_proj"}, false, glu},
                     {{m + "down_proj"}, false, any}});
    lins.push_back({&L.qkv, &L.o, &L.gate_up, &L.down});
  }
  stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)),
               datapath::UnitStack::plan(block_bytes(st, "llm.layers.", n, conv), fit), true);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < n; i++) {
      Layer& L = layers_[i];
      stack_.load(i);
      L.n1 = load_vec_f32(st, pre(i) + "input_layernorm.weight");
      L.n2 = load_vec_f32(st, pre(i) + "post_attention_layernorm.weight");
      L.qn = load_vec_f32(st, pre(i) + "self_attn.q_norm.weight");
      L.kn = load_vec_f32(st, pre(i) + "self_attn.k_norm.weight");
    }
    norm_ = load_vec_f32(st, "llm.norm.weight");
  }
  batch.wait();
  sync();
  stack_.finish();
  audio_emb_ = upload(st.to_f32("audio_embeddings.weight"), false);
  heads_ = load_linear(st, "audio_heads", conv, false);
  if (heads_.N != cells || heads_.K != D_) FAIL("%s: unexpected audio heads", path.c_str());
  sync();
  bytes_ = stack_.slot_bytes() + audio_emb_.size() + heads_.bytes();
  for (auto& L : layers_)
    for (Linear* l : {&L.qkv, &L.o, &L.gate_up, &L.down}) bytes_ += l->bytes();
  st_ = stp;
  loaded_ = true;
  LOGI("OmniVoice loaded from %s: %d layers (%d streamed), width %d, %d / %d heads, %s, %.2f GiB on GPU, %.0f ms", path.c_str(), n,
       stack_.n_streamed(), D_, H_, HK_, mode_desc().c_str(), bytes_ / 1073741824.0, t.ms());
  std::string c = codec;
  if (c.empty()) c = path.substr(0, path.find_last_of('/') + 1) + "audio_tokenizer/model.safetensors";
  if (os::is_dir(c)) c += "/model.safetensors";
  codec_.load(c);
  if (codec_.books() != Q_) FAIL("%s: %d codebooks for a model of %d", c.c_str(), codec_.books(), Q_);
}

void OmniVoice::unload() {
  stack_.clear();
  layers_.clear();
  audio_emb_.reset();
  norm_.reset();
  heads_ = Linear();
  codec_.unload();
  st_.reset();
  bytes_ = 0;
  loaded_ = false;
}

std::string OmniVoice::mode_desc() const {
  if (layers_.empty()) return "";
  std::string s = prec_desc(layers_[0].gate_up, p_);
  if (const int ns = stack_.n_streamed()) s += strf(", %d/%zu layers streamed", ns, layers_.size());
  return s;
}

OmniVoice::Pass OmniVoice::prepare(const Request& r, bool guided) {
  if (!loaded_) FAIL("OmniVoice not loaded");
  if (r.T <= 0 || r.ref.size() % Q_) FAIL("OmniVoice: %d frames asked for, %zu codes of a voice", r.T, r.ref.size());
  Pass s;
  s.P = (int)r.text.size(); s.R = (int)(r.ref.size() / Q_); s.T = r.T;
  s.C = s.P + s.R + s.T;
  s.guided = guided;
  s.S = guided ? up16(s.C) : s.C;
  // (the rows alone end on a multiple of 16 too: zeros, so that the keys behind them are)
  s.M = guided ? s.S + up16(s.T) : s.C;
  std::vector<float> e((size_t)std::max(s.P, 1) * D_, 0.f);
  std::vector<int> row(s.M, -1);
  for (int i = 0; i < s.P; i++) {
    if (r.text[i] < 0 || r.text[i] >= emb_.rows) FAIL("OmniVoice: token id %d outside the vocabulary", r.text[i]);
    emb_.row(r.text[i], e.data() + (size_t)i * D_);
    row[i] = i;
  }
  s.text = upload(e);
  s.row = upload(row);
  s.codes.assign((size_t)s.M * Q_, -1);
  for (size_t i = 0; i < r.ref.size(); i++) {
    if (r.ref[i] < 0 || r.ref[i] >= V_) FAIL("OmniVoice: audio code %d outside the codebook", r.ref[i]);
    s.codes[(size_t)s.P * Q_ + i] = r.ref[i];
  }
  std::vector<float> cs((size_t)s.M * HD, 0.f);
  // theta^(-2 i / HD) of square roots and products alone: every machine rounds those alike, a power is another one here and there
  double by[HD / 2], root = 1.0 / (double)theta_;
  std::fill(by, by + HD / 2, 1.0);
  for (int bit = HD / 4; bit; bit /= 2) {
    root = std::sqrt(root);
    for (int i = 0; i < HD / 2; i++) if (i & bit) by[i] *= root;
  }
  for (int m = 0; m < s.M; m++) {
    const int pos = m < s.S || !guided ? m : m - s.S;
    for (int i = 0; i < HD / 2; i++) {
      const double a = pos * by[i];
      cs[(size_t)m * HD + 2 * i] = (float)std::cos(a);
      cs[(size_t)m * HD + 2 * i + 1] = (float)std::sin(a);
    }
  }
  s.cs = upload(cs);
  return s;
}

void OmniVoice::forward(Pass& s, DBuf& logits) {
  const int D = D_, H = H_, HK = HK_, W = H_ * HD, WK = HK_ * HD, M = s.M;
  const WT act = p_.act(layers_[0].qkv.wt);
  DBuf codes = upload(s.codes), x((size_t)M * D * 4);
  kern::CodeSum em;
  em.codes = codes.as<int>(); em.T = M; em.Q = Q_; em.table = audio_emb_.as<float>(); em.V = V_; em.D = D;
  em.row = s.row.as<int>(); em.rows = s.text.as<float>(); em.out = x.as<float>(); em.ldo = D;
  kern::code_sum(em, st_main());

  const int mpad = (M + 63) / 64 * 64;
  DBuf q((size_t)M * W * 2), o(act_in_bytes(M, W)), h(act_in_bytes(M, F_ + 128)), kt, vt;
  o.zero();
  std::vector<RowRun> calls{{0, s.C, false}};
  if (s.guided) calls.push_back({s.S, s.C, false});  // (the rows alone get the tiles of a run as long as the first: their tail stays 0)
  auto args = [&](int r0, int n, kern::Layout l) {
    kern::AttnArgs a{};
    a.q = q.as<bf16_t>() + (size_t)r0 * W; a.q_ts = W; a.q_hs = HD;
    a.v_trans = true;
    if (kt) { a.ka = kt.as<bf16_t>() + (size_t)r0 * WK; a.va = vt.as<bf16_t>() + r0; }
    a.a_ts = WK; a.a_hs = HD; a.lenA = n; a.a_vhs = (int64_t)HD * mpad; a.a_vds = mpad;
    a.kb = a.ka; a.vb = a.va; a.b_ts = WK; a.b_hs = HD; a.lenB = 0; a.b_vhs = a.a_vhs; a.b_vds = mpad;
    attn_out(a, o, W, HD, r0, l);
    a.Mq = n; a.heads = H; a.heads_per_kv = H / HK; a.d = HD; a.scale = 1.f / sqrtf((float)HD);
    return a;
  };
  RingTiles rt_tiles;
  QAct qa;
  for (size_t l = 0; l < layers_.size(); l++) {
    stack_.acquire((int)l);
    const Layer& L = layers_[l];
    const kern::Layout fo = act_in_layout(L.o, act, WT::BF16, false);
    quant_act(qa, x.get(), D, M, D, kern::Pro::RMSNormW, L.n1.as<float>(), eps_, L.qkv, act);
    if (l == 0) {
      const bool both = !s.guided || rt::attention_ring_produced(args(s.S, s.T, fo)) >= 0;
      rt_tiles.plan(args(0, s.C, fo), calls, both && qkv_gemm_fuses(L.qkv, qa, M, {}));
      if (rt_tiles.ring >= 0) {
        rt_tiles.buf.zero();
      } else {
        kt = DBuf((size_t)M * WK * 2);
        vt = DBuf((size_t)WK * mpad * 2);
        vt.zero();
      }
    }
    kern::QKVEpi e;
    e.H = H; e.Hk = HK; e.qw = L.qn.as<float>(); e.kw = L.kn.as<float>(); e.eps = eps_; e.cs = s.cs.as<float>(); e.rope_il = 0;
    e.q = q.as<bf16_t>(); e.ldq = W; e.ldk = WK;
    if (kt) { e.k = kt.as<bf16_t>(); e.vt = vt.as<bf16_t>(); e.vt_hs = (int64_t)HD * mpad; e.vt_ds = mpad; }
    rt_tiles.route(e, calls);
    linear_qkv_rows(L.qkv, qa, 0, M, e, {});
    rt_tiles.attend(args(0, s.C, fo), 0);
    if (s.guided) {
      const kern::AttnArgs a = args(s.S, s.T, fo);
      const int var = rt_tiles.ring >= 0 ? rt::attention_ring_produced(a) : -1;
      if (var >= 0) kern::attention_ring2(a, {rt_tiles.tiles + rt_tiles.item, kern::ring128_hs(s.C, false)}, {}, var, st_main());
      else rt::attention(a, st_main());
    }
    quant_act(qa, o.get(), W, M, W, kern::Pro::BF16, nullptr, 0.f, L.o, act, false, fo);
    kern::GemmOut go;
    go.out = x.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear(L.o, qa, go);
    quant_act(qa, x.get(), D, M, D, kern::Pro::RMSNormW, L.n2.as<float>(), eps_, L.gate_up, act);
    const bool h16 = act_for(L.down.wt, act) == WT::F16;
    const kern::Layout fh = act_in_layout(L.down, act, h16 ? WT::F16 : WT::BF16, false, &L.gate_up);
    const int64_t hl = fh == kern::Layout::Rows ? act_ld(L.down, h16 ? WT::F16 : WT::BF16) : F_;
    linear_glu_rows(L.gate_up, qa, 0, M, h.get(), hl, h16, kern::Glu::Silu, {}, fh);
    quant_act(qa, h.get(), hl, M, F_, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, L.down, act, false, fh);
    linear(L.down, qa, go);
    stack_.release((int)l);
    if (const char* dp = std::getenv("KORAT_OV_DUMP")) {  // every layer's rows appended (against the reference)
      const std::vector<float> v = download<float>(x.get(), (size_t)M * D);
      if (FILE* f = std::fopen(dp, l ? "ab" : "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
      }
    }
  }
  const int r0 = s.C - s.T, n = (s.guided ? s.S + s.T : s.C) - r0;
  if (logits.size() < (size_t)n * heads_.N * 4) logits = DBuf((size_t)n * heads_.N * 4);
  quant_act(qa, x.as<float>() + (size_t)r0 * D, D, n, D, kern::Pro::RMSNormW, norm_.as<float>(), eps_, heads_, act);
  kern::GemmOut go;
  go.out = logits.get(); go.ldo = heads_.N; go.mode = kern::OutMode::StoreF32;
  linear(heads_, qa, go);
}

void OmniVoice::logits(const Request& r, const std::vector<int>& codes, std::vector<float>& cond, std::vector<float>& uncond) {
  if (codes.size() != (size_t)r.T * Q_) FAIL("OmniVoice: %zu codes for %d frames", codes.size(), r.T);
  Pass s = prepare(r, true);
  std::copy(codes.begin(), codes.end(), s.codes.begin() + (size_t)(s.C - s.T) * Q_);
  std::copy(codes.begin(), codes.end(), s.codes.begin() + (size_t)s.S * Q_);
  DBuf l;
  forward(s, l);
  const size_t n = (size_t)s.T * heads_.N;
  cond = download<float>(l.get(), n);
  uncond = download<float>(l.as<float>() + (size_t)(s.S - s.C + s.T) * heads_.N, n);
}

std::vector<int> OmniVoice::schedule(int cells, const OmniVoiceParams& p) {
#pragma clang fp contract(off)
  // torch.linspace(0, 1, steps + 1) as its x86 builds round it (one fma), shifted, in fp32; the differences in fp64
  const int n = p.steps + 1;
  const float step = 1.f / (float)p.steps, a = (float)((double)p.t_shift - 1.0);
  std::vector<double> t(n);
  for (int i = 0; i < n; i++) {
    const float v = i < n / 2 ? step * (float)i : std::fmaf(-step, (float)(n - i - 1), 1.f);
    t[i] = (p.t_shift * v) / (a * v + 1.f);
  }
  std::vector<int> k(p.steps);
  int rem = cells;
  for (int i = 0; i < p.steps; i++) {
    k[i] = i + 1 == p.steps ? rem : std::min((int)std::ceil(cells * (t[i + 1] - t[i])), rem);
    rem -= k[i];
  }
  return k;
}

namespace {
// (a C library's fp32 logarithm is another one on another machine: in fp64, rounded once)
float log1(float x) { return (float)std::log((double)x); }
float gumbel(float u) { return -log1(-log1(u + 1e-10f) + 1e-10f); }
}  // namespace

std::vector<int> OmniVoice::generate(const Request& r, const OmniVoiceParams& p, TorchCpuGen& gen,
                                     const std::function<bool(int, const std::vector<int>&)>& on_step) {
  if (p.steps <= 0) FAIL("OmniVoice: %d steps", p.steps);
  const bool guided = p.guidance != 0.f;
  Pass s = prepare(r, guided);
  const int T = s.T, cells = T * Q_, mask = V_ - 1;
  std::vector<int> codes((size_t)cells, mask), tok, idx;
  const std::vector<int> sched = schedule(cells, p);
  DBuf lg, dt((size_t)cells * 4), ds((size_t)cells * 4);
  std::vector<float> noise(cells), score, u;
  // (torch's cells run book by book, ours frame by frame)
  auto cell = [&](int i) { return (i % T) * Q_ + i / T; };
  for (int i = 0; i < p.steps; i++) {
    if (sched[i] > 0) {
      std::copy(codes.begin(), codes.end(), s.codes.begin() + (size_t)(s.C - T) * Q_);
      if (guided) std::copy(codes.begin(), codes.end(), s.codes.begin() + (size_t)s.S * Q_);
      if (stand_in) {
        std::vector<float> v((size_t)(s.S - s.C + 2 * T) * heads_.N);
        stand_in(i, v.data(), v.data() + (size_t)(s.S - s.C + T) * heads_.N);
        lg = upload(v);
      } else {
        forward(s, lg);
      }
      kern::MaskScore m;
      m.c = lg.as<float>(); m.u = guided ? lg.as<float>() + (size_t)(s.S - s.C + T) * heads_.N : nullptr;
      m.T = T; m.Q = Q_; m.V = V_; m.g = p.guidance; m.mask = mask; m.token = dt.as<int>(); m.score = ds.as<float>();
      kern::mask_score(m, st_main());
      const bool pick = p.class_temperature > 0.f;
      if (pick) {  // the class drawn too, among the best tenth: on the host, its noise first
        const int K = (int)std::ceil(0.1 * V_);
        const std::vector<float> c = download<float>(m.c, (size_t)cells * V_), w = guided ? download<float>(m.u, (size_t)cells * V_) : c;
        tok = download<int>(dt.get(), cells);
        u.resize((size_t)cells * V_);
        gen.rand(u.data(), u.size());
        std::vector<float> v(V_);
        std::vector<int> o(V_);
        for (int j = 0; j < cells; j++) {
          const size_t b = (size_t)cell(j) * V_;
          for (int x = 0; x < V_; x++) v[x] = x == mask ? -INFINITY : guided ? c[b + x] + p.guidance * (c[b + x] - w[b + x]) : c[b + x];
          std::iota(o.begin(), o.end(), 0);
          std::nth_element(o.begin(), o.begin() + K, o.end(), [&](int x, int y) { return v[x] != v[y] ? v[x] > v[y] : x < y; });
          float best = -INFINITY;
          for (int x = 0; x < K; x++) {
            const float g = v[o[x]] / p.class_temperature + gumbel(u[(size_t)j * V_ + o[x]]);
            if (g > best) { best = g; tok[cell(j)] = o[x]; }
          }
        }
      }
      if (p.position_temperature > 0.f) {
        gen.rand(noise.data(), noise.size());
        for (float& v : noise) v = gumbel(v);
      }
      score = download<float>(ds.get(), cells);
      if (!pick) tok = download<int>(dt.get(), cells);
      std::vector<float> rank(cells);  // in torch's order
      for (int j = 0; j < cells; j++) {
        const int c = cell(j);
        float v = score[c] - (float)(j / T) * p.layer_penalty;
        if (p.position_temperature > 0.f) v = v / p.position_temperature + noise[j];
        rank[j] = codes[c] != mask ? -INFINITY : v;
      }
      idx.resize(cells);
      std::iota(idx.begin(), idx.end(), 0);
      const int k = std::min(sched[i], cells);
      if (k < cells) std::nth_element(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return rank[a] != rank[b] ? rank[a] > rank[b] : a < b; });
      for (int j = 0; j < k; j++) codes[cell(idx[j])] = tok[cell(idx[j])];
    }
    if (on_step && !on_step(i, codes)) break;
  }
  return codes;
}

}  // namespace korat
