#include "models/mert2.h"
#include <algorithm>
#include <cmath>
#include "arch/sheet.h"
#include "arch/speech.h"
#include "device/path.h"
#include "runtime/ops.h"
#include "runtime/sched/speech.h"

namespace korat {

static void fit(DBuf& b, size_t n) {
  if (b.size() < n) b = DBuf(n);
}

// ---------------- names ----------------
bool mert2_names(SafeTensors& st) {
  const char* first = "layers.0.ffn1.w_1.weight";
  if (st.has(std::string("encoder.") + first)) return true;
  std::vector<std::pair<std::string, std::string>> found;  // name here, in the file
  if (st.has(first)) {
    for (auto& [n, i] : st.all())
      if (n.rfind("layers.", 0) == 0 || n.rfind("subsampling_module.", 0) == 0 || n.rfind("feature_extractor.", 0) == 0) found.push_back({"encoder." + n, n});
  } else if (st.has("enc.blk.0.ffn1_up.weight")) {
    static const std::vector<std::pair<std::string, std::string>> whole = {
        {"enc.mel.stft_window", "encoder.feature_extractor.spectrogram.window"}, {"enc.mel.filterbank", "encoder.feature_extractor.mel_scale.fb"},
        {"enc.mel.mean", "encoder.feature_extractor.mel_mean"}, {"enc.mel.std", "encoder.feature_extractor.mel_std"}, {"enc.layer_w", "layer_weight"},
        {"dec.tok_embd", "token_embedding.weight"}, {"dec.pos_embd", "decoder.embed_positions.weight"}};
    static const std::vector<std::pair<std::string, std::string>> part = {
        {"dw", "depthwise_block.1"}, {"norm", "pointwise_block.0"}, {"pw_up", "pointwise_block.1"}, {"grn", "pointwise_block.3"}, {"pw_down", "pointwise_block.4"},
        {"down_norm", "resampling_layer.0"}, {"down_conv", "resampling_layer.2"},
        {"ffn1_norm", "ffn1_layer_norm"}, {"ffn1_up", "ffn1.w_1"}, {"ffn1_down", "ffn1.w_2"}, {"ffn2_norm", "ffn2_layer_norm"}, {"ffn2_up", "ffn2.w_1"}, {"ffn2_down", "ffn2.w_2"},
        {"attn_norm", "attn_layer_norm"}, {"attn_q", "attn.query_proj"}, {"attn_k", "attn.key_proj"}, {"attn_v", "attn.value_proj"}, {"attn_output", "attn.out_proj"},
        {"conv_norm", "conv_module.layer_norm"}, {"conv_pw1", "conv_module.conv_block.1"}, {"conv_dw", "conv_module.conv_block.3"}, {"conv_dw_norm", "conv_module.conv_block.4.1"},
        {"conv_pw2", "conv_module.conv_block.6"}, {"final_norm", "final_layer_norm"},
        {"self_attn_norm", "self_attn_layer_norm"}, {"self_attn_q", "self_attn.q_proj"}, {"self_attn_k", "self_attn.k_proj"}, {"self_attn_v", "self_attn.v_proj"}, {"self_attn_output", "self_attn.out_proj"},
        {"cross_attn_norm", "encoder_attn_layer_norm"}, {"cross_attn_q", "encoder_attn.q_proj"}, {"cross_attn_k", "encoder_attn.k_proj"}, {"cross_attn_v", "encoder_attn.v_proj"},
        {"cross_attn_output", "encoder_attn.out_proj"}, {"ffn_up", "fc1"}, {"ffn_down", "fc2"}};
    for (auto& [n, i] : st.all()) {
      std::string to;
      for (auto& [a, b] : whole) if (n == a) to = b;
      const size_t dot = n.rfind('.');
      if (to.empty() && dot != std::string::npos) {
        const std::string end = n.substr(dot);
        std::string head = n.substr(0, dot), name;
        const size_t d2 = head.rfind('.');
        const std::string last = d2 == std::string::npos ? "" : head.substr(d2 + 1);
        if (head == "enc.proj") name = "encoder_projection";
        if (head == "dec.norm_embd") name = "decoder.layernorm_embedding";
        for (auto& [a, b] : part)
          if (last == a) {
            int s = 0, l = 0;
            char tail = 0;
            if (sscanf(head.c_str(), "enc.sub.%d.cnx.%d.%c", &s, &l, &tail) == 3) name = strf("encoder.subsampling_module.%d.convnext_layers.%d.%s", s, l, b.c_str());
            else if (sscanf(head.c_str(), "enc.sub.%d.%c", &s, &tail) == 2) name = strf("encoder.subsampling_module.%d.%s", s, b.c_str());
            else if (sscanf(head.c_str(), "enc.blk.%d.%c", &s, &tail) == 2) name = strf("encoder.layers.%d.%s", s, b.c_str());
            else if (sscanf(head.c_str(), "dec.blk.%d.%c", &s, &tail) == 2) name = strf("decoder.layers.%d.%s", s, b.c_str());
          }
        if (!name.empty()) to = name + end;
      }
      if (!to.empty()) found.push_back({to, n});
    }
  }
  for (auto& [a, b] : found)
    if (!st.has(a)) st.alias(a, b);
  return !found.empty();
}

// ---------------- load ----------------
void Mert2::unload() {
  stages_.clear();
  blocks_.clear();
  attn_.unload();
  release();
}
void Mert2::release() { w_ = Work(); }

void Mert2::load(std::shared_ptr<SafeTensors> stp, const StagePrec& prec, size_t reserve) {
  unload();
  SafeTensors& st = *stp;
  prec_ = prec;
  const std::string e = "encoder.";
  auto shape = [&](const std::string& n, size_t size) {
    std::vector<float> v = st.to_f32(n);
    if (v.size() != size) FAIL("%s: %s has %zu values, not %zu", st.path().c_str(), n.c_str(), v.size(), size);
    return v;
  };
  window_ = upload(shape(e + "feature_extractor.spectrogram.window", 2048), false);
  bank_ = upload(shape(e + "feature_extractor.mel_scale.fb", (size_t)1025 * kMels), false);
  mean_ = upload(shape(e + "feature_extractor.mel_mean", kMels), false);
  std_ = upload(shape(e + "feature_extractor.mel_std", kMels), false);
  // ---- the stages in front ----
  const int width[3] = {128, 512, kDim}, depth[3] = {3, 4, 5};
  stages_.resize(3);
  for (int s = 0; s < 3; s++) {
    Stage& S = stages_[s];
    const std::string p = e + strf("subsampling_module.%d.", s);
    const int C = S.width = width[s], in = s ? width[s - 1] : kMels;
    if (s) {
      S.nw = upload_vec1d(shape(p + "resampling_layer.0.weight", in));
      S.nb = upload_vec1d(shape(p + "resampling_layer.0.bias", in));
      S.conv = make_conv1d(shape(p + "resampling_layer.2.weight", (size_t)C * in * 2), shape(p + "resampling_layer.2.bias", C), C, in, 2, 2);
      S.conv.pads = 0;
    }
    for (int l = 0; l < depth[s]; l++) {
      const std::string q = p + strf("convnext_layers.%d.", l);
      Next n;
      const std::vector<float> w = shape(q + "depthwise_block.1.weight", (size_t)C * 7);
      std::vector<float> t(w.size());
      for (int c = 0; c < C; c++)
        for (int j = 0; j < 7; j++) t[(size_t)j * C + c] = w[(size_t)c * 7 + j];
      n.dw = upload_vec1d(t);
      n.db = upload_vec1d(shape(q + "depthwise_block.1.bias", C));
      n.nw = upload_vec1d(shape(q + "pointwise_block.0.weight", C));
      n.nb = upload_vec1d(shape(q + "pointwise_block.0.bias", C));
      n.up = make_linear1d(shape(q + "pointwise_block.1.weight", (size_t)4 * C * C), shape(q + "pointwise_block.1.bias", 4 * C), 4 * C, C);
      n.gw = upload_vec1d(shape(q + "pointwise_block.3.weight", 4 * C));
      n.gb = upload_vec1d(shape(q + "pointwise_block.3.bias", 4 * C));
      n.down = make_linear1d(shape(q + "pointwise_block.4.weight", (size_t)4 * C * C), shape(q + "pointwise_block.4.bias", C), C, 4 * C);
      S.layers.push_back(std::move(n));
    }
  }
  // ---- the blocks ----
  int L = 0;
  while (st.has(e + strf("layers.%d.ffn1.w_1.weight", L))) L++;
  const WConv conv = prec.conv(WT::BF16);
  RowPlace wide;
  wide.pad = true;                                                   // (rows of 4 KiB and 8 KiB: RowPlace::pad)
  blocks_.resize(L);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L; i++) {
      const std::string b = e + strf("layers.%d.", i), m = b + "conv_module.";
      Block& B = blocks_[i];
      for (const char* n : {"conv_block.1", "conv_block.6"})
        if (st.info(m + n + ".weight").shape.size() == 3 && !st.has(m + n + "#.weight")) st.alias_matrix(m + n + "#.weight", m + n + ".weight");
        else if (!st.has(m + n + "#.weight")) st.alias(m + n + "#.weight", m + n + ".weight");
      B.up1 = load_linear_placed(st, {b + "ffn1.w_1"}, conv, true, wide);
      B.down1 = load_linear_placed(st, {b + "ffn1.w_2"}, conv, true, wide);
      B.glu = load_linear_placed(st, {m + "conv_block.1#"}, conv, true, wide);
      B.point = load_linear_placed(st, {m + "conv_block.6#"}, conv, true, wide);
      B.up2 = load_linear_placed(st, {b + "ffn2.w_1"}, conv, true, wide);
      B.down2 = load_linear_placed(st, {b + "ffn2.w_2"}, conv, true, wide);
      auto norm = [&](const std::string& n, DBuf& w, DBuf& o) {
        w = upload(shape(n + ".weight", kDim), false);
        o = upload(shape(n + ".bias", kDim), false);
      };
      norm(b + "ffn1_layer_norm", B.n1w, B.n1b);
      norm(m + "layer_norm", B.ncw, B.ncb);
      norm(m + "conv_block.4.1", B.lw, B.lb);
      norm(b + "ffn2_layer_norm", B.n2w, B.n2b);
      norm(b + "final_layer_norm", B.now, B.nob);
      const std::vector<float> w = shape(m + "conv_block.3.weight", (size_t)kDim * 31);
      std::vector<float> t(w.size());
      for (int c = 0; c < kDim; c++)
        for (int j = 0; j < 31; j++) t[(size_t)j * kDim + c] = w[(size_t)c * 31 + j];
      B.dw = upload(t, false);
    }
  }
  batch.wait();
  sync();
  for (const Block& B : blocks_)
    if (B.up1.N != 4 * kDim || B.up1.K != kDim || B.down2.K != 4 * kDim || B.glu.N != 2 * kDim || B.point.N != kDim) FAIL("%s: no MERT-v2 of the size known here", st.path().c_str());
  VitNames nm;
  nm.block = e + "layers.";
  nm.norm1 = "attn_layer_norm";
  nm.qkv = {"attn.query_proj", "attn.key_proj", "attn.value_proj"};
  nm.out = "attn.out_proj";
  VitShape sh;
  sh.heads = 16; sh.eps = 1e-5f;
  attn_.load(stp, nm, sh, prec, reserve, "MERT-v2's attention");
  half_ = upload(std::vector<float>(kDim, 0.5f), false);
  one1_ = upload_vec1d(std::vector<float>(kDim, 1.f));
}

size_t Mert2::bytes() const {
  size_t n = attn_.bytes();
  for (const Block& B : blocks_)
    for (const Linear* l : {&B.up1, &B.down1, &B.glu, &B.point, &B.up2, &B.down2}) n += l->bytes();
  for (const Stage& S : stages_) {
    n += S.conv.bytes();
    for (const Next& l : S.layers) n += l.up.bytes() + l.down.bytes();
  }
  return n;
}
std::string Mert2::mode_desc() const { return blocks_.empty() ? "" : prec_desc(blocks_[0].up1, prec_); }

void Mert2::see(const std::string& name, const void* p, int kind, int M, int N, int64_t ld) const {  // kind 0: fp32 rows, 1: bf16 rows, 2: fp32 planes [N][M]
  if (!tap) return;
  std::vector<float> r((size_t)M * N);
  if (kind == 1) {
    const std::vector<uint16_t> a = download<uint16_t>(p, (size_t)M * ld);
    for (int m = 0; m < M; m++) for (int k = 0; k < N; k++) r[(size_t)m * N + k] = bf2f(a[(size_t)m * ld + k]);
  } else {
    const std::vector<float> a = download<float>(p, kind ? (size_t)M * N : (size_t)M * ld);
    for (int m = 0; m < M; m++) for (int k = 0; k < N; k++) r[(size_t)m * N + k] = kind ? a[(size_t)k * M + m] : a[(size_t)m * ld + k];
  }
  tap(name.c_str(), M, N, r);
}

// ---------------- run ----------------
void Mert2::feed_forward(const Linear& up, const Linear& down, float* x, int M) {
  constexpr int F = 4 * kDim, C = 8192;                             // rows at a time
  const WT act = prec_.act(down.wt);
  const kern::Layout hl = act_in_layout(down, act, WT::BF16, false, &up);
  const int64_t hld = hl == kern::Layout::Rows ? act_ld(down, WT::BF16) : F;
  fit(w_.h, act_in_bytes(std::min(M, C), F + 64));
  for (int r = 0; r < M; r += C) {
    const int n = std::min(C, M - r);
    kern::GemmOut g;
    g.out = w_.h.get(); g.ldo = hld; g.mode = kern::OutMode::StoreBF16; g.ol = hl; g.act = kern::Act::GeluErf;
    linear_rows(up, w_.qa, r, n, g);
    quant_act(w_.qh, w_.h.get(), hld, n, F, kern::Pro::BF16, nullptr, 0.f, down, act, false, hl);
    kern::GemmOut o;
    o.out = x + (size_t)r * ld(); o.ldo = ld(); o.mode = kern::OutMode::ResidGateF32; o.gate = half_.as<float>();
    linear(down, w_.qh, o);
  }
}

const float* Mert2::run(const float* pcm, int64_t n, int upto, const std::function<void(int, const float*)>& state) {
  if (!loaded()) FAIL("MERT-v2 is not loaded");
  if (n < 1025) FAIL("MERT-v2: %lld samples", (long long)n);
  constexpr int D = kDim;
  const int M = rows(n);
  const int64_t xld = ld();
  Work& w = w_;
  fit(w.x, (size_t)M * xld * 4);
  float* x = w.x.as<float>();
  {  // ---- the stages in front, on planes
    int T = (int)(n / kHop);                                         // (torchaudio's last frame is left out)
    DBuf p = mel(pcm, n);
    see("mel", p.get(), 2, T, kMels, 0);
    for (size_t s = 0; s < stages_.size(); s++) {
      const Stage& S = stages_[s];
      const int C = S.width, I = 4 * C;
      if (S.conv.cout) {
        DBuf y((size_t)S.conv.cin * T * 4), q((size_t)C * (T / 2) * 4);
        kern::DwNorm1d d;
        d.x = p.as<float>(); d.T = T; d.C = S.conv.cin; d.nw = S.nw.as<float>(); d.nb = S.nb.as<float>(); d.eps = 1e-6f; d.y = y.as<float>();
        kern::dw_norm1d(d, st_main());
        kern::Conv1dStep c = S.conv.step(y.as<float>(), 1, T);
        c.y = q.as<float>();
        run_conv1d(c);
        T = c.N;
        p = std::move(q);
      }
      DBuf h((size_t)C * T * 4), m((size_t)I * T * 4), z((size_t)C * T * 4), q((size_t)I * 4);
      for (size_t l = 0; l < S.layers.size(); l++) {
        const Next& L = S.layers[l];
        kern::DwNorm1d d;
        d.x = p.as<float>(); d.T = T; d.C = C; d.w = L.dw.as<float>(); d.b = L.db.as<float>(); d.nw = L.nw.as<float>(); d.nb = L.nb.as<float>(); d.eps = 1e-6f; d.y = h.as<float>();
        kern::dw_norm1d(d, st_main());
        kern::Conv1dStep a = L.up.step(h.as<float>(), 1, T);
        a.act = kern::Act1d::Gelu; a.sy = m.as<float>();
        run_conv1d(a);
        kern::sheet_grn({m.as<float>(), I, T, L.gw.as<float>(), L.gb.as<float>(), q.as<float>()}, st_main());
        kern::Conv1dStep b = L.down.step(m.as<float>(), 1, T);
        b.resid = p.as<float>(); b.gamma = one1_.as<float>(); b.y = z.as<float>();
        run_conv1d(b);
        std::swap(p, z);
        see(strf("sub%zu.%zu", s, l), p.get(), 2, T, C, 0);
      }
    }
    if (T != M) FAIL("internal: %d rows for %d", T, M);
    kern::sheet_rows(p.as<float>(), D, M, x, xld, st_main());
  }
  if (state) state(0, x);
  // ---- the blocks
  std::vector<float> cs((size_t)M * 64);
  for (int r = 0; r < M; r++)
    for (int i = 0; i < 32; i++) {  // (torch: positions times frequencies in fp32, cos and sin of that)
      const double a = (float)r * (1.f / (float)std::pow(10000.0, (double)((float)(2 * i) / 64)));
      cs[((size_t)r * 32 + i) * 2] = (float)std::cos(a);  // (worked out in fp64: a C library's fp32 ones round differently from machine to machine)
      cs[((size_t)r * 32 + i) * 2 + 1] = (float)std::sin(a);
    }
  const VitSeq seq = attn_.seq(M, Turn::Halves, cs);
  fit(w.y, act_in_bytes(M, D + 64));
  fit(w.g, (size_t)M * 2 * D * 2);
  fit(w.z, act_in_bytes(M, D + 64));
  for (int i = 0; i < upto; i++) {
    const Block& B = blocks_[i];
    auto norm = [&](const DBuf& nw, const DBuf& nb, const Linear& lin) {
      quant_act_seg(w.qa, x, xld, M, D, 0, M, kern::Pro::LayerNormAB, nw.as<float>(), nb.as<float>(), 1e-5f, lin, prec_.act(lin.wt));
    };
    if (!i || state) norm(B.n1w, B.n1b, B.up1);  // (behind another block: made with that one's last norm, unless its rows go out in between)
    feed_forward(B.up1, B.down1, x, M);
    attn_.run(x, seq, i, i + 1, w.v);
    // the convolution module
    norm(B.ncw, B.ncb, B.glu);
    kern::GemmOut g;
    g.out = w.g.get(); g.ldo = 2 * D; g.mode = kern::OutMode::StoreBF16;
    linear(B.glu, w.qa, g);
    const WT actp = prec_.act(B.point.wt);
    kern::SheetMid m;
    m.x = w.g.as<bf16_t>(); m.ldx = 2 * D; m.M = M; m.w = B.dw.as<float>(); m.nw = B.lw.as<float>(); m.nb = B.lb.as<float>();
    m.ol = act_in_layout(B.point, actp, WT::BF16, false, nullptr, M);
    m.y = w.z.as<bf16_t>(); m.ldy = m.ol == kern::Layout::Rows ? act_ld(B.point, WT::BF16) : D;
    kern::sheet_mid(m, st_main());
    quant_act(w.qa, w.z.get(), m.ldy, M, D, kern::Pro::BF16, nullptr, 0.f, B.point, actp, false, m.ol);
    kern::GemmOut add;
    add.out = x; add.ldo = xld; add.mode = kern::OutMode::AddF32;
    linear(B.point, w.qa, add);
    norm(B.n2w, B.n2b, B.up2);
    feed_forward(B.up2, B.down2, x, M);
    const Block* next = i + 1 < upto && !state ? &blocks_[i + 1] : nullptr;
    const bool with = next && prec_.act(next->up1.wt) == WT::BF16 && !next->up1.group;
    kern::NormPair np;
    np.x = x; np.ldx = xld; np.M = M; np.C = D; np.w1 = B.now.as<float>(); np.b1 = B.nob.as<float>();
    if (with) {
      np.y = w.y.as<bf16_t>();
      np.ol = act_in_layout(next->up1, WT::BF16, WT::BF16, false, nullptr, M);
      np.ldy = np.ol == kern::Layout::Rows ? act_ld(next->up1, WT::BF16) : D;
      np.w2 = next->n1w.as<float>(); np.b2 = next->n1b.as<float>();
    }
    sched::speech_plan(np);
    kern::norm_pair(np, st_main());
    if (with) quant_act(w.qa, w.y.get(), np.ldy, M, D, kern::Pro::BF16, nullptr, 0.f, next->up1, WT::BF16, false, np.ol);
    else if (next) norm(next->n1w, next->n1b, next->up1);
    if (tap) see(strf("block%d", i), x, 0, M, D, xld);
    if (state) state(i + 1, x);
  }
  return x;
}

}  // namespace korat
