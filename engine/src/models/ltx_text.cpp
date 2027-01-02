#include "models/ltx_text.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "arch/ltx.h"
#include "arch/ltx_text.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ops.h"

namespace korat {

namespace {
constexpr float kEps = 1e-6f, kSpan = 4096.f, kTheta = 10000.f;
constexpr size_t kPiece = 200ull << 20;  // bytes of the projection on the card at a time (two of them)

struct ProjNames { std::string v, a; };  // a == v: one for both
bool proj_names(const SafeTensors& st, ProjNames& n) {
  static const ProjNames kAll[] = {{"text_embedding_projection.video_aggregate_embed", "text_embedding_projection.audio_aggregate_embed"},
                                   {"video_text_proj_in", "audio_text_proj_in"},
                                   {"text_embedding_projection.aggregate_embed", "text_embedding_projection.aggregate_embed"},
                                   {"text_embedding_projection", "text_embedding_projection"},
                                   {"text_proj_in", "text_proj_in"}};
  for (auto& k : kAll)
    if (st.has(k.v + ".weight") && st.has(k.a + ".weight")) {
      n = k;
      return true;
    }
  return false;
}
struct ConnNames {
  std::string v, a;               // the connectors
  const char *blocks, *qn, *kn;
};
bool conn_names(const SafeTensors& st, ConnNames& n) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", "model.", ""}) {
    const std::string v = std::string(p) + "video_embeddings_connector.";
    if (st.has(v + "transformer_1d_blocks.0.attn1.to_q.weight")) {
      n = {v, std::string(p) + "audio_embeddings_connector.", "transformer_1d_blocks.", "q_norm.weight", "k_norm.weight"};
      return st.has(n.a + "transformer_1d_blocks.0.attn1.to_q.weight");
    }
  }
  n = {"video_connector.", "audio_connector.", "transformer_blocks.", "norm_q.weight", "norm_k.weight"};
  return st.has(n.v + "transformer_blocks.0.attn1.to_q.weight") && st.has(n.a + "transformer_blocks.0.attn1.to_q.weight");
}


void dump(const std::string& name, const std::vector<float>& v) {
  if (const char* d = getenv("KORAT_LTX_TEXT_DUMP"))
    std::ofstream(std::string(d) + "/" + name + ".f32", std::ios::binary).write((const char*)v.data(), (std::streamsize)(v.size() * 4));
}
}  // namespace

bool LtxConnectors::has_projection(const SafeTensors& st) {
  ProjNames n;
  return proj_names(st, n);
}
bool LtxConnectors::has_connectors(const SafeTensors& st) {
  ConnNames n;
  return conn_names(st, n);
}

void LtxConnectors::load(const std::string& projection, const std::string& connectors) {
  if (serves(projection, connectors)) return;
  unload();
  Timer t;
  auto ps = std::make_shared<SafeTensors>(projection);
  auto cs = connectors == projection ? ps : std::make_shared<SafeTensors>(connectors);
  ProjNames pn;
  ConnNames cn;
  if (!proj_names(*ps, pn)) FAIL("%s has no LTX text projection", projection.c_str());
  if (!conn_names(*cs, cn)) FAIL("%s has no LTX text connectors", connectors.c_str());
  by_token_ = pn.v != pn.a;

  // ---- the projection, in pieces of rows ----
  std::vector<std::vector<LinearSpec>> sp;
  std::vector<std::vector<Linear*>> lp;
  for (int a = 0; a < (by_token_ ? 2 : 1); a++) {
    const std::string& name = a ? pn.a : pn.v;
    const auto [N, K] = linear_nk(*ps, name);
    if (K_ && K != K_) FAIL("%s: the projections read %d and %d columns", projection.c_str(), K_, K);
    K_ = K;
    const int piece = std::max(64, (int)std::min<size_t>(N, kPiece / ((size_t)K * 2) / 64 * 64)), parts = (N + piece - 1) / piece;
    piece_ = std::max(piece_, std::min(piece, N));
    Stream& s = s_[a];
    s.proj.resize(parts);
    for (int i = 0; i < parts; i++) {
      const std::string part = strf("ltx_projection.%d.%d", a, i);
      ps->split_rows(part, name, (int64_t)i * piece, std::min(piece, N - i * piece));
      sp.push_back({{{part}, false, RowPlace()}});
      lp.push_back({&s.proj[i]});
    }
    s.bias = ps->has(name + ".bias") ? ps->to_f32(name + ".bias") : std::vector<float>(N, 0.f);
    s.W = N;
  }
  if (!by_token_) s_[1].W = s_[0].W;

  // ---- the connectors, a unit a block ----
  std::vector<std::vector<LinearSpec>> sc;
  std::vector<std::vector<Linear*>> lc;
  for (int a = 0; a < 2; a++) {
    Stream& s = s_[a];
    const std::string p = a ? cn.a : cn.v, b0 = p + cn.blocks + "0.";
    const auto [W, W2] = linear_nk(*cs, b0 + "attn1.to_q");
    if (W != s.W || W2 != W) FAIL("%s: a connector of width %d behind a projection to %d (%s)", connectors.c_str(), W, s.W, projection.c_str());
    const bool gated = cs->has(b0 + "attn1.to_gate_logits.weight");
    s.H = gated ? linear_nk(*cs, b0 + "attn1.to_gate_logits").first : W / 128;
    s.hd = W / std::max(1, s.H);
    if (s.H * s.hd != W || (s.hd != 128 && s.hd != 64) || (gated && s.H % 8)) FAIL("%s: a connector of %d heads and width %d", connectors.c_str(), s.H, W);
    int n = 0;
    while (cs->has(p + cn.blocks + strf("%d.attn1.to_q.weight", n))) n++;
    s.blocks = std::vector<Block>(n);
    for (int i = 0; i < n; i++) {
      Block& B = s.blocks[i];
      const std::string q = p + cn.blocks + strf("%d.attn1.", i), f = p + cn.blocks + strf("%d.ff.net.", i);
      const bool qb = cs->has(q + "to_q.bias"), fb = cs->has(f + "0.proj.bias");
      sc.push_back({{{q + "to_q", q + "to_k"}, qb, RowPlace()}, {{q + "to_v"}, qb, RowPlace()}, {{q + "to_out.0"}, cs->has(q + "to_out.0.bias"), RowPlace()},
                    {{f + "0.proj"}, fb, RowPlace()}, {{f + "2"}, fb, RowPlace()}});
      lc.push_back({&B.qk, &B.v, &B.out, &B.up, &B.down});
      if (gated) {
        sc.back().push_back({{q + "to_gate_logits"}, true, RowPlace()});
        lc.back().push_back(&B.gate);
      }
      B.qn = load_vec_f32(*cs, q + cn.qn);
      B.kn = load_vec_f32(*cs, q + cn.kn);
    }
    s.regs = cs->to_f32(p + "learnable_registers");
    if (s.regs.empty() || s.regs.size() % W || kRows % (s.regs.size() / W)) FAIL("%s: unexpected registers", connectors.c_str());
    std::vector<float> fr(W / 2);
    for (int i = 0; i < W / 2; i++) fr[i] = (float)(std::pow((double)kTheta, W > 2 ? (double)i / (W / 2 - 1) : 0.0) * M_PI / 2.0);
    s.freq = upload(fr, false);
    s.ones = upload(std::vector<float>(W, 1.f), false);
  }

  up_ = {ps, std::move(sp), std::move(lp)};
  uc_ = {cs, std::move(sc), std::move(lc)};
  proj_path_ = projection;
  conn_path_ = connectors;
  loaded_ = true;
  LOGI("LTX text: %d columns a token -> %d + %d, connectors of %zu + %zu blocks (%s%s), %.0f ms", K_, s_[0].W, s_[1].W, s_[0].blocks.size(), s_[1].blocks.size(),
       projection.c_str(), connectors == projection ? "" : (", " + connectors).c_str(), t.ms());
}

void LtxConnectors::start() {
  if (!up_.st) return;
  auto begin = [](datapath::UnitStack& k, Units& w, const char* what) {
    const int n = (int)w.specs.size();
    datapath::UnitStack::Fit fit;
    fit.force = n;
    fit.what = what;
    k.begin(std::make_shared<LinearBlockSource>(w.st, WConv{WT::BF16}, w.specs, w.lins), datapath::UnitStack::plan(std::vector<size_t>(n, 1), fit), false);
    UploadBatch batch;
    {
      UploadBatch::Use use(batch);
      for (int i = 0; i < n; i++) k.load(i);
    }
    batch.wait();
    sync();
    k.finish();
    w = Units();
  };
  begin(proj_, up_, "LTX text projection");
  begin(conn_, uc_, "LTX connectors");
}

void LtxConnectors::unload() {
  proj_.clear();
  conn_.clear();
  for (Stream& s : s_) s = Stream();
  rows_ = DBuf();
  stat_ = DBuf();
  up_ = uc_ = Units();
  n_ = K_ = piece_ = 0;
  loaded_ = by_token_ = false;
  proj_path_.clear();
  conn_path_.clear();
}

void LtxConnectors::release_slots() {
  if (!loaded_) return;
  proj_.ws().release_slots();
  conn_.ws().release_slots();
}

// the slots of both stacks, a block's rows: q | k in fp32, v twice, the attention's, the feed-forward's
size_t LtxConnectors::work_bytes() const {
  size_t block = 0;
  for (const Stream& s : s_) block = std::max(block, (size_t)s.W * s.W * 12 * 2);
  return 2 * (block + (size_t)piece_ * K_ * 2) + (size_t)kRows * s_[0].W * 40 + (128ull << 20);
}

void LtxConnectors::begin(int n, int hidden, int states) {
  if (!loaded_) FAIL("LTX connectors not loaded");
  if (n < 1 || n > kRows) FAIL("LTX: a prompt of %d tokens (at most %d)", n, kRows);
  if ((int64_t)hidden * states != K_) FAIL("this LTX text projection reads %d columns a token, the text encoder has %d states of %d", K_, states, hidden);
  n_ = n;
  hidden_ = hidden;
  states_ = states;
  got_ = 0;
  if (rows_.size() < rows_bytes(n)) rows_ = DBuf(rows_bytes(n));
  if (!by_token_) stat_ = DBuf((size_t)n * 12);
}

void LtxConnectors::state(int l, const float* x) {
  kern::LtxFeat f;
  f.x = x; f.n = n_; f.D = hidden_; f.L = states_; f.l = l; f.by_row = by_token_; f.stat = stat_.as<float>(); f.y = rows_.as<bf16_t>();
  kern::ltx_feat(f, st_main());
  got_++;
}

// x: [n][W] fp32 on the host
void LtxConnectors::project(const Stream& s, int u0, std::vector<float>& x) {
  DBuf y((size_t)n_ * s.W * 4);
  QAct qa;
  int c = 0;
  for (size_t i = 0; i < s.proj.size(); i++) {
    const int u = u0 + (int)i;
    proj_.acquire(u);
    const Linear& l = s.proj[i];
    if (!i) quant_act(qa, rows_.get(), K_, n_, K_, kern::Pro::BF16, nullptr, 0.f, l, act_for(l.wt, WT::BF16));  // (the pieces are of one kind)
    kern::GemmOut o;
    o.out = y.as<float>() + c; o.ldo = s.W; o.mode = kern::OutMode::StoreF32;
    linear(l, qa, o);
    proj_.release(u);
    c += l.N;
  }
  x = download<float>(y.get(), (size_t)n_ * s.W);
  const float g = by_token_ ? sqrtf((float)s.W / (float)hidden_) : 1.f;
  for (int m = 0; m < n_; m++)
    for (int k = 0; k < s.W; k++) x[(size_t)m * s.W + k] = x[(size_t)m * s.W + k] * g + s.bias[k];
}

// x: [n][W] -> [kRows][W]
void LtxConnectors::connect(const Stream& s, int u0, std::vector<float>& x, const char* what) {
  const int M = kRows, W = s.W, H = s.H, hd = s.hd, R = (int)(s.regs.size() / W), F = s.blocks.empty() ? 0 : s.blocks[0].up.N;
  x.resize((size_t)M * W);
  for (int m = n_; m < M; m++) memcpy(x.data() + (size_t)m * W, s.regs.data() + (size_t)(m % R) * W, (size_t)W * 4);
  dump(strf("%s_in", what), x);
  DBuf z = upload(x), qk((size_t)M * 2 * W * 4), q((size_t)M * W * 2), k((size_t)M * W * 2), v((size_t)M * W * 2), vt((size_t)M * W * 2), o((size_t)M * W * 2),
       g((size_t)M * H * 2), h((size_t)M * F * 2);
  QAct qa;
  for (size_t i = 0; i < s.blocks.size(); i++) {
    const int u = u0 + (int)i;
    conn_.acquire(u);
    const Block& B = s.blocks[i];
    const WT act = act_for(B.qk.wt, WT::BF16);
    auto from = [&](const Linear& l) { quant_act(qa, z.get(), W, M, W, kern::Pro::RMSNormW, s.ones.as<float>(), kEps, l, act); };
    auto store = [&](const Linear& l, DBuf& to, kern::OutMode mode, kern::Act fn = kern::Act::None) {
      kern::GemmOut e;
      e.out = to.get(); e.ldo = l.N; e.mode = mode; e.act = fn;
      linear(l, qa, e);
    };
    from(B.qk);
    store(B.qk, qk, kern::OutMode::StoreF32);
    from(B.v);
    store(B.v, v, kern::OutMode::StoreBF16);
    if (B.gate.N) {
      from(B.gate);
      store(B.gate, g, kern::OutMode::StoreBF16);
    }
    kern::LtxTurn t;
    t.ldx = 2 * W; t.M = M; t.H = H; t.hd = hd; t.freq = s.freq.as<float>(); t.span = kSpan; t.eps = kEps; t.ldy = W;
    t.x = qk.as<float>(); t.w = B.qn.as<float>(); t.y = q.as<bf16_t>();
    kern::ltx_turn(t, st_main());
    t.x += W; t.w = B.kn.as<float>(); t.y = k.as<bf16_t>();
    kern::ltx_turn(t, st_main());
    kern::transpose_bf16(v.as<bf16_t>(), M, W, W, vt.as<bf16_t>(), M, st_main());
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = W; at.q_hs = hd;
    at.v_trans = true;
    at.ka = at.kb = k.as<bf16_t>(); at.va = at.vb = vt.as<bf16_t>();
    at.a_ts = at.b_ts = W; at.a_hs = at.b_hs = hd; at.lenA = M; at.lenB = 0;
    at.a_vhs = at.b_vhs = (int64_t)hd * M; at.a_vds = at.b_vds = M;
    at.o = o.as<bf16_t>(); at.o_ts = W; at.o_hs = hd;
    at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = hd; at.scale = 1.f / sqrtf((float)hd);
    rt::attention(at, st_main());
    if (B.gate.N) {
      kern::HeadGate e;
      e.o = o.as<bf16_t>(); e.ldo = W; e.g = g.as<bf16_t>(); e.ldg = H; e.M = M; e.H = H; e.hd = hd;
      kern::head_gate(e, st_main());
    }
    quant_act(qa, o.get(), W, M, W, kern::Pro::BF16, nullptr, 0.f, B.out, act);
    store(B.out, z, kern::OutMode::AddF32);
    from(B.up);
    store(B.up, h, kern::OutMode::StoreBF16, kern::Act::GeluTanh);
    quant_act(qa, h.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, B.down, act);
    store(B.down, z, kern::OutMode::AddF32);
    conn_.release(u);
    if (getenv("KORAT_LTX_TEXT_DUMP")) dump(strf("%s_%zu", what, i), download<float>(z.get(), x.size()));
  }
  x = download<float>(z.get(), x.size());
  for (int m = 0; m < M; m++) {  // the closing norm
    float* r = x.data() + (size_t)m * W;
    double ss = 0;
    for (int j = 0; j < W; j++) ss += (double)r[j] * r[j];
    const float n = (float)(1.0 / std::sqrt(ss / W + kEps));
    for (int j = 0; j < W; j++) r[j] *= n;
  }
}

void LtxConnectors::run(std::vector<float>& video, std::vector<float>& audio) {
  if (!n_ || got_ != states_) FAIL("LTX: %d of the text encoder's %d states", got_, states_);
  start();
  project(s_[0], 0, video);
  dump("proj_v", video);
  if (by_token_) project(s_[1], (int)s_[0].proj.size(), audio);
  else audio = video;
  dump("proj_a", audio);
  connect(s_[0], 0, video, "v");
  connect(s_[1], (int)s_[0].blocks.size(), audio, "a");
  sync();
  rows_ = DBuf();
  n_ = 0;
}

}  // namespace korat
