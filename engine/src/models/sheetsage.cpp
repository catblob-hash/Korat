#include "models/sheetsage.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "arch/frame.h"
#include "arch/llm_dims.h"
#include "arch/sheet.h"
#include "runtime/ops.h"
#include "runtime/sched/attn_dims.h"
#include "runtime/sched/common.h"
#include "runtime/sched/gemm.h"
#include "runtime/seg.h"

namespace korat {

static constexpr int kHead = SheetSage::kDim / SheetSage::kHeads;

// ---------------- what may follow what ----------------
// What happens at one moment is written in the order of its kinds' numbers. 0: a step to the next moment, 1 .. 8: what can happen there, -1: what no score has
static constexpr int kind(int t) {
  constexpr int first[] = {SheetSage::Shift, SheetSage::Time, SheetSage::Meter, SheetSage::Eighth, SheetSage::Structure, SheetSage::Key, SheetSage::Chord, SheetSage::Pitch, SheetSage::Length, SheetSage::kVocab};
  if (t < first[0] || t >= first[9] || (t >= SheetSage::Majmin && t < SheetSage::Chord)) return -1;
  int k = 0;
  while (t >= first[k + 1]) k++;
  return k;
}

int SheetSage::after(int state, int t) {
  if (t == Eos) return state;                      // (a finished score to go on from)
  const int k = kind(t);
  if (k < 0) FAIL("SheetSage2: token %d has no place in a score", t);
  if (k) return kSteps + k;
  return state > kSteps ? 1 : std::min(state + 1, kSteps);
}

bool SheetSage::may(int state, int t) {
  const int last = std::max(0, state - kSteps), k = kind(t);  // (0: nothing has happened at this moment yet)
  if (t == Eos) return last > 0;
  if (k <= 0) return k == 0 && state != kSteps;
  switch (last) {
    case kind(Meter): return k == kind(Eighth);    // a new meter begins at a place in its bar
    case kind(Pitch): return k >= last;            // a chord's next note, or how long this one is
    case kind(Length): return k == kind(Pitch);
    default: return k > last && k <= kind(Pitch);
  }
}

// ---------------- load ----------------
bool SheetSage::is(const SafeTensors& st) { return st.has("decoder.layers.0.encoder_attn.q_proj.weight") && st.has("layer_weight") && st.has("encoder_projection.weight"); }
bool SheetSage::whole(const SafeTensors& st) { return st.has("encoder.layers.0.ffn1.w_1.weight"); }

void SheetSage::unload() {
  mert_.unload();
  layers_.clear();
  self_ = Pool(); cross_ = Pool();
  proj_ = Linear(); head_ = Linear();
  emb_ = DBuf(); off_ = DBuf(); enw_ = DBuf(); enb_ = DBuf(); bias_ = DBuf(); zero_ = DBuf();
  path_.clear();
  heard_ = 0;
  bytes_ = 0;
}

namespace {
RowPlace place() {
  RowPlace p;
  p.use = sched::WeightUse::Llm;
  return p;
}
DBuf bias_of(const SafeTensors& st, const std::vector<std::string>& names, int each) {
  std::vector<float> b;
  for (auto& n : names) {
    const std::vector<float> a = st.to_f32(n + ".bias");
    if ((int)a.size() != each) FAIL("%s: %s.bias has %zu values, not %d", st.path().c_str(), n.c_str(), a.size(), each);
    b.insert(b.end(), a.begin(), a.end());
  }
  b.resize(pad32((int)b.size()), 0.f);
  return upload(b, false);
}
}  // namespace

void SheetSage::load(const std::string& path, const std::string& parent, const StagePrec& prec, size_t reserve) {
  unload();
  Timer timer;
  auto stp = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *stp;
  mert2_names(st);
  if (!is(st)) FAIL("%s is no SheetSage2", path.c_str());
  std::shared_ptr<SafeTensors> enc = stp;
  if (!whole(st)) {
    if (parent.empty()) FAIL("%s holds what SheetSage2 adds to MERT-v2-FullSong: that model's own file is needed beside it", path.c_str());
    enc = std::make_shared<SafeTensors>(parent);
    if (!mert2_names(*enc) || !whole(*enc)) FAIL("%s is no MERT-v2-FullSong", parent.c_str());
    // its attention's linears, changed by adapters of rank 64 (lora_alpha 128 of the configuration)
    for (int i = 0; enc->has(strf("encoder.layers.%d.ffn1.w_1.weight", i)); i++)
      for (const char* n : {"query_proj", "key_proj", "value_proj", "out_proj"}) {
        const std::string a = strf("adapter.layers.%d.attn.%s.", i, n);
        if (!st.has(a + "lora_A.weight")) FAIL("%s: no %s", path.c_str(), a.c_str());
        const double rank = (double)st.info(a + "lora_A.weight").shape[0];
        enc->change(strf("encoder.layers.%d.attn.%s", i, n), SafeTensors::Adapter{stp, a + "lora_A.weight", a + "lora_B.weight", (float)(128.0 / rank)});
      }
  }
  asked_ = prec;
  prec_ = prec;
  mert_.load(enc, prec, reserve);
  if (mert_.layers() != 24) FAIL("%s: %d blocks", path.c_str(), mert_.layers());
  {  // softmax of the states' weights
    const std::vector<float> w = st.to_f32("layer_weight");
    if (w.size() != 25) FAIL("%s: %zu states mixed", path.c_str(), w.size());
    double most = -INFINITY, sum = 0;
    for (float v : w) most = std::max(most, (double)v);
    for (float v : w) sum += std::exp(v - most);
    mix_.clear();
    for (float v : w) mix_.push_back((float)(std::exp(v - most) / sum));
  }
  const WConv conv = prec.conv(WT::BF16);
  proj_ = load_linear(st, "encoder_projection", conv);
  if (proj_.N != kDim || proj_.K != Mert2::kDim) FAIL("%s: a projection of %d x %d", path.c_str(), proj_.N, proj_.K);
  int L = 0;
  while (st.has(strf("decoder.layers.%d.fc1.weight", L))) L++;
  layers_.resize(L);
  for (int l = 0; l < L; l++) {
    Layer& Y = layers_[l];
    const std::string b = strf("decoder.layers.%d.", l), s = b + "self_attn.", x = b + "encoder_attn.";
    auto norm = [&](const char* n, DBuf& w, DBuf& v) { w = load_vec_f32(st, b + n + ".weight"); v = load_vec_f32(st, b + n + ".bias"); };
    norm("self_attn_layer_norm", Y.n1w, Y.n1b);
    norm("encoder_attn_layer_norm", Y.n2w, Y.n2b);
    norm("final_layer_norm", Y.n3w, Y.n3b);
    auto linear = [&](Linear& W, DBuf& bias, const std::vector<std::string>& n, int each) {
      W = load_linear_placed(st, n, conv, false, place());
      bias = bias_of(st, n, each);
      bytes_ += W.bytes();
    };
    DBuf kvb;
    linear(Y.qkv, Y.b_qkv, {s + "q_proj", s + "k_proj", s + "v_proj"}, kDim);
    linear(Y.o, Y.b_o, {s + "out_proj"}, kDim);
    linear(Y.q, Y.b_q, {x + "q_proj"}, kDim);
    linear(Y.kv, kvb, {x + "k_proj", x + "v_proj"}, kDim);
    Y.kv.bias = std::move(kvb);
    linear(Y.xo, Y.b_xo, {x + "out_proj"}, kDim);
    linear(Y.up, Y.b_up, {b + "fc1"}, kFfn);
    linear(Y.down, Y.b_down, {b + "fc2"}, kDim);
    if (Y.qkv.N != 3 * kDim || Y.up.N != kFfn || Y.down.K != kFfn || Y.kv.K != kDim) FAIL("%s: layer %d is not of the size known here", path.c_str(), l);
  }
  enw_ = load_vec_f32(st, "decoder.layernorm_embedding.weight");
  enb_ = load_vec_f32(st, "decoder.layernorm_embedding.bias");
  {
    const std::vector<float> e = st.to_f32("token_embedding.weight"), q = st.to_f32("decoder.embed_positions.weight");
    if (e.size() != (size_t)kVocab * kDim || q.size() < (size_t)(kContext + 2) * kDim) FAIL("%s: tables of another shape", path.c_str());
    std::vector<uint16_t> t(e.size() + (size_t)kContext * kDim);
    for (size_t i = 0; i < e.size(); i++) t[i] = f2bf(e[i]);
    for (size_t i = 0; i < (size_t)kContext * kDim; i++) t[e.size() + i] = f2bf(q[(size_t)2 * kDim + i]);  // (BART's positions begin at 2)
    emb_ = upload(t, false);
    off_ = upload(std::vector<int>{0, kVocab}, false);
    Conv v;
    v.cin = v.cin_p = kDim; v.cout = kVocab; v.cout_p = pad32(kVocab); v.k = 1;
    conv_weights(v, true, [&](int n, uint16_t* d) { for (int k = 0; k < kDim; k++) d[k] = f2bf(e[(size_t)n * kDim + k]); });
    head_ = conv_linear(std::move(v));
    bytes_ += emb_.size() + head_.bytes();
  }
  zero_ = upload(std::vector<float>(kFfn, 0.f), false);
  std::vector<float> rows((size_t)kStates * kVocab);
  for (int s = 0; s < kStates; s++) for (int t = 0; t < kVocab; t++) rows[(size_t)s * kVocab + t] = may(s, t) ? 0.f : -INFINITY;
  bias_ = upload(rows, false);
  open(self_, kContext);
  open(cross_, kSeconds * Mert2::kRowsPerSecond);
  path_ = path;
  parent_ = parent;
  LOGI("SheetSage2 loaded from %s: %s, %.2f GiB, %.0f ms", path.c_str(), mode_desc().c_str(), bytes() / 1073741824.0, timer.ms());
}

void SheetSage::open(Pool& p, int rows) {
  p.per = (rows + kern::KV_PAGE - 1) / kern::KV_PAGE;
  p.layer = (size_t)p.per * kern::KV_PAGE * kDim;
  p.k = DBuf(p.layer * layers_.size() * 2, false);
  p.v = DBuf(p.layer * layers_.size() * 2, false);
  p.k.zero();
  p.v.zero();
  std::vector<int> t(p.per);
  for (int i = 0; i < p.per; i++) t[i] = i;
  p.table = upload(t, false);
}
kern::KvPages SheetSage::pages(const Pool& p, int l) const {
  kern::KvPages k;
  k.k = p.k.as<bf16_t>() + (size_t)l * p.layer; k.v = p.v.as<bf16_t>() + (size_t)l * p.layer;
  k.ptab = p.table.as<int>(); k.maxp = p.per; k.kv_heads = kHeads;
  return k;
}

// ---------------- the recording ----------------
void SheetSage::hear(const float* pcm, int64_t n) {
  if (!loaded()) FAIL("SheetSage2 is not loaded");
  constexpr int64_t all = (int64_t)kSeconds * Mert2::kRate;
  if (n < 1025 || n > all) FAIL("SheetSage2 hears up to %d seconds at a time, %lld samples were given", kSeconds, (long long)n);
  std::vector<float> x(pcm, pcm + n);
  x.resize((size_t)all, 0.f);
  const int M = Mert2::rows(all);
  const int64_t ld = mert_.ld(), size = (int64_t)M * ld;
  DBuf mixed((size_t)size * 4);
  mert_.run(x.data(), all, mert_.layers(), [&](int i, const float* h) { kern::sheet_mix(h, mix_[i], mixed.as<float>(), size, !i, st_main()); });
  DBuf enc((size_t)M * kDim * 2);
  {
    QAct qa;
    quant_act(qa, mixed.get(), ld, M, Mert2::kDim, kern::Pro::F32, nullptr, 0.f, proj_, prec_.act(proj_.wt));
    kern::GemmOut o;
    o.out = enc.get(); o.ldo = kDim;
    linear(proj_, qa, o);
  }
  if (tap) {
    const std::vector<uint16_t> a = download<uint16_t>(enc.get(), (size_t)M * kDim);
    std::vector<float> r(a.size());
    for (size_t i = 0; i < a.size(); i++) r[i] = bf2f(a[i]);
    tap("memory", M, kDim, r);
  }
  std::vector<int> at(M);
  for (int i = 0; i < M; i++) at[i] = i;
  DBuf pos = upload(at), slot = upload(std::vector<int>(M, 0)), kv((size_t)M * 2 * kDim * 2);
  for (size_t l = 0; l < layers_.size(); l++) {
    const Layer& Y = layers_[l];
    kern::GemmOut o;
    o.out = kv.get(); o.ldo = 2 * kDim;
    linear_any(Y.kv, enc.as<bf16_t>(), kDim, M, o, prec_.act(Y.kv.wt));
    kern::QkvD a;
    a.x = kv.as<bf16_t>(); a.ld = 2 * kDim; a.M = M; a.heads = 0; a.kv_heads = kHeads; a.D = kHead;
    a.slot = slot.as<int>(); a.pos = pos.as<int>(); a.kv = pages(cross_, (int)l);
    kern::qkv_cache_d(a, st_main());
  }
  heard_ = M;
  mert_.release();
}

// ---------------- the decoder ----------------
void SheetSage::lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) const {
  const bool sk = sched::lin_skinny(kern::dt_bits(qa.xt), M, kern::dt_bits(L.wt)) && kern::skinny_supported(qa.xt, L.wt, M, L.N, L.K, false);
  if (qa.xl == kern::Layout::Rows && (sk || (M <= 8 && kern::gemv_supported(qa.xt, L.wt, M, L.K)))) {
    kern::GemvA g;
    g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
    g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K; g.out = out; g.ldo = ldo; g.mode = mode;
    if (sk ? rt::seg_skinny(g) : rt::seg_gemv(g)) return;
    if (sk) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
    else kern::gemv(g, st_main());
    return;
  }
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = mode;
  linear(L, qa, o);
}

int SheetSage::pass(const std::vector<int>& ids, int at, int state, DBuf* lg) {
  constexpr int H = kDim, W = 3 * kDim;
  const int M = (int)ids.size(), P = head_.N;
  if (M < 1 || M > kMaxRows || at < 0 || at + M > kContext || !heard_) FAIL("SheetSage2: %d tokens at %d", M, at);
  std::vector<int> code((size_t)M * 2), pos(M), len(M);
  for (int m = 0; m < M; m++) {
    if (ids[m] < 0 || ids[m] >= kVocab) FAIL("SheetSage2: token %d", ids[m]);
    code[2 * m] = ids[m]; code[2 * m + 1] = pos[m] = at + m; len[m] = at + m + 1;
  }
  const std::vector<int> last{M - 1};
  kern::PickRow pk;
  pk.lo = 0; pk.hi = kVocab; pk.bias = std::max(0, state);
  // (uploaded before the first stage: a copy ends the launch that is being put together)
  DBuf code_d = upload(code), slot_d = upload(std::vector<int>(M, 0)), pos_d = upload(pos), len_d = upload(len), xlen_d = upload(std::vector<int>(M, heard_)), last_d = upload(last), pk_d = upload(std::vector<kern::PickRow>{pk});
  DBuf out(sizeof(kern::Picked));
  {
    rt::SegScope scope(true);
    // x: a sublayer's sum, y: the rows behind its norm, which the next one begins with
    DBuf x((size_t)M * H * 4), y;
    {
      kern::SumRows s;
      s.t = emb_.as<bf16_t>(); s.off = off_.as<int>(); s.codes = code_d.as<int>(); s.ldc = 2; s.books = 2; s.y = x.as<float>(); s.ldy = H; s.n = M; s.H = H;
      if (!rt::seg_sum_rows(s, 0, M)) kern::sum_rows(s, st_main());
    }
    auto see = [&](const std::string& n, const DBuf& b) {
      if (tap) tap(n.c_str(), M, H, download<float>(b.get(), (size_t)M * H));
    };
    auto norm = [&](const float* add, const DBuf& w, const DBuf& b) {  // x = LN(x + add)
      DBuf z((size_t)M * H * 4);
      kern::LnRows a;
      a.x = x.as<float>(); a.ldx = H; a.add = add; a.w = w.as<float>(); a.b = b.as<float>(); a.M = M; a.H = H; a.y = z.get(); a.ldy = H; a.y32 = true; a.eps = 1e-5f;
      if (!rt::seg_ln_rows(a)) kern::ln_rows(a, st_main());
      y = std::move(x);
      x = std::move(z);
    };
    auto act = [&](const DBuf& in, int N, const DBuf* b, kern::Act fn, DBuf& o) {
      kern::ActRows a;
      a.x = in.as<float>(); a.ldx = N; a.b = (b ? *b : zero_).as<float>(); a.fn = fn; a.M = M; a.N = N; a.y = o.as<bf16_t>(); a.ldy = N;
      if (!rt::seg_act_rows(a)) kern::act_rows(a, st_main());
    };
    auto prep = [&](QAct& qa, DBuf& b, int K, const Linear& L) { quant_act(qa, b.get(), K, M, K, kern::Pro::BF16, nullptr, 0.f, L, prec_.act(L.wt)); };
    auto attend = [&](const bf16_t* q, const kern::KvPages& kv, const DBuf& n, int longest, bf16_t* o) {
      kern::AttnDecD a;
      a.q = q; a.ldq = H; a.kv = kv; a.slot = slot_d.as<int>(); a.len = n.as<int>(); a.items = M; a.heads = kHeads; a.D = kHead; a.max_len = longest; a.scale = 1.f / std::sqrt((float)kHead); a.out = o; a.ldo = H;
      sched::attn_dec_d_plan(a);
      DBuf scr(kern::attn_dec_d_scratch(a.items, a.heads, kHead, a.ns));
      a.scratch = scr.as<float>();
      if (!rt::seg_attn_decode_d(a)) kern::attn_decode_d(a, st_main());
    };
    norm(nullptr, enw_, enb_);
    see("embedded", x);
    for (size_t l = 0; l < layers_.size(); l++) {
      const Layer& Y = layers_[l];
      DBuf h((size_t)M * H * 2), qkv((size_t)M * W * 4), q((size_t)M * H * 2), o((size_t)M * H * 2);
      {  // ---- what is written so far
        act(x, H, nullptr, kern::Act::None, h);
        QAct qa, qo;
        prep(qa, h, H, Y.qkv);
        lin(Y.qkv, qa, M, qkv.get(), W, kern::OutMode::StoreF32);
        kern::QkvD c;
        c.xf = qkv.as<float>(); c.bias = Y.b_qkv.as<float>(); c.ld = W; c.M = M; c.heads = c.kv_heads = kHeads; c.D = kHead;
        c.slot = slot_d.as<int>(); c.pos = pos_d.as<int>(); c.q_out = q.as<bf16_t>(); c.ldq = H; c.kv = pages(self_, (int)l);
        if (!rt::seg_qkv_cache_d(c)) kern::qkv_cache_d(c, st_main());
        attend(q.as<bf16_t>(), c.kv, len_d, at + M, o.as<bf16_t>());
        prep(qo, o, H, Y.o);
        lin(Y.o, qo, M, x.get(), H, kern::OutMode::AddF32);
        norm(Y.b_o.as<float>(), Y.n1w, Y.n1b);
      }
      DBuf h2((size_t)M * H * 2), qf((size_t)M * H * 4), q2((size_t)M * H * 2), o2((size_t)M * H * 2);
      {  // ---- the recording
        act(x, H, nullptr, kern::Act::None, h2);
        QAct qa, qo;
        prep(qa, h2, H, Y.q);
        lin(Y.q, qa, M, qf.get(), H, kern::OutMode::StoreF32);
        act(qf, H, &Y.b_q, kern::Act::None, q2);
        attend(q2.as<bf16_t>(), pages(cross_, (int)l), xlen_d, heard_, o2.as<bf16_t>());
        prep(qo, o2, H, Y.xo);
        lin(Y.xo, qo, M, x.get(), H, kern::OutMode::AddF32);
        norm(Y.b_xo.as<float>(), Y.n2w, Y.n2b);
      }
      DBuf h3((size_t)M * H * 2), f((size_t)M * kFfn * 4), g((size_t)M * kFfn * 2);
      {  // ---- the feed-forward
        act(x, H, nullptr, kern::Act::None, h3);
        QAct qa, qd;
        prep(qa, h3, H, Y.up);
        lin(Y.up, qa, M, f.get(), kFfn, kern::OutMode::StoreF32);
        act(f, kFfn, &Y.b_up, kern::Act::GeluErf, g);
        prep(qd, g, kFfn, Y.down);
        lin(Y.down, qd, M, x.get(), H, kern::OutMode::AddF32);
        norm(Y.b_down.as<float>(), Y.n3w, Y.n3b);
      }
      see("layer" + std::to_string(l), x);
    }
    DBuf h((size_t)M * H * 2), r((size_t)H * 2), l;
    act(x, H, nullptr, kern::Act::None, h);
    const bf16_t* in = h.as<bf16_t>();
    int n = M;
    if (!lg && M > 1) {
      if (!rt::seg_gather_rows(in, M, r.get(), last_d.as<int>(), 1, (int64_t)H * 2)) kern::gather_rows(in, r.get(), last_d.as<int>(), 1, (int64_t)H * 2, st_main());
      in = r.as<bf16_t>();
    }
    if (!lg) n = 1;
    if (state < 0) return -1;                     // (a piece of a prompt)
    l = DBuf((size_t)n * P * 4);
    QAct qa;
    quant_act(qa, in, H, n, H, kern::Pro::BF16, nullptr, 0.f, head_, prec_.act(head_.wt));
    lin(head_, qa, n, l.get(), P, kern::OutMode::StoreF32);
    if (lg) {
      *lg = std::move(l);
      return -1;
    }
    kern::PickRows p;
    p.x = l.as<float>(); p.ldx = P; p.n = 1; p.V = kVocab; p.bias = bias_.as<float>(); p.row = pk_d.as<kern::PickRow>(); p.out = out.as<kern::Picked>();
    if (!rt::seg_pick_rows(p, 1)) kern::pick_rows(p, st_main());
  }
  const kern::Picked g = download<kern::Picked>(out.get(), 1)[0];
  if (dev().name.rfind("paper", 0) == 0) return Eos;  // (tools/paper: nothing runs there)
  return g.first;
}

std::vector<int> SheetSage::write(const std::vector<int>& prefix, double stop, int max_length, const std::function<bool(int)>& token) {
  std::vector<int> out = prefix;
  if (!out.empty() && out.back() == Eos) out.pop_back();
  const auto from = std::find(out.begin(), out.end(), (int)Out);
  if (out.empty() || out[0] != Sos || from == out.end()) FAIL("SheetSage2: a beginning without its tasks");
  int state = 0;
  for (auto i = from + 1; i != out.end(); ++i) state = after(state, *i);
  max_length = std::min(max_length, (int)kContext);
  if ((int)out.size() >= max_length) FAIL("SheetSage2: a beginning of %zu tokens leaves no room", out.size());
  size_t done = 0;
  while ((int)out.size() < max_length) {
    int t = -1;
    while (done < out.size()) {
      const size_t n = std::min<size_t>(kMaxRows, out.size() - done);
      const bool end = done + n == out.size();
      t = pass(std::vector<int>(out.begin() + done, out.begin() + done + n), (int)done, end ? state : -1, nullptr);
      done += n;
    }
    out.push_back(t);
    if (token && !token(t)) return {};
    if (t == Eos) return out;
    state = after(state, t);
    if (t >= Time && t < Meter && (t - Time) / 100.0 >= stop) break;
  }
  out.push_back(Eos);
  return out;
}

std::vector<float> SheetSage::logits(const std::vector<int>& ids) {
  std::vector<float> out;
  for (size_t a = 0; a < ids.size(); a += kMaxRows) {
    const size_t n = std::min<size_t>(kMaxRows, ids.size() - a);
    DBuf l;
    pass(std::vector<int>(ids.begin() + a, ids.begin() + a + n), (int)a, 0, &l);
    const std::vector<float> v = download<float>(l.get(), n * head_.N);
    for (size_t i = 0; i < n; i++) out.insert(out.end(), v.begin() + i * head_.N, v.begin() + i * head_.N + kVocab);
  }
  return out;
}

}  // namespace korat
