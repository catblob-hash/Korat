// NemoChonk (Mistral 5 Nano; config_chonk.cpp reads its configuration, arch/chonk.h has its operators, chonk_moe.cpp its experts). A layer:
//   y = norm(read S), ys = norm(read' S)            the mixer's and the routed experts' input, both from the residual streams as the layer finds them
//   S <- write(mixer(y))                            Gated DeltaProduct, or attention over the 2048 keys an indexer finds best
//   S <- write(shared(norm(read S)) + up(norm(experts(down ys))))   or a plain feed-forward, or nothing
// The routing, the experts' reads and the mixer overlap: the host sorts experts while the card runs the mixer and the shared expert.
// Every operator gives a token the same bits in any pass, so a chunk's length, saved prefixes and drafted tokens change nothing but which linears run on which kernel.
// State: a page has 64 tokens of all attention layers (K, V, index keys: kern::MqaPages; layer after layer in kpool_), the delta products keep S and the last raw inputs of their
// convolution (rec_, conv_). Next-token layer: Model::guess; it is layer c_.layers, its keys lie in the same pages.
#include <algorithm>
#include <cmath>
#include "arch/chonk.h"
#include "arch/llm_dims.h"
#include "core/common.h"
#include "llm/chonk.h"
#include "llm/gguf_model.h"
#include "llm/moe.h"
#include "llm/rows.h"
#include "runtime/datapath/uploader.h"
#include "runtime/llm_ops.h"
#include "runtime/runtime.h"
#include "runtime/sched/gemm.h"
#include "runtime/sched/layout.h"
#include "runtime/sched/recur.h"
#include "runtime/seg.h"

namespace korat::llm {

namespace {
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
float to_bf(float v) { return bf2f(f2bf(v)); }
RowPlace place(std::shared_ptr<const std::vector<int>> map = nullptr) {
  RowPlace p;
  p.map = std::move(map);
  p.use = sched::WeightUse::Llm;
  return p;
}
}  // namespace

void Model::chonk_setup() {
  if (!src_->gguf()) src_->rename([&](const std::string& n) { return chonk_name(c_.pattern, n); });
  if (o_.kv) {
    c_.chonk.kv8 = kern::dt_bits(*o_.kv) == 8;
    c_.chonk.mtp_kv8 &= c_.chonk.kv8;
  }
  ChonkCfg& k = c_.chonk;
  if (k.drafts && !src_->has("mtp.linear.weight")) k.drafts = 0;
  k.drafts = o_.drafts < 0 ? k.drafts : std::min(o_.drafts, k.drafts ? kern::GDP_KEEP - 1 : 0);
  if (!k.drafts && !c_.ssm.moe_at.empty() && c_.ssm.moe_at.back() == c_.layers) c_.ssm.moe_at.pop_back();
  chonk_ = std::make_unique<Chonk>();
  Chonk& C = *chonk_;
  C.places = k.places = k.drafts ? kern::GDP_KEEP : 1;
  int64_t at = 0;
  for (int l = 0; l < c_.layers + (k.drafts ? 1 : 0); l++) {
    const bool mtp = l == c_.layers;
    if (!mtp && !(c_.ssm.parts[l] & SsmCfg::Attn)) continue;
    C.page_at.push_back(at);
    C.page_kv8.push_back(mtp ? k.mtp_kv8 : k.kv8);
    at += kern::mqa_page(C.page_kv8.back());
  }
  C.page_b = at;
}
size_t Model::chonk_page_bytes() const { return (size_t)chonk_->page_b; }

// the parts of a layer (l == c_.layers: the next-token layer)
void Model::load_chonk_layer(int l, Layer& L) {
  const bool mtp = l == c_.layers;
  const int H = c_.hidden, parts = mtp ? SsmCfg::Attn | SsmCfg::Moe : c_.ssm.parts[l], S = c_.chonk.streams;
  const std::string p = strf("layers.%d.", l), a = p + "self_attn.", g = p + "linear_attn.", f = p + "mlp.";
  const WConv dc = o_.dense.conv(WT::BF16), wide{WT::BF16};
  std::vector<std::string> used;
  auto lin = [&](const std::vector<std::string>& v, const WConv& conv, const RowPlace& pl, int N, int K) {
    int64_t n = 0;
    for (const std::string& s : v) used.push_back(s + ".weight"), n += src_->info(s + ".weight").shape.at(0);
    Linear r = lin_as_is(v, conv, n % 32 ? RowPlace() : pl);
    if (n != N || r.K != K) FAIL("%s: %lld x %d, not %d x %d", v[0].c_str(), (long long)n, r.K, N, K);
    if (n % 32) pad_rows(r, 32), r.use = place().use;
    return adapted(std::move(r), v, n % 32 ? RowPlace() : pl);  // (an adapter's rows are filled up with it)
  };
  auto vec = [&](const std::string& n, size_t want) {
    used.push_back(n);
    std::vector<float> v = host_f32(*src_, n);
    if (v.size() != want) FAIL("%s: %zu values, not %zu", n.c_str(), v.size(), want);
    return v;
  };
  auto dev = [&](const std::string& n, size_t want) { return upload(vec(n, want), false); };
  L.ck = std::make_unique<ChonkL>();
  ChonkL& C = *L.ck;
  const bool gg = src_->gguf() != nullptr;  // (a GGUF file has the factors themselves, not what the sigmoid takes)
  auto read = [&](const std::string& n, float* o) {
    const std::vector<float> v = vec(n, S);
    for (int k = 0; k < S; k++) o[k] = to_bf(gg ? v[k] : sigm(v[k]));
  };
  auto port = [&](const std::string& n, ChonkPort& q) {
    if (mtp) {
      q.f[0] = q.put[0] = q.keep[0] = 1.f;
      return;
    }
    read(p + n + ".read", q.f);
    const std::vector<float> w = vec(p + n + ".write", S), r = vec(p + n + ".keep", gg ? S * S : S);
    for (int k = 0; k < S; k++) q.put[k] = gg ? w[k] : 2.f * sigm(w[k]), q.keep[k] = gg ? r[k * S + k] : std::fma(sigm(-r[k]), -c_.chonk.forget, 1.f);
  };
  L.ln1 = dev(p + "input_layernorm.weight", H);
  port("mixer", C.mix);
  if (parts & SsmCfg::Attn) {
    const int nq = c_.heads * c_.head_dim, D = c_.head_dim;
    L.qkv = lin({a + "q_proj", a + "k_proj", a + "v_proj"}, dc, place(), nq + 2 * D, H);
    L.o = lin({a + "o_proj"}, dc, place(), H, nq);
    const std::string x = a + "indexer.";
    C.qi = lin({x + "wq_b"}, dc, place(), kern::DSA_H * kern::DSA_D, H);
    C.ki = lin({x + "wk", x + "weights_proj"}, wide, RowPlace(), kern::DSA_D + kern::DSA_H, H);
    frag_linear(C.ki);  // (parts of 4 and 24 rows come as rows, which the assembly GEMM does not read: prompts ran the compiled one)
    C.qw = dev(x + "q_input_norm.weight", H); C.qb = dev(x + "q_input_norm.bias", H);
    C.kw = dev(x + "k_norm.weight", kern::DSA_D); C.kb = dev(x + "k_norm.bias", kern::DSA_D);
  } else {
    const int h = c_.chonk.H, Q = h * 128, K = 3 * Q, V = h * 192, Z = h * 64;
    auto m = std::make_shared<std::vector<int>>(), b = std::make_shared<std::vector<int>>();
    // (rows as published: [head][update][dim]; llama.cpp's converter has the updates outside)
    auto put = [&](int heads, int updates, int w, int at, int step, std::vector<int>& o) {
      if (gg) {
        for (int u = 0; u < updates; u++)
          for (int i = 0; i < heads; i++)
            for (int d = 0; d < w; d++) o.push_back(i * step + at + u * w + d);
      } else {
        for (int i = 0; i < heads; i++)
          for (int d = 0; d < updates * w; d++) o.push_back(i * step + at + d);
      }
    };
    put(h, 1, 128, 0, kern::GDP_X, *m); put(h, 3, 128, 128, kern::GDP_X, *m); put(h, 3, 64, 512, kern::GDP_X, *m); put(h, 1, 64, kern::GDP_C, kern::GDP_X, *m);
    put(h, 1, 1, 0, 4, *b); put(h, 3, 1, 1, 4, *b);
    C.in = lin({a + "q_proj", a + "k_proj", a + "v_proj", g + "in_proj_z"}, dc, place(m), Q + K + V + Z, H);
    RowPlace pb = place(b);
    if (4 * h % 32) FAIL("%d heads of the delta product: not wired", h);
    C.g = lin({g + "in_proj_a", g + "in_proj_b"}, wide, pb, 4 * h, H);
    frag_linear(C.g);
    L.o = lin({a + "o_proj"}, dc, place(), H, Z);
    std::vector<float> cw((size_t)h * kern::GDP_C * 4), src;
    std::vector<int> to;
    put(h, 1, 128, 0, kern::GDP_C, to); put(h, 3, 128, 128, kern::GDP_C, to); put(h, 3, 64, 512, kern::GDP_C, to);
    if (gg) src = vec(g + "conv1d.weight", cw.size());
    else
      for (const char* n : {"conv_q", "conv_k", "conv_v"}) {
        const std::vector<float> v = vec(g + n + ".weight", (size_t)(n[5] == 'q' ? Q : n[5] == 'k' ? K : V) * 4);
        src.insert(src.end(), v.begin(), v.end());
      }
    for (size_t r = 0; r < to.size(); r++)
      for (int i = 0; i < 4; i++) cw[(size_t)to[r] * 4 + i] = src[r * 4 + i];
    C.conv = upload(cw, false);
    const std::vector<float> A = vec(g + "A_log", h), dt = vec(g + "dt_bias", h);
    std::vector<float> hd;
    for (int i = 0; i < h; i++) hd.insert(hd.end(), {dt[i], (float)((gg ? (double)A[i] : -std::exp((double)A[i])) * 1.4426950408889634)});
    C.head = upload(hd, false);
    L.gnorm = dev(g + "norm.weight", Z);
  }
  if (parts & (SsmCfg::Mlp | SsmCfg::Moe)) {
    L.ln2 = dev(p + "post_attention_layernorm.weight", H);
    port("ffn", C.ffn);
  }
  if (parts & SsmCfg::Mlp) {
    L.gate_up = lin({f + "up_proj"}, dc, place(), c_.ffn, H);
    L.down = lin({f + "down_proj"}, dc, place(), H, c_.ffn);
  }
  if (parts & SsmCfg::Moe) {
    C.cut = !mtp || c_.chonk.mtp_shortcut;
    if (C.cut) C.ln3 = dev(p + "shortcut_layernorm.weight", H);
    if (mtp) C.fs[0] = 1.f;
    else read(p + "shortcut.read", C.fs);
    L.router = lin({f + "gate"}, wide, place(), c_.experts, H);
    if (!src_->has(f + "gate.e_score_correction_bias")) FAIL("%sgate: no load balancing bias", f.c_str());  // (moe_split.cpp would take none for zeros)
    used.push_back(f + "gate.e_score_correction_bias");
    L.sh_gate_up = lin({f + "shared_experts.up_proj"}, dc, place(), c_.shared_ffn, H);
    L.sh_down = lin({f + "shared_experts.down_proj"}, dc, place(), H, c_.shared_ffn);
    C.li = lin({f + "fc1_latent_proj"}, dc, place(), c_.ssm.latent, H);
    C.lo = lin({f + "fc2_latent_proj"}, dc, place(), H, c_.ssm.latent);
    C.ln = dev(f + "latent_norm.weight", c_.ssm.latent);
  }
  // what the file has for the layer and this graph does not use would be left out without a word (the grids' own scales: the weights are stored on them)
  for (const std::string& t : src_->names())
    if (t.compare(0, p.size(), p) == 0 && std::find(used.begin(), used.end(), t) == used.end() && !((parts & SsmCfg::Moe) && t.compare(p.size(), 11, "mlp.experts") == 0) && t.find(".qscale_") == std::string::npos)
      FAIL("%s: no part of this kind of layer", t.c_str());
}

// what lies beside the layers, once those are placed
void Model::chonk_load_rest() {
  Chonk& C = *chonk_;
  const int H = c_.hidden, S = c_.chonk.streams;
  const std::vector<float> r = host_f32(*src_, "readout.read");
  if ((int)r.size() != S) FAIL("the readout has %zu factors", r.size());
  for (int k = 0; k < S; k++) C.out_f[k] = to_bf(src_->gguf() ? r[k] : sigm(r[k]));
  C.out_n = load_vec(*src_, "norm.weight");
  if (!c_.chonk.drafts) return;
  C.mtp = std::make_unique<Layer>();
  C.mtp->attn_idx = (int)C.page_at.size() - 1;
  load_chonk_layer(c_.layers, *C.mtp);
  C.join = lin_of({"mtp.linear"}, o_.dense.conv(WT::BF16), place());
  if (C.join.N != H || C.join.K != 2 * H) FAIL("the next-token layer's input projection is %d x %d", C.join.N, C.join.K);
  C.ne = load_vec(*src_, "mtp.norm_e.weight");
  C.nh = load_vec(*src_, "mtp.norm_h.weight");
  C.nx = load_vec(*src_, "mtp.norm.weight");
  for (Linear* p : layer_lins(*C.mtp)) pack(*p, false);
  pack(C.join, false);
  C.last = DBuf((size_t)o_.max_seqs * H * 2, false);
  C.last.zero();
}

std::vector<Linear*> Model::chonk_lins(Layer& L) {
  std::vector<Linear*> v;
  for (Linear* p : {&L.ck->in, &L.ck->qi, &L.ck->li, &L.ck->lo})
    if (p->wp()) v.push_back(p);
  return v;
}

kern::MqaPages Model::chonk_pages(int attn_idx) const {
  kern::MqaPages p;
  p.pool = const_cast<uint8_t*>(kpool_.as<uint8_t>()) + chonk_->page_at[attn_idx] * npages_;
  p.ptab = d_ptab_.as<int>();
  p.maxp = maxp_;
  p.kv8 = chonk_->page_kv8[attn_idx];
  return p;
}

void Model::chonk_page_copy(int from, int to) {
  for (size_t i = 0; i < chonk_->page_at.size(); i++) {
    uint8_t* const p = kpool_.as<uint8_t>() + chonk_->page_at[i] * npages_;
    const size_t b = (size_t)kern::mqa_page(chonk_->page_kv8[i]);
    HIP_CHECK(hipMemcpyAsync(p + to * b, p + from * b, b, hipMemcpyDeviceToDevice, st_main()));
  }
}

// The pass's small tables: the runs of the delta products, the rows that choose their keys. (R.slot, R.pos: every row's; the runs of R.pre whose item keeps its states: drafted tokens)
void Model::chonk_rows(Rows& R, const std::vector<uint8_t>& keeps) {
  Chonk& C = *chonk_;
  std::vector<kern::GdpRun> runs;
  std::vector<int> sel(R.M, -1), len, tiles;
  C.next.clear();
  R.ck_most = R.ck_longest = 0;
  auto item = [&](int slot, int r0, int n, int start, bool keep) {
    kern::GdpRun q{r0, n, slot, start, slots_[slot].place, 1, {slots_[slot].place, 0, 0, 0}};
    if (keep) {
      if (n > C.places) FAIL("%d drafted tokens at once", n);
      q.keep = n;
      for (int i = 0; i < n; i++) q.to[i] = (q.from + 1 + i) % C.places;
      C.next.push_back({slot, n, {q.to[0], q.to[1], q.to[2], q.to[3]}, r0, start, {}});
    }
    runs.push_back(q);
    R.ck_longest = std::max(R.ck_longest, n);
    for (int i = std::max(0, c_.chonk.best - start), k = 0; i < n; i++, k++) {
      if (k % 4 == 0) tiles.insert(tiles.end(), {slot, 0}), len.resize(tiles.size() * 2, 0);
      sel[r0 + i] = (int)(tiles.size() / 2 - 1) * 4 + k % 4;
      len[sel[r0 + i]] = tiles.back() = start + i + 1;
      R.ck_most = std::max(R.ck_most, start + i + 1);
    }
  };
  for (int m = 0; m < R.nd; m++) item(R.slot[m], m, 1, R.pos[m], false);
  for (size_t i = 0; i < R.pre.size(); i++) item(R.pre[i].slot, R.pre[i].r0, R.pre[i].n, R.pre[i].start, i < keeps.size() && keeps[i]);
  R.put(R.ck_runs, runs);
  R.put(R.ck_sel, sel);
  R.put(R.ck_len, len);
  R.put(R.ck_tile, tiles);
  R.ck_nruns = (int)runs.size();
  R.ck_tiles = (int)tiles.size() / 2;
}

// a token's row of the embedding table, or the row that stands in for one (a picture's)
void Model::emb_row(int t, bf16_t* e) {
  const int H = c_.hidden;
  if (t < 0) {
    int r = 0;
    const Soft* s = soft_of(t, &r);
    if (!s || s->rows.empty()) FAIL("no input row %d", -1 - t);
    memcpy(e, &s->rows[(size_t)r * H], (size_t)H * 2);
    return;
  }
  if (t >= c_.vocab) FAIL("token %d out of range", t);
  if (gg_) {
    std::vector<float> v(H);
    gg_->embed(t, v.data());
    for (int k = 0; k < H; k++) e[k] = f2bf(v[k]);
  } else {
    memcpy(e, emb_ + (size_t)t * H * 2, (size_t)H * 2);
  }
}

// ---- the residual: what waits to be written goes with the next reads
struct Model::ChonkS {
  bf16_t* s;
  int M, S;
  const ChonkPort* port = nullptr;
  DBuf u, u2;             // what waits
  bool fresh = false;
  const bf16_t* first = nullptr;
};
void Model::chonk_read(ChonkS& r, int n, const float* const* f, const float* const* v, bf16_t* const* y, const ChonkL* idx, bf16_t* z) {
  kern::StreamsA a;
  a.s = r.s; a.M = r.M; a.S = r.S; a.H = c_.hidden; a.eps = c_.eps;
  if (r.first) a.u = r.first, a.ldu = a.H, a.fresh = true;
  else if (r.port) {
    a.u = r.u.as<bf16_t>(); a.ldu = a.H;
    if (r.u2) a.u2 = r.u2.as<bf16_t>(), a.ldu2 = a.H;
    for (int k = 0; k < r.S; k++) a.keep[k] = r.port->keep[k], a.put[k] = r.port->put[k];
  }
  a.reads = n;
  for (int i = 0; i < n; i++) {
    for (int k = 0; k < r.S; k++) a.f[i][k] = f[i][k];
    a.v[i] = v[i]; a.y[i] = y[i]; a.ldy[i] = a.H;
  }
  if (idx) a.lw = idx->qw.as<float>(), a.lb = idx->qb.as<float>(), a.leps = c_.chonk.idx_eps, a.z = z, a.ldz = a.H;
  if (!rt::seg_streams(a)) kern::streams(a, st_main());
  r.first = nullptr;
  r.port = nullptr;
  r.u.reset();
  r.u2.reset();
}

// ---- a row's sums whatever stands beside it. The kernels of linears add up in three orders: the GEMVs, the skinny ones, the general GEMM's; which one runs is a matter of the number of rows, so a
// sequence's numbers would change with its neighbours, the length of a prompt's chunks, the tokens drafted (every other operator of this model, its experts' products too, gives a row the same bits
// in any pass). Here a step's row (one token of an answer, or a run of drafted ones) always has the GEMVs' sums, a prompt's row the GEMM's: passes hold one kind or are made in parts, steps of up to
// 16 rows at a time (the decode kernel's units take the rows in passes: kern::GemvA::glu 8). That costs nothing up to 4 rows, 3 % of a step at 5 and 22 % at 16; rounding between batches does no harm,

std::vector<std::vector<int>> Model::chonk_parts(const std::vector<Item>& items) const {
  const auto set = [](const char* k) { const char* const e = getenv(k); return e && atoi(e) != 0; };
  static const bool free = set("KORAT_CHONK_FREE"), always = set("KORAT_CHONK_APART");
  std::vector<std::vector<int>> v;
  if (free) return v;
  int steps = 0;  // (rows of answers; a prompt read again to be gone on from is none)
  for (const Item& it : items) steps += it.again || (!it.run && (it.prompt || it.tokens.size() != 1)) ? 0 : (int)it.tokens.size();
  if (!always && steps > 4) return v;
  std::vector<std::vector<int>> first;
  std::vector<int> prompts, runs;
  int rows = 0;
  for (int i = 0; i < (int)items.size(); i++) {
    const Item& it = items[i];
    if (it.again && it.tokens.size() > 1) { first.push_back({i}); continue; }
    if (!it.run && (it.prompt || it.tokens.size() != 1)) { prompts.push_back(i); continue; }
    if (it.run && it.tokens.size() > 1) { runs.push_back(i); rows += (int)it.tokens.size(); continue; }
    if (v.empty() || v.back().size() == (size_t)kern::kSegMaxRows) v.emplace_back();
    v.back().push_back(i);
  }
  if (!runs.empty()) {  // (the last part: what is drafted next stands on its rows)
    if (!v.empty() && (int)v.back().size() + rows <= kern::kSegMaxRows) runs.insert(runs.begin(), v.back().begin(), v.back().end()), v.pop_back();
    v.push_back(std::move(runs));
  }
  if (!prompts.empty()) first.push_back(std::move(prompts));
  v.insert(v.begin(), first.begin(), first.end());
  return v;
}
std::vector<float> Model::chonk_apart(const std::vector<std::vector<int>>& parts, const std::vector<Item>& items, int K, std::vector<Cand>* cands) {
  std::vector<int> at(items.size() + 1, 0);
  for (size_t i = 0; i < items.size(); i++) at[i + 1] = at[i] + (items[i].logits == 1 ? 1 : items[i].logits == 2 ? (int)items[i].tokens.size() : items[i].logits == 3 ? (int)items[i].at.size() : 0);
  std::vector<float> out(cands ? 0 : (size_t)at.back() * c_.vocab);
  if (cands) cands->assign(at.back(), {});
  apart_ = true;
  std::vector<int> row(items.size());  // (dumps: a pass has its items of one token first)
  for (int one = 1, r = 0; one >= 0; one--)
    for (size_t i = 0; i < items.size(); i++)
      if ((items[i].tokens.size() == 1) == one) row[i] = r, r += (int)items[i].tokens.size();
  part_rows_.first = 0;
  part_kept_.clear();
  part_of_.assign(at.back(), {0, 0});
  try {
    for (const auto& p : parts) {
      std::vector<Item> v;
      for (int i : p) v.push_back(items[i]);
      part_rows_.second.clear();
      for (int one = 1; one >= 0; one--)
        for (int i : p)
          for (int r = 0; r < (int)items[i].tokens.size() && (items[i].tokens.size() == 1) == one; r++) part_rows_.second.push_back(row[i] + r);
      std::vector<Cand> c;
      const std::vector<float> f = forward_impl(v, K, cands ? &c : nullptr);
      size_t from = 0;
      for (int i : p)
        for (int r = at[i]; r < at[i + 1]; r++, from++) {
          if (cands) (*cands)[r] = std::move(c[from]);
          else std::copy_n(f.begin() + from * c_.vocab, c_.vocab, out.begin() + (size_t)r * c_.vocab);
        }
      from = 0;
      for (int i : p)
        for (int r = at[i]; r < at[i + 1]; r++) part_of_[r] = {part_rows_.first, (int)from++};
      part_kept_.push_back(std::move(kept_));
      kept_ = {};
      part_rows_.first++;
    }
  } catch (...) {
    apart_ = false;
    throw;
  }
  apart_ = false;
  return out;
}

// a step's linear: every row the GEMVs' sums. capped: bf16 outputs behind cap2_rows, in a decode segment alone (false: not done)
bool Model::chonk_step(const Linear& L, const QAct& q, int M, void* out, int64_t ldo, kern::OutMode mode, bool capped) {
  if (L.low || L.bias || M > kern::kSegMaxRows || !kern::gemv_supported(q.xt, L.wt, 1, L.K)) return false;  // (weights in blocks: one definition of a row's sums, arch/blockq.h)
  if (q.xt == WT::I8 && L.wt == WT::I4) {  // (whole numbers' sums: the general GEMM's are a row's own already, and this model's builds have no units for them)
    if (!capped) chonk_prompt(L, q, M, out, ldo, mode);
    return !capped;
  }
  kern::GemvA g;
  g.x = q.x; g.ldx = q.ld; g.xt = q.xt; g.sx = q.sx;
  if (L.packed()) g.w = L.wp(), g.ldw = L.K, g.wl = kern::Layout::Pack12, g.sw = L.pk_head();
  else g.w = L.wp(), g.ldw = L.wld(), g.wl = L.wl, g.wt = L.wt, g.sw = L.ws.as<float>();
  g.M = M; g.N = L.N; g.K = L.K; g.out = out; g.ldo = ldo; g.mode = capped ? kern::OutMode::StoreBF16 : mode;
  g.glu = (uint8_t)((M > 4 ? 8 : 0) | (capped ? 3 : 0));
  if (rt::seg_gemv(g)) return true;
  if (capped) return false;
  g.glu = 0;
  const int nb = L.packed() ? std::min(L.N, 32768) : L.N;  // (launches: plain weights, eight rows at a time)
  for (int n0 = 0; n0 < L.N; n0 += nb) {
    Linear S;
    if (L.packed()) S = unpacked(L, n0, std::min(nb, L.N - n0)), g.w = S.wp(), g.ldw = S.wld(), g.wl = S.wl, g.sw = nullptr, g.N = S.N;
    for (int m = 0; m < M; m += 8) {
      kern::GemvA h = g;
      h.M = std::min(8, M - m);
      h.x = (const uint8_t*)g.x + (int64_t)m * g.ldx * kern::dt_bits(g.xt) / 8;
      if (h.sx) h.sx += m;
      h.out = (uint8_t*)g.out + ((int64_t)m * ldo + n0) * (mode == kern::OutMode::StoreBF16 ? 2 : 4);
      kern::gemv(h, st_main());
    }
  }
  return true;
}
// a small linear with bf16 weights on the pass's bf16 rows
void Model::chonk_rows16(const Linear& L, const bf16_t* x, int M, void* out, kern::OutMode mode) {
  if (sums_ == Sums::Any) return lin_bf16(L, x, L.K, M, out, L.N, mode);
  QAct q;
  q.x = q.xbp = x; q.ld = q.ldb = L.K; q.M = M; q.K = L.K; q.xt = WT::BF16;
  lin(L, q, M, out, L.N, mode);
}
// a prompt's: the general GEMM however few they are, what adapters add inside it
void Model::chonk_prompt(const Linear& L, const QAct& q, int M, void* out, int64_t ldo, kern::OutMode mode) {
  DBuf s;
  kern::GemmOut go;
  go.out = out; go.ldo = ldo; go.mode = mode;
  if (L.has_lora() && L.lora_active()) return linear_rows(L, q, 0, M, go, lora_extra(L, q.xbp, q.ldb, M, s));
  linear(L, q, go);
}

void Model::chonk_lin(const Linear& L, const bf16_t* x, int M, bf16_t* out, const float* norm, const float* x32) {
  QAct q;
  sched::LongPass whole(sums_ == Sums::Prompt);
  if (x32) quant_act(q, x32, L.K, M, L.K, norm ? kern::Pro::RMSNormW : kern::Pro::F32, norm, c_.eps, L, act(o_.dense, L));
  else quant_act(q, x, L.K, M, L.K, kern::Pro::BF16, nullptr, 0.f, L, act(o_.dense, L));
  lin(L, q, M, out, L.N, kern::OutMode::StoreBF16);
}

// up x through the activation in the last step of the linear's own units, where a decode segment has them (kern::GemvA::glu 3: a cap of 16, as published)
bool Model::chonk_up(const Linear& L, const QAct& q, int M, bf16_t* out) {
  if (c_.chonk.cap != 16.f || !rt::seg_scope_open() || L.low || L.bias || !by_gemv(L, q.xt, M) || L.lora_active()) return false;
  if (sums_ == Sums::Step) return chonk_step(L, q, M, out, L.N, kern::OutMode::StoreBF16, true);
  kern::GemvA g;
  g.x = q.x; g.ldx = q.ld; g.xt = q.xt; g.sx = q.sx;
  if (L.packed()) g.w = L.wp(), g.ldw = L.K, g.wl = kern::Layout::Pack12, g.sw = L.pk_head();
  else g.w = L.wp(), g.ldw = L.wld(), g.wl = L.wl, g.wt = L.wt, g.sw = L.ws.as<float>();
  g.M = M; g.N = L.N; g.K = L.K; g.out = out; g.ldo = L.N; g.glu = 3;
  return sched::lin_skinny(kern::dt_bits(q.xt), M) && kern::skinny_supported(q.xt, L.wt, M, L.N, L.K, false) ? rt::seg_skinny(g) : rt::seg_gemv(g);
}

// down(max(16 tanh(up x / 16), 0)^2)
void Model::chonk_half(const Linear& up, const Linear& down, const bf16_t* x, int M, bf16_t* out) {
  QAct q;
  sched::LongPass whole(sums_ == Sums::Prompt);
  quant_act(q, x, up.K, M, up.K, kern::Pro::BF16, nullptr, 0.f, up, act(o_.dense, up));
  DBuf h((size_t)M * up.N * 2);
  if (!chonk_up(up, q, M, h.as<bf16_t>())) {
    DBuf u((size_t)M * up.N * 4);
    lin(up, q, M, u.get(), up.N, kern::OutMode::StoreF32);
    kern::Cap2A c;
    c.x = u.as<float>(); c.ldx = up.N; c.M = M; c.N = up.N; c.cap = c_.chonk.cap; c.out = h.as<bf16_t>(); c.ldo = up.N;
    if (!rt::seg_cap2_rows(c, M)) kern::cap2_rows(c, st_main());
  }
  chonk_lin(down, h.as<bf16_t>(), M, out);
}

DBuf Model::chonk_gdp(const Layer& L, const bf16_t* y, const Rows& R) {
  const ChonkL& C = *L.ck;
  const int M = R.M, h = c_.chonk.H, S = (int)slots_.size();
  DBuf x((size_t)M * C.in.N * 2), g((size_t)M * C.g.N * 2), o((size_t)M * h * 64 * 2), u((size_t)M * c_.hidden * 2);
  chonk_lin(C.in, y, M, x.as<bf16_t>());
  chonk_rows16(C.g, y, M, g.get(), kern::OutMode::StoreBF16);
  kern::GdpA a;
  a.H = h; a.x = x.as<bf16_t>(); a.ldx = C.in.N; a.g = g.as<bf16_t>(); a.ldg = C.g.N; a.conv = C.conv.as<float>(); a.head = C.head.as<float>();
  a.floor = c_.chonk.floor * 1.4426950408889634f; a.w = L.gnorm.as<float>(); a.eps = c_.eps;
  a.ring = (bf16_t*)(conv_.as<uint8_t>() + (size_t)L.lin_idx * S * c_.conv_bytes());
  a.places = chonk_->places;
  a.state = (float*)(rec_.as<uint8_t>() + (size_t)L.lin_idx * S * c_.rec_bytes());
  a.run = R.ck_runs.as<kern::GdpRun>(); a.runs = R.ck_nruns; a.longest = R.ck_longest; a.out = o.as<bf16_t>(); a.ldo = h * 64;
  sched::recur_plan(a, M);
  if (!rt::seg_gdp(a, M)) kern::gdp(a, st_main());
  chonk_lin(L.o, o.as<bf16_t>(), M, u.as<bf16_t>());
  return u;
}

DBuf Model::chonk_attn(const Layer& L, const bf16_t* y, const bf16_t* z, const Rows& R) {
  const ChonkL& C = *L.ck;
  const int M = R.M, nq = c_.heads * c_.head_dim, places = R.ck_tiles * 4, best = c_.chonk.best;
  const kern::MqaPages pg = chonk_pages(L.attn_idx);
  DBuf q((size_t)M * L.qkv.N * 2), k((size_t)M * C.ki.N * 2), qi, q8, f, idx, o((size_t)M * nq * 2), u((size_t)M * c_.hidden * 2);
  chonk_lin(L.qkv, y, M, q.as<bf16_t>());
  chonk_rows16(C.ki, y, M, k.get(), kern::OutMode::StoreBF16);
  if (places) {
    qi = DBuf((size_t)M * C.qi.N * 2);
    q8 = DBuf((size_t)R.ck_tiles * kern::DSA_QTILE);
    f = DBuf((size_t)places * 16);
    idx = DBuf((size_t)places * best * 4);
    chonk_lin(C.qi, z, M, qi.as<bf16_t>());
  }
  kern::MqaPutA a;
  a.kv = q.as<bf16_t>() + nq; a.ldkv = L.qkv.N; a.ki = k.as<bf16_t>(); a.ldki = C.ki.N; a.w = C.kw.as<float>(); a.b = C.kb.as<float>(); a.eps = c_.chonk.idx_eps;
  a.slot = R.d_slot.as<int>(); a.pos = R.d_pos.as<int>(); a.M = M; a.p = pg;
  if (places) a.qi = qi.as<bf16_t>(), a.ldqi = C.qi.N, a.sel = R.ck_sel.as<int>(), a.q8 = q8.as<uint8_t>(), a.f = f.as<float>();
  if (!rt::seg_mqa_put(a)) kern::mqa_put(a, st_main());
  if (places) {  // (scores of all keys for some tiles of rows at once: at most 128 MB of them)
    const int64_t ld = align_up((size_t)R.ck_most, 64);
    const int per = (int)std::max<int64_t>(1, (int64_t(128) << 20) / (ld * 16));
    DBuf s((size_t)std::min(per, R.ck_tiles) * 4 * ld * 4);
    for (int t0 = 0; t0 < R.ck_tiles; t0 += per) {
      const int n = std::min(per, R.ck_tiles - t0);
      kern::DsaScoreA sc;
      sc.q8 = q8.as<uint8_t>() + (size_t)t0 * kern::DSA_QTILE; sc.f = f.as<float>() + (size_t)t0 * 16; sc.tile = R.ck_tile.as<int>() + t0 * 2; sc.tiles = n; sc.most = R.ck_most; sc.p = pg;
      sc.s = s.as<uint32_t>(); sc.ld = ld;
      if (!rt::seg_dsa_score(sc, M)) kern::dsa_score(sc, st_main());
      kern::DsaPickA p;
      p.s = s.as<uint32_t>(); p.ld = ld; p.len = R.ck_len.as<int>() + t0 * 4; p.R = n * 4; p.best = best; p.most = R.ck_most; p.tile = sc.tile; p.ptab = pg.ptab; p.maxp = pg.maxp; p.idx = idx.as<int>() + (size_t)t0 * 4 * best;
      if (!rt::seg_dsa_pick(p, M)) kern::dsa_pick(p, st_main());
    }
  }
  kern::MqaA m;
  m.q = q.as<bf16_t>(); m.ldq = L.qkv.N; m.M = M; m.slot = a.slot; m.pos = a.pos; m.p = pg; m.best = best; m.out = o.as<bf16_t>(); m.ldo = nq;
  if (places) m.sel = a.sel, m.idx = idx.as<int>();
  if (!rt::seg_mqa(m)) kern::mqa(m, st_main());
  chonk_lin(L.o, o.as<bf16_t>(), M, u.as<bf16_t>());
  return u;
}

// one layer; the residual's last write waits in r. e: the layer's number among those with experts
void Model::chonk_layer(const Layer& L, int parts, int e, ChonkS& r, const Rows& R) {
  const ChonkL& C = *L.ck;
  const int M = R.M, H = c_.hidden, W = c_.ssm.latent;
  const bool moe = parts & SsmCfg::Moe, att = parts & SsmCfg::Attn, pick = att && R.ck_tiles;
  const size_t row = (size_t)M * H * 2;
  DBuf y(row), ys, z, yf;
  if (moe) ys = DBuf(row);
  if (pick) z = DBuf(row);
  const float *f[2] = {C.mix.f, C.fs}, *v[2] = {L.ln1.as<float>(), C.cut ? C.ln3.as<float>() : nullptr};
  bf16_t* o[2] = {y.as<bf16_t>(), ys.as<bf16_t>()};
  chonk_read(r, moe && C.cut ? 2 : 1, f, v, o, pick ? &C : nullptr, z.as<bf16_t>());
  prof("residual");
  auto mixer = [&] {
    r.u = att ? chonk_attn(L, y.as<bf16_t>(), z.as<bf16_t>(), R) : chonk_gdp(L, y.as<bf16_t>(), R);
    r.port = &C.mix;
    prof(att ? "attn" : "gdp");
  };
  auto second = [&] {
    yf = DBuf(row);
    const float *f2 = C.ffn.f, *v2 = L.ln2.as<float>();
    bf16_t* o2 = yf.as<bf16_t>();
    chonk_read(r, 1, &f2, &v2, &o2, nullptr, nullptr);
    prof("residual");
  };
  if (!moe) {
    mixer();
    if (!(parts & SsmCfg::Mlp)) return;
    second();
    DBuf u(row);
    chonk_half(L.gate_up, L.down, yf.as<bf16_t>(), M, u.as<bf16_t>());
    r.u = std::move(u);
    r.port = &C.ffn;
    prof("ffn");
    return;
  }
  DBuf us(row);
  auto between = [&] {
    if (C.cut) mixer(), second();
    chonk_half(L.sh_gate_up, L.sh_down, yf.as<bf16_t>(), M, us.as<bf16_t>());
    prof("shared");
  };
  if (!C.cut) {  // (experts behind the mixer, as anywhere else)
    mixer();
    second();
  }
  const bf16_t* x = C.cut ? ys.as<bf16_t>() : yf.as<bf16_t>();
  DBuf logits((size_t)M * c_.experts * 4), next, lx((size_t)M * W * 2), lo((size_t)M * W * 4), ur(row);
  chonk_rows16(L.router, x, M, logits.get(), kern::OutMode::StoreF32);
  if (moe_->prefetching() && M <= 16 && e + 1 < (int)c_.ssm.moe_at.size() && c_.ssm.moe_at[e + 1] < c_.layers && r.S > 1) {
    // (what the next router would say to the residual as it is now: its experts' reads begin)
    const Layer& N = layers_[c_.ssm.moe_at[e + 1]];
    DBuf yn(row);
    const float *fn = N.ck->fs, *vn = N.ck->ln3.as<float>();
    bf16_t* on = yn.as<bf16_t>();
    chonk_read(r, 1, &fn, &vn, &on, nullptr, nullptr);
    next = DBuf((size_t)M * c_.experts * 4);
    chonk_rows16(N.router, on, M, next.get(), kern::OutMode::StoreF32);
  }
  chonk_lin(C.li, x, M, lx.as<bf16_t>());
  prof("moe_router");
  moe_->forward(e, lx.as<bf16_t>(), W, logits.as<float>(), M, lo.as<float>(), W, next ? next.as<float>() : nullptr, true, between);
  chonk_lin(C.lo, nullptr, M, ur.as<bf16_t>(), C.ln.as<float>(), lo.as<float>());
  r.u = std::move(ur);
  r.u2 = std::move(us);
  r.port = &C.ffn;
  prof("moe_experts");
}

// all layers: the rows behind the final norm, fp32 [M][H] (their bf16 numbers), as the head reads them
DBuf Model::chonk_layers(Rows& R) {
  Chonk& C = *chonk_;
  const int M = R.M, H = c_.hidden, S = c_.chonk.streams;
  DBuf s((size_t)M * S * H * 2), h((size_t)M * H * 2), x((size_t)M * H * 4);
  ChonkS r{s.as<bf16_t>(), M, S};
  r.first = R.d_emb.as<bf16_t>();
  int e = 0;
  for (int l = 0; l < c_.layers; l++) {
    Layer& L = layers_[l];
    stack_.acquire(l);
    chonk_layer(L, c_.ssm.parts[l], e, r, R);
    e += (c_.ssm.parts[l] & SsmCfg::Moe) != 0;
    if (!dump_.empty()) {  // (tests: the streams behind the layer, one after the other)
      if (r.port || r.first) chonk_read(r, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
      const auto b = download<uint16_t>(s.get(), (size_t)M * S * H);
      std::vector<float> hx(b.size());
      for (size_t i = 0; i < b.size(); i++) hx[i] = bf2f(b[i]);
      // (a pass made in parts: the rows where they stand in the pass)
      FILE* f = fopen(strf("%s%d.f32", dump_.c_str(), l).c_str(), apart_ && part_rows_.first ? "r+b" : "wb");
      const size_t rb = (size_t)S * H * 4;
      for (int m = 0; m < M; m++)
        if (!f || fseek(f, (long)((apart_ ? (size_t)part_rows_.second[m] : (size_t)m) * rb), SEEK_SET) || fwrite(&hx[(size_t)m * S * H], 1, rb, f) != rb) FAIL("cannot write %s%d.f32", dump_.c_str(), l);
      fclose(f);
    }
    stack_.release(l);
  }
  const float *f = C.out_f, *v = C.out_n.as<float>();
  bf16_t* o = h.as<bf16_t>();
  chonk_read(r, 1, &f, &v, &o, nullptr, nullptr);
  if (!rt::seg_rows_f32(h.as<bf16_t>(), M, H, 1, x.as<float>())) kern::bf16_to_f32(h.as<bf16_t>(), x.as<float>(), (int64_t)M * H, st_main());
  if (c_.chonk.drafts) C.rows = std::move(h);
  return x;
}

// ---- the next-token layer
// Behind a pass: every sequence whose tokens stand gives the layer its keys, a pair (token j's row, token j + 1) at position j; the last row waits for the token behind it
void Model::chonk_after(const std::vector<Item>& items, const std::vector<int>& r0, const std::vector<uint8_t>& keeps) {
  Chonk& C = *chonk_;
  if (!c_.chonk.drafts) return;
  std::vector<ChonkPair> v;
  std::vector<std::pair<int, int>> last;
  for (size_t i = 0; i < items.size(); i++) {
    const Item& it = items[i];
    if (keeps[i]) {  // (accept says how many of them stand; the row in front of them waits still, if nobody guessed behind it)
      if (const int at = slots_[it.slot].len; at && slots_[it.slot].paired < at) v.push_back({it.slot, at - 1, it.tokens[0], -1}), slots_[it.slot].paired = at;
      std::find_if(C.next.begin(), C.next.end(), [&](const Chonk::Next& k) { return k.slot == it.slot; })->tok = it.tokens;
      continue;
    }
    const int n = (int)it.tokens.size(), start = slots_[it.slot].len;
    for (int j = start ? -1 : 0; j < n - 1; j++) v.push_back({it.slot, start + j, it.tokens[j + 1], j < 0 ? -1 : r0[i] + j});
    last.push_back({it.slot, r0[i] + n - 1});
    slots_[it.slot].paired = start + n - 1;
  }
  if (!v.empty()) chonk_pairs(v, C.rows, nullptr);
  chonk_last(last, C.rows);
}
void Model::chonk_last(const std::vector<std::pair<int, int>>& v, const DBuf& rows) {
  const size_t b = (size_t)c_.hidden * 2;
  for (auto& [slot, r] : v) HIP_CHECK(hipMemcpyAsync(chonk_->last.as<uint8_t>() + slot * b, rows.as<uint8_t>() + r * b, b, hipMemcpyDeviceToDevice, st_main()));
}

// The layer over pairs (a slot's in the order of their positions); out: the rows behind its norm
void Model::chonk_pairs(const std::vector<ChonkPair>& v, const DBuf& rows, DBuf* out) {
  Chonk& C = *chonk_;
  const int M = (int)v.size(), H = c_.hidden;
  const size_t b = (size_t)H * 2;
  if (sums_ != Sums::Any) sums_ = M <= kern::kSegMaxRows ? Sums::Step : Sums::Prompt;  // (guesses: whatever is fast)
  Rows R;
  R.M = M;
  for (int m = 0; m < M; m++) {
    R.slot.push_back(v[m].slot);
    R.pos.push_back(v[m].pos);
    if (m && v[m].slot == v[m - 1].slot) R.pre.back().n++;
    else R.pre.push_back({v[m].slot, m, 1, v[m].pos});
  }
  R.put(R.d_slot, R.slot);
  R.put(R.d_pos, R.pos);
  const auto keep = std::move(C.next);
  chonk_rows(R, {});
  C.next = keep;
  bf16_t* e = R.room<bf16_t>(R.d_emb, (size_t)M * H);
  for (int m = 0; m < M; m++) emb_row(v[m].tok, e + (size_t)m * H);
  R.send();
  if (!dirty_idx_.empty()) {
    DBuf di = upload(dirty_idx_), dv = upload(dirty_val_);
    kern::scatter_i32_d(d_ptab_.as<int>(), di.as<int>(), dv.as<int>(), (int)dirty_idx_.size(), st_main());
    dirty_idx_.clear();
    dirty_val_.clear();
  }
  DBuf hr((size_t)M * b), s((size_t)M * b), j((size_t)M * b * 2), x((size_t)M * b), h((size_t)M * b);
  for (int m = 0; m < M;) {  // (runs of rows that lie side by side)
    int n = 1;
    while (m + n < M && v[m].row >= 0 && v[m + n].row == v[m].row + n) n++;
    const uint8_t* from = v[m].row < 0 ? C.last.as<uint8_t>() + v[m].slot * b : rows.as<uint8_t>() + v[m].row * b;
    HIP_CHECK(hipMemcpyAsync(hr.as<uint8_t>() + m * b, from, n * b, hipMemcpyDeviceToDevice, st_main()));
    m += n;
  }
  std::optional<rt::SegScope> seg;
  seg.emplace(M <= kern::kSegMaxRows, false);
  for (int k = 0; k < 2; k++) {
    kern::StreamsA a;
    a.s = s.as<bf16_t>(); a.M = M; a.S = 1; a.H = H; a.u = k ? hr.as<bf16_t>() : R.d_emb.as<bf16_t>(); a.ldu = H; a.fresh = true; a.reads = 1; a.f[0][0] = 1.f; a.eps = c_.eps;
    a.v[0] = (k ? C.nh : C.ne).as<float>(); a.y[0] = j.as<bf16_t>() + k * H; a.ldy[0] = 2 * H;
    if (!rt::seg_streams(a)) kern::streams(a, st_main());
  }
  chonk_lin(C.join, j.as<bf16_t>(), M, x.as<bf16_t>());
  ChonkS r{s.as<bf16_t>(), M, 1};
  r.first = x.as<bf16_t>();
  chonk_layer(*C.mtp, SsmCfg::Attn | SsmCfg::Moe, (int)c_.ssm.moe_at.size() - 1, r, R);
  if (!out) return;  // (its keys are what the pass was for)
  const float one = 1.f, *f = &one, *n = C.nx.as<float>();
  bf16_t* o = h.as<bf16_t>();
  chonk_read(r, 1, &f, &n, &o, nullptr, nullptr);
  *out = std::move(h);
}

void Model::chonk_accept(int s, int n) {
  Chonk& C = *chonk_;
  for (auto& k : C.next)
    if (k.slot == s) {
      if (n < 1 || n > k.n) FAIL("accept %d of %d rows", n, k.n);
      slots_[s].place = k.to[n - 1];
      slots_[s].len += n - k.keep;
      k.keep = n;
      return;
    }
  if (n != 1) FAIL("accept %d rows: slot %d had no run", n, s);  // (a run of the sampled token alone is a step)
}

// The runs nobody guessed behind: the next-token layer reads their rows now, but for the newest, whose token is not known (it waits as any pass's last row)
void Model::chonk_runs() {
  Chonk& C = *chonk_;
  std::vector<ChonkPair> v;
  std::vector<std::pair<int, int>> last;
  for (auto& k : C.next) {
    if (!slots_[k.slot].used || slots_[k.slot].len != k.start + k.keep) continue;  // (the sequence is gone)
    for (int i = 0; i + 1 < k.keep; i++) v.push_back({k.slot, k.start + i, k.tok[i + 1], k.r0 + i});
    last.push_back({k.slot, k.r0 + k.keep - 1});
    slots_[k.slot].paired = k.start + k.keep - 1;
  }
  if (c_.chonk.drafts && !v.empty()) chonk_pairs(v, C.rows, nullptr);
  if (c_.chonk.drafts) chonk_last(last, C.rows);
  C.next.clear();
}

std::vector<std::vector<int>> Model::chonk_guess(const std::vector<Guess>& d, int depth, const More& more) {
  Chonk& C = *chonk_;
  std::vector<std::vector<int>> out(d.size());
  if (!c_.chonk.drafts || d.empty()) return out;
  depth = std::min(depth, C.places - 1);
  std::vector<ChonkPair> v;
  std::vector<int> at;
  std::vector<std::pair<int, int>> last;  // (the newest row stays: a pass without guesses pairs it once more, with the same token)
  for (const Guess& q : d) {
    const int len = slots_[q.slot].len;
    auto k = std::find_if(C.next.begin(), C.next.end(), [&](const Chonk::Next& x) { return x.slot == q.slot; });
    const int n = k == C.next.end() ? 1 : k->keep;  // the rows it has not read: of a run those that stand, else the last one
    for (int i = 0; i < n; i++) v.push_back({q.slot, len - n + i, i + 1 < n ? k->tok[i + 1] : q.token, k == C.next.end() ? -1 : k->r0 + i});
    at.push_back((int)v.size() - 1);
    slots_[q.slot].paired = len;
    if (k != C.next.end()) last.push_back({q.slot, k->r0 + n - 1}), C.next.erase(k);
  }
  chonk_runs();  // (runs of sequences nobody asks for: their rows are this pass's too)
  take_draft_pages(d, depth);
  DBuf rows, h;
  chonk_pairs(v, C.rows, &h);
  chonk_last(last, C.rows);
  for (int k = 0; k < depth; k++) {
    std::vector<ChonkPair> w;
    std::vector<float> sure;
    const std::vector<int> best = chonk_best(h, at, more ? &sure : nullptr);
    for (size_t i = 0; i < d.size(); i++) {
      out[i].push_back(best[i]);
      w.push_back({d[i].slot, slots_[d[i].slot].len + k, best[i], at[i]});
      at[i] = (int)i;
    }
    if ((more && !more(sure)) || k + 1 == depth) break;
    rows = std::move(h);
    chonk_pairs(w, rows, &h);
  }
  return out;
}

// pages for tokens that may never stand: the sequence keeps them for those that come in their place
void Model::take_draft_pages(const std::vector<Guess>& d, int depth) {
  for (const Guess& q : d) take_pages(q.slot, depth);
}

// the head's best token behind rows `at` of h
std::vector<int> Model::chonk_best(const DBuf& h, const std::vector<int>& at, std::vector<float>* sure) {
  const int n = (int)at.size(), H = c_.hidden, V = c_.vocab;
  DBuf x((size_t)n * H * 2), lg((size_t)n * lm_head_.N * 4), tv((size_t)n * 32), ti((size_t)n * 32);
  const int K = sure ? 8 : 1;  // (sure: the first's probability, among the 8 likeliest: mtp.cpp)
  for (int i = 0; i < n; i++)
    HIP_CHECK(hipMemcpyAsync(x.as<uint8_t>() + (size_t)i * H * 2, h.as<uint8_t>() + (size_t)at[i] * H * 2, (size_t)H * 2, hipMemcpyDeviceToDevice, st_main()));
  std::optional<rt::SegScope> seg;
  seg.emplace(n <= kern::kSegMaxRows, false);
  QAct q;
  quant_act(q, x.get(), H, n, H, kern::Pro::BF16, nullptr, 0.f, lm_head_, act(o_.head, lm_head_));
  lin(lm_head_, q, n, lg.get(), lm_head_.N, kern::OutMode::StoreF32);
  if (guess_logits) {
    const std::vector<float> v = download<float>(lg.get(), (size_t)n * lm_head_.N);
    for (int i = 0; i < n; i++) guess_logits->insert(guess_logits->end(), v.begin() + (size_t)i * lm_head_.N, v.begin() + (size_t)i * lm_head_.N + V);
  }
  const size_t sb = kern::topk_scratch_bytes(n, V);
  DBuf sc(sb ? sb : 4);
  kern::topk_rows(lg.as<float>(), lm_head_.N, n, V, K, tv.as<float>(), ti.as<int>(), sb ? sc.get() : nullptr, st_main());
  const std::vector<int> i = download<int>(ti.get(), (size_t)n * K);
  if (!sure) return i;
  const std::vector<float> v = download<float>(tv.get(), (size_t)n * K);
  std::vector<int> best;
  for (int r = 0; r < n; r++) {
    const float* const p = &v[(size_t)r * K];
    const size_t b = std::max_element(p, p + K) - p;
    double s = 0;
    for (int k = 0; k < K; k++) s += std::exp((double)p[k] - p[b]);
    best.push_back(i[(size_t)r * K + b]);
    sure->push_back((float)(1 / s));
  }
  return best;
}

// a sequence's state beside its pages, to or from a saved prefix: S as it is now, the convolutions' rings, the row that waits
size_t Model::chonk_snapshot_bytes() const { return (size_t)c_.n_linear() * (c_.conv_bytes() + c_.rec_bytes() / chonk_->places) + (c_.chonk.drafts ? (size_t)c_.hidden * 2 : 0); }
void Model::chonk_snapshot(int s, uint8_t* host, bool save) {
  const size_t cb = c_.conv_bytes(), pl = chonk_->places, rb = c_.rec_bytes() / pl, nl = c_.n_linear(), ns = slots_.size();
  auto copy = [&](uint8_t* dev, size_t dp, size_t w, size_t h) {
    if (save) HIP_CHECK(hipMemcpy2DAsync(host, w, dev, dp, w, h, hipMemcpyDeviceToHost, st_main()));
    else HIP_CHECK(hipMemcpy2DAsync(dev, dp, host, w, w, h, hipMemcpyHostToDevice, st_main()));
    host += w * h;
  };
  if (!save) slots_[s].place = 0;
  copy(conv_.as<uint8_t>() + s * cb, ns * cb, cb, nl);
  copy(rec_.as<uint8_t>() + (s * pl + slots_[s].place) * rb, ns * pl * rb, rb, nl);
  if (c_.chonk.drafts) copy(chonk_->last.as<uint8_t>() + (size_t)s * c_.hidden * 2, (size_t)c_.hidden * 2, (size_t)c_.hidden * 2, 1);
}

}  // namespace korat::llm
