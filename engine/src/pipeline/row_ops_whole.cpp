// Row ops (row_ops.h) of networks that see a whole sequence at once, pass after pass: the text and sound of a masked-diffusion model, the blocks of a DiT. All rows go through a layer together, and
// where one linear's or attention's rows are the next one's activations its kernels write them as those of the next read them (models/layers.h act_in_layout, RingTiles).
//
//   whole_qkv        rows -> q, k and v of all heads: a norm in front of the matrix, norms and turns of the heads behind it, in one launch
//   whole_attention  every run of queries over its run of keys. Runs are the sequences of a pass (with the text and without, the images of a batch), or read what others wrote
//   whole_linear     rows through a matrix, onto others or as they are
//   whole_mlp        y += down (silu(gate x) up x)
//
// whole_qkv + whole_attention + whole_linear in a group, q, k, v and o values between them, are what the engine's own networks do: K and V go straight into the ring's tiles, o into the fragments
// the last matrix reads. Alone each does the same sums over plain rows.
//
// Two streams of one sequence, each with matrices of its own, write q, k and v into places of the same buffers and read places of one o. What else a DiT's block has is a field more where it
// belongs, missing by default: a scale and a shift of the norm (kern::Pro::RMSNormAB, LayerNormAB), another pairing of the turns, or none (QKVEpi::rope_il, cs), columns behind v (QKVEpi::rest),
// heads of 64 and 256, a gate on what goes onto rows (OutMode::ResidGateF32), the other gated and ungated activations of an MLP.
#include <algorithm>
#include <cmath>
#include <cstring>
#include "models/layers.h"
#include "pipeline/row_ops.h"
#include "runtime/ops.h"
#include "runtime/runtime.h"

namespace korat::plan {

using namespace kernels;
namespace {

constexpr int64_t kRows = 1 << 20, kWide = 1 << 20;
[[noreturn]] void bad(const It& it, const std::string& why) { throw Bad{std::string(it.op.name) + ": " + why}; }
bool is(const It& it, const char* name) { return !strcmp(it.op.name, name); }
const Matrix& matrix(const It& it, int f, bool glu = false) {
  const Matrix& m = *(const Matrix*)it.weight(f).own;
  if (m.words || m.host) bad(it, std::string(it.op.field[f].name) + " is no matrix of the card's");
  if (m.glu != glu) bad(it, std::string(it.op.field[f].name) + (glu ? " is no gate with its up matrix" : " is a gate with its up matrix: that is an mlp's"));
  return m;
}
bf16_t* half(const It& it, int f) { return (bf16_t*)it.at(f); }
bool meet(const void* a, int64_t n, const void* b, int64_t m) { return a && b && (const float*)a < (const float*)b + m && (const float*)b < (const float*)a + n; }

// ---------------- the ops and what they touch ----------------
enum { qX, qNorm, qW, qQn, qKn, qCs, qQ, qK, qV, qRows, qHeads, qKvh, qD, qMost, qEps };
struct Heads { int H, HK, D; int64_t W, WK; };  // of q, of k and v, a head's width; both rows'
Heads heads(const It& it, int h, int kv, int d) {
  const Heads x{(int)it.whole(h, 1, 1024), (int)it.whole(kv, 1, 1024), (int)it.whole(d, 1, 4096), 0, 0};
  if (x.D != 128 || x.H % 2 || x.HK % 2) bad(it, "heads of 128, an even number of them");
  if (x.H % x.HK) bad(it, "heads of q and of k that do not go together");
  return {x.H, x.HK, x.D, (int64_t)x.H * x.D, (int64_t)x.HK * x.D};
}
// keys a turned v has room for: whole blocks of 64
int64_t most(const It& it, int f, int64_t keys) {
  const int64_t m = it.whole(f, keys, 2 * kRows);
  if (m % 64) bad(it, "v has room for whole blocks of 64 keys");
  return m;
}
void check_qkv(const It& it, const Spans& s) {
  const Linear& L = matrix(it, qW).lin;
  const Heads h = heads(it, qHeads, qKvh, qD);
  const int64_t M = it.whole(qRows, 1, kRows), room = most(it, qMost, M);
  if (L.N != h.W + 2 * h.WK) bad(it, "a matrix of " + std::to_string(L.N) + " rows for heads of " + std::to_string(h.W + 2 * h.WK));
  s.reads(qX, M * L.K); s.reads(qNorm, L.K); s.reads(qQn, h.D); s.reads(qKn, h.D); s.reads(qCs, M * h.D);
  s.writes(qQ, M * h.W / 2); s.writes(qK, M * h.WK / 2); s.writes(qV, h.WK * room / 2);
}

enum { aQ, aK, aV, aRuns, aO, aN, aRows, aKeys, aHeads, aKvh, aD, aMost, aScale };
struct Run4 { int q0, q, k0, k; };  // queries from q0 on, keys from k0 on
std::vector<Run4> runs(const It& it) {
  std::vector<Run4> r((size_t)it.whole(aN));
  memcpy(r.data(), it.v[aRuns].host, r.size() * sizeof(Run4));
  return r;
}
void check_attention(const It& it, const Spans& s) {
  const Heads h = heads(it, aHeads, aKvh, aD);
  const int64_t n = it.whole(aN, 1, 4096), M = it.whole(aRows, 1, kRows), keys = it.whole(aKeys, 1, kRows), room = most(it, aMost, keys);
  if (it.v[aRuns].room < (size_t)n * sizeof(Run4)) bad(it, "fewer runs than n");
  int64_t end = 0, last = 0;
  for (const Run4& r : runs(it)) {
    if (r.q0 < end || r.q < 1 || r.q0 % 16 || (int64_t)r.q0 + r.q > M) bad(it, "queries of runs go up, each run's from a multiple of 16 on, inside the rows");
    if (r.k0 < 0 || r.k < 1 || r.k0 % 16 || (int64_t)r.k0 + r.k > keys) bad(it, "a run's keys begin at a multiple of 16, inside the keys");
    if ((int64_t)r.k0 + (r.k + 63) / 64 * 64 > room) bad(it, "v ends less than a block of 64 behind a run's last key");
    end = (int64_t)r.q0 + r.q;
    last = std::max(last, (int64_t)r.k0 + r.k);
  }
  if (meet(it.at(aQ), M * h.W / 2, it.at(aO), M * h.W / 2)) bad(it, "q and o share memory");
  s.reads(aQ, end * h.W / 2); s.reads(aK, last * h.WK / 2); s.reads(aV, h.WK * room / 2); s.reads(aRuns, n * 4); s.writes(aO, M * h.W / 2);
}

enum { lX, lNorm, lW, lY, lRows, lEps, lMode };
void check_linear(const It& it, const Spans& s) {
  const Linear& L = matrix(it, lW).lin;
  const int64_t M = it.whole(lRows, 1, kRows), mode = it.whole(lMode, 0, 2);
  if (L.bias && mode == 0) bad(it, "a bias goes onto fp32 rows");
  if (L.K % 2 || L.N % 2) bad(it, "an odd number of 16-bit values");
  s.reads(lX, it.has(lNorm) ? M * L.K : M * L.K / 2); s.reads(lNorm, L.K);
  if (mode == 2) s.reads(lY, M * L.N);
  s.writes(lY, mode ? M * L.N : M * L.N / 2);
}

enum { mX, mNorm, mUp, mDown, mY, mRows, mEps };
void check_mlp(const It& it, const Spans& s) {
  const Linear &u = matrix(it, mUp, true).lin, &d = matrix(it, mDown).lin;
  const int64_t M = it.whole(mRows, 1, kRows);
  if (u.N != 2 * d.K || u.bias || d.bias) bad(it, "a gate, an up and a down matrix that do not go together");
  s.reads(mX, M * u.K); s.reads(mNorm, u.K); s.reads(mY, M * d.N); s.writes(mY, M * d.N);
}

// ---------------- launches ----------------
// What the layers of a pass share, as they do in the engine's own networks: the tiles k and v are written to and o's rows. Rows of no run and keys behind a run's last are never written: zeros
// from when it was made, for every layer
struct Shared {
  int M = 0;
  Heads h{};
  kern::Layout ol = kern::Layout::Rows;
  bool tiled = false;
  std::vector<Run4> runs;
  RingTiles ring;
  std::vector<RowRun> calls;
  DBuf q, o, k, v;
  int room = 0;
  bool serves(int m, const Heads& x, kern::Layout l, bool t, const std::vector<Run4>& r) const {
    return M == m && h.H == x.H && h.HK == x.HK && ol == l && tiled == t && runs.size() == r.size() && !memcmp(runs.data(), r.data(), r.size() * sizeof(Run4));
  }
};
thread_local std::vector<std::unique_ptr<Shared>>* t_shared = nullptr;

void prologue(QAct& qa, const It& it, int x, int norm, int eps, const Linear& L, int M, WT act) {
  if (it.has(norm)) quant_act(qa, it.at(x), L.K, M, L.K, kern::Pro::RMSNormW, it.in(norm), (float)it.num(eps), L, act);
  else quant_act(qa, it.at(x), L.K, M, L.K, kern::Pro::BF16, nullptr, 0.f, L, act);
}
kern::QKVEpi epilogue(const It& it, const Heads& h) {
  kern::QKVEpi e;
  e.H = h.H; e.Hk = h.HK; e.qw = it.in(qQn); e.kw = it.in(qKn); e.eps = (float)it.num(qEps); e.cs = it.in(qCs); e.rope_il = 0; e.ldq = h.W; e.ldk = h.WK;
  return e;
}
void qkv(const It& it, void*, hipStream_t) {
  const Matrix& m = matrix(it, qW);
  const Heads h = heads(it, qHeads, qKvh, qD);
  const int M = (int)it.whole(qRows);
  const int64_t room = it.whole(qMost);
  QAct qa;
  prologue(qa, it, qX, qNorm, qEps, m.lin, M, m.prec.act(m.lin.wt));
  kern::QKVEpi e = epilogue(it, h);
  e.q = half(it, qQ); e.k = half(it, qK); e.vt = half(it, qV); e.vt_hs = h.D * room; e.vt_ds = room;
  linear_qkv_rows(m.lin, qa, 0, M, e, {});
  if (room > M) HIP_CHECK(hipMemset2DAsync(half(it, qV) + M, room * 2, 0, (size_t)(room - M) * 2, (size_t)h.WK, st_main()));
}

kern::AttnArgs args(const Heads& h, const Run4& r, const bf16_t* q, const bf16_t* k, const bf16_t* v, int64_t room, const DBuf& o, kern::Layout ol, float scale) {
  kern::AttnArgs a{};
  a.q = q + r.q0 * h.W; a.q_ts = h.W; a.q_hs = h.D;
  a.v_trans = true;
  if (k) { a.ka = k + r.k0 * h.WK; a.va = v + r.k0; }
  a.a_ts = h.WK; a.a_hs = h.D; a.lenA = r.k; a.a_vhs = h.D * room; a.a_vds = room;
  a.kb = a.ka; a.vb = a.va; a.b_ts = h.WK; a.b_hs = h.D; a.lenB = 0; a.b_vhs = a.a_vhs; a.b_vds = room;
  if (o) attn_out(a, o, h.W, h.D, r.q0, ol);
  a.Mq = r.q; a.heads = h.H; a.heads_per_kv = h.H / h.HK; a.d = h.D; a.scale = scale;
  return a;
}
float scale_of(const It& it, const Heads& h) { return it.has(aScale) ? (float)it.num(aScale) : 1.f / std::sqrt((float)h.D); }
void attention(const It& it, void*, hipStream_t) {
  const Heads h = heads(it, aHeads, aKvh, aD);
  const float scale = scale_of(it, h);
  const int64_t M = it.whole(aRows);
  bf16_t* const o = half(it, aO);
  int64_t at = 0;
  auto none = [&](int64_t to) { if (to > at) HIP_CHECK(hipMemsetAsync(o + at * h.W, 0, (size_t)((to - at) * h.W) * 2, st_main())); };
  for (const Run4& r : runs(it)) {
    none(r.q0);
    kern::AttnArgs a = args(h, r, half(it, aQ), half(it, aK), half(it, aV), it.whole(aMost), DBuf(), kern::Layout::Rows, scale);
    a.o = o + r.q0 * h.W; a.o_ts = h.W; a.o_hs = h.D;
    rt::attention(a, st_main());
    at = (int64_t)r.q0 + r.q;
  }
  none(M);
}

void linear(const It& it, void*, hipStream_t) {
  const Matrix& m = matrix(it, lW);
  const int mode = (int)it.whole(lMode);
  QAct qa;
  prologue(qa, it, lX, lNorm, lEps, m.lin, (int)it.whole(lRows), m.prec.act(m.lin.wt));
  kern::GemmOut g;
  g.out = it.at(lY); g.ldo = m.lin.N; g.mode = mode == 0 ? kern::OutMode::StoreBF16 : mode == 1 ? kern::OutMode::StoreF32 : kern::OutMode::AddF32;
  korat::linear(m.lin, qa, g);
}

void mlp(const It& it, void*, hipStream_t) {
  const Matrix &u = matrix(it, mUp, true), &d = matrix(it, mDown);
  const int M = (int)it.whole(mRows), F = d.lin.K;
  const WT act = u.prec.act(u.lin.wt), mid = act_for(d.lin.wt, act) == WT::F16 ? WT::F16 : WT::BF16;  // (what lies between is of the type it is multiplied in)
  QAct qa, qd;
  quant_act(qa, it.at(mX), u.lin.K, M, u.lin.K, kern::Pro::RMSNormW, it.in(mNorm), (float)it.num(mEps), u.lin, act);
  const kern::Layout l = act_in_layout(d.lin, act, mid, false, &u.lin);
  const int64_t ld = l == kern::Layout::Rows ? act_ld(d.lin, mid) : F;
  const DBuf h(act_in_bytes(M, ld));
  linear_glu_rows(u.lin, qa, 0, M, h.get(), ld, mid == WT::F16, kern::Glu::Silu, {}, l);
  quant_act(qd, h.get(), ld, M, F, mid == WT::F16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, d.lin, act, false, l);
  kern::GemmOut g;
  g.out = it.at(mY); g.ldo = d.lin.N; g.mode = kern::OutMode::AddF32;
  korat::linear(d.lin, qd, g);
}

// ---------------- an attention as a whole ----------------
bool from(const It& a, int y, const It& b, int f) { return a.local(y) && b.has(f) && a.at(y) == b.at(f); }
int match(const std::vector<It>& l) {
  if (l.size() < 3 || !is(l[0], "whole_qkv") || !is(l[1], "whole_attention") || !is(l[2], "whole_linear")) return 0;
  const It &p = l[0], &a = l[1], &o = l[2];
  if (!from(p, qQ, a, aQ) || !from(p, qK, a, aK) || !from(p, qV, a, aV) || !from(a, aO, o, lX) || o.has(lNorm)) return 0;
  const int64_t M = p.whole(qRows);
  if (a.whole(aRows) != M || a.whole(aKeys) != M || o.whole(lRows) != M || a.whole(aHeads) != p.whole(qHeads) || a.whole(aKvh) != p.whole(qKvh) || a.whole(aMost) != p.whole(qMost)) return 0;
  const Matrix &w = matrix(p, qW), &ow = matrix(o, lW);
  if (ow.lin.K != p.whole(qHeads) * p.whole(qD) || ow.prec.act(ow.lin.wt) != w.prec.act(w.lin.wt)) return 0;
  // (o's rows go onto x while others of them are still read from the activations made of x: x is read before)
  for (const Run4& r : runs(a)) if (r.q0 != r.k0 || r.q != r.k) return 0;
  return 3;
}
void run(const std::vector<It>& l, void*, hipStream_t) {
  const It &p = l[0], &at = l[1], &out = l[2];
  const Matrix &w = matrix(p, qW), &ow = matrix(out, lW);
  const Heads h = heads(p, qHeads, qKvh, qD);
  const int M = (int)p.whole(qRows);
  const int64_t room = p.whole(qMost);
  const float scale = scale_of(at, h);
  const std::vector<Run4> r = runs(at);
  const WT act = w.prec.act(w.lin.wt);
  const kern::Layout ol = act_in_layout(ow.lin, act, WT::BF16, false);
  QAct qa;
  prologue(qa, p, qX, qNorm, qEps, w.lin, M, act);
  const bool fuses = qkv_gemm_fuses(w.lin, qa, M, {});
  Shared* s = nullptr;
  std::unique_ptr<Shared> own;
  if (t_shared) for (auto& x : *t_shared) if (x->serves(M, h, ol, fuses, r) && x->room == room) s = x.get();
  if (!s) {
    own = std::make_unique<Shared>();
    s = own.get();
    s->M = M; s->h = h; s->ol = ol; s->tiled = fuses; s->runs = r; s->room = (int)room;
    s->q = DBuf((size_t)M * h.W * 2);
    s->o = DBuf(act_in_bytes(M, h.W));
    s->o.zero();
    // tiles for every run, as many as the first (the longest) needs: runs lie one distance apart, and what a shorter one leaves stays zeros
    bool ok = fuses;
    for (size_t i = 0; i < r.size(); i++) {
      s->calls.push_back({r[i].q0, r[0].q, false});
      ok = ok && r[i].q <= r[0].q && (i == 0 || rt::attention_ring_produced(args(h, r[i], s->q.as<bf16_t>(), nullptr, nullptr, room, s->o, ol, scale)) >= 0);
    }
    s->ring.plan(args(h, r[0], s->q.as<bf16_t>(), nullptr, nullptr, room, s->o, ol, scale), s->calls, ok);
    if (s->ring.ring >= 0) {
      s->ring.buf.zero();
    } else {
      s->k = DBuf((size_t)M * h.WK * 2);
      s->v = DBuf((size_t)(h.WK * room) * 2);
      s->v.zero();
    }
    if (t_shared) t_shared->push_back(std::move(own));
  }
  const bf16_t *q = s->q.as<bf16_t>(), *k = s->k.as<bf16_t>(), *v = s->v.as<bf16_t>();
  kern::QKVEpi e = epilogue(p, h);
  e.q = s->q.as<bf16_t>();
  if (k) { e.k = s->k.as<bf16_t>(); e.vt = s->v.as<bf16_t>(); e.vt_hs = h.D * room; e.vt_ds = room; }
  s->ring.route(e, s->calls);
  linear_qkv_rows(w.lin, qa, 0, M, e, {});
  for (size_t i = 0; i < r.size(); i++) {
    const kern::AttnArgs a = args(h, r[i], q, k, v, room, s->o, ol, scale);
    if (s->ring.ring < 0) rt::attention(a, st_main());
    else kern::attention_ring2(a, {s->ring.of(i), kern::ring128_hs(r[0].q, false)}, {}, i ? rt::attention_ring_produced(a) : s->ring.ring, st_main());
  }
  quant_act(qa, s->o.get(), h.W, M, (int)h.W, kern::Pro::BF16, nullptr, 0.f, ow.lin, act, false, ol);
  kern::GemmOut g;
  const int mode = (int)out.whole(lMode);
  g.out = out.at(lY); g.ldo = ow.lin.N; g.mode = mode == 0 ? kern::OutMode::StoreBF16 : mode == 1 ? kern::OutMode::StoreF32 : kern::OutMode::AddF32;
  korat::linear(ow.lin, qa, g);
}

}  // namespace

WholePass::WholePass() : was_(t_shared) { t_shared = new std::vector<std::unique_ptr<Shared>>; }
WholePass::~WholePass() {
  delete t_shared;
  t_shared = (std::vector<std::unique_ptr<Shared>>*)was_;
}

void whole_row_ops(Table& t) {
  constexpr int I = KORAT_IN, O = KORAT_OUT, W = KORAT_WEIGHT, T = KORAT_TABLE, N = KORAT_INT, F = KORAT_FLOAT;
  t.ops.push_back({"whole_qkv", 1,
                   {buf("x", I), buf("norm", I), buf("w", W), buf("q_norm", I), buf("k_norm", I), buf("cs", I), buf("q", O), buf("k", O), buf("v", O), num("rows", N), num("heads", N), num("kv_heads", N), num("d", N), num("most", N),
                    num("eps", F, 1e-6)},
                   "the RMSNorm (weight norm) of fp32 rows x through a matrix [q | k | v]: q [rows][heads d] and k [rows][kv_heads d] in 16 bits, a head's RMSNorm on each and its halves turned by cs [rows][d / 2] (cos, sin); "
                   "v turned, [kv_heads d][most] in 16 bits, a row a column, zeros behind the last", check_qkv, qkv});
  t.ops.push_back({"whole_attention", 1,
                   {buf("q", I), buf("k", I), buf("v", I), buf("runs", T), buf("o", O), num("n", N), num("rows", N), num("keys", N), num("heads", N), num("kv_heads", N), num("d", N), num("most", N), num("scale", F, 0)},
                   "o [rows][heads d] in 16 bits: attention of whole_qkv's q over its k and v, or others laid like them. runs [n][4]: queries from .. on, how many, keys from .. on, how many; rows of no run are zeros", check_attention, attention});
  t.ops.push_back({"whole_linear", 1, {buf("x", I), buf("norm", I, true), buf("w", W), buf("y", O), num("rows", N), num("eps", F, 1e-6), num("mode", N, 0)},
                   "y [rows][out] = x [rows][in] through a matrix; norm: x are fp32 rows, taken by their RMSNorm with this weight, else 16-bit ones. mode 0: y in 16 bits, 1: fp32, 2: onto fp32 rows", check_linear, linear});
  t.ops.push_back({"whole_mlp", 1, {buf("x", I), buf("norm", I), buf("up", W), buf("down", W), buf("y", O), num("rows", N), num("eps", F, 1e-6)},
                   "y += down (silu(gate x') up x'), x' the RMSNorm of fp32 rows x; y may be x", check_mlp, mlp});
  t.fused.push_back({"whole_attention", {{"whole_qkv"}, {"whole_attention"}, {"whole_linear"}}, match, run});
}

}  // namespace korat::plan
