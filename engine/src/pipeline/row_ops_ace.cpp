// Row ops for networks whose layers are Gated DeltaNets and gated attention in turns (Qwen3.5's kind): as a language model, whose passes are steps and prompts with states and pages that stay, and
// over whole sequences that start from nothing, which see all of themselves (ACE-Music V1 Flash's planner, text encoders and DiT). A layer is
//   gdn_rows -> gdn                                       a norm, [q | k | v | z] and the two gates; the convolution, the recurrence, the output norm, the way back onto the rows
//   linear -> keep_gated -> attend_gated                  heads of 256, a quarter turned, the gates beside the queries
//   linear -> attend_whole -> linear                      ... of one sequence, either way round
//   mlp                                                   (row_ops.cpp)
// and beside them: rows by their numbers, words of a table that stays in its file, where a round of a looped model begins, rows a layer reads out of learned keys, the best of rows of logits.
#include <algorithm>
#include <cmath>
#include "arch/ace_flash.h"
#include "arch/llm_dims.h"
#include "arch/llm_win.h"
#include "core/parallel.h"
#include "device/path.h"
#include "llm/rows.h"
#include "models/rows.h"
#include "pipeline/row_ops.h"
#include "runtime/datapath/copy.h"
#include "runtime/llm_ops.h"
#include "runtime/ops.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn_win.h"
#include "runtime/sched/recur.h"
#include "runtime/seg.h"

namespace korat::plan {

using namespace kernels;
namespace {

constexpr int64_t kRows = 1 << 20, kWide = 1 << 20;
constexpr int P = kern::KV_PAGE, HD = 256;
[[noreturn]] void bad(const It& it, const std::string& why) { throw Bad{std::string(it.op.name) + ": " + why}; }
int64_t halves(const It& it, int64_t n, const char* what) {
  if (n % 2) bad(it, std::string(what) + ": an odd number of 16-bit values");
  return n / 2;
}
const Matrix& matrix(const It& it, int f) {
  const Matrix& m = *(const Matrix*)it.weight(f).own;
  if (m.glu || m.words || m.host || !m.lin.K) bad(it, std::string(it.op.field[f].name) + " is no matrix for rows");
  return m;
}
bf16_t* half(const It& it, int f) { return (bf16_t*)it.at(f); }
// Counters of the kernels that merge their parts themselves: zero, and left zero. For as many rows as a step has at most
int* counters(int which) {
  static DBuf* const all = [] {  // (never given back: at the end of the process the card is gone before it)
    DBuf* b = new DBuf[2];
    for (int i = 0; i < 2; i++) b[i] = DBuf((size_t)kern::kSegSkinnyMaxRows * 256 * 4, false), b[i].zero();
    return b;
  }();
  return all[which].as<int>();
}

// ---------------- Gated DeltaNet ----------------
enum { gX, gNorm, gW, gGates, gY, gG, gRows, gEps };
void check_gdn_rows(const It& it, const Spans& s) {
  const Linear &w = matrix(it, gW).lin, &g = matrix(it, gGates).lin;
  const int64_t M = it.whole(gRows, 1, kRows);
  if (w.bias || g.bias || g.K != w.K) bad(it, "matrices that do not go together");
  s.reads(gX, M * w.K); s.reads(gNorm, w.K); s.writes(gY, halves(it, M * w.N, "y")); s.writes(gG, halves(it, M * g.N, "g"));
}
void gdn_rows(const It& it, void*, hipStream_t) {
  const Matrix &m = matrix(it, gW), &g = matrix(it, gGates);
  const int M = (int)it.whole(gRows), K = m.lin.K;
  QAct qa;
  quant_act(qa, it.at(gX), K, M, K, kern::Pro::RMSNormW, it.in(gNorm), (float)it.num(gEps), m.lin, m.prec.act(m.lin.wt), true);
  rows::lin(m.lin, qa, M, it.at(gY), m.lin.N, kern::OutMode::StoreBF16);
  if (qa.ldb < 0) {  // (the projection's own rows, in fragments: QAct::ldb)
    QAct v;
    v.x = qa.xbp; v.ld = -qa.ldb; v.xl = kern::Layout::Frag; v.xt = WT::BF16; v.M = M; v.K = K;
    kern::GemmOut o;
    o.out = it.at(gG); o.ldo = g.lin.N; o.mode = kern::OutMode::StoreBF16;
    korat::linear(g.lin, v, o);
  } else llm::lin_bf16(g.lin, qa.xbp, qa.ldb, M, it.at(gG), g.lin.N, kern::OutMode::StoreBF16);
}

enum { dY, dG, dConv, dDecay, dStep, dNorm, dConvState, dState, dSlot, dRuns, dW, dX, dRows, dSteps, dRunsN, dSlots, dKeys, dValues, dEps };
struct Heads { int nk, nv, C, VD; int64_t conv, state; };
Heads heads(const It& it) {
  Heads h;
  h.nk = (int)it.whole(dKeys, 1, 256); h.nv = (int)it.whole(dValues, 1, 256);
  if (h.nv % h.nk) bad(it, "heads of keys and of values that do not go together");
  h.VD = h.nv * 128; h.C = 2 * h.nk * 128 + h.VD;
  h.conv = (int64_t)3 * h.C; h.state = (int64_t)h.nv * 128 * 128;
  return h;
}
void check_gdn(const It& it, const Spans& s) {
  const Heads h = heads(it);
  const int64_t M = it.whole(dRows, 1, kRows), nd = it.whole(dSteps, 0, kern::kSegSkinnyMaxRows), nr = it.whole(dRunsN, 0, 4096), S = it.whole(dSlots, 1, 1 << 16);
  if ((nd > 0) != it.has(dSlot) || (nr > 0) != it.has(dRuns) || nd > M || nd + nr < 1) bad(it, "steps have their sequences, runs their table");
  if (it.has(dW) != it.has(dX)) bad(it, "a matrix, and the rows its products go onto");
  const auto state = [&](int64_t slot) {
    if (slot < 0 || slot >= S) bad(it, "sequence " + std::to_string(slot) + " of " + std::to_string(S));
    for (auto [f, n] : {std::pair{dConvState, h.conv}, std::pair{dState, h.state}}) s.reads(f, n, slot * n), s.writes(f, n, slot * n);
  };
  int64_t at = nd;
  for (int64_t i = 0; i < nd; i++) state(it.table(dSlot, nd)[i]);
  for (int64_t i = 0; i < nr; i++) {
    const int32_t* r = it.table(dRuns, nr * 3) + 3 * i;  // sequence, its first row, rows
    if (r[1] != at || r[2] < 1 || (at += r[2]) > M) bad(it, "runs that do not follow each other");
    state(r[0]);
  }
  if (at != M) bad(it, "rows that are no step's and no run's");
  s.reads(dY, M * (h.C + h.VD) / 2); s.reads(dG, M * h.nv); s.reads(dConv, (int64_t)4 * h.C); s.reads(dDecay, h.nv); s.reads(dStep, h.nv); s.reads(dNorm, 128); s.reads(dSlot, nd); s.reads(dRuns, nr * 3);
  if (it.has(dW)) {
    const Linear& o = matrix(it, dW).lin;
    if (o.K != h.VD || o.bias) bad(it, "w reads other rows than the heads give");
    s.reads(dX, M * o.N); s.writes(dX, M * o.N);
  }
}
kern::DeltaArgs delta(const It& it, const Heads& h, int n) {
  kern::DeltaArgs d;
  d.ldm = d.ldz = h.C + h.VD; d.ldab = 2 * h.nv; d.M = n; d.nk = h.nk; d.nv = h.nv; d.dk = d.dv = 128; d.chunked = true; d.eps = (float)it.num(dEps);
  return d;
}
void gdn(const It& it, void*, hipStream_t) {
  const Heads h = heads(it);
  const int M = (int)it.whole(dRows), nd = (int)it.whole(dSteps), nr = (int)it.whole(dRunsN), ld = h.C + h.VD;
  const Matrix* const w = it.has(dW) ? &matrix(it, dW) : nullptr;
  const bf16_t *const y = half(it, dY), *const g = half(it, dG);
  const int32_t* const runs = it.v[dRuns].host;
  // (a prompt's rows go to the matrix behind as it reads them: the loop kernel writes either layout)
  kern::Layout ol = nd || !w ? kern::Layout::Rows : act_in_layout(w->lin, w->prec.act(w->lin.wt), WT::BF16, false, nullptr, M);
  for (int i = 0; i < nr; i++) if (!kern::delta_fused(delta(it, h, runs[3 * i + 2]))) ol = kern::Layout::Rows;
  DBuf out((size_t)kern::lay_bytes(ol, w ? M : (int)kern::delta_rows(M), (int64_t)h.VD * 2));
  if (nd) {
    const DBuf scr(kern::gdn_decode_scratch(nd, h.nk, h.nv, 128, 128));
    kern::GdnDecA a;
    a.mixed = y; a.ldm = ld; a.ab = g; a.ldab = 2 * h.nv; a.z = y + h.C; a.ldz = ld;
    a.conv_w = it.in(dConv); a.A_log = it.in(dDecay); a.dt_bias = it.in(dStep); a.norm_w = it.in(dNorm);
    a.conv_state = it.out(dConvState); a.conv_stride = h.conv; a.rec_state = it.out(dState); a.rec_stride = h.state;
    a.slot = (const int*)it.at(dSlot); a.slot0 = it.v[dSlot].host[0]; a.M = nd; a.nk = h.nk; a.nv = h.nv; a.eps = (float)it.num(dEps);
    a.scratch = scr.as<float>(); a.out = out.as<bf16_t>(); a.ldo = h.VD;
    if (h.nk + h.nv <= 256) a.sync = counters(0);
    if (!rt::seg_gdn(a)) rt::gdn_decode(a, st_main());
  }
  for (int i = 0; i < nr; i++) {
    const int slot = runs[3 * i], r0 = runs[3 * i + 1], n = runs[3 * i + 2];
    kern::DeltaArgs d = delta(it, h, n);
    d.mixed = y + (int64_t)r0 * ld; d.z = d.mixed + h.C; d.ab = g + (int64_t)r0 * 2 * h.nv;
    d.conv_w = it.in(dConv); d.A_log = it.in(dDecay); d.dt_bias = it.in(dStep); d.norm_w = it.in(dNorm);
    d.conv_state = it.out(dConvState) + slot * h.conv; d.state = it.out(dState) + slot * h.state;
    d.out = out.as<bf16_t>(); d.ldo = h.VD; d.ol = ol;
    if (ol == kern::Layout::Rows) d.out += (int64_t)r0 * h.VD;
    else d.or0 = r0;
    sched::recur_plan(d);
    if (d.free) {
      const DBuf met(kern::delta_met_bytes(d.nk));
      d.ring = met.as<float>();
      kern::delta_rule(d, st_main());
      continue;
    }
    // (the fused path keeps v, o, the gates and q k in registers)
    const bool fused = kern::delta_fused(d);
    const size_t all = (size_t)kern::delta_rows(n), vb = all * h.VD * 4, kb = all * h.nk * 128 * 4;
    const DBuf q(kb), k(kb), v(fused ? 0 : vb), qk(fused ? 0 : (size_t)n * h.nk * 4), gates(fused ? 0 : (size_t)n * h.nv * 8), o(fused ? 0 : vb), ring(fused ? kern::delta_ring_bytes(h.nv) : 0);
    d.q = q.as<float>(); d.k = k.as<float>(); d.v = v.as<float>(); d.qk = qk.as<float>(); d.gates = gates.as<float>(); d.o = o.as<float>(); d.ring = ring.as<float>();
    DBuf pre;
    if (n >= 16 && !device::on_hip(device::Family::Gdn)) pre = DBuf(kern::delta_pre_bytes((int64_t)all, h.nv)), d.pre = pre.as<float>();
    kern::delta_rule(d, st_main());
  }
  if (!w) return;
  QAct qo;
  quant_act(qo, out.get(), h.VD, M, h.VD, kern::Pro::BF16, nullptr, 0.f, w->lin, w->prec.act(w->lin.wt), false, ol);
  rows::lin(w->lin, qo, M, it.at(dX), w->lin.N, kern::OutMode::AddF32);
}

// ---------------- paged K / V, as row_ops.cpp's ----------------
struct Paged { int64_t pages, slots, maxp, kvh, d; };
int64_t pool(const Paged& p) { return p.pages * p.kvh * P * p.d / 2; }
void holds(const It& it, const Paged& p, const int32_t* tab, int64_t slot, int64_t len) {
  if (slot < 0 || slot >= p.slots) bad(it, "sequence " + std::to_string(slot) + " of " + std::to_string(p.slots));
  if (len < 1 || len > p.maxp * P) bad(it, "position " + std::to_string(len - 1) + " of a sequence that holds " + std::to_string(p.maxp * P));
  for (int64_t i = 0; i < (len + P - 1) / P; i++)
    if (const int g = tab[slot * p.maxp + i]; g < 0 || g >= p.pages) bad(it, "page " + std::to_string(g) + " of " + std::to_string(p.pages));
}
kern::KvPages kv(const It& it, const Paged& p, int k, int v, int tab) {
  kern::KvPages q;
  q.k = half(it, k); q.v = half(it, v); q.ptab = (const int*)it.at(tab); q.maxp = (int)p.maxp; q.kv_heads = (int)p.kvh;
  return q;
}
// every row's place is one its sequence has a page for
void places(const It& it, const Paged& p, int64_t M, int fslot, int fpos, int ftab) {
  const int32_t *slot = it.table(fslot, M), *pos = it.table(fpos, M), *tab = it.table(ftab, p.slots * p.maxp);
  for (int64_t m = 0; m < M; m++) {
    if (m + 1 < M && slot[m + 1] == slot[m] && pos[m] >= 0 && pos[m + 1] > pos[m]) continue;  // (a run's rows: the last of them says it for all)
    if (pos[m] < 0) bad(it, "a position below 0");
    holds(it, p, tab, slot[m], (int64_t)pos[m] + 1);
  }
}

// ---------------- gated attention with pages that stay ----------------
// (heads of 256 whose gates stand beside their queries: rows [heads][q | gate], then k, then v)
enum { kX, kQn, kKn, kCs, kSlot, kPos, kTab, kK, kV, kQ, kRowsN, kHeads, kKvh, kTurned, kPages, kSlots, kMaxp, kEps };
void check_keep(const It& it, const Spans& s) {
  const Paged p{it.whole(kPages, 1, 1 << 24), it.whole(kSlots, 1, 1 << 16), it.whole(kMaxp, 1, 1 << 20), it.whole(kKvh, 1, 64), HD};
  const int64_t M = it.whole(kRowsN, 1, kRows), h = it.whole(kHeads, 1, 64), rot = it.whole(kTurned, 2, HD);
  if (h % p.kvh || !kern::attn_prefill_supported((int)h, (int)p.kvh, HD)) bad(it, "heads no kernel has");
  s.reads(kX, M * (2 * h + 2 * p.kvh) * HD / 2); s.reads(kQn, HD); s.reads(kKn, HD); s.reads(kCs, M * rot); s.reads(kSlot, M); s.reads(kPos, M); s.reads(kTab, p.slots * p.maxp);
  places(it, p, M, kSlot, kPos, kTab);
  for (int f : {kK, kV}) s.reads(f, pool(p)), s.writes(f, pool(p));
  s.writes(kQ, M * h * HD / 2);
}
void keep(const It& it, void*, hipStream_t) {
  const Paged p{it.whole(kPages), it.whole(kSlots), it.whole(kMaxp), it.whole(kKvh), HD};
  const int32_t *slot = it.v[kSlot].host, *pos = it.v[kPos].host;
  kern::QKVCacheA c;
  c.qkv = half(it, kX); c.M = (int)it.whole(kRowsN); c.heads = (int)it.whole(kHeads); c.kv_heads = (int)p.kvh; c.ld = (int64_t)(2 * c.heads + 2 * c.kv_heads) * HD; c.D = HD; c.rot = (int)it.whole(kTurned);
  c.qw = it.in(kQn); c.kw = it.in(kKn); c.eps = (float)it.num(kEps); c.cs = it.in(kCs); c.slot = (const int*)it.at(kSlot); c.pos = (const int*)it.at(kPos);
  c.q_out = half(it, kQ); c.ldq = (int64_t)c.heads * HD; c.kv = kv(it, p, kK, kV, kTab);
  bool one = c.M > 1;
  for (int m = 1; m < c.M && one; m++) one = slot[m] == slot[0] && pos[m] == pos[m - 1] + 1;
  if (one) c.run = pos[0];
  if (!rt::seg_qkv_cache(c)) kern::qkv_cache(c, st_main());
}

enum { aQ, aQkv, aK, aV, aTab, aSlot, aLen, aRuns, aW, aX, aSteps, aRunsN, aRowsN, aHeads, aKvh, aPages, aSlots, aMaxp };
void check_attend(const It& it, const Spans& s) {
  const Paged p{it.whole(aPages, 1, 1 << 24), it.whole(aSlots, 1, 1 << 16), it.whole(aMaxp, 1, 1 << 20), it.whole(aKvh, 1, 64), HD};
  const int64_t nd = it.whole(aSteps, 0, kern::kSegSkinnyMaxRows), nr = it.whole(aRunsN, 0, 4096), M = it.whole(aRowsN, 1, kRows), h = it.whole(aHeads, 1, 64);
  const Linear& o = matrix(it, aW).lin;
  if (h % p.kvh || !kern::attn_prefill_supported((int)h, (int)p.kvh, HD)) bad(it, "heads no kernel has");
  if (o.K != h * HD || o.bias) bad(it, "w reads other rows than the heads give");
  if ((nd > 0) != (it.has(aSlot) && it.has(aLen)) || (nr > 0) != it.has(aRuns) || nd > M || nd + nr < 1) bad(it, "steps have slot and len, runs their table");
  const int32_t *tab = it.table(aTab, p.slots * p.maxp), *step = it.table(aSlot, nd), *length = it.table(aLen, nd), *runs = it.table(aRuns, nr * 4);
  int64_t at = nd;
  for (int64_t i = 0; i < nd; i++) holds(it, p, tab, step[i], length[i]);
  for (int64_t i = 0; i < nr; i++) {
    const int32_t* r = runs + 4 * i;  // sequence, its first row, rows, the position of the first
    if (r[1] != at || r[2] < 1 || r[3] < 0 || (at += r[2]) > M) bad(it, "runs that do not follow each other");
    holds(it, p, tab, r[0], (int64_t)r[3] + r[2]);
  }
  if (at != M) bad(it, "rows that are no step's and no run's");
  s.reads(aQ, M * h * HD / 2); s.reads(aQkv, M * (2 * h + 2 * p.kvh) * HD / 2); s.reads(aK, pool(p)); s.reads(aV, pool(p)); s.reads(aTab, p.slots * p.maxp); s.reads(aSlot, nd); s.reads(aLen, nd); s.reads(aRuns, nr * 4);
  s.reads(aX, M * o.N); s.writes(aX, M * o.N);
}
void attend(const It& it, void*, hipStream_t) {
  const Paged p{it.whole(aPages), it.whole(aSlots), it.whole(aMaxp), it.whole(aKvh), HD};
  const Matrix& w = matrix(it, aW);
  const int H = (int)it.whole(aHeads), M = (int)it.whole(aRowsN), nd = (int)it.whole(aSteps), nq = H * HD, ld = 2 * nq + 2 * (int)p.kvh * HD;
  const float scale = 1.f / std::sqrt((float)HD);
  const kern::KvPages pages = kv(it, p, aK, aV, aTab);
  const bf16_t *const q = half(it, aQ), *const gate = half(it, aQkv) + HD;  // (the gate of head h, row m: gate[m ld + 2 h 256 + d])
  // a prompt's rows as the matrix behind reads them, rotated as well: a wave has a rotation's 256 columns
  const kern::Layout ol = nd || device::on_hip(device::Family::Attn) ? kern::Layout::Rows : act_in_layout(w.lin, w.prec.act(w.lin.wt), WT::BF16, false, nullptr, M);
  const bool turn = act_in_turns(w.lin, ol, HD);
  DBuf o((size_t)kern::lay_bytes(ol, M, (int64_t)nq * 2));
  if (nd) {
    kern::AttnDecA a;
    a.q = q; a.ldq = nq; a.kv = pages; a.slot = (const int*)it.at(aSlot); a.len = (const int*)it.at(aLen); a.items = nd; a.heads = H; a.kv_heads = (int)p.kvh; a.scale = scale;
    for (int i = 0; i < nd; i++) a.max_len = std::max(a.max_len, it.v[aLen].host[i]);
    const DBuf scr(kern::attn_decode_scratch(nd, H, std::max(sched::attn_dec_plan(a).ns, sched::attn_dec_splits_max(nd, (int)p.kvh, a.max_len))));
    a.out = o.as<bf16_t>(); a.ldo = nq; a.scratch = scr.as<float>(); a.sync = counters(1); a.gate = gate; a.ldg = ld; a.ghs = 2 * HD;
    if (!rt::seg_attn_decode(a)) rt::attn_decode(a, st_main());
  }
  for (int i = 0; i < (int)it.whole(aRunsN); i++) {
    const int32_t* r = it.v[aRuns].host + 4 * i;
    kern::AttnPreA a;
    a.q = q + (int64_t)r[1] * nq; a.ldq = nq; a.kv = pages; a.slot = r[0]; a.start = r[3]; a.n = r[2]; a.heads = H; a.scale = scale; a.out = o.as<bf16_t>(); a.ldo = nq; a.ol = ol; a.turn = turn;
    if (ol == kern::Layout::Rows) a.out += (int64_t)r[1] * nq;
    else a.or0 = r[1];
    a.gate = gate + (int64_t)r[1] * ld; a.ldg = ld; a.ghs = 2 * HD;
    rt::attn_prefill(a, st_main());
  }
  QAct qo;
  quant_act(qo, o.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, w.lin, w.prec.act(w.lin.wt), false, ol, turn);
  rows::lin(w.lin, qo, M, it.at(aX), w.lin.N, kern::OutMode::AddF32);
}

// ---------------- attention of one whole sequence ----------------
enum { wX, wQn, wKn, wCs, wSlot, wPos, wTab, wHi, wK, wV, wQ, wY, wRows, wHeads, wKvh, wD, wPairs, wGate, wEps, wScale };
void check_whole(const It& it, const Spans& s) {
  const int64_t M = it.whole(wRows, 1, kRows), h = it.whole(wHeads, 1, 4096), d = it.whole(wD, 16, 4096), pairs = it.whole(wPairs, 0, d / 2), np = (M + P - 1) / P;
  const Paged p{np, 1, np, it.whole(wKvh, 1, 4096), d};
  if (!kern::llm_win_dim_ok((int)d) || h % p.kvh || pairs % 8) bad(it, "heads no kernel has");
  if (it.has(wQn) != it.has(wKn)) bad(it, "both norms or none");
  const int64_t ld = ((it.whole(wGate, 0, 1) ? 2 : 1) * h + 2 * p.kvh) * d;
  s.reads(wX, M * ld / 2); s.reads(wQn, d); s.reads(wKn, d); s.reads(wCs, M * (pairs ? 2 * pairs : d)); s.reads(wSlot, M); s.reads(wPos, M); s.reads(wTab, np);
  places(it, p, M, wSlot, wPos, wTab);
  if (it.has(wHi)) {  // the last row a row sees (behind them, up to whole sixteens, a row its own), then the least and the largest of every 16
    const int64_t n = kern::attn_hi_size((int)M);
    for (int64_t i = 0; i < n; i++) if (const int x = it.table(wHi, n)[i]; x < 0 || (x >= M && !(i >= M && x == i && i < (M + 15) / 16 * 16))) bad(it, "a row that sees row " + std::to_string(x) + " of " + std::to_string(M));
    s.reads(wHi, n);
  }
  // (whole pages are loaded, and what lies behind the last row weighs 0: it has to be numbers)
  for (int f : {wK, wV}) s.reads(f, pool(p)), s.writes(f, pool(p));
  s.writes(wQ, M * h * d / 2); s.writes(wY, M * h * d / 2);
}
void whole(const It& it, void*, hipStream_t) {
  const int M = (int)it.whole(wRows), H = (int)it.whole(wHeads), D = (int)it.whole(wD), np = (M + P - 1) / P, nq = H * D;
  const Paged p{np, 1, np, it.whole(wKvh), D};
  const bool gate = it.whole(wGate);
  kern::QkvW a;
  a.x = half(it, wX); a.ld = nq * (gate ? 2 : 1) + 2 * p.kvh * D; a.M = M; a.heads = H; a.kv_heads = (int)p.kvh; a.D = a.rot = D; a.pairs = (int)it.whole(wPairs); a.eps = (float)it.num(wEps); a.cs = it.in(wCs);
  a.qw = it.in(wQn); a.kw = it.in(wKn); a.slot = (const int*)it.at(wSlot); a.pos = (const int*)it.at(wPos); a.q_out = half(it, wQ); a.ldq = nq; a.kv = kv(it, p, wK, wV, wTab);
  kern::qkv_cache_w(a, st_main());
  kern::AttnPreW w;
  w.q = a.q_out; w.ldq = nq; w.kv = a.kv; w.n = M; w.heads = H; w.D = D; w.scale = it.has(wScale) ? (float)it.num(wScale) : 1.f / std::sqrt((float)D); w.out = half(it, wY); w.ldo = nq; w.hi = (const int*)it.at(wHi);
  sched::attn_pre_w_plan(w);
  kern::attn_prefill_w(w, st_main());
  if (gate) kern::sigmoid_gate(half(it, wY), nq, a.x + nq + 2 * p.kvh * D, a.ld, D, M, H, D, st_main());
}

// ---------------- rows out of learned keys ----------------
enum { rX, rQ, rConv, rKey, rValue, rN, rLdq, rH, rD, rBefore, rScale, rSharp };
void check_refine(const It& it, const Spans& s) {
  const int64_t n = it.whole(rN, 1, kRows), H = it.whole(rH, 128, 8192), D = it.whole(rD, 128, 256), ldq = it.whole(rLdq, H, kWide), before = it.whole(rBefore, 0, kRows);
  if ((D != 128 && D != 256) || H % D) bad(it, "heads no kernel has");
  if (before && !it.has(rConv)) bad(it, "rows in front of q are the convolution's");
  s.reads(rX, n * H); s.writes(rX, n * H);
  s.reads_rows(rQ, before + n, halves(it, ldq, "q"), H / 2);
  s.reads(rConv, 4 * H); s.reads(rKey, kern::kRefineKeys * H); s.reads(rValue, kern::kRefineKeys * H);
}
void refine(const It& it, void*, hipStream_t) {
  kern::RefinerRead r;
  r.H = (int)it.whole(rH); r.D = (int)it.whole(rD); r.n = (int)it.whole(rN); r.before = (int)it.whole(rBefore); r.x = it.out(rX); r.ldx = r.H; r.ldq = it.whole(rLdq); r.q = half(it, rQ) + r.before * r.ldq;
  r.conv = it.in(rConv); r.key = it.in(rKey); r.value = it.in(rValue); r.scale = (float)it.num(rScale); r.ss = (float)it.num(rSharp);
  kern::refiner_read(r, st_main());
}

// ---------------- rows on their own ----------------
enum { tX, tAt, tY, tN, tH, tTall };
void check_take(const It& it, const Spans& s) {
  const int64_t n = it.whole(tN, 1, kRows), H = it.whole(tH, 4, kWide), all = it.whole(tTall, 1, 1ll << 31);
  if (H % 4) bad(it, "rows of a width no kernel has");
  for (int64_t i = 0; i < n; i++) if (const int a = it.table(tAt, n)[i]; a < 0 || a >= all) bad(it, "row " + std::to_string(a) + " of " + std::to_string(all));
  s.reads(tX, all * H); s.reads(tAt, n); s.writes(tY, n * H);
}
void take(const It& it, void*, hipStream_t) {
  const int n = (int)it.whole(tN);
  const int64_t H = it.whole(tH);
  if (!rt::seg_scope_open() || !rt::seg_gather_rows(it.at(tX), (int)it.whole(tTall), it.at(tY), (const int*)it.at(tAt), n, H * 4)) kern::gather_rows_d(it.at(tX), it.at(tY), (const int*)it.at(tAt), n, H * 4, st_main());
}

enum { eTable, eIds, eY, eN, eFull };
const Words& words(const It& it) {
  const Matrix& m = *(const Matrix*)it.weight(eTable).own;
  if (!m.words) bad(it, "table is no table of words");
  return *m.words;
}
void check_words(const It& it, const Spans& s) {
  const HostTable& t = words(it).of;
  const int64_t n = it.whole(eN, 1, kRows);
  for (int64_t i = 0; i < n; i++) if (const int a = it.table(eIds, n)[i]; a < 0 || a >= t.rows) bad(it, "word " + std::to_string(a) + " of " + std::to_string(t.rows));
  s.writes(eY, it.whole(eFull, 0, 1) ? n * t.cols : halves(it, n * t.cols, "y"));
}
void put_words(const It& it, void*, hipStream_t) {
  const Words& t = words(it);
  const int n = (int)it.whole(eN);
  const size_t K = (size_t)t.of.cols;
  std::vector<uint16_t> h(n * K);
  const auto some = [&](int64_t a, int64_t b) {
    std::vector<float> v(K);
    for (int64_t i = a; i < b; i++) t.row(it.v[eIds].host[i], &h[(size_t)i * K], v.data());
  };
  if (n > 64) parallel_ranges(n, 16, some);
  else some(0, n);
  if (!it.whole(eFull)) return h2d(it.at(eY), h.data(), h.size() * 2);
  const DBuf x = upload(h);
  if (!rt::seg_rows_f32(x.as<bf16_t>(), n, (int)K, 1, it.out(eY))) rt::bf16_rows_to_f32(x.as<bf16_t>(), n, (int)K, 1, it.out(eY), st_main());
}

enum { fX, fW, fY, fRows, fOnto };
void check_full(const It& it, const Spans& s) {
  const Linear& L = matrix(it, fW).lin;
  const int64_t M = it.whole(fRows, 1, kRows);
  s.reads(fX, M * L.K);
  if (it.whole(fOnto, 0, 1)) s.reads(fY, M * L.N);
  s.writes(fY, M * L.N);
}
void full(const It& it, void*, hipStream_t) {
  const Matrix& m = matrix(it, fW);
  const int M = (int)it.whole(fRows);
  QAct qa;
  quant_act(qa, it.at(fX), m.lin.K, M, m.lin.K, kern::Pro::F32, nullptr, 1e-6f, m.lin, m.prec.act(m.lin.wt));
  rows::lin(m.lin, qa, M, it.at(fY), m.lin.N, it.whole(fOnto) ? kern::OutMode::AddF32 : kern::OutMode::StoreF32);
}

enum { hX, hW, hY, hRows };
void check_half(const It& it, const Spans& s) {
  const Linear& L = matrix(it, hW).lin;
  const int64_t M = it.whole(hRows, 1, kRows);
  if (L.wt != WT::F16 || L.bias) bad(it, "w is no matrix in fp16");
  s.reads(hX, halves(it, M * L.K, "x")); s.writes(hY, M * L.N);
}
void linear_half(const It& it, void*, hipStream_t) {
  const Linear& L = matrix(it, hW).lin;
  QAct qa;
  qa.x = it.at(hX); qa.ld = L.K; qa.xt = WT::F16; qa.M = (int)it.whole(hRows); qa.K = L.K;
  kern::GemmOut o;
  o.out = it.at(hY); o.ldo = L.N; o.mode = kern::OutMode::StoreF32;
  korat::linear(L, qa, o);
}

enum { lX, lP, lW, lScale, lDecay, lTable, lPos, lRows, lH, lTall, lEps };
void check_loop(const It& it, const Spans& s) {
  const int64_t M = it.whole(lRows, 1, kRows), H = it.whole(lH, HD, 8192), all = it.whole(lTall, 1, 1 << 24);
  if (H % 256) bad(it, "rows of a width no kernel has");
  for (int64_t i = 0; i < M; i++) if (const int a = it.table(lPos, M)[i]; a < 0 || a >= all) bad(it, "position " + std::to_string(a) + " of a table of " + std::to_string(all));
  s.reads(lX, it.has(lP) ? 0 : M * H); s.writes(lX, M * H); s.reads(lP, M * H);
  if (it.has(lP)) s.writes(lW, M * H);
  else s.reads(lW, M * H);
  s.reads(lScale, H); s.reads(lDecay, H); s.reads(lTable, all * H / 2); s.reads(lPos, M);
}
void loop(const It& it, void*, hipStream_t) {
  kern::LoopEnter a;
  a.x = it.out(lX); a.p = it.in(lP); a.w = it.out(lW); a.scale = it.in(lScale); a.decay = it.in(lDecay); a.table = half(it, lTable); a.pos = (const int*)it.at(lPos); a.M = (int)it.whole(lRows); a.H = (int)it.whole(lH); a.eps = (float)it.num(lEps);
  kern::loop_enter(a, st_main());
}

enum { bX, bVal, bIdx, bN, bV, bK, bLd, bPass };
void check_best(const It& it, const Spans& s) {
  const int64_t n = it.whole(bN, 1, kRows), V = it.whole(bV, 4, kWide), K = it.whole(bK, 1, 1024), ld = it.whole(bLd, V, kWide);
  if (K > V) bad(it, "more of the best than there are");
  it.whole(bPass, 0, kRows);
  s.reads_rows(bX, n, ld, V); s.writes(bVal, n * K); s.writes_rows(bIdx, 1, 0, n * K, 0, V);
}
void best(const It& it, void*, hipStream_t) {
  const int n = (int)it.whole(bN), pass = (int)it.whole(bPass);
  llm::best_rows(it.in(bX), it.whole(bLd), n, (int)it.whole(bV), (int)it.whole(bK), it.out(bVal), (int*)it.at(bIdx), pass ? pass : n);
}

// ---------------- a product on the host ----------------
// (for small networks whose sums are defined there: 16 chains of neighbours, then the bias and the chains in turn)
enum { oX, oW, oY, oRowsN, oAct };
const HostRows& hosted(const It& it) {
  const Matrix& m = *(const Matrix*)it.weight(oW).own;
  if (!m.host) bad(it, "w is no matrix of the host's");
  return *m.host;
}
void check_host(const It& it, const Spans& s) {
  const HostRows& w = hosted(it);
  const int64_t M = it.whole(oRowsN, 1, kRows);
  it.whole(oAct, 0, 2);
  s.reads(oX, M * w.K); s.writes(oY, M * w.N);
}
void host_rows(const It& it, void*, hipStream_t) {
  const HostRows& w = hosted(it);
  const size_t M = (size_t)it.whole(oRowsN), N = (size_t)w.N, K = (size_t)w.K;
  const int act = (int)it.whole(oAct);
  std::vector<float> x(M * K), y(M * N);
  d2h(x.data(), it.at(oX), x.size() * 4);
  parallel_ranges((int64_t)N, 32, [&](int64_t a, int64_t e) {
    for (size_t n = (size_t)a; n < (size_t)e; n++) {
      const float* const r = &w.w[n * K];
      for (size_t m = 0; m < M; m++) {
        const float* const v = &x[m * K];
        float s[16] = {}, t = w.b[n];
        size_t k = 0;
        for (; k + 16 <= K; k += 16) for (int j = 0; j < 16; j++) s[j] += r[k + j] * v[k + j];
        for (; k < K; k++) t += r[k] * v[k];
        for (float q : s) t += q;
        y[m * N + n] = act == 1 ? t * 0.5f * (1.f + (float)std::erf((double)(t * 0.70710678f))) : act == 2 ? t / (1.f + (float)std::exp((double)-t)) : t;
      }
    }
  });
  h2d(it.at(oY), y.data(), y.size() * 4);
}

// ---------------- a token by a rule, on the host ----------------
// (its sums are fp64 ones over what the best of a row are, and what stands behind it is a table that stays in its file: the card waits as long as that takes, and not for whoever sent the plan)
enum { uVal, uIdx, uU, uRule, uStops, uTo, uTable, uK, uV, uLast, uWindow, uStopsN };
struct WordRule { int32_t lo, a, n, from, to, top_k; float temperature, top_p, penalty; };  // output a of the head is token lo; of the n from there on [from, to) and the stops may come
static_assert(sizeof(WordRule) == 36);
const Words& behind(const It& it) {
  const Matrix& m = *(const Matrix*)it.weight(uTable).own;
  if (!m.words) bad(it, "table is no table of words");
  return *m.words;
}
void check_draw_words(const It& it, const Spans& s) {
  const int64_t K = it.whole(uK, 1, 1024), V = it.whole(uV, 4, kWide), W = it.whole(uWindow, 0, 4096), S = it.whole(uStopsN, 0, 64), L = it.whole(uLast, 1, 4096);
  const HostTable& t = behind(it).of;
  WordRule r;
  memcpy(&r, it.table(uRule, 9), sizeof(r));
  if ((S > 0) != it.has(uStops) || W > L) bad(it, "stops have their table, and a window lies in what came last");
  if (r.lo < 0 || r.a < 0 || r.n < 1 || (int64_t)r.a + r.n > V || (int64_t)r.lo + r.n > t.rows || r.top_k < 0 || !(r.temperature >= 0) || !(r.top_p > 0) || !(r.penalty >= 1)) bad(it, "a rule that is none");
  s.reads(uVal, K); s.reads_rows(uIdx, 1, 0, K, 0, V); s.reads(uU, 2); s.reads(uRule, 9); s.reads(uStops, S); s.reads(uTo, L); s.writes(uTo, L + halves(it, t.cols, "to"));
}
void draw_words(const It& it, void*, hipStream_t) {
  const int K = (int)it.whole(uK), W = (int)it.whole(uWindow), S = (int)it.whole(uStopsN), L = (int)it.whole(uLast);
  const Words& t = behind(it);
  WordRule r;
  double u;
  memcpy(&r, it.v[uRule].host, sizeof(r));
  memcpy(&u, it.v[uU].host, sizeof(u));
  std::vector<float> got((size_t)K * 2), room((size_t)t.of.cols);
  std::vector<int> to((size_t)L + room.size() / 2);
  const float* const val = got.data();
  const int* const idx = (const int*)(got.data() + K);
  hipStream_t st = st_main();
  // (few copies: each takes as long as a small kernel)
  const bool one = it.in(uIdx) == it.in(uVal) + K;
  HIP_CHECK(hipMemcpyAsync(got.data(), it.at(uVal), (size_t)K * (one ? 8 : 4), hipMemcpyDeviceToHost, st));
  if (!one) HIP_CHECK(hipMemcpyAsync(got.data() + K, it.at(uIdx), (size_t)K * 4, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipMemcpyAsync(to.data(), it.at(uTo), (size_t)L * 4, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipStreamSynchronize(st));
  const int32_t* const stops = it.v[uStops].host;
  std::vector<std::pair<float, int>> c;
  for (int i = 0; i < K; i++) {
    const int at = idx[i] - r.a, id = r.lo + at;
    if (at >= 0 && at < r.n && std::isfinite(val[i]) && ((id >= r.from && id < r.to) || std::find(stops, stops + S, id) != stops + S)) c.push_back({val[i], id});
  }
  if (c.empty()) FAIL("a language model gave no numbers");
  if (r.penalty != 1.f)
    for (auto& [v, id] : c)
      if (const auto n = std::count(to.begin() + (L - W), to.begin() + L, id)) {
        const float f = (float)std::pow((double)r.penalty, (double)n);
        v = v < 0 ? v * f : v / f;
      }
  const size_t k = r.top_k > 0 ? std::min<size_t>((size_t)r.top_k, c.size()) : c.size();
  std::partial_sort(c.begin(), c.begin() + (ptrdiff_t)k, c.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  const double T = std::max((double)r.temperature, 1e-5);
  std::vector<double> p(k);
  double sum = 0, before = 0;
  for (size_t i = 0; i < k; i++) sum += p[i] = std::exp(((double)c[i].first - (double)c[0].first) / T);
  size_t n = 0;
  for (; n < k && (n == 0 || before < (double)r.top_p * sum); n++) before += p[n];
  sum = 0;
  for (size_t i = 0; i < n; i++) sum += p[i];
  size_t at = 0;
  for (; at + 1 < n; at++) {
    const double x = p[at] / sum;
    if (u < x) break;
    u -= x;
  }
  const int id = c[at].second;
  std::copy(to.begin() + 1, to.begin() + L, to.begin());
  to[(size_t)L - 1] = id;
  t.row(id, (uint16_t*)(to.data() + L), room.data());
  h2d(it.at(uTo), to.data(), to.size() * 4);
}

}  // namespace

void Words::row(int64_t r, uint16_t* to, float* v) const {
  const int K = of.cols;
  of.row(r, v);
  for (int k = 0; k < K; k++) to[k] = f2bf(v[k]);
  if (norm.empty()) return;
  double s = 0;
  for (int k = 0; k < K; k++) v[k] = bf2f(to[k]), s += (double)v[k] * v[k];
  const float by = (float)(1.0 / std::sqrt(s / K + (double)eps));
  for (int k = 0; k < K; k++) to[k] = f2bf(v[k] * by * norm[k]);
}

void row_ops_ace(std::vector<Op>& ops) {
  constexpr int I = KORAT_IN, O = KORAT_OUT, W = KORAT_WEIGHT, T = KORAT_TABLE, N = KORAT_INT, F = KORAT_FLOAT;
  ops.push_back({"gdn_rows", 1, {buf("x", I), buf("norm", I), buf("w", W), buf("gates", W), buf("y", O), buf("g", O), num("rows", N), num("eps", F, 1e-6)},
                 "what a Gated DeltaNet reads of fp32 rows, behind their RMSNorm: y [rows][q | k | v | z] and its gates g [rows][2 values], both bf16", check_gdn_rows, gdn_rows});
  ops.push_back({"gdn", 1,
                 {buf("y", I), buf("g", I), buf("conv", I), buf("decay", I), buf("step", I), buf("norm", I), buf("conv_state", O), buf("state", O), buf("slot", T, true), buf("runs", T, true), buf("w", W, true), buf("x", O, true),
                  num("rows", N), num("steps", N, 0), num("runs_n", N, 0), num("slots", N, 1), num("keys", N), num("values", N), num("eps", F, 1e-6)},
                 "Gated DeltaNet over rows of gdn_rows: heads of 128, a causal convolution of 4 taps, conv [channels][4]; the states of every sequence, conv_state [slots][3][channels] and state [slots][values][128][128], go on. "
                 "The first `steps` rows: one of a sequence; runs (sequence, first row, rows): each sequence's rows one behind the other. x += w (what comes of it), or without them the states alone", check_gdn, gdn});
  ops.push_back({"keep_gated", 1,
                 {buf("x", I), buf("q_norm", I), buf("k_norm", I), buf("cs", I), buf("slot", T), buf("pos", T), buf("table", T), buf("k", O), buf("v", O), buf("q", O), num("rows", N), num("heads", N), num("kv_heads", N), num("turned", N, 64),
                  num("pages", N), num("slots", N), num("most", N), num("eps", F, 1e-6)},
                 "keep_rows for heads of 256 whose gates stand beside their queries, x [rows][heads: q | gate][k | v] bf16; the first `turned` values of a head turn, by cs [rows][turned / 2] (cos, sin)", check_keep, keep});
  ops.push_back({"attend_gated", 1,
                 {buf("q", I), buf("qkv", I), buf("k", I), buf("v", I), buf("table", T), buf("slot", T, true), buf("len", T, true), buf("runs", T, true), buf("w", W), buf("x", O), num("steps", N, 0), num("runs_n", N, 0), num("rows", N),
                  num("heads", N), num("kv_heads", N), num("pages", N), num("slots", N), num("most", N)},
                 "attend for keep_gated's rows (qkv: they, for their gates), and x += w (o sigmoid(gate))", check_attend, attend});
  ops.push_back({"attend_whole", 1,
                 {buf("x", I), buf("q_norm", I, true), buf("k_norm", I, true), buf("cs", I), buf("slot", T), buf("pos", T), buf("table", T), buf("hi", T, true), buf("k", O), buf("v", O), buf("q", O), buf("y", O), num("rows", N), num("heads", N),
                  num("kv_heads", N), num("d", N), num("pairs", N, 0), num("gate", N, 0), num("eps", F, 1e-6), num("scale", F, 0)},
                 "attention of one whole sequence, rows x [rows][q | k | v (| gate)] bf16: the norms, the rotation by cs of the first `pairs` pairs (d, d + half a head; 0: all), y bf16 (times sigmoid(gate)); q: the queries as the attention "
                 "read them. A row sees those up to its own, or up to hi [rows, then of every 16 the least and the largest]. k, v: memory for whole pages of 64 rows", check_whole, whole});
  ops.push_back({"refine_rows", 1,
                 {buf("x", O), buf("q", I), buf("conv", I, true), buf("key", I), buf("value", I), num("rows", N), num("ldq", N), num("h", N), num("d", N), num("before", N, 0), num("scale", F), num("sharp", F)},
                 "x [rows][h] += scale softmax(sharp q key) value, head by head of d, over 16 keys and values [16][h]; q bf16 rows ldq apart, or silu of the causal convolution over them (conv [h][4]; `before` rows lie in front)", check_refine, refine});
  ops.push_back({"take_rows", 1, {buf("x", I), buf("at", T), buf("y", O), num("n", N), num("h", N), num("tall", N)}, "y [n][h] = the rows `at` of x [tall][h], values of 32 bits", check_take, take});
  ops.push_back({"word_rows", 1, {buf("table", W), buf("ids", T), buf("y", O), num("n", N), num("full", N, 0)}, "y = rows of a table that stays in its file (a weight of the kind words), each value rounded to bf16; y in bf16, or (full) fp32", check_words, put_words});
  ops.push_back({"linear_full", 1, {buf("x", I), buf("w", W), buf("y", O), num("rows", N), num("onto", N, 0)}, "y [rows][out] = (y +) x [rows][in] through a matrix, x fp32 rows as they are, y fp32", check_full, full});
  ops.push_back({"linear_half", 1, {buf("x", I), buf("w", W), buf("y", O), num("rows", N)}, "y [rows][out] fp32 = x [rows][in] fp16 through a matrix in fp16", check_half, linear_half});
  ops.push_back({"loop_enter", 1,
                 {buf("x", O), buf("p", I, true), buf("w", O), buf("scale", I), buf("decay", I), buf("table", I), buf("pos", T), num("rows", N), num("h", N), num("tall", N), num("eps", F, 0)},
                 "where a round of layers that run several times begins. The first: w = p scale, v = table[pos] decay; a later one (no p): v = x decay; eps above 0: v -= w (v . w) / (w . w + eps); x = v + w", check_loop, loop});
  ops.push_back({"best_rows", 1, {buf("x", I), buf("val", O), buf("idx", O), num("n", N), num("v", N), num("k", N), num("ld", N), num("pass", N, 0)},
                 "the k largest of the first v values of each row [n][ld], in no order, and where they stand; pass: rows of the step they come from (0: n)", check_best, best});
  ops.push_back({"host_rows", 1, {buf("x", I), buf("w", W), buf("y", O), num("rows", N), num("act", N, 0)}, "y [rows][out] = act(x [rows][in] w' + b) in fp32, worked out on the host (a weight of the kind hosted); act 0 none, 1 gelu, 2 silu", check_host, host_rows});
  ops.push_back({"draw_words", 1,
                 {buf("val", I), buf("idx", I), buf("u", T), buf("rule", T), buf("stops", T, true), buf("to", O), buf("table", W), num("k", N), num("v", N), num("last", N), num("window", N, 0), num("stops_n", N, 0)},
                 "a token out of the best of a row (best_rows of its first v outputs), drawn on the host in fp64 by the number u in [0, 1) (an fp64 one). to: the last tokens [last], the new one behind them, then its row (bf16) of a table of words. rule: the token of output a, a, how many behind it are "
                 "looked at, the tokens [from, to) of these that may come (and the stops), top k, then in fp32 the temperature, top p, the penalty: "
                 "a token that stands n times among the last `window` ones has its value / penalty^n (times it below 0)", check_draw_words, draw_words});
}

}  // namespace korat::plan
