#include "pipeline/row_ops.h"
#include <algorithm>
#include <cmath>
#include "arch/asr_step.h"
#include "arch/frame.h"
#include "arch/llm_dims.h"
#include "arch/llm_win.h"
#include "models/rows.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn_dims.h"
#include "runtime/sched/attn_win.h"
#include "runtime/seg.h"

namespace korat::plan {

using namespace kernels;
namespace {

constexpr int64_t kRows = 1 << 20, kWide = 1 << 20;
constexpr int P = kern::KV_PAGE;
[[noreturn]] void bad(const It& it, const std::string& why) { throw Bad{std::string(it.op.name) + ": " + why}; }
// 16-bit values by twos: a buffer is counted in values of 32 bits
int64_t halves(const It& it, int64_t n, const char* what) {
  if (n % 2) bad(it, std::string(what) + ": an odd number of 16-bit values");
  return n / 2;
}
const Matrix& matrix(const It& it, int f, bool glu = false) {
  const Matrix& m = *(const Matrix*)it.weight(f).own;
  if (m.words || m.host) bad(it, std::string(it.op.field[f].name) + " is no matrix of the card's");
  if (m.glu != glu) bad(it, std::string(it.op.field[f].name) + (glu ? " is no gate with its up matrix" : " is a gate with its up matrix: that is an mlp's"));
  return m;
}
const bf16_t* half(const It& it, int f) { return (const bf16_t*)it.at(f); }

// ---------------- linears ----------------
enum { lX, lNorm, lW, lY, lRows, lLdx, lLdy, lEps, lMode };
void check_linear(const It& it, const Spans& s) {
  const Linear& L = matrix(it, lW).lin;
  const int64_t M = it.whole(lRows, 1, kRows), ldx = it.whole(lLdx, 0, kWide) ? it.whole(lLdx) : L.K, ldy = it.whole(lLdy, 0, kWide) ? it.whole(lLdy) : L.N, mode = it.whole(lMode, 0, 2);
  if (ldx < L.K || ldy < L.N) bad(it, "rows closer to one another than they are wide");
  if (L.bias && mode == 0) bad(it, "a bias goes onto fp32 rows");
  if (it.has(lNorm)) s.reads_rows(lX, M, ldx, L.K), s.reads(lNorm, L.K);
  else s.reads_rows(lX, M, halves(it, ldx, "x"), halves(it, L.K, "x"));
  if (mode == 2) s.reads_rows(lY, M, ldy, L.N);
  if (mode) s.writes_rows(lY, M, ldy, L.N);
  else s.writes_rows(lY, M, halves(it, ldy, "y"), halves(it, L.N, "y"));
}
void linear(const It& it, void*, hipStream_t) {
  const Matrix& m = matrix(it, lW);
  const Linear& L = m.lin;
  const int M = (int)it.whole(lRows), mode = (int)it.whole(lMode);
  QAct qa;
  if (it.has(lNorm)) quant_act(qa, it.at(lX), it.whole(lLdx) ? it.whole(lLdx) : L.K, M, L.K, kern::Pro::RMSNormW, it.in(lNorm), (float)it.num(lEps), L, m.prec.act(L.wt));
  else quant_act(qa, it.at(lX), it.whole(lLdx) ? it.whole(lLdx) : L.K, M, L.K, kern::Pro::BF16, nullptr, 0.f, L, m.prec.act(L.wt));
  rows::lin(L, qa, M, it.at(lY), it.whole(lLdy) ? it.whole(lLdy) : L.N, mode == 0 ? kern::OutMode::StoreBF16 : mode == 1 ? kern::OutMode::StoreF32 : kern::OutMode::AddF32);
}

enum { eX, eW, eY, eRows, eAct, eFull };
void check_dense(const It& it, const Spans& s) {
  const Linear& L = matrix(it, eW).lin;
  const int64_t M = it.whole(eRows, 1, kRows);
  it.whole(eAct, 0, 4);
  s.reads(eX, halves(it, M * L.K, "x"));
  s.writes(eY, it.whole(eFull, 0, 1) ? M * L.N : halves(it, M * L.N, "y"));
}
void dense(const It& it, void*, hipStream_t) {
  const Linear& L = matrix(it, eW).lin;
  kern::GemmOut o;
  o.out = it.at(eY); o.ldo = L.N; o.act = (kern::Act)it.whole(eAct); o.mode = it.whole(eFull) ? kern::OutMode::StoreF32 : kern::OutMode::StoreBF16;
  linear_any(L, half(it, eX), L.K, (int)it.whole(eRows), o);
}

enum { mX, mNorm, mUp, mDown, mY, mRows, mEps };
void check_mlp(const It& it, const Spans& s) {
  const Linear &u = matrix(it, mUp, true).lin, &d = matrix(it, mDown).lin;
  const int64_t M = it.whole(mRows, 1, kRows);
  if (u.N != 2 * d.K || u.bias || d.bias) bad(it, "a gate, an up and a down matrix that do not go together");
  if (it.has(mNorm)) s.reads(mX, M * u.K), s.reads(mNorm, u.K);
  else s.reads(mX, halves(it, M * u.K, "x"));
  s.reads(mY, M * d.N);
  s.writes(mY, M * d.N);
}
void mlp(const It& it, void*, hipStream_t) {
  const Matrix &u = matrix(it, mUp, true), &d = matrix(it, mDown);
  const int M = (int)it.whole(mRows);
  QAct qa;
  quant_act(qa, it.at(mX), u.lin.K, M, u.lin.K, it.has(mNorm) ? kern::Pro::RMSNormW : kern::Pro::BF16, it.in(mNorm), it.has(mNorm) ? (float)it.num(mEps) : 0.f, u.lin, u.prec.act(u.lin.wt));
  rows::mlp(u.lin, d.lin, qa, M, it.out(mY), d.lin.N, d.prec);
}

// ---------------- paged K / V ----------------
// A layer's keys and values lie in pages of 64 positions, [pages][heads of k and v][64][d] in 16 bits each; a sequence's pages stand in its line of the table, [slots][most pages of one].
struct Paged { int64_t pages, slots, maxp, kvh, d; };
Paged paged(const It& it, int pages, int slots, int maxp, int kvh, int d) {
  const Paged p{it.whole(pages, 1, 1 << 24), it.whole(slots, 1, 1 << 16), it.whole(maxp, 1, 1 << 20), it.whole(kvh, 1, 4096), it.whole(d, 16, 4096)};
  if (!kern::llm_dim_ok((int)p.d)) bad(it, "heads of " + std::to_string(p.d) + ": no kernel has these");
  return p;
}
int64_t pool(const Paged& p) { return p.pages * p.kvh * P * p.d / 2; }  // values of a layer's keys, or of its values
// The pages a sequence's positions [0, len) lie in are pages there are
void holds(const It& it, const Paged& p, const int32_t* tab, int64_t slot, int64_t len) {
  if (slot < 0 || slot >= p.slots) bad(it, "sequence " + std::to_string(slot) + " of " + std::to_string(p.slots));
  if (len < 1 || len > p.maxp * P) bad(it, "position " + std::to_string(len - 1) + " of a sequence that holds " + std::to_string(p.maxp * P));
  for (int64_t i = 0; i < (len + P - 1) / P; i++)
    if (const int g = tab[slot * p.maxp + i]; g < 0 || g >= p.pages) bad(it, "page " + std::to_string(g) + " of " + std::to_string(p.pages));
}
kern::KvPages kv(const It& it, const Paged& p, int k, int v, int tab) {
  kern::KvPages q;
  q.k = (bf16_t*)it.at(k); q.v = (bf16_t*)it.at(v); q.ptab = (const int*)it.at(tab); q.maxp = (int)p.maxp; q.kv_heads = (int)p.kvh;
  return q;
}

enum { kX, kXf, kBias, kQn, kKn, kCs, kSlot, kPos, kTab, kK, kV, kQ, kRowsN, kHeads, kKvh, kD, kPages, kSlots, kMaxp, kEps, kWindow };
void check_keep(const It& it, const Spans& s) {
  const Paged p = paged(it, kPages, kSlots, kMaxp, kKvh, kD);
  const int64_t M = it.whole(kRowsN, 1, kRows), h = it.whole(kHeads, 1, 4096), ld = (h + 2 * p.kvh) * p.d;
  if (h % p.kvh) bad(it, "heads of q and of k that do not go together");
  if (it.has(kX) == it.has(kXf) || it.has(kXf) != it.has(kBias)) bad(it, "either x, or xf with its bias");
  if (it.has(kQn) != it.has(kKn)) bad(it, "both norms or none");
  s.reads(kX, M * ld / 2); s.reads(kXf, M * ld); s.reads(kBias, ld); s.reads(kQn, p.d); s.reads(kKn, p.d); s.reads(kCs, M * p.d);
  s.reads(kSlot, M); s.reads(kPos, M); s.reads(kTab, p.slots * p.maxp);
  const int32_t *slot = it.table(kSlot, M), *pos = it.table(kPos, M), *tab = it.table(kTab, p.slots * p.maxp);
  for (int64_t m = 0; m < M; m++) {
    // (a run's rows: the last of them says it for all)
    if (m + 1 < M && slot[m + 1] == slot[m] && pos[m] >= 0 && pos[m + 1] > pos[m]) continue;
    if (pos[m] < 0) bad(it, "a position below 0");
    holds(it, p, tab, slot[m], (int64_t)pos[m] + 1);
  }
  // (all of a layer's pages: what nobody wrote yet are numbers for whoever reads whole pages)
  for (int f : {kK, kV}) s.reads(f, pool(p)), s.writes(f, pool(p));
  s.writes(kQ, M * h * p.d / 2);
}
void keep(const It& it, void*, hipStream_t) {
  const Paged p = paged(it, kPages, kSlots, kMaxp, kKvh, kD);
  kern::QkvW c;
  c.x = half(it, kX); c.xf = it.in(kXf); c.bias = it.in(kBias);
  c.M = (int)it.whole(kRowsN); c.heads = (int)it.whole(kHeads); c.kv_heads = (int)p.kvh; c.D = c.rot = (int)p.d;
  c.ld = (c.heads + 2 * c.kv_heads) * p.d;
  c.qw = it.in(kQn); c.kw = it.in(kKn); c.eps = (float)it.num(kEps); c.cs = it.in(kCs);
  c.slot = (const int*)it.at(kSlot); c.pos = (const int*)it.at(kPos);
  c.q_out = (bf16_t*)it.at(kQ); c.ldq = c.heads * p.d; c.kv = kv(it, p, kK, kV, kTab);
  if (it.whole(kWindow)) {
    if (!rt::seg_qkv_cache_w(c)) kern::qkv_cache_w(c, st_main());
  } else if (!rt::seg_qkv_cache_d(c)) {
    kern::qkv_cache_d(c, st_main());
  }
}

enum { aQ, aK, aV, aTab, aSlot, aLen, aRuns, aO, aSteps, aRunsN, aRowsN, aHeads, aKvh, aD, aPages, aSlots, aMaxp, aScale, aWindow };
void check_attend(const It& it, const Spans& s) {
  const Paged p = paged(it, aPages, aSlots, aMaxp, aKvh, aD);
  const int64_t nd = it.whole(aSteps, 0, kRows), nr = it.whole(aRunsN, 0, 4096), M = it.whole(aRowsN, 1, kRows), h = it.whole(aHeads, 1, 4096), wide = M * h * p.d / 2;
  if (h % p.kvh) bad(it, "heads of q and of k that do not go together");
  if (!nd && !nr) bad(it, "no rows at all");
  if ((nd > 0) != (it.has(aSlot) && it.has(aLen)) || (nr > 0) != it.has(aRuns)) bad(it, "steps have slot and len, runs their table");
  it.whole(aWindow, 0, 1 << 24);
  const int32_t *tab = it.table(aTab, p.slots * p.maxp), *step = it.table(aSlot, nd), *length = it.table(aLen, nd), *runs = it.table(aRuns, nr * 4);
  s.reads(aQ, wide); s.reads(aK, pool(p)); s.reads(aV, pool(p)); s.reads(aTab, p.slots * p.maxp); s.reads(aSlot, nd); s.reads(aLen, nd); s.reads(aRuns, nr * 4);
  std::vector<std::pair<int64_t, int64_t>> own;  // the rows it writes
  if (nd > M) bad(it, "more steps than rows");
  for (int64_t i = 0; i < nd; i++) holds(it, p, tab, step[i], length[i]);
  if (nd) own.push_back({0, nd});
  for (int64_t i = 0; i < nr; i++) {
    const int32_t* r = runs + 4 * i;  // sequence, its first row, rows, the position of the first
    if (r[1] < nd || r[2] < 1 || r[3] < 0 || (int64_t)r[1] + r[2] > M) bad(it, "a run outside the rows");
    holds(it, p, tab, r[0], (int64_t)r[3] + r[2]);
    if (own.empty() || r[1] != own.back().second) own.push_back({r[1], (int64_t)r[1] + r[2]});
    else own.back().second = (int64_t)r[1] + r[2];
  }
  for (auto& [a, b] : own) s.writes(aO, (b - a) * h * p.d / 2, a * h * p.d / 2);
}
void attend(const It& it, void*, hipStream_t) {
  const Paged p = paged(it, aPages, aSlots, aMaxp, aKvh, aD);
  const int heads = (int)it.whole(aHeads), D = (int)p.d, nq = heads * D, nd = (int)it.whole(aSteps), window = (int)it.whole(aWindow);
  const float scale = it.has(aScale) ? (float)it.num(aScale) : 1.f / std::sqrt((float)D);
  const kern::KvPages pages = kv(it, p, aK, aV, aTab);
  if (nd) {
    kern::AttnDecW a;
    a.q = half(it, aQ); a.ldq = nq; a.kv = pages; a.slot = (const int*)it.at(aSlot); a.len = (const int*)it.at(aLen);
    a.items = nd; a.heads = heads; a.D = D; a.scale = scale; a.window = window;
    for (int i = 0; i < nd; i++) a.max_len = std::max(a.max_len, it.v[aLen].host[i]);
    a.out = (bf16_t*)it.at(aO); a.ldo = nq;
    if (window) sched::attn_dec_w_plan(a);
    else sched::attn_dec_d_plan(a);
    const DBuf scr(kern::attn_dec_d_scratch(nd, heads, D, a.ns));
    a.scratch = scr.as<float>();
    if (window) {
      if (!rt::seg_attn_decode_w(a)) kern::attn_decode_w(a, st_main());
    } else if (!rt::seg_attn_decode_d(a)) {
      kern::attn_decode_d(a, st_main());
    }
  }
  for (int i = 0; i < (int)it.whole(aRunsN); i++) {
    const int32_t* r = it.v[aRuns].host + 4 * i;
    kern::AttnPreW a;
    a.q = half(it, aQ) + (int64_t)r[1] * nq; a.ldq = nq; a.kv = pages; a.slot = r[0]; a.start = r[3]; a.n = r[2]; a.heads = heads; a.D = D; a.scale = scale;
    a.out = (bf16_t*)it.at(aO) + (int64_t)r[1] * nq; a.ldo = nq;
    if (window) {
      a.window = window;
      sched::attn_pre_w_plan(a);
      kern::attn_prefill_w(a, st_main());
    } else {
      sched::attn_pre_d_plan(a);
      kern::attn_prefill_d(a, st_main());
    }
  }
}

// ---------------- rows on their own ----------------
enum { nX, nW, nY, nRows, nH, nEps, nLdy };
void check_norm(const It& it, const Spans& s) {
  const int64_t M = it.whole(nRows, 1, kRows), H = it.whole(nH, 2, kWide), ldy = it.whole(nLdy, 0, kWide) ? it.whole(nLdy) : H;
  if (ldy < H) bad(it, "rows closer to one another than they are wide");
  s.reads(nX, M * H); s.reads(nW, H); s.writes_rows(nY, M, halves(it, ldy, "y"), halves(it, H, "y"));
}
void norm(const It& it, void*, hipStream_t) {
  kern::QuantArgs q;
  q.x = it.at(nX); q.M = (int)it.whole(nRows); q.K = (int)it.whole(nH); q.ldx = q.ldxr = q.K; q.pro = kern::Pro::RMSNormW; q.vec = it.in(nW); q.eps = (float)it.num(nEps); q.group = 0;
  q.xr = (bf16_t*)it.at(nY);
  if (it.whole(nLdy)) q.ldxr = it.whole(nLdy);
  if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
}

enum { fX, fY, fRows, fH };
void check_wide(const It& it, const Spans& s) {
  const int64_t n = it.whole(fRows, 1, kRows) * it.whole(fH, 2, kWide);
  s.reads(fX, halves(it, n, "x")); s.writes(fY, n);
}
void wide(const It& it, void*, hipStream_t) {
  const int M = (int)it.whole(fRows), H = (int)it.whole(fH);
  if (!rt::seg_rows_f32(half(it, fX), M, H, 1, it.out(fY))) kern::bf16_to_f32(half(it, fX), it.out(fY), (int64_t)M * H, st_main());
}

enum { sT, sOff, sCodes, sAdd, sAddi, sY, sN, sH, sBooks, sLdc, sLdy, sTall, sAll, sScale };
void check_sum(const It& it, const Spans& s) {
  const int64_t n = it.whole(sN, 1, kRows), H = it.whole(sH, 8, kWide), books = it.whole(sBooks, 0, kern::kSumMaxBooks), ldc = it.whole(sLdc, 0, kWide), ldy = it.whole(sLdy, 0, kWide) ? it.whole(sLdy) : H;
  const int64_t tall = it.whole(sTall, 0, 1ll << 31), all = it.whole(sAll, 0, 1ll << 31);
  if (H % 8 || ldy < H) bad(it, "rows of a width no kernel has");
  if (books && !(it.has(sT) && it.has(sOff) && it.has(sCodes) && tall && ldc >= books)) bad(it, "codes are read from tables: t, off, codes, ldc, tall");
  if (!books && !it.has(sAdd)) bad(it, "a sum of nothing");
  if (it.has(sAdd) && !all) bad(it, "add has so many rows: all");
  s.reads(sT, tall * H / 2); s.reads(sOff, books); s.reads(sAdd, all * H); s.reads(sAddi, n);
  // (a code is a row behind where its book begins)
  for (int64_t b = 0; b < books; b++) {
    const int64_t off = it.table(sOff, books)[b];
    if (off < 0 || off >= tall) bad(it, "a book that begins outside the tables");
    s.reads_rows(sCodes, n, ldc, 1, b, tall - off);
  }
  if (it.has(sAddi)) for (int64_t i = 0; i < n; i++) if (const int a = it.table(sAddi, n)[i]; a < 0 || a >= all) bad(it, "row " + std::to_string(a) + " of " + std::to_string(all));
  s.writes_rows(sY, n, ldy, H);
}
void sum(const It& it, void*, hipStream_t) {
  kern::SumRows a;
  a.t = half(it, sT); a.off = (const int*)it.at(sOff); a.codes = (const int*)it.at(sCodes); a.ldc = it.whole(sLdc); a.books = (int)it.whole(sBooks);
  a.add = it.in(sAdd); a.addi = (const int*)it.at(sAddi); a.y = it.out(sY); a.n = (int)it.whole(sN); a.H = (int)it.whole(sH); a.ldy = it.whole(sLdy) ? it.whole(sLdy) : a.H; a.scale = (float)it.num(sScale);
  if (!kern::sum_rows_ok(a)) bad(it, "sizes no kernel has");
  if (!rt::seg_sum_rows(a, (int)it.whole(sAll), a.n)) kern::sum_rows(a, st_main());
}

enum { dLogits, dP, dU, dSeen, dOut, dN, dV, dLdl, dLdu, dLds, dLdo };
void check_draw(const It& it, const Spans& s) {
  const int64_t n = it.whole(dN, 1, kern::kSegSkinnyMaxRows), V = it.whole(dV, 4, kern::kDrawMaxV), ldl = it.whole(dLdl, V, kWide), ldu = it.whole(dLdu, 0, kWide), lds = it.whole(dLds, 0, kWide), ldo = it.whole(dLdo, 0, kWide);
  static_assert(sizeof(kern::DrawP) == 32);
  int64_t top = V;
  s.reads(dP, n * 8);
  for (int64_t i = 0; i < n; i++) {
    const kern::DrawP& p = ((const kern::DrawP*)it.table(dP, n * 8))[i];
    if (p.extra < -1 || p.extra >= ldl) bad(it, "one more token than a row has");
    top = std::max(top, (int64_t)p.extra + 1);
  }
  if (it.has(dSeen) && lds * 32 < V) bad(it, "a bit a token, and more tokens than bits");
  s.reads_rows(dLogits, n, ldl, top); s.reads_rows(dU, n, ldu, 1);
  s.reads_rows(dSeen, n, lds, (V + 31) / 32); s.writes_rows(dSeen, n, lds, (V + 31) / 32);
  s.writes_rows(dOut, n, ldo, 1, 0, top);
}
void draw(const It& it, void*, hipStream_t) {
  kern::DrawArgs a;
  a.logits = it.in(dLogits); a.ldl = it.whole(dLdl); a.n = (int)it.whole(dN); a.V = (int)it.whole(dV); a.p = (const kern::DrawP*)it.at(dP); a.u = it.in(dU); a.ldu = it.whole(dLdu);
  a.seen = (uint32_t*)it.at(dSeen); a.lds = it.whole(dLds); a.out = (int*)it.at(dOut); a.ldo = it.whole(dLdo);
  if (!kern::draw_ok(a)) bad(it, "sizes no kernel has");
  if (!rt::seg_draw(a, a.n)) kern::draw_rows(a, st_main());
}

// ... with what the sublayer before still owes them, and a shift: LayerNorms
enum { oX, oAdd, oW, oB, oY, oRows, oH, oEps };
void check_ln(const It& it, const Spans& s) {
  const int64_t M = it.whole(oRows, 1, kRows), H = it.whole(oH, 8, 2048);
  if (H % 8) bad(it, "rows of a width no kernel has");
  s.reads(oX, M * H); s.reads(oAdd, H); s.reads(oW, H); s.reads(oB, H);
  if (it.has(oAdd)) s.writes(oX, M * H);
  s.writes(oY, M * H / 2);
}
void ln(const It& it, void*, hipStream_t) {
  kern::LnRows n;
  n.x = (float*)it.at(oX); n.ldx = it.whole(oH); n.add = it.in(oAdd); n.w = it.in(oW); n.b = it.in(oB); n.eps = (float)it.num(oEps); n.M = (int)it.whole(oRows); n.H = (int)it.whole(oH); n.y = it.at(oY); n.ldy = n.H;
  if (!rt::seg_ln_rows(n)) kern::ln_rows(n, st_main());
}

enum { cX, cB, cY, cRows, cN, cFn, cLevels, cLdy };
void check_act(const It& it, const Spans& s) {
  const int64_t M = it.whole(cRows, 1, kRows), N = it.whole(cN, 8, kWide), ldy = it.whole(cLdy, 0, kWide) ? it.whole(cLdy) : N;
  it.whole(cFn, 0, 4);
  if (N % 8 || ldy % 8 || ldy < N) bad(it, "rows of a width no kernel has");
  s.reads(cX, M * N); s.reads(cB, N); s.writes_rows(cY, M, ldy / 2, N / 2);
}
void act(const It& it, void*, hipStream_t) {
  kern::ActRows a;
  a.x = it.in(cX); a.M = (int)it.whole(cRows); a.N = (int)it.whole(cN); a.ldx = a.ldy = a.N; a.b = it.in(cB); a.fn = (kern::Act)it.whole(cFn); a.levels = (float)it.num(cLevels); a.y = (bf16_t*)it.at(cY);
  if (it.whole(cLdy)) a.ldy = it.whole(cLdy);
  if (!rt::seg_act_rows(a)) kern::act_rows(a, st_main());
}

}  // namespace

const Table& row_ops() {
  static const Table t = [] {
    constexpr int I = KORAT_IN, O = KORAT_OUT, W = KORAT_WEIGHT, T = KORAT_TABLE, N = KORAT_INT, F = KORAT_FLOAT;
    Table t;
    t.ops.push_back({"linear", 1, {buf("x", I), buf("norm", I, true), buf("w", W), buf("y", O), num("rows", N), num("ldx", N, 0), num("ldy", N, 0), num("eps", F, 1e-6), num("mode", N, 0)},
                     "y [rows][out] = x [rows][in] through a matrix; norm: x are fp32 rows, taken by their RMSNorm with this weight, else bf16 ones. mode 0: y bf16, 1: fp32, 2: onto fp32 rows", check_linear, linear});
    t.ops.push_back({"dense", 1, {buf("x", I), buf("w", W), buf("y", O), num("rows", N), num("act", N, 0), num("full", N, 0)},
                     "y [rows][out] = act(x [rows][in] w + bias), x bf16, y bf16 or (full) fp32; act 0 none, 1 gelu (tanh), 2 gelu, 3 silu, 4 relu", check_dense, dense});
    t.ops.push_back({"mlp", 1, {buf("x", I), buf("norm", I, true), buf("up", W), buf("down", W), buf("y", O), num("rows", N), num("eps", F, 1e-6)},
                     "y += down (silu(gate x) up x), x as linear's; y may be x", check_mlp, mlp});
    t.ops.push_back({"keep_rows", 1,
                     {buf("x", I, true), buf("xf", I, true), buf("bias", I, true), buf("q_norm", I, true), buf("k_norm", I, true), buf("cs", I), buf("slot", T), buf("pos", T), buf("table", T), buf("k", O), buf("v", O), buf("q", O),
                      num("rows", N), num("heads", N), num("kv_heads", N), num("d", N), num("pages", N), num("slots", N), num("most", N), num("eps", F, 1e-6), num("window", N, 0)},
                     "x [rows][q | k | v] bf16 (or bf16(xf + bias)): the norms, the rotation by cs [rows][d / 2] (cos, sin); q is written, k and v go into the pages of their sequence: position pos of slot", check_keep, keep});
    t.ops.push_back({"attend", 1,
                     {buf("q", I), buf("k", I), buf("v", I), buf("table", T), buf("slot", T, true), buf("len", T, true), buf("runs", T, true), buf("o", O), num("steps", N, 0), num("runs_n", N, 0), num("rows", N), num("heads", N),
                      num("kv_heads", N), num("d", N), num("pages", N), num("slots", N), num("most", N), num("scale", F, 0), num("window", N, 0)},
                     "attention of rows over the pages of their sequences. The first `steps` rows: one of a sequence, over its first len positions; runs (sequence, first row, rows, position of the first): each over the positions up "
                     "to its own", check_attend, attend});
    t.ops.push_back({"norm_rows", 1, {buf("x", I), buf("w", I), buf("y", O), num("rows", N), num("h", N), num("eps", F, 1e-6), num("ldy", N, 0)}, "y bf16 = the RMSNorm of fp32 rows", check_norm, norm});
    t.ops.push_back({"ln_rows", 1, {buf("x", I), buf("add", I, true), buf("w", I), buf("b", I, true), buf("y", O), num("rows", N), num("h", N), num("eps", F, 1e-5)},
                     "x += add; y bf16 = the LayerNorm of x", check_ln, ln});
    t.ops.push_back({"act_rows", 1, {buf("x", I), buf("b", I, true), buf("y", O), num("rows", N), num("n", N), num("fn", N, 0), num("levels", F, 0), num("ldy", N, 0)},
                     "y bf16 = fn(x + b); fn 0 none, 1 gelu (tanh), 2 gelu, 3 silu, 4 relu; levels above 0: rint(levels tanh(x + b)) / levels", check_act, act});
    t.ops.push_back({"wide_rows", 1, {buf("x", I), buf("y", O), num("rows", N), num("h", N)}, "bf16 rows as fp32", check_wide, wide});
    t.ops.push_back({"sum_rows", 1,
                     {buf("t", I, true), buf("off", T, true), buf("codes", I, true), buf("add", I, true), buf("add_row", T, true), buf("y", O), num("n", N), num("h", N), num("books", N, 0), num("ldc", N, 0), num("ldy", N, 0),
                      num("tall", N, 0), num("all", N, 0), num("scale", F, 1)},
                     "y[i] = scale (sum over the books b of t[off[b] + codes[i][b]] + add[add_row[i]]): t [tall][h] bf16 tables one behind the other, add [all][h] fp32", check_sum, sum});
    t.ops.push_back({"draw_rows", 1,
                     {buf("logits", I), buf("p", T), buf("u", I), buf("seen", O, true), buf("out", O), num("n", N), num("v", N), num("ldl", N), num("ldu", N, 1), num("lds", N, 0), num("ldo", N, 1)},
                     "a token of each row of logits, by the number u in [0, 1): p [n][8] says how (1 / temperature, top k, 1 - top p, min p, repetition penalty and its reciprocal, one more token or -1, 0)", check_draw, draw});
    flow_ops(t);
    row_ops_ace(t.ops);
    song_ops(t);  // row_ops_song.cpp
    t.weights.push_back({"matrix", {"out", "in"}, 0, "matrices of a file, in the precision the model is loaded with", nullptr});
    whole_row_ops(t);
    t.done();
    return t;
  }();
  return t;
}

}  // namespace korat::plan
