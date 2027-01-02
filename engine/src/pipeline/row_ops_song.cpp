// Row ops (row_ops.h) of models that write songs and hear them: tokens drawn from a run of a vocabulary with guidance by several prompts, a network of many rows behind the keys and values a
// language model left, and the blocks of a Conformer and of ordinary encoders.
#include <algorithm>
#include <cmath>
#include "arch/asr_step.h"
#include "arch/guide.h"
#include "arch/llm_dims.h"
#include "arch/sheet.h"
#include "arch/song.h"
#include "arch/speech.h"
#include "llm/rows.h"
#include "models/layers.h"
#include "pipeline/row_ops.h"
#include "runtime/ops.h"
#include "runtime/runtime.h"
#include "runtime/sched/speech.h"
#include "runtime/seg.h"

namespace korat::plan {

using namespace kernels;
namespace {

constexpr int64_t kRows = 1 << 20, kWide = 1 << 20;
constexpr int P = kern::KV_PAGE, HD = 128;
[[noreturn]] void bad(const It& it, const std::string& why) { throw Bad{std::string(it.op.name) + ": " + why}; }
int64_t halves(const It& it, int64_t n, const char* what) {
  if (n % 2) bad(it, std::string(what) + ": an odd number of 16-bit values");
  return n / 2;
}
const Matrix& matrix(const It& it, int f, bool glu = false) {
  const Matrix& m = *(const Matrix*)it.weight(f).own;
  if (m.words || m.host) bad(it, std::string(it.op.field[f].name) + " is no matrix of the card's");
  if (m.glu != glu) bad(it, std::string(it.op.field[f].name) + (glu ? " is no gate with its up matrix" : " is a gate with its up matrix"));
  return m;
}
bf16_t* half(const It& it, int f) { return (bf16_t*)it.at(f); }
int64_t apart(const It& it, int f, int64_t least) {
  const int64_t ld = it.whole(f, 0, kWide) ? it.whole(f) : least;
  if (ld < least) bad(it, "rows closer to one another than they are wide");
  return ld;
}
int64_t whole64(int64_t n) { return (n + 63) / 64 * 64; }

// ---------------- a run of a vocabulary ----------------
enum { gX, gY, gN, gV, gLd, gWays, gA, gB, gStyle, gWords };
void check_guide(const It& it, const Spans& s) {
  const int64_t n = it.whole(gN, 1, 64), V = it.whole(gV, 1, kWide), ld = it.whole(gLd, V, kWide), ways = it.whole(gWays, 1, 3), a = it.whole(gA, 0, V);
  if (it.whole(gB, 0, V) <= a || ld % 4) bad(it, "columns nobody is left in, or rows no kernel has");
  s.reads_rows(gX, n * ways, ld, V); s.writes_rows(gY, n, ld, V);
}
void guide(const It& it, void*, hipStream_t) {
  const int n = (int)it.whole(gN), V = (int)it.whole(gV), ways = (int)it.whole(gWays);
  if (ways == 3) {
    kern::SongGuide h;
    h.lg = it.in(gX); h.ld = h.ldo = it.whole(gLd); h.P = n; h.n = V; h.a = (int)it.whole(gA); h.b = (int)it.whole(gB); h.style = (float)it.num(gStyle); h.words = (float)it.num(gWords); h.out = it.out(gY);
    return kern::song_guide(h, st_main());
  }
  DBuf stat((size_t)n * kern::guide_blocks(V) * 8);
  kern::GuideRows g;
  g.lg = it.in(gX); g.ld = g.ldo = it.whole(gLd); g.pairs = ways == 2; g.P = n; g.n = V; g.s = (float)it.num(gStyle); g.a = (int)it.whole(gA); g.b = (int)it.whole(gB); g.k = 1.4426950408889634f;
  g.out = it.out(gY); g.stat = stat.as<float>();
  kern::guide_rows(g, st_main());
}

// ---------------- rows behind the keys of another network ----------------
// The keys and values of a sequence's first n rows as the attention behind them reads them: the ring's tiles, or plain matrices where there is no ring for the sizes. What lies where is the engine's
// business; it fits into 4 values of 16 bits a column of a head and key, of whole 64 keys
struct Kept { kern::AttnArgs shape{}; bool tiled = false, k8 = false; int n = 0, HK = 0; int64_t vpad = 0; };
Kept kept(int n, int rows, int H, int HK, bool k8) {
  Kept k;
  k.n = n; k.HK = HK; k.k8 = k8; k.vpad = whole64(n);
  k.shape.v_trans = true; k.shape.qk8 = k8; k.shape.lenA = n; k.shape.lenB = k.shape.Mq = rows; k.shape.heads = H; k.shape.heads_per_kv = H / HK; k.shape.d = HD; k.shape.kv_heads = HK;
  k.tiled = rt::attention_ring_produced(k.shape) >= 0;
  return k;
}
int64_t kept_values(int64_t n, int64_t HK) { return HK * whole64(n) * HD; }
struct Plain { bf16_t *k, *v; float* s; };  // k [n][HK 128] (bf16 or int8), its scales, v^T [HK 128][vpad]
Plain plain(const Kept& k, void* at) {
  uint8_t* p = (uint8_t*)at;
  const size_t kb = (size_t)k.vpad * k.HK * HD * (k.k8 ? 1 : 2);
  return {(bf16_t*)p, (bf16_t*)(p + (size_t)k.vpad * k.HK * HD * 2), (float*)(p + kb)};
}

enum { tK, tV, tTab, tY, tSlot, tN, tRows, tHeads, tKvh, tPages, tSlots, tMaxp, tInt8 };
void check_hand(const It& it, const Spans& s) {
  const int64_t pages = it.whole(tPages, 1, 1 << 24), slots = it.whole(tSlots, 1, 1 << 16), maxp = it.whole(tMaxp, 1, 1 << 20), HK = it.whole(tKvh, 1, 64), H = it.whole(tHeads, 1, 64), n = it.whole(tN, 1, maxp * P),
                slot = it.whole(tSlot, 0, slots - 1);
  it.whole(tRows, 1, kRows); it.whole(tInt8, 0, 1);
  if (H % HK) bad(it, "heads of q and of k that do not go together");
  if (it.v[tTab].room < (size_t)(slots * maxp) * 4) bad(it, "a table of fewer pages");
  for (int64_t i = 0; i < (n + P - 1) / P; i++)
    if (const int g = it.v[tTab].host[slot * maxp + i]; g < 0 || g >= pages) bad(it, "page " + std::to_string(g) + " of " + std::to_string(pages));
  const int64_t pool = pages * HK * P * HD / 2;
  s.reads(tK, pool); s.reads(tV, pool); s.reads(tTab, slots * maxp);
  s.writes(tY, kept_values(n, HK));
}
void hand(const It& it, void*, hipStream_t) {
  const int n = (int)it.whole(tN), HK = (int)it.whole(tKvh), H = (int)it.whole(tHeads), DK = HK * HD;
  const Kept k = kept(n, (int)it.whole(tRows), H, HK, it.whole(tInt8));
  kern::KvPages kv;
  kv.k = half(it, tK); kv.v = half(it, tV); kv.ptab = (const int*)it.at(tTab); kv.maxp = (int)it.whole(tMaxp); kv.kv_heads = HK;
  const int slot = (int)it.whole(tSlot);
  const int64_t hs = kern::ring128_hs(n, k.k8);
  if (k.tiled && !k.k8) {
    kern::SongTiles a;
    a.kv = kv; a.slot = slot; a.n = n; a.t = (uint8_t*)it.at(tY); a.hs = hs;
    return kern::song_tiles(a, st_main());
  }
  const Plain to = plain(k, it.at(tY));
  DBuf kr, vt;
  if (k.k8) kr = DBuf((size_t)n * DK * 2);
  if (k.tiled) vt = DBuf((size_t)k.vpad * DK * 2);
  kern::SongRows a;
  a.kv = kv; a.slot = slot; a.n = n; a.k = k.k8 ? kr.as<bf16_t>() : to.k; a.ldk = DK; a.vt = k.tiled ? vt.as<bf16_t>() : to.v; a.vt_hs = HD * k.vpad; a.vt_ds = k.vpad;
  kern::song_rows(a, st_main());
  if (!k.k8) return;
  DBuf q8, sq;
  if (k.tiled) q8 = DBuf((size_t)n * DK), sq = DBuf((size_t)n * HK * 4);
  kern::QKVArgs c;  // (codes and scales as the projection's epilogue makes them, without a norm or a turn)
  c.qkv = kr.as<bf16_t>(); c.ld = DK; c.M = n; c.Hq = HK; c.Hk = 0; c.D = HD;
  c.q8 = k.tiled ? q8.as<int8_t>() : (int8_t*)to.k; c.ldq = DK; c.sq = k.tiled ? sq.as<float>() : to.s;
  kern::qkv_norm_rope(c, st_main());
  if (!k.tiled) return;
  if (n % kern::ring128_bk(true))  // (the last tile's keys behind the n)
    HIP_CHECK(hipMemset2DAsync((uint8_t*)it.at(tY) + hs - kern::ring128_tbt(true), (size_t)hs, 0, (size_t)kern::ring128_tbt(true), (size_t)HK, st_main()));
  kern::AttnArgs at = kept(n, 1, H, HK, true).shape;
  at.ka8 = c.q8; at.ska = c.sq; at.a_ts = DK; at.a_hs = HD; at.va = vt.as<bf16_t>(); at.a_vhs = a.vt_hs; at.a_vds = a.vt_ds;
  kern::attention_ring_tile_seg(at, false, it.at(tY), hs, st_main());
}

// x += out(attention(q | k | v of norm(x))): rows that see each other and n keys in front of them
enum { cX, cNorm, cQkv, cOut, cQn, cKn, cCs, cBefore, cRowsM, cN, cHeads, cKvh, cEps, cInt8 };
void check_behind(const It& it, const Spans& s) {
  const Linear &p = matrix(it, cQkv).lin, &o = matrix(it, cOut).lin;
  const int64_t M = it.whole(cRowsM, 1, kRows), H = it.whole(cHeads, 1, 64), HK = it.whole(cKvh, 1, 64), n = it.whole(cN, 1, 1 << 24);
  it.whole(cInt8, 0, 1);
  if (H % HK || p.N != (H + 2 * HK) * HD || o.K != H * HD || o.N != p.K || p.bias || o.bias) bad(it, "matrices of another shape than so many heads of 128");
  s.reads(cX, M * p.K); s.writes(cX, M * p.K); s.reads(cNorm, p.K); s.reads(cQn, HD); s.reads(cKn, HD); s.reads(cCs, M * HD); s.reads(cBefore, kept_values(n, HK));
}
void behind(const It& it, void*, hipStream_t) {
  const Matrix &qm = matrix(it, cQkv), &om = matrix(it, cOut);
  const Linear &lq = qm.lin, &lo = om.lin;
  const int M = (int)it.whole(cRowsM), H = (int)it.whole(cHeads), HK = (int)it.whole(cKvh), D = lq.K, DQ = H * HD, DK = HK * HD, mpad = (int)whole64(M);
  const float eps = (float)it.num(cEps);
  const bool a8 = it.whole(cInt8), adds_q = lq.lora_active(), adds_o = lo.lora_active();
  const Kept tok = kept((int)it.whole(cN), M, H, HK, a8);
  const Plain front = plain(tok, it.at(cBefore));
  float* const x = it.out(cX);
  QAct qa;
  DBuf scratch;
  auto adds = [&](const Linear& l) { return lora_extra(l, qa.xbp, qa.ldb, M, scratch); };
  quant_act(qa, x, D, M, D, kern::Pro::RMSNormW, it.in(cNorm), eps, lq, qm.prec.act(lq.wt), adds_q);
  DBuf q((size_t)M * DQ * (a8 ? 1 : 2)), o(act_in_bytes(M, DQ)), sq, kt, sk, vt;
  if (a8) sq = DBuf((size_t)M * H * 4);
  const kern::Layout fo = act_in_layout(lo, om.prec.act(lo.wt), WT::BF16, adds_o);
  bf16_t *kd = nullptr, *vd = nullptr;
  float* sd = nullptr;
  auto args = [&] {
    kern::AttnArgs at = tok.shape;
    at.q = q.as<bf16_t>(); at.q_ts = DQ; at.q_hs = HD;
    if (a8) { at.q8 = q.as<int8_t>(); at.sq = sq.as<float>(); at.kb8 = (const int8_t*)kd; at.skb = sd; }
    at.kb = kd; at.vb = vd; at.b_ts = DK; at.b_hs = HD; at.b_vhs = (int64_t)HD * mpad; at.b_vds = mpad;
    at.a_ts = DK; at.a_hs = HD;
    if (!tok.tiled) {
      at.ka = front.k; at.va = front.v; at.a_vhs = HD * tok.vpad; at.a_vds = tok.vpad;
      if (a8) { at.ka8 = (const int8_t*)front.k; at.ska = front.s; }
    }
    attn_out(at, o, DQ, HD, 0, fo);
    at.scale = 1.f / sqrtf((float)HD);
    return at;
  };
  kern::QKVEpi e;
  e.H = H; e.Hk = HK == H ? 0 : HK; e.qw = it.in(cQn); e.kw = it.in(cKn); e.eps = eps; e.cs = it.in(cCs);
  if (a8) { e.q8 = q.as<int8_t>(); e.sq = sq.as<float>(); }
  else e.q = q.as<bf16_t>();
  e.ldq = DQ; e.ldk = DK; e.vt_hs = (int64_t)HD * mpad; e.vt_ds = mpad;
  RingTiles tiles;
  tiles.cur_b = true;
  const std::vector<RowRun> calls{{0, M, false}};
  {
    const GemmExtra ex = adds(lq);
    if (tok.tiled && qkv_gemm_fuses(lq, qa, M, ex)) tiles.plan(args(), calls, true, true);
    if (tiles.ring < 0) {
      kt = DBuf((size_t)M * DK * (a8 ? 1 : 2));
      if (a8) sk = DBuf((size_t)M * HK * 4);
      vt = DBuf((size_t)DK * mpad * 2);
      vt.zero();
      kd = kt.as<bf16_t>(); vd = vt.as<bf16_t>(); sd = sk.as<float>();
    }
    e.vt = vd;
    if (a8) { e.k8 = (int8_t*)kd; e.sk = sd; }
    else e.k = kd;
    tiles.route(e, calls);
    linear_qkv_rows(lq, qa, 0, M, e, ex);
  }
  if (!tok.tiled) rt::attention(args(), st_main());
  else {  // (RingTiles::attend, whose other keys are a KVTiles')
    const kern::AttnArgs at = args();
    const int var = tiles.ring >= 0 ? tiles.ring : rt::attention_ring_produced(at);
    if (var < 0) bad(it, "keys as the ring's tiles, and no ring");
    kern::RingKV own{tiles.ring >= 0 ? tiles.of(0) : nullptr, kern::ring128_hs(M, a8)};
    DBuf made;
    if (tiles.ring < 0) {
      made = DBuf((size_t)HK * own.hs);
      kern::attention_ring_tile_seg(at, true, made.get(), own.hs, st_main());
      own.t = made.as<uint8_t>();
    }
    kern::attention_ring2(at, {(uint8_t*)it.at(cBefore), kern::ring128_hs(tok.n, a8)}, own, var, st_main());
  }
  quant_act(qa, o.get(), DQ, M, DQ, kern::Pro::BF16, nullptr, 0.f, lo, om.prec.act(lo.wt), adds_o, fo);
  kern::GemmOut go;
  go.out = x; go.ldo = D; go.mode = kern::OutMode::AddF32;
  linear_rows(lo, qa, 0, M, go, adds(lo), !adds_o);
}

// x += down(silu(gate norm(x)) up norm(x)), the matrices laid out for whole tiles
enum { mX, mNorm, mUp, mDown, mRows, mEps };
void check_swiglu(const It& it, const Spans& s) {
  const Linear &u = matrix(it, mUp, true).lin, &d = matrix(it, mDown).lin;
  const int64_t M = it.whole(mRows, 1, kRows);
  if (u.N != 2 * d.K || d.N != u.K || u.bias || d.bias) bad(it, "a gate, an up and a down matrix that do not go together");
  s.reads(mX, M * u.K); s.writes(mX, M * u.K); s.reads(mNorm, u.K);
}
void swiglu(const It& it, void*, hipStream_t) {
  const Matrix &um = matrix(it, mUp, true), &dm = matrix(it, mDown);
  const Linear &lu = um.lin, &ld = dm.lin;
  const int M = (int)it.whole(mRows), D = lu.K, F = ld.K;
  const bool adds_u = lu.lora_active(), adds_d = ld.lora_active();
  float* const x = it.out(mX);
  QAct qa;
  DBuf scratch;
  quant_act(qa, x, D, M, D, kern::Pro::RMSNormW, it.in(mNorm), (float)it.num(mEps), lu, um.prec.act(lu.wt), adds_u);
  const WT act = dm.prec.act(ld.wt);
  const bool h16 = act == WT::F16;
  const kern::Layout fh = act_in_layout(ld, act, h16 ? WT::F16 : WT::BF16, adds_d, &lu);
  const int64_t hl = fh == kern::Layout::Rows ? act_ld(ld, WT::BF16) : F;
  DBuf h(act_in_bytes(M, hl));
  linear_glu(lu, qa, h.get(), hl, h16, kern::Glu::Silu, lora_extra(lu, qa.xbp, qa.ldb, M, scratch), fh);
  quant_act(qa, h.get(), hl, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, ld, act, adds_d, fh);
  kern::GemmOut go;
  go.out = x; go.ldo = D; go.mode = kern::OutMode::AddF32;
  linear_rows(ld, qa, 0, M, go, lora_extra(ld, qa.xbp, qa.ldb, M, scratch), !adds_d);
}

// ---------------- rows on their own ----------------
enum { aX, aV, aRowsA, aH };
void check_add_row(const It& it, const Spans& s) {
  const int64_t M = it.whole(aRowsA, 1, kRows), H = it.whole(aH, 1, kWide);
  s.reads(aX, M * H); s.writes(aX, M * H); s.reads(aV, H);
}
void add_row(const It& it, void*, hipStream_t) { kern::add_row_vec(it.out(aX), it.whole(aH), (int)it.whole(aRowsA), (int)it.whole(aH), it.in(aV), st_main()); }

enum { hX, hY, hN };
void check_half(const It& it, const Spans& s) {
  const int64_t n = it.whole(hN, 2, (int64_t)1 << 32);
  s.reads(hX, n); s.writes(hY, halves(it, n, "y"));
}
void to_half(const It& it, void*, hipStream_t) { kern::f32_to_bf16(it.in(hX), half(it, hY), it.whole(hN), st_main()); }

enum { lX, lIdx, lY, lN, lTall, lH };
void check_take(const It& it, const Spans& s) {
  const int64_t n = it.whole(lN, 1, kRows), tall = it.whole(lTall, 1, 1ll << 31), H = it.whole(lH, 8, kWide);
  if (H % 8) bad(it, "rows of a width no kernel has");
  s.reads(lX, tall * H / 2); s.reads_rows(lIdx, 1, 0, n, 0, tall); s.writes(lY, n * H / 2);
}
void take(const It& it, void*, hipStream_t) {
  const int n = (int)it.whole(lN);
  const int64_t bytes = it.whole(lH) * 2;
  // (told as many rows as the step has: by them the queue picks its build, and nobody writes into the table)
  if (!rt::seg_gather_rows(it.at(lX), n, it.at(lY), (const int*)it.at(lIdx), n, bytes)) kern::gather_rows_d(it.at(lX), it.at(lY), (const int*)it.at(lIdx), n, bytes, st_main());
}

enum { iX, iY, iRowsI, iLd, iV };
void check_argmax(const It& it, const Spans& s) {
  const int64_t M = it.whole(iRowsI, 1, kRows), V = it.whole(iV, 1, kWide), ld = apart(it, iLd, V);
  s.reads_rows(iX, M, ld, V); s.writes_rows(iY, 1, 0, M, 0, V);
}
void argmax(const It& it, void*, hipStream_t) { kern::argmax_rows(it.in(iX), it.whole(iLd) ? it.whole(iLd) : it.whole(iV), (int)it.whole(iRowsI), (int)it.whole(iV), (int*)it.at(iY), st_main()); }

// ---------------- encoders ----------------
// rows x [M][ld] fp32: as many values more behind each as `ld` says (rows of whole 4 KiB collide in the caches)
enum { pX, pW, pY, pRows, pLdx, pLdy, pFull, pTo };
void check_project(const It& it, const Spans& s) {
  const Linear& L = matrix(it, pW).lin;
  const int64_t M = it.whole(pRows, 1, kRows), ldx = apart(it, pLdx, L.K), ldy = apart(it, pLdy, L.N);
  if (it.whole(pFull, 0, 1)) s.reads_rows(pX, M, ldx, L.K);
  else s.reads_rows(pX, M, halves(it, ldx, "x"), halves(it, L.K, "x"));
  const int64_t to = it.whole(pTo, 0, 2);
  if (to == 2) s.reads_rows(pY, M, ldy, L.N);
  if (to) s.writes_rows(pY, M, ldy, L.N);
  else s.writes_rows(pY, M, halves(it, ldy, "y"), halves(it, L.N, "y"));
}
void project(const It& it, void*, hipStream_t) {
  const Matrix& m = matrix(it, pW);
  const Linear& L = m.lin;
  const int M = (int)it.whole(pRows), to = (int)it.whole(pTo);
  QAct qa;
  quant_act(qa, it.at(pX), it.whole(pLdx) ? it.whole(pLdx) : L.K, M, L.K, it.whole(pFull) ? kern::Pro::F32 : kern::Pro::BF16, nullptr, 0.f, L, m.prec.act(L.wt));
  kern::GemmOut o;
  o.out = it.at(pY); o.ldo = it.whole(pLdy) ? it.whole(pLdy) : L.N; o.mode = to == 0 ? kern::OutMode::StoreBF16 : to == 1 ? kern::OutMode::StoreF32 : kern::OutMode::AddF32;
  linear(L, qa, o);
}

enum { nX, nW, nB, nY, nRows, nLd, nH, nEps };
void check_ln(const It& it, const Spans& s) {
  const int64_t M = it.whole(nRows, 1, kRows), H = it.whole(nH, 8, kWide), ld = apart(it, nLd, H);
  s.reads_rows(nX, M, ld, H); s.reads(nW, H); s.reads(nB, H); s.writes(nY, halves(it, M * H, "y"));
}
void ln(const It& it, void*, hipStream_t) {
  const int H = (int)it.whole(nH);
  kern::layernorm(it.in(nX), false, it.whole(nLd) ? it.whole(nLd) : H, (int)it.whole(nRows), H, it.in(nW), it.in(nB), (float)it.num(nEps), half(it, nY), H, st_main());
}

// How a norm's rows lie for the matrix that reads them: at most whole 64 rows of so many values, and 128 bytes a row more
int64_t normed_values(const It& it, int64_t M, int64_t H) { return halves(it, whole64(M) * (H + 64), "rows"); }

// x += times down(fn(up LN(x))): the feed-forward of an encoder; the norm's rows may be there already (norm_twice)
enum { fX, fNw, fNb, fXn, fUp, fDown, fTimes, fRows, fLd, fEps, fFn };
constexpr int64_t kFfn = 8192;  // rows at a time
void check_ffn(const It& it, const Spans& s) {
  const Linear &u = matrix(it, fUp).lin, &d = matrix(it, fDown).lin;
  const int64_t M = it.whole(fRows, 1, kFfn), D = u.K, ld = apart(it, fLd, D);
  if (d.K != u.N || d.N != D) bad(it, "two matrices that do not go together");
  if (it.has(fXn) == it.has(fNw) || it.has(fNw) != it.has(fNb)) bad(it, "either the norm, or its rows");
  it.whole(fFn, 1, 4);
  s.reads_rows(fX, M, ld, D); s.writes_rows(fX, M, ld, D); s.reads(fNw, D); s.reads(fNb, D); s.reads(fXn, normed_values(it, M, D)); s.reads(fTimes, D);
}
void norm_of(QAct& qa, const It& it, int x, int w, int b, int eps, int64_t ld, int M, const Matrix& m) {
  quant_act_seg(qa, it.in(x), ld, M, m.lin.K, 0, M, kern::Pro::LayerNormAB, it.in(w), it.in(b), (float)it.num(eps), m.lin, m.prec.act(m.lin.wt));
}
void ffn(const It& it, void*, hipStream_t) {
  const Matrix &um = matrix(it, fUp), &dm = matrix(it, fDown);
  const Linear &u = um.lin, &d = dm.lin;
  const int M = (int)it.whole(fRows), D = u.K, F = u.N;
  const int64_t ld = it.whole(fLd) ? it.whole(fLd) : D;
  QAct qa, qh;
  if (it.has(fNw)) norm_of(qa, it, fX, fNw, fNb, fEps, ld, M, um);
  else {
    const kern::Layout ol = act_in_layout(u, WT::BF16, WT::BF16, false, nullptr, M);
    quant_act(qa, it.at(fXn), ol == kern::Layout::Rows ? act_ld(u, WT::BF16) : D, M, D, kern::Pro::BF16, nullptr, 0.f, u, WT::BF16, false, ol);
  }
  const WT act = dm.prec.act(d.wt);
  const kern::Layout hl = act_in_layout(d, act, WT::BF16, false, &u);
  const int64_t hld = hl == kern::Layout::Rows ? act_ld(d, WT::BF16) : F;
  DBuf h(act_in_bytes(M, hld));
  kern::GemmOut g;
  g.out = h.get(); g.ldo = hld; g.mode = kern::OutMode::StoreBF16; g.ol = hl; g.act = (kern::Act)it.whole(fFn);
  linear(u, qa, g);
  quant_act(qh, h.get(), hld, M, F, kern::Pro::BF16, nullptr, 0.f, d, act, false, hl);
  kern::GemmOut o;
  o.out = it.at(fX); o.ldo = ld; o.mode = it.has(fTimes) ? kern::OutMode::ResidGateF32 : kern::OutMode::AddF32; o.gate = it.in(fTimes);
  linear(d, qh, o);
}

// x = LN1(x); its LN2 as the matrix `next` reads it, where somebody asks for that
enum { wX, wW1, wB1, wW2, wB2, wY, wNext, wRows, wLd, wH, wEps };
void check_twice(const It& it, const Spans& s) {
  const int64_t M = it.whole(wRows, 1, kRows), H = it.whole(wH, 8, 1 << 14), ld = apart(it, wLd, H);
  if (it.has(wW2) != it.has(wB2) || it.has(wW2) != it.has(wY) || it.has(wY) != it.has(wNext)) bad(it, "a second norm has its weights, a matrix that reads it, and rows");
  if (it.has(wNext)) {
    const Matrix& n = matrix(it, wNext);
    if (n.lin.K != H || n.prec.act(n.lin.wt) != WT::BF16 || n.lin.group) bad(it, "a matrix that does not read 16-bit rows as they are");
    s.writes(wY, normed_values(it, M, H));
  }
  s.reads_rows(wX, M, ld, H); s.writes_rows(wX, M, ld, H);
  for (int f : {wW1, wB1, wW2, wB2}) s.reads(f, H);
}
void twice(const It& it, void*, hipStream_t) {
  kern::NormPair a;
  a.x = it.out(wX); a.C = (int)it.whole(wH); a.ldx = it.whole(wLd) ? it.whole(wLd) : a.C; a.M = (int)it.whole(wRows); a.w1 = it.in(wW1); a.b1 = it.in(wB1); a.eps = (float)it.num(wEps);
  if (it.has(wNext)) {
    const Linear& n = matrix(it, wNext).lin;
    a.y = half(it, wY); a.ol = act_in_layout(n, WT::BF16, WT::BF16, false, nullptr, a.M); a.ldy = a.ol == kern::Layout::Rows ? act_ld(n, WT::BF16) : a.C; a.w2 = it.in(wW2); a.b2 = it.in(wB2);
  }
  sched::speech_plan(a);
  kern::norm_pair(a, st_main());
}

// x += point(gelu(LN(depthwise(u sigmoid(v))))), [u | v] = glu(LN(x)): the convolution of a Conformer block, 1024 channels and 31 taps
enum { kX, kNw, kNb, kGlu, kTaps, kMw, kMb, kPoint, kRowsK, kLd, kEps };
void check_mid(const It& it, const Spans& s) {
  const Linear &g = matrix(it, kGlu).lin, &p = matrix(it, kPoint).lin;
  const int64_t M = it.whole(kRowsK, 1, kRows), ld = apart(it, kLd, 1024);
  if (g.K != 1024 || g.N != 2048 || p.K != 1024 || p.N != 1024) bad(it, "no kernel has these widths");
  s.reads_rows(kX, M, ld, 1024); s.writes_rows(kX, M, ld, 1024); s.reads(kNw, 1024); s.reads(kNb, 1024); s.reads(kTaps, 31 * 1024); s.reads(kMw, 1024); s.reads(kMb, 1024);
}
void mid(const It& it, void*, hipStream_t) {
  const Matrix &gm = matrix(it, kGlu), &pm = matrix(it, kPoint);
  const int M = (int)it.whole(kRowsK), D = 1024;
  const int64_t ld = it.whole(kLd) ? it.whole(kLd) : D;
  QAct qa;
  norm_of(qa, it, kX, kNw, kNb, kEps, ld, M, gm);
  DBuf u((size_t)M * 2 * D * 2), z(act_in_bytes(M, D + 64));
  kern::GemmOut g;
  g.out = u.get(); g.ldo = 2 * D; g.mode = kern::OutMode::StoreBF16;
  linear(gm.lin, qa, g);
  const WT act = pm.prec.act(pm.lin.wt);
  kern::SheetMid m;
  m.x = u.as<bf16_t>(); m.ldx = 2 * D; m.M = M; m.w = it.in(kTaps); m.nw = it.in(kMw); m.nb = it.in(kMb);
  m.ol = act_in_layout(pm.lin, act, WT::BF16, false, nullptr, M);
  m.y = z.as<bf16_t>(); m.ldy = m.ol == kern::Layout::Rows ? act_ld(pm.lin, WT::BF16) : D;
  kern::sheet_mid(m, st_main());
  quant_act(qa, z.get(), m.ldy, M, D, kern::Pro::BF16, nullptr, 0.f, pm.lin, act, false, m.ol);
  kern::GemmOut o;
  o.out = it.at(kX); o.ldo = ld; o.mode = kern::OutMode::AddF32;
  linear(pm.lin, qa, o);
}

// x += out(attention(q | k | v of LN(x))): heads of 64, no norm of q and k; a row sees all others, or those of its own part of the rows; `cs`: the halves of a head turned
enum { sX, sNw, sNb, sQkv, sOut, sCs, sLo, sHi, sV, sRowsS, sLd, sHeads, sEps };
void check_self(const It& it, const Spans& s) {
  const Linear &p = matrix(it, sQkv).lin, &o = matrix(it, sOut).lin;
  const int64_t M = it.whole(sRowsS, 1, kRows), D = p.K, ld = apart(it, sLd, D);
  if (it.whole(sHeads, 1, 64) * 64 != D || D % 128 || p.N != 3 * D || o.K != D || o.N != D) bad(it, "matrices of another shape than so many heads of 64");
  if (it.has(sLo) != it.has(sHi)) bad(it, "a part has two ends");
  s.reads(sLo, M); s.reads(sHi, M);
  if (it.has(sLo))
    for (int64_t m = 0; m < M; m++)
      if (const int a = it.v[sLo].host[m], b = it.v[sHi].host[m]; a < 0 || a >= b || b > M) bad(it, "a row that sees no rows, or some there are not");
  s.reads_rows(sX, M, ld, D); s.writes_rows(sX, M, ld, D); s.reads(sNw, D); s.reads(sNb, D); s.reads(sCs, M * 64); s.reads(sV, D * whole64(M) / 2); s.writes(sV, D * whole64(M) / 2);
}
void self(const It& it, void*, hipStream_t) {
  const Matrix &qm = matrix(it, sQkv), &om = matrix(it, sOut);
  const Linear &lq = qm.lin, &lo = om.lin;
  const int M = (int)it.whole(sRowsS), D = lq.K, H = D / 64;
  const int64_t ld = it.whole(sLd) ? it.whole(sLd) : D, ldq = D + (D % 1024 || device::nvidia() ? 0 : 64), capv = whole64(M);
  const WT act = qm.prec.act(lq.wt);
  QAct qa;
  norm_of(qa, it, sX, sNw, sNb, sEps, ld, M, qm);
  DBuf q((size_t)M * ldq * 2), k((size_t)M * ldq * 2), v64 = it.has(sV) ? DBuf() : DBuf((size_t)D * capv * 2), o(act_in_bytes(M, D + 64));
  bf16_t* const vt = it.has(sV) ? half(it, sV) : v64.as<bf16_t>();
  if (v64) v64.zero();  // (the attention reads whole 64 keys)
  const kern::Layout ol = act_in_layout(lo, act, WT::BF16, false, nullptr, M);
  const int64_t old = ol == kern::Layout::Rows ? act_ld(lo, WT::BF16) : D;
  kern::AttnArgs at{};
  at.q = q.as<bf16_t>(); at.q_ts = ldq; at.q_hs = 64;
  at.ka = at.kb = k.as<bf16_t>(); at.va = at.vb = vt; at.a_ts = at.b_ts = ldq; at.a_hs = at.b_hs = 64; at.lenA = M; at.lenB = 0;
  at.v_trans = true; at.a_vhs = at.b_vhs = 64 * capv; at.a_vds = at.b_vds = capv;
  at.Mq = M; at.heads = at.kv_heads = H; at.heads_per_kv = 1; at.d = 64; at.scale = 1.f / 8.f;
  if (it.has(sLo)) { at.kv_lo = (const int*)it.at(sLo); at.kv_hi = (const int*)it.at(sHi); }
  attn_out(at, o, old, 64, 0, ol);
  kern::QKVEpi e;
  e.eps = 1e-5f; e.q = q.as<bf16_t>(); e.ldq = ldq; e.k = k.as<bf16_t>(); e.ldk = ldq; e.vt = vt; e.vt_ds = capv; e.vt_hs = 64 * capv; e.hd = 64; e.H = H; e.cs = it.in(sCs); e.rope_il = 0;
  if (!it.has(sCs)) e.rope_il = 1;
  if (!linear_qkv_asm(lq, qa, e)) {  // (in steps)
    DBuf p((size_t)M * 3 * D * 2), v((size_t)M * D * 2);
    kern::GemmOut g;
    g.out = p.get(); g.ldo = 3 * D; g.mode = kern::OutMode::StoreBF16;
    linear_rows(lq, qa, 0, M, g);
    kern::QKVArgs a;
    a.qkv = p.as<bf16_t>(); a.ld = 3 * D; a.M = M; a.Hq = a.Hk = H; a.D = 64; a.cs = it.in(sCs); a.rope_half = true;
    a.q = q.as<bf16_t>(); a.ldq = ldq; a.k = k.as<bf16_t>(); a.ldk = ldq; a.v = v.as<bf16_t>(); a.ldv = D;
    kern::qkv_norm_rope(a, st_main());
    kern::transpose_bf16(v.as<bf16_t>(), M, D, D, vt, capv, st_main());
  }
  RingTiles().attend(at, 0);
  quant_act(qa, o.get(), old, M, D, kern::Pro::BF16, nullptr, 0.f, lo, act, false, ol);
  kern::GemmOut g;
  g.out = it.at(sX); g.ldo = ld; g.mode = kern::OutMode::AddF32;
  linear(lo, qa, g);
}

// ---------------- steps of decoders with norms behind their parts ----------------
enum { zX, zAdd, zW, zB, zY, zRows, zH, zEps };
void check_ln_full(const It& it, const Spans& s) {
  const int64_t M = it.whole(zRows, 1, kRows), H = it.whole(zH, 8, 2048);
  if (H % 8) bad(it, "rows of a width no kernel has");
  s.reads(zX, M * H); s.reads(zAdd, H); s.reads(zW, H); s.reads(zB, H);
  if (it.has(zAdd)) s.writes(zX, M * H);
  s.writes(zY, M * H);
}
void ln_full(const It& it, void*, hipStream_t) {
  kern::LnRows n;
  n.x = it.out(zX); n.ldx = it.whole(zH); n.add = it.in(zAdd); n.w = it.in(zW); n.b = it.in(zB); n.eps = (float)it.num(zEps); n.M = (int)it.whole(zRows); n.H = (int)it.whole(zH); n.y = it.at(zY); n.ldy = n.H; n.y32 = true;
  if (!rt::seg_ln_rows(n)) kern::ln_rows(n, st_main());
}

// [q | k | v] of rows without a norm or a turn into the pages of keep_rows: fp32 with the bias it still lacks, or 16-bit rows of [k | v] alone (heads 0)
enum { vX, vXf, vBias, vSlot, vPos, vTab, vK, vV, vQ, vRows, vHeads, vKvh, vD, vPages, vSlots, vMaxp };
void check_still(const It& it, const Spans& s) {
  const int64_t M = it.whole(vRows, 1, kRows), h = it.whole(vHeads, 0, 4096), kvh = it.whole(vKvh, 1, 4096), d = it.whole(vD, 16, 4096), pages = it.whole(vPages, 1, 1 << 24), slots = it.whole(vSlots, 1, 1 << 16),
                maxp = it.whole(vMaxp, 1, 1 << 20), ld = (h + 2 * kvh) * d;
  if (!kern::llm_dim_ok((int)d) || h % kvh) bad(it, "heads no kernel has");
  if (it.has(vX) == it.has(vXf) || it.has(vXf) != it.has(vBias) || (h > 0) != it.has(vQ)) bad(it, "either x, or xf with its bias; q where there are heads of it");
  s.reads(vX, M * ld / 2); s.reads(vXf, M * ld); s.reads(vBias, ld); s.reads(vSlot, M); s.reads(vPos, M); s.reads(vTab, slots * maxp);
  const int32_t *slot = it.v[vSlot].host, *pos = it.v[vPos].host, *tab = it.v[vTab].host;
  for (int64_t m = 0; m < M; m++) {
    if (slot[m] < 0 || slot[m] >= slots || pos[m] < 0 || pos[m] >= maxp * P) bad(it, "a row of no sequence, or behind its end");
    if (const int g = tab[slot[m] * maxp + pos[m] / P]; g < 0 || g >= pages) bad(it, "page " + std::to_string(g) + " of " + std::to_string(pages));
  }
  const int64_t pool = pages * kvh * P * d / 2;
  for (int f : {vK, vV}) s.reads(f, pool), s.writes(f, pool);
  s.writes(vQ, M * h * d / 2);
}
void still(const It& it, void*, hipStream_t) {
  kern::QkvD c;
  c.x = half(it, vX); c.xf = it.in(vXf); c.bias = it.in(vBias); c.M = (int)it.whole(vRows); c.heads = (int)it.whole(vHeads); c.kv_heads = (int)it.whole(vKvh); c.D = (int)it.whole(vD);
  c.ld = (int64_t)(c.heads + 2 * c.kv_heads) * c.D; c.slot = (const int*)it.at(vSlot); c.pos = (const int*)it.at(vPos); c.q_out = half(it, vQ); c.ldq = (int64_t)c.heads * c.D;
  c.kv.k = half(it, vK); c.kv.v = half(it, vV); c.kv.ptab = (const int*)it.at(vTab); c.kv.maxp = (int)it.whole(vMaxp); c.kv.kv_heads = c.kv_heads;
  if (!c.heads || !rt::seg_qkv_cache_d(c)) kern::qkv_cache_d(c, st_main());
}

}  // namespace

void song_ops(Table& t) {
  constexpr int I = KORAT_IN, O = KORAT_OUT, W = KORAT_WEIGHT, T = KORAT_TABLE, N = KORAT_INT, F = KORAT_FLOAT;
  t.ops.push_back({"guide_rows", 1, {buf("x", I), buf("y", O), num("n", N), num("v", N), num("ld", N), num("ways", N, 1), num("a", N, 0), num("b", N), num("style", F, 1), num("words", F, 1)},
                   "logits of several prompts into one, y [n][ld] of x [n ways][ld] (c: all of the prompt; s: without its words; u: neither): ways 1: c, 2: u + style (c - u), rows c u; 3: u + style (s - u) + words (c - s), "
                   "rows c s u; columns outside [a, b) become -inf", check_guide, guide});
  t.ops.push_back({"hand_keys", 1, {buf("k", I), buf("v", I), buf("table", T), buf("y", O), num("slot", N, 0), num("n", N), num("rows", N), num("heads", N), num("kv_heads", N), num("pages", N), num("slots", N), num("most", N), num("int8", N, 0)},
                   "the keys and values of a sequence's first n rows, out of the pages of keep_rows (heads of 128), for `rows` rows that stand behind them: attend_behind. y: kv_heads x whole 64 of n x 128 values", check_hand, hand});
  t.ops.push_back({"attend_behind", 1, {buf("x", O), buf("norm", I), buf("qkv", W), buf("out", W), buf("q_norm", I), buf("k_norm", I), buf("cs", I), buf("before", I), num("rows", N), num("n", N), num("heads", N), num("kv_heads", N), num("eps", F, 1e-6), num("int8", N, 0)},
                   "x [rows] += the attention of its RMSNorm to all of the rows and to the n keys in front of them (hand_keys); heads of 128, cs [rows][64] (cos, sin); int8: q and k in 8 bits", check_behind, behind});
  t.ops.push_back({"swiglu_onto", 1, {buf("x", O), buf("norm", I), buf("up", W), buf("down", W), num("rows", N), num("eps", F, 1e-6)}, "x += down (silu(gate n) up n), n the RMSNorm of x: mlp for matrices laid out for whole tiles", check_swiglu, swiglu});
  t.ops.push_back({"add_row", 1, {buf("x", O), buf("v", I), num("rows", N), num("h", N)}, "a row onto every row", check_add_row, add_row});
  t.ops.push_back({"half_rows", 1, {buf("x", I), buf("y", O), num("n", N)}, "fp32 as bf16", check_half, to_half});
  t.ops.push_back({"take_half_rows", 1, {buf("x", I), buf("idx", I), buf("y", O), num("n", N), num("tall", N), num("h", N)}, "y[i] = row idx[i] of a table x [tall][h] of 16-bit values", check_take, take});
  t.ops.push_back({"argmax_rows", 1, {buf("x", I), buf("y", O), num("rows", N), num("ld", N, 0), num("v", N)}, "where the first largest of a row's v values stands", check_argmax, argmax});
  t.ops.push_back({"project_rows", 1, {buf("x", I), buf("w", W), buf("y", O), num("rows", N), num("ldx", N, 0), num("ldy", N, 0), num("full", N, 0), num("to", N, 0)},
                   "y = x w + bias of many rows, x bf16 or (full) fp32; to 0: bf16, 1: fp32, 2: onto fp32", check_project, project});
  t.ops.push_back({"layer_norm_rows", 1, {buf("x", I), buf("w", I), buf("b", I), buf("y", O), num("rows", N), num("ld", N, 0), num("h", N), num("eps", F, 1e-5)}, "y bf16 = the LayerNorm of fp32 rows", check_ln, ln});
  t.ops.push_back({"feed_forward", 1, {buf("x", O), buf("w", I, true), buf("b", I, true), buf("normed", I, true), buf("up", W), buf("down", W), buf("times", I, true), num("rows", N), num("ld", N, 0), num("eps", F, 1e-5), num("fn", N, 2)},
                   "x += times (down fn(up n)), n the LayerNorm of x, or what norm_twice made; fn as act_rows'", check_ffn, ffn});
  t.ops.push_back({"norm_twice", 1, {buf("x", O), buf("w1", I), buf("b1", I), buf("w2", I, true), buf("b2", I, true), buf("y", O, true), buf("next", W, true), num("rows", N), num("ld", N, 0), num("h", N), num("eps", F, 1e-5)},
                   "x = LN1(x); y = LN2(x) as the feed_forward whose first matrix is `next` reads it: whole 64 of the rows x (h + 64) values of 16 bits", check_twice, twice});
  t.ops.push_back({"conformer_mid", 1, {buf("x", O), buf("w", I), buf("b", I), buf("glu", W), buf("taps", I), buf("mid_w", I), buf("mid_b", I), buf("point", W), num("rows", N), num("ld", N, 0), num("eps", F, 1e-5)},
                   "x += point(gelu(LN(taps * (u sigmoid(v))))), [u | v] = glu(LN(x)): taps [31][1024], every channel its own", check_mid, mid});
  t.ops.push_back({"attend_self", 1, {buf("x", O), buf("w", I), buf("b", I), buf("qkv", W), buf("out", W), buf("cs", I, true), buf("lo", T, true), buf("hi", T, true), buf("v", O, true), num("rows", N), num("ld", N, 0), num("heads", N), num("eps", F, 1e-5)},
                   "x += the attention of its LayerNorm to all rows, or to [lo, hi) of them; heads of 64, cs [rows][32] (cos, sin): the halves of a head turned; v: memory for the values, h x whole 64 rows of 16 bits, which all blocks of a pass may share", check_self, self});
  t.ops.push_back({"ln_full", 1, {buf("x", O), buf("add", I, true), buf("w", I), buf("b", I, true), buf("y", O), num("rows", N), num("h", N), num("eps", F, 1e-5)}, "x += add; y fp32 = the LayerNorm of x", check_ln_full, ln_full});
  t.ops.push_back({"keep_still", 1, {buf("x", I, true), buf("xf", I, true), buf("bias", I, true), buf("slot", T), buf("pos", T), buf("table", T), buf("k", O), buf("v", O), buf("q", O, true), num("rows", N), num("heads", N, 0), num("kv_heads", N),
                    num("d", N), num("pages", N), num("slots", N), num("most", N)}, "keep_rows without norms and turns: x [rows][q | k | v] bf16, or bf16(xf + bias); heads 0: [k | v] alone", check_still, still});
}

}  // namespace korat::plan
