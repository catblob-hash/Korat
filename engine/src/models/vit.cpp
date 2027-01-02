#include "arch/llm_dims.h"
#include "models/vit.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "arch/gemm_qkv.h"
#include "arch/maps32.h"
#include "device/path.h"
#include "runtime/ops.h"

namespace korat {

static constexpr int kPack = 128;      // (the QKV launch's heads: Vit::attention)
static constexpr int kProjRows = 8192;  // the most rows of a projection [q | k | v] at a time, where they lie in memory between two launches

int Vit::count(const SafeTensors& st, const VitNames& n) {
  int L = 0;
  while (st.has(n.block + std::to_string(L) + "." + n.norm1 + ".weight")) L++;
  return L;
}

// ---------------- load ----------------
void Vit::load(std::shared_ptr<const SafeTensors> stp, const VitNames& nm, const VitShape& sh, const StagePrec& prec, size_t reserve,
               const char* what) {
  unload();
  const SafeTensors& st = *stp;
  auto pre = [&](int i) { return nm.block + std::to_string(i) + "."; };
  const int L = count(st, nm);
  if (!L) FAIL("%s: no transformer blocks under %s", st.path().c_str(), nm.block.c_str());
  D_ = linear_nk(st, pre(0) + nm.out).first;
  F_ = nm.up.empty() ? 0 : linear_nk(st, pre(0) + nm.down).second;
  H_ = sh.heads;
  swiglu_ = sh.swiglu;
  quick_ = sh.quick || sh.silu;
  enc_ring_ = sh.enc_ring;
  tanh_ = sh.tanh;
  rms_ = sh.rms;
  eps_ = sh.eps;
  qk_eps_ = sh.qk_eps;
  prec_ = prec;
  if (H_ <= 0 || D_ % H_ || (D_ / H_) % 8 || D_ / H_ > 128) FAIL("%s: %d heads for a width of %d", what, H_, D_);
  if (nm.qkv.empty() || nm.qkv.size() == 2) FAIL("%s: q / k / v in %zu parts", what, nm.qkv.size());
  const WConv conv = prec.conv();
  // a feed-forward whose rows are no whole pieces of 64 (SigLIP's 4304): filled up with zeros on the way back, whose input has zeros there (room_h). The kernels that read weights
  // from fragments take no other rows, those of int4 not at all
  const bool fill = swiglu_ && F_ % 16;
  if (fill) F_ = (F_ + 127) / 128 * 128;  // (Qwen2.5-VL's 3420: the GLU takes 16 rows of a kind at a time)
  FK_ = F_ % 64 ? (F_ + 255) / 256 * 256 : F_;
  RowPlace qkv, down, up;
  qkv.use = sched::WeightUse::DitQkv;
  qkv.pad = up.pad = D_ % 2048 == 0;  // (RowPlace::pad: rows of a multiple of 4 KiB)
  down.pad = F_ % 2048 == 0;
  if (fill) up.to_n = F_;
  if (FK_ != F_ || fill) down.to_k = FK_;
  if (swiglu_) up.kind = RowPlace::Swiglu;
  blocks_.resize(L);
  std::vector<std::vector<LinearSpec>> specs;
  std::vector<std::vector<Linear*>> lins;
  for (int i = 0; i < L; i++) {
    auto names = [&](const std::vector<std::string>& v) {
      std::vector<std::string> r;
      for (auto& s : v) r.push_back(pre(i) + s);
      return r;
    };
    RowPlace out;
    out.pad = qkv.pad;
    specs.push_back({{names(nm.qkv), true, qkv}, {names({nm.out}), true, out}});
    lins.push_back({&blocks_[i].qkv, &blocks_[i].out});
    if (F_) {
      specs.back().insert(specs.back().end(), {{names(nm.up), true, up}, {names({nm.down}), true, down}});
      lins.back().insert(lins.back().end(), {&blocks_[i].up, &blocks_[i].down});
    }
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve;
  if (reserve >= fit.free) fit.force = L;  // (all of it from RAM is what was asked for)
  fit.what = what;
  const std::vector<int> streamed = datapath::UnitStack::plan(block_bytes(st, nm.block, L, conv), fit);
  stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)), streamed, true);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L; i++) {
      const std::string b = pre(i);
      Block& B = blocks_[i];
      stack_.load(i);
      B.n1w = load_vec_f32(st, b + nm.norm1 + ".weight");
      if (F_) B.n2w = load_vec_f32(st, b + nm.norm2 + ".weight");
      if (!rms_) {
        B.n1b = load_vec_f32(st, b + nm.norm1 + ".bias");
        if (F_) B.n2b = load_vec_f32(st, b + nm.norm2 + ".bias");
      }
      if (!nm.scale1.empty()) {
        B.s1 = load_vec_f32(st, b + nm.scale1);
        B.s2 = load_vec_f32(st, b + nm.scale2);
      }
      if (!nm.qnorm.empty() && st.has(b + nm.qnorm + ".weight")) {
        B.qw = load_vec_f32(st, b + nm.qnorm + ".weight");
        B.kw = load_vec_f32(st, b + nm.knorm + ".weight");
        if (B.qw.size() != (size_t)head_dim() * 4) FAIL("%s: a norm of %zu values for heads of %d", what, B.qw.size() / 4, head_dim());
      }
    }
  }
  batch.wait();
  sync();
  stack_.finish();
  for (auto& B : blocks_)
    if (B.qkv.N != 3 * D_ || B.qkv.K != D_ || B.out.K != D_ || (F_ && (B.up.N != F_ * (swiglu_ ? 2 : 1) || B.down.K != FK_ || B.down.N != D_)))
      FAIL("%s: %s has a block of another size", what, st.path().c_str());
  for (int i = 0; i < L && !sh.k_bias; i++) {
    std::vector<float> b;
    for (auto& q : nm.qkv) {
      const std::vector<float> a = st.has(pre(i) + q + ".bias") ? st.to_f32(pre(i) + q + ".bias") : std::vector<float>(D_ * (3 / nm.qkv.size()), 0.f);  // (transformers has none of k, timm none at all)
      b.insert(b.end(), a.begin(), a.end());
    }
    std::fill(b.begin() + D_, b.begin() + 2 * D_, 0.f);
    blocks_[i].qkv.bias = upload(b, false);
  }
  // c x sigmoid(c x) is SiLU(c x): c goes into the norm before `up` and its bias, 1 / c into a layer scale, c into the bias of `down` under it
  for (int i = 0; i < L && sh.quick; i++) {
    constexpr float c = 1.702f;
    Block& B = blocks_[i];
    if (swiglu_) FAIL("%s: a quick GELU beside a gate", what);
    for (DBuf* b : {&B.n2w, &B.n2b, &B.up.bias, &B.down.bias}) {
      std::vector<float> v = download<float>(b->get(), b->size() / 4);
      for (float& x : v) x *= c;
      *b = upload(v, false);
    }
    std::vector<float> s = B.s2 ? download<float>(B.s2.get(), D_) : std::vector<float>(D_, 1.f);
    for (float& x : s) x /= c;
    B.s2 = upload(s, false);
  }
  ones_ = upload(std::vector<float>(D_, 1.f), false);
}

void Vit::unload() {
  stack_.clear();
  blocks_.clear();
  ones_.reset();
  D_ = H_ = F_ = FK_ = 0;
}

void Vit::set_scales(int i, const std::vector<float>& s1, const std::vector<float>& s2) {
  if (i < 0 || i >= layers() || (int)s1.size() != D_ || (int)s2.size() != D_) FAIL("ViT: scales of %zu and %zu values for block %d", s1.size(), s2.size(), i);
  blocks_[i].s1 = upload(s1, false);
  blocks_[i].s2 = upload(s2, false);
}

size_t Vit::bytes() const {
  size_t n = stack_.slot_bytes();
  for (auto& B : blocks_) n += B.qkv.bytes() + B.out.bytes() + B.up.bytes() + B.down.bytes();
  return n;
}

std::string Vit::mode_desc() const {
  return blocks_.empty() ? "" : strf("%s, %d of %d blocks streamed", prec_desc(blocks_[0].out, prec_).c_str(), streamed_blocks(), layers());
}

// ---------------- what a size decides ----------------
VitSeq Vit::seq(int M, const std::vector<float>& rope, const std::vector<int>& lo, const std::vector<int>& hi) const {
  if (rope.empty()) return seq(M, Turn::Pairs, rope, lo, hi);
  if (rope.size() != (size_t)M * head_dim() * 2) FAIL("ViT: a RoPE table of %zu values for %d rows", rope.size(), M);
  std::vector<float> t;
  t.reserve(rope.size() / 2);
  for (size_t i = 0; i < rope.size(); i += 4) {
    if (rope[i] != rope[i + 2] || rope[i + 1] != rope[i + 3]) FAIL("ViT: a RoPE table with two angles a pair");
    t.insert(t.end(), {rope[i], rope[i + 1]});
  }
  return seq(M, Turn::Pairs, t, lo, hi);
}

VitSeq Vit::seq(int M, Turn turn, const std::vector<float>& rope, const std::vector<int>& lo, const std::vector<int>& hi) const {
  VitSeq s;
  s.M = M;
  s.turn = turn;
  const int HD = head_dim();
  if (!rope.empty()) {
    if (rope.size() != (size_t)M * HD || (turn == Turn::Axes && HD % 4)) FAIL("ViT: a RoPE table of %zu values for %d rows", rope.size(), M);
    s.rope = upload(rope, false);
    if (turn == Turn::Pairs && kPack % HD == 0 && D_ % kPack == 0 && std::any_of(blocks_.begin(), blocks_.end(), [](const Block& b) { return !b.qw; })) {
      std::vector<float> t;
      t.reserve((size_t)M * kPack);
      for (int m = 0; m < M; m++)
        for (int r = 0; r < kPack / HD; r++) t.insert(t.end(), rope.begin() + (size_t)m * HD, rope.begin() + (size_t)(m + 1) * HD);
      s.wide = upload(t, false);
    }
  }
  if (HD == 72 && rope.empty()) {
    std::vector<float> t((size_t)M * HD, 0.f);
    for (size_t i = 0; i < t.size(); i += 2) t[i] = 1.f;
    s.still = upload(t, false);
  }
  if (lo.size() != hi.size() || (!lo.empty() && (int)lo.size() != M)) FAIL("ViT: key ranges for %zu of %d rows", lo.size(), M);
  if (!lo.empty()) {
    s.lo = upload(lo, false);
    s.hi = upload(hi, false);
  }
  return s;
}

// ---------------- blocks ----------------
static void fit(DBuf& b, size_t n) {
  if (b.size() < n) b = DBuf(n);
}

void Vit::attention(const Block& B, float* x, const VitSeq& s, Work& w) {
  const int M = s.M, D = D_, H = H_, HD = head_dim();
  const int64_t xld = ldx(), ldq = this->ldq(), capv = (M + 63) / 64 * 64;  // (the attention reads whole tiles of 64 keys)
  const WT act = prec_.act(B.qkv.wt);
  quant_act_seg(w.qa, x, xld, M, D, 0, M, rms_ ? kern::Pro::RMSNormW : kern::Pro::LayerNormAB, B.n1w.as<float>(), B.n1b.as<float>(), eps_, B.qkv, act);
  // ---- q and k, normed and turned, and V transposed: one launch where its forms have it. Heads of 64 without a norm may be counted as half
  // as many of 128, whose form leaves a norm of q and k out (QKVEpi::ss) ----
  const bool normed = (bool)B.qw;
  bf16_t *k = w.k.as<bf16_t>(), *vt = w.vt.as<bf16_t>();
  kern::QKVEpi e;
  e.eps = qk_eps_;
  e.q = w.q.as<bf16_t>(); e.ldq = ldq; e.k = k; e.ldk = ldq; e.vt = vt; e.vt_ds = capv;
  static const int want = [] { const char* v = getenv("KORAT_QKV_FUSE"); return v ? atoi(v) : 1; }();  // 0: none, 2: heads of 128 first
  // ---- the attention's arguments, its output as the projection reads it ----
  kern::AttnArgs at{};
  at.q = w.q.as<bf16_t>(); at.q_ts = ldq; at.q_hs = HD;
  at.ka = k; at.va = vt; at.a_ts = ldq; at.a_hs = HD; at.lenA = M;
  at.kb = at.ka; at.vb = at.va; at.b_ts = ldq; at.b_hs = HD; at.lenB = 0;
  at.v_trans = true; at.a_vhs = at.b_vhs = (int64_t)HD * capv; at.a_vds = at.b_vds = capv;
  at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.kv_heads = H; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  if (s.lo) { at.kv_lo = s.lo.as<int>(); at.kv_hi = s.hi.as<int>(); }
  const bool enc_hip = enc_ring_ && device::on_hip(device::Family::Attn);
  const kern::Layout ol = enc_hip || (HD % 16 && HD != 72) ? kern::Layout::Rows : act_in_layout(B.out, act, WT::BF16, false, nullptr, M);
  const int64_t old = ol == kern::Layout::Rows ? act_ld(B.out, WT::BF16) : D;
  attn_out(at, w.o, old, HD, 0, ol);
  // heads of 128 leave the projection as the ring's tiles (`wide`)
  RingTiles tiles;
  const std::vector<RowRun> whole{{0, M, false}};
  bool done = false;
  auto wide = [&] {
    if (done || !want || normed || D % kPack || s.turn != Turn::Pairs || (s.rope && !s.wide)) return;
    // (the compiled kernels' tiles hold two heads of 128; formats the hand-written one does not read run on them)
    const bool narrow = w.qa.xt == B.qkv.wt && !kern::dt_fp4(B.qkv.wt), asm_form = !device::on_hip(device::Family::Gemm) && B.qkv.wl == kern::Layout::Frag &&
               w.qa.xl == kern::Layout::Frag && (narrow || kern::gemm_qkv_mixed(w.qa.xt, B.qkv.wt));
    if ((D / kPack % 2 && !asm_form) || !qkv_gemm_fuses(B.qkv, w.qa, M, {})) return;
    kern::QKVEpi p = e;
    p.H = D / kPack; p.rope_il = 1; p.cs = s.wide.as<float>(); p.ss = w.ss.as<float>(); p.qw = p.kw = ones_.as<float>();
    p.vt_hs = (int64_t)kPack * capv;
    if (HD == kPack) {
      tiles.plan(at, whole, true);
      tiles.route(p, whole);
    }
    linear_qkv(B.qkv, w.qa, p);
    done = true;
  };
  auto heads64 = [&] {
    if (done || !want || HD != 64) return;
    kern::QKVEpi p = e;
    p.hd = 64; p.H = H; p.cs = s.rope.as<float>(); p.vt_hs = (int64_t)HD * capv;
    p.rope_il = s.turn == Turn::Pairs;
    p.qw = B.qw.as<float>(); p.kw = B.kw.as<float>();
    done = linear_qkv_asm(B.qkv, w.qa, p);
    // (an RMSNorm in halves or neighbouring pairs is the base build's, whose baseline is the DiTs' compiled launch: it sums a head's squares in the same order, the steps below do not)
    if (!done && normed && qkv_gemm_fuses(B.qkv, w.qa, M, {})) {
      linear_qkv(B.qkv, w.qa, p);
      done = true;
    }
  };
  if (HD == 72 && !normed && (s.turn == Turn::Halves || !s.rope)) {
    project(B, &w.qa, M, s, w, k, vt, capv);
    done = true;
  }
  if (want == 2) wide();
  heads64();                           // (0.86-0.98 of the time of heads of 128)
  wide();
  if (!done) {  // (in pieces, as Vit::project: the rows of a large picture's projection are more than all else of a pass)
    const int R = std::min(M, kProjRows);
    fit(w.qkv, (size_t)R * 3 * D * 2);
    fit(w.v, (size_t)R * D * 2);
    for (int r = 0; r < M; r += R) {
      const int n = std::min(R, M - r);
      kern::GemmOut o;
      o.out = w.qkv.get(); o.ldo = 3 * D; o.mode = kern::OutMode::StoreBF16;
      linear_rows(B.qkv, w.qa, r, n, o);
      kern::QKVArgs a;
      a.qkv = w.qkv.as<bf16_t>(); a.ld = 3 * D; a.M = n; a.Hq = a.Hk = H; a.D = HD;
      a.cs = s.rope ? s.rope.as<float>() + (size_t)r * HD : nullptr;
      a.rope_half = !s.rope || s.turn == Turn::Halves;
      if (normed) { a.qw = B.qw.as<float>(); a.kw = B.kw.as<float>(); a.eps = e.eps; }
      a.q = e.q + (size_t)r * ldq; a.ldq = ldq; a.k = k + (size_t)r * ldq; a.ldk = ldq; a.v = w.v.as<bf16_t>(); a.ldv = D;
      kern::qkv_norm_rope(a, st_main());
      kern::transpose_bf16(w.v.as<bf16_t>(), n, D, D, vt + r, capv, st_main());
    }
  }
  if (const int plan = enc_ring_ && tiles.ring < 0 ? sched::enc_attn(at) : -1; plan >= 0) {  // (heads of 128: no copy of the keys to pay for)
    kern::attention_enc(at, plan, st_main());
  } else if (enc_hip && tiles.ring < 0) {  // (its baseline reads V in rows)
    fit(w.v, (size_t)M * ldq * 2);
    kern::transpose_bf16(at.va, D, M, capv, w.v.as<bf16_t>(), ldq, st_main());
    kern::AttnArgs r = at;
    r.v_trans = false;
    r.va = r.vb = w.v.as<bf16_t>();
    r.a_vhs = r.b_vhs = r.a_vds = r.b_vds = 0;
    rt::attention(r, st_main());
  } else {
    tiles.attend(at, 0);
  }
  quant_act(w.qa, w.o.get(), old, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act, false, ol);
  kern::GemmOut o;
  o.out = x; o.ldo = xld;
  o.mode = B.s1 ? kern::OutMode::ResidGateF32 : kern::OutMode::AddF32;
  o.gate = B.s1.as<float>();
  linear(B.out, w.qa, o);
}

// ... for heads the QKV launch has no form for: the projection's rows, at most 8192 of them at a time ([rows, 3 D] of a whole clip is hundreds of megabytes)
void Vit::project(const Block& B, const QAct* qa, int M, const VitSeq& s, Work& w, bf16_t* k, bf16_t* vt, int64_t capv) {
  constexpr int kRows = kProjRows;
  const int D = D_, HD = head_dim();
  const int64_t ld = ldq();
  if (qa) fit(w.qkv, (size_t)std::min(M, kRows) * 3 * D * 2);
  for (int r = 0; r < M; r += kRows) {
    const int n = std::min(kRows, M - r);
    kern::GemmOut o;
    o.out = w.qkv.get(); o.ldo = 3 * D; o.mode = kern::OutMode::StoreBF16;
    if (qa) linear_rows(B.qkv, *qa, r, n, o);
    kern::TowerTurn t;
    t.x = w.qkv.as<bf16_t>() + (qa ? 0 : (size_t)r * 3 * D); t.ldx = 3 * D; t.M = n; t.heads = H_; t.d = HD; t.eps = eps_;
    t.cs = (s.rope ? s.rope : s.still).as<float>() + (size_t)r * HD;
    t.q = w.q.as<bf16_t>() + (size_t)r * ld; t.ldq = ld; t.k = k + (size_t)r * ld; t.ldk = ld; t.vt = vt + r; t.vds = capv;
    kern::tower_turn(t, st_main());
  }
}

// the most rows of a feed-forward pass: [rows, hidden] of a whole clip is hundreds of megabytes (as the Wan DiT's)
static int ff_rows(int M) {
  const int n = (M + 8191) / 8192;
  return std::min(M, ((M + n - 1) / n + 63) / 64 * 64);
}

// ... how they lie: weights in turned groups turn fragments of x where they are, which would mix values into the zeros that fill a row up; rows are turned into a copy
kern::Layout Vit::back_layout(const Block& B, WT act) const { return FK_ != F_ && B.down.group ? kern::Layout::Rows : act_in_layout(B.down, act, WT::BF16, false, &B.up); }

// the rows between the two linears of a feed-forward; the columns behind F_ that fill the second one's up are never written by the first
void Vit::room_h(Work& w, size_t bytes, kern::Layout l, int64_t ld) {
  const bool same = w.h.size() >= bytes && w.hl == l && w.hld == ld && w.hclean == w.h.get();
  fit(w.h, bytes);
  if (FK_ == F_ || same) return;
  w.h.zero();
  w.hl = l; w.hld = ld; w.hclean = w.h.get();
}

void Vit::feed_forward(const Block& B, float* x, int M, Work& w) {
  const int D = D_, C = ff_rows(M);
  const int64_t xld = ldx();
  const WT act = prec_.act(B.up.wt), actd = prec_.act(B.down.wt);
  const kern::Layout hl = back_layout(B, actd);
  const int64_t hld = hl == kern::Layout::Rows ? act_ld(B.down, WT::BF16) : FK_;
  room_h(w, act_in_bytes(C, hld), hl, hld);
  for (int c = 0; c < M; c += C) {
    const int n = std::min(C, M - c);
    float* xc = x + (size_t)c * xld;
    quant_act_seg(w.qa, xc, xld, n, D, 0, n, rms_ ? kern::Pro::RMSNormW : kern::Pro::LayerNormAB, B.n2w.as<float>(), B.n2b.as<float>(), eps_, B.up, act);
    if (swiglu_) {
      linear_glu(B.up, w.qa, w.h.get(), hld, false, kern::Glu::Silu, {}, hl);
    } else {
      kern::GemmOut g;
      g.out = w.h.get(); g.ldo = hld; g.mode = kern::OutMode::StoreBF16; g.ol = hl; g.act = quick_ ? kern::Act::Silu : tanh_ ? kern::Act::GeluTanh : kern::Act::GeluErf;
      linear(B.up, w.qa, g);
    }
    quant_act(w.qh, w.h.get(), hld, n, FK_, kern::Pro::BF16, nullptr, 0.f, B.down, actd, false, hl);
    kern::GemmOut o;
    o.out = xc; o.ldo = xld;
    o.mode = B.s2 ? kern::OutMode::ResidGateF32 : kern::OutMode::AddF32;
    o.gate = B.s2.as<float>();
    linear(B.down, w.qh, o);
  }
}

void Vit::run(float* x, const VitSeq& s, int i0, int i1, Work& w) {
  if (blocks_.empty()) FAIL("ViT not loaded");
  const int M = s.M, D = D_, mpad = (M + 63) / 64 * 64;
  if (M < 1 || i0 < 0 || i1 > layers()) FAIL("ViT: blocks %d .. %d of %d on %d rows", i0, i1, layers(), M);
  const int64_t ld = ldq();
  fit(w.q, (size_t)M * ld * 2);
  fit(w.ss, (size_t)M * (D / kPack + 1) * 2 * 4);
  fit(w.o, act_in_bytes(M, D + 64));
  if (F_) fit(w.h, act_in_bytes(ff_rows(M), FK_ + 64));
  fit(w.k, (size_t)M * ld * 2);
  if (w.vt.size() < (size_t)D * mpad * 2 || w.M != M) {  // (the attention reads whole tiles of 64 keys)
    fit(w.vt, (size_t)D * mpad * 2);
    w.vt.zero();
    w.M = M;
  }
  for (int i = i0; i < i1; i++) {
    stack_.acquire(i);
    attention(blocks_[i], x, s, w);
    if (F_) feed_forward(blocks_[i], x, M, w);
    stack_.release(i);
  }
}

// ---------------- around the blocks ----------------
void VitNorm::load(const SafeTensors& st, const std::string& p, float e) {
  w = load_vec_f32(st, p + ".weight");
  b = load_vec_f32(st, p + ".bias");
  eps = e;
}
void VitNorm::run(const float* x, int64_t ldx, int M, int D, bf16_t* y, int64_t ldy) const {
  kern::layernorm(x, false, ldx, M, D, w.as<float>(), b.as<float>(), eps, y, ldy, st_main());
}

void Norm32::load(const SafeTensors& st, const std::string& name, float e) {
  w = upload(st.to_f32(name + ".weight"), false);
  b = upload(st.to_f32(name + ".bias"), false);
  eps = e;
}
void Norm32::run(const float* x, int64_t ldx, int M, int D, float* y, int64_t ldy) const {
  kern::NormF32Args a;
  a.x = x; a.ldx = ldx; a.M = M; a.D = D; a.w = w.as<float>(); a.b = b.as<float>(); a.eps = eps; a.y = y; a.ldy = ldy;
  kern::layernorm_f32(a, st_main());
}

void VitPatch::load(const SafeTensors& st, const std::string& p) {
  const TInfo& i = st.info(p + ".weight");
  const size_t r = i.shape.size();
  if ((r != 4 && r != 5) || i.shape[1] != 3 || i.shape[r - 1] != i.shape[r - 2]) FAIL("%s: unexpected patch embedding", p.c_str());
  D = (int)i.shape[0];
  this->t = r == 5 ? (int)i.shape[2] : 1;
  this->p = (int)i.shape[r - 1];
  const std::vector<float> s = st.to_f32(p + ".weight");
  std::vector<float> d(s.size());
  const int n = this->t * this->p * this->p;
  for (int o = 0; o < D; o++)
    for (int c = 0; c < 3; c++)
      for (int q = 0; q < n; q++) d[((size_t)o * n + q) * 3 + c] = s[((size_t)o * 3 + c) * n + q];
  w = upload(d, false);
  b = st.has(p + ".bias") ? load_vec_f32(st, p + ".bias") : DBuf();
}

void VitPatch::run(const float* px, int T, int H, int W, float* out, int64_t ldo, bool add) const {
  if (T % t || H % p || W % p) FAIL("patch embedding: %d frames of %dx%d for patches of %d x %d x %d", T, W, H, t, p, p);
  const int M = T / t * (H / p) * (W / p), k = K();
  std::vector<float> r((size_t)M * k);
  float* o = r.data();
  for (int f = 0; f < T; f += t)
    for (int y = 0; y < H; y += p)
      for (int x = 0; x < W; x += p)
        for (int a = 0; a < t; a++)
          for (int i = 0; i < p; i++, o += p * 3) memcpy(o, px + (((size_t)(f + a) * H + y + i) * W + x) * 3, (size_t)p * 12);
  DBuf in = upload(r);
  kern::gemm_f32(in.as<float>(), k, w.as<float>(), k, b.as<float>(), out, ldo, M, D, k, add, st_main());
}

void VitGrid::load(const SafeTensors& st, const std::string& c, const std::string& p, const std::string& r) {
  cls = st.to_f32(c);
  D = (int)cls.size();
  pos = p.empty() ? std::vector<float>() : st.to_f32(p);
  regs = r.empty() ? std::vector<float>() : st.to_f32(r);
  const size_t N = D ? pos.size() / D : 0;
  n = p.empty() ? 0 : (int)lround(sqrt((double)N - 1));
  if (!D || regs.size() % D || (!p.empty() && (N < 2 || pos.size() != N * D || (size_t)n * n + 1 != N)))
    FAIL("%s: %zu positions of width %d are no square grid", p.c_str(), N, D);
  h_ = w_ = 0;
}
const DBuf& VitGrid::rows(int h, int w, int64_t ldx) {
  if (h_ == h && w_ == w && rows_) return rows_;
  const int S = special();
  if (n && (h != n || w != n)) FAIL("ViT: %d x %d patches, the positions are of %d x %d", w, h, n, n);
  std::vector<float> r((size_t)(S + h * w) * ldx, 0.f);
  for (int d = 0; d < D; d++) r[d] = cls[d] + (n ? pos[d] : 0.f);
  for (int i = 1; i < S; i++) memcpy(&r[(size_t)i * ldx], &regs[(size_t)(i - 1) * D], (size_t)D * 4);
  for (int i = 0; i < n * n; i++) memcpy(&r[(size_t)(S + i) * ldx], pos.data() + (size_t)(1 + i) * D, (size_t)D * 4);
  rows_ = upload(r, false);
  h_ = h; w_ = w;
  return rows_;
}

}  // namespace korat
