#include "models/ace_flash_tower.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "arch/ace_flash.h"
#include "arch/llm_win.h"
#include "device/path.h"
#include "llm/rows.h"
#include "runtime/ops.h"
#include "runtime/sched/attn_win.h"
#include "runtime/sched/recur.h"

namespace korat {

namespace {
constexpr int HQ = 8, HK = 2, HD = 256, kTurn = 32;  // attention: heads of queries, of keys, their width, the pairs of a head that turn
constexpr int DQ = HQ * HD, DK = HK * HD, W = 2 * DQ + 2 * DK;
constexpr int NH = 16, KD = NH * 128, C = 3 * KD;     // Gated DeltaNet: heads (of keys and of values), channels of q, k, v together
constexpr double kTheta = 1e7;
constexpr int kRefined = 6;                           // the DiT's last layers, which read the refiner

// Where dim d of a head's q and k lies: the model turns the pairs (d, d + 32) for d < 32, the kernels the pairs (d, d + 128) - the same head with its dims in another order
int perm(int d) { return d < kTurn ? d : d < 2 * kTurn ? HD / 2 + d - kTurn : d < HD / 2 + kTurn ? d - kTurn : d; }
void fit(DBuf& b, size_t n) { if (b.size() < n) b = DBuf(n); }
}  // namespace

std::vector<Linear*> FlashTower::linears(Block& B) const {
  if (B.scan) return {&B.qkvz, &B.o, &B.gate_up, &B.down};
  return {&B.qkvg, &B.o, &B.gate_up, &B.down};
}

void FlashTower::load(const std::shared_ptr<SafeTensors>& stp, const std::string& names, bool both_ways, const WConv& conv, size_t reserve, bool keep_ram, int rows) {
  unload();
  const SafeTensors& st = *stp;
  both_ = both_ways;
  auto pre = [&](int l) { return names + strf("layers.%d.", l); };
  int L = 0;
  while (st.has(pre(L) + "input_layernorm.weight")) L++;
  if (!L) FAIL("%s: no layers %s0", st.path().c_str(), names.c_str());
  D_ = (int)st.info(pre(0) + "input_layernorm.weight").numel();
  F_ = linear_nk(st, pre(0) + "mlp.gate_proj").first;
  if (D_ % 256 || F_ % 64) FAIL("%s: layers of %d and %d", what_, D_, F_);
  auto map = std::make_shared<std::vector<int>>();  // of [q_proj | k_proj | v_proj]; q_proj: a head's 256 of q, then of its gate
  for (int h = 0; h < HQ; h++) {
    for (int d = 0; d < HD; d++) map->push_back(h * HD + perm(d));
    for (int d = 0; d < HD; d++) map->push_back(DQ + 2 * DK + h * HD + d);
  }
  for (int h = 0; h < HK; h++) for (int d = 0; d < HD; d++) map->push_back(DQ + h * HD + perm(d));
  for (int i = 0; i < DK; i++) map->push_back(DQ + DK + i);
  RowPlace dit, glu, qkvg;
  dit.use = glu.use = qkvg.use = sched::WeightUse::Dit;
  dit.dense = glu.dense = qkvg.dense = true;  // (a GGUF file's blocks become what the precision says)
  glu.kind = RowPlace::Swiglu;
  qkvg.map = map;
  qkvg_ = map;
  blocks_.resize(L);
  std::vector<std::vector<LinearSpec>> specs;
  std::vector<std::vector<Linear*>> lins;
  n_scan_ = 0;
  for (int l = 0; l < L; l++) {
    const std::string s = pre(l) + "linear_attn.", a = pre(l) + "self_attn.", f = pre(l) + "mlp.";
    Block& B = blocks_[l];
    B.scan = st.has(s + "A_log") || st.has(s + "decay");
    n_scan_ += B.scan;
    if (B.scan) specs.push_back({{{s + "in_proj_qkv", s + "in_proj_z"}, false, dit}, {{s + "out_proj"}, false, dit}});
    else specs.push_back({{{a + "q_proj", a + "k_proj", a + "v_proj"}, false, qkvg}, {{a + "o_proj"}, false, dit}});
    specs.back().push_back({{f + "gate_proj", f + "up_proj"}, false, glu});
    specs.back().push_back({{f + "down_proj"}, false, dit});
    lins.push_back(linears(B));
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit room;
  room.free = device_free_mem();
  room.reserve = reserve;
  room.what = what_;
  const std::vector<size_t> bytes = block_bytes(st, names + "layers.", L, conv);
  const BlockPlan placed = plan_blocks(st, {specs}, conv, {bytes}, {1.0}, room, rows);
  stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, specs, lins, placed.pack[0]), placed.streamed[0], keep_ram);
  const bool hot = st.meta("general.architecture") == "ace-music-flash-dit";  // HOT-Step's file (core/gguf.cpp): norms with their 1, -e^A_log, the convolution [taps][channels]
  const float one = hot ? 0.f : 1.f;
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int l = 0; l < L; l++) {
      stack_.load(l);
      Block& B = blocks_[l];
      const std::string s = pre(l) + "linear_attn.", a = pre(l) + "self_attn.";
      B.n1 = load_vec_f32(st, pre(l) + "input_layernorm.weight", 0, one);
      B.n2 = load_vec_f32(st, pre(l) + "post_attention_layernorm.weight", 0, one);
      if (B.scan) {
        B.ab = load_linear_placed(st, {s + "in_proj_a", s + "in_proj_b"}, WConv{WT::BF16}, false, dit);
        if (hot) {
          const std::vector<float> w = st.to_f32(s + "conv1d.taps");
          std::vector<float> c(w.size()), a = st.to_f32(s + "decay");
          for (size_t i = 0, n = w.size() / 4; i < n; i++) for (size_t k = 0; k < 4; k++) c[i * 4 + k] = w[k * n + i];
          for (float& v : a) v = std::log(-v);
          B.conv = upload(c, false);
          B.A_log = upload(a, false);
        } else {
          B.conv = load_vec_f32(st, s + "conv1d.weight");
          B.A_log = load_vec_f32(st, s + "A_log");
        }
        B.dt = load_vec_f32(st, s + "dt_bias");
        B.gnorm = load_vec_f32(st, s + "norm.weight");
        if (B.ab.N != 2 * NH || B.conv.size() != (size_t)C * 16 || B.gnorm.size() != 512) FAIL("%s: layer %d is no Gated DeltaNet of 16 heads", what_, l);
      } else {
        for (auto [from, to] : {std::pair{"q_norm.weight", &B.qn}, std::pair{"k_norm.weight", &B.kn}}) {
          const std::vector<float> n = st.to_f32(a + from);
          if (n.size() != HD) FAIL("%s: heads of %zu", what_, n.size());
          std::vector<float> p(HD);
          for (int d = 0; d < HD; d++) p[perm(d)] = one + n[d];
          *to = upload(p, false);
        }
      }
      if (both_ && st.has(pre(l) + "refiner_scale")) {
        std::vector<float> k = st.to_f32(pre(l) + "refiner_key"), v = st.to_f32(pre(l) + "refiner_value"), t(k);
        if (k.size() != (size_t)kern::kRefineKeys * 2048 || v.size() != k.size()) FAIL("%s: layer %d: refiner rows of %zu values", what_, l, k.size() / 16);
        if (!B.scan) for (size_t i = 0; i < k.size(); i++) t[i / HD * HD + perm((int)(i % HD))] = k[i];
        B.rkey = upload(t, false);
        B.rval = upload(v, false);
        B.rscale = st.to_f32(pre(l) + "refiner_scale").at(0);
      } else if (both_ && l >= L - kRefined) {
        FAIL("%s: the weights have no refiner (layer %d): an older file, whose sound is wrong; download them again", st.path().c_str(), l);
      }
    }
  }
  batch.wait();
  sync();
  device_trim();
  stack_.finish();
  bytes_ = stack_.slot_bytes();
  for (auto& B : blocks_) {
    if (B.scan ? B.qkvz.N != C + KD || B.o.K != KD : B.qkvg.N != W || B.o.K != DQ) FAIL("%s: unexpected heads", what_);
    for (Linear* l : linears(B)) bytes_ += l->bytes();
  }
}

void FlashTower::adapt(const std::vector<LoraSpec>& loras) {
  if (loras.empty()) return;
  std::vector<LoraSpec> l;
  for (const LoraSpec& s : active_loras(loras)) l.push_back(with_config(s));
  LoraHooks on;
  on.module = [](std::string m) {
    for (const char* p : {"model.", "transformer."}) if (m.rfind(p, 0) == 0) m = m.substr(strlen(p));
    return m;
  };
  on.place = [&](const std::string& m, LoraPlace& p) {
    int n = -1, at = 0;
    if (sscanf(m.c_str(), "layers.%d.%n", &n, &at) < 1 || !at || n < 0 || n >= layers()) return false;
    Block& B = blocks_[n];
    const std::string r = m.substr(at);
    p.stack = &stack_;
    p.unit = n;
    const auto put = [&](Linear& x, int part, int row0, int rows, bool glu = false) { p.lin = &x; p.part = part; p.row0 = row0; p.rows = rows; p.glu = glu; return true; };
    if (r == "mlp.gate_proj") return put(B.gate_up, 2, 0, F_, true);
    if (r == "mlp.up_proj") return put(B.gate_up, 2, F_, F_, true);
    if (r == "mlp.down_proj") return put(B.down, 3, 0, D_);
    if (B.scan) {
      if (r == "linear_attn.in_proj_qkv") return put(B.qkvz, 0, 0, C);
      if (r == "linear_attn.in_proj_z") return put(B.qkvz, 0, C, KD);
      if (r == "linear_attn.out_proj") return put(B.o, 1, 0, D_);
      p.stack = nullptr;
      if (r == "linear_attn.in_proj_a") return put(B.ab, 0, 0, NH);
      if (r == "linear_attn.in_proj_b") return put(B.ab, 0, NH, NH);
      return false;
    }
    if (r == "self_attn.o_proj") return put(B.o, 1, 0, D_);
    p.map = qkvg_.get();
    if (r == "self_attn.q_proj") return put(B.qkvg, 0, 0, 2 * DQ);
    if (r == "self_attn.k_proj") return put(B.qkvg, 0, 2 * DQ, DK);
    if (r == "self_attn.v_proj") return put(B.qkvg, 0, 2 * DQ + DK, DK);
    return false;
  };
  apply_loras(l, false, on);
}

void FlashTower::unload() {
  stack_.clear();
  blocks_.clear();
  w_ = Work();
  bytes_ = 0;
}

std::string FlashTower::mode_desc() const {
  if (blocks_.empty()) return "";
  const Linear& g = blocks_[0].down;
  return strf("W %s%s / A %s, %d of %d layers streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", kern::dt_name(act_for(g.wt, act_)), stack_.n_streamed(), layers());
}

size_t FlashTower::work_bytes(int D, int F, int rows) {
  const size_t M = (size_t)(rows + 63) / 64 * 64;
  return M * (8 * D + 2 * (C + KD) + 2 * KD + 2 * F + 4 * (2 * KD) + 4 * D) + kern::delta_pre_bytes(M, NH) + kern::delta_ring_bytes(NH) + ((size_t)18 << 20) + ((size_t)64 << 20);
}

void FlashTower::dump(int l, const float* x, int M, bool back) const {
  static const char* dir = getenv("KORAT_DUMP_DIR");
  if (!dir) return;
  std::vector<float> h = download<float>(x, (size_t)M * D_);
  FILE* f = fopen(strf("%s/%s%d.f32", dir, both_ ? "dit" : "text", l).c_str(), "wb");
  if (!f) FAIL("cannot write to %s", dir);
  for (int m = 0; m < M; m++) fwrite(&h[(size_t)(back ? M - 1 - m : m) * D_], 4, D_, f);
  fclose(f);
}

// what the rows' numbers decide
void FlashTower::places(int M) {
  if (w_.at == M) return;
  const int np = (M + kern::KV_PAGE - 1) / kern::KV_PAGE;
  std::vector<int> pos(M), pages(np), back(M);
  std::vector<float> cs((size_t)M * kTurn * 2);
  for (int i = 0; i < np; i++) pages[i] = i;
  for (int m = 0; m < M; m++) {
    pos[m] = m;
    back[m] = M - 1 - m;
    for (int i = 0; i < kTurn; i++) {
      const float a = (float)m * (1.f / (float)std::pow(kTheta, (double)((float)(2 * i) / (float)(2 * kTurn))));  // (fp32 angles, as the official code's)
      cs[((size_t)m * kTurn + i) * 2] = (float)std::cos((double)a);
      cs[((size_t)m * kTurn + i) * 2 + 1] = (float)std::sin((double)a);
    }
  }
  w_.pos = upload(pos);
  w_.pages = upload(pages);
  w_.back = upload(back);
  w_.slot = upload(std::vector<int>(M, 0));
  w_.cs = upload(cs);
  if (both_) {
    std::vector<int> hi(kern::attn_hi_size(M), M - 1);
    kern::attn_hi_fill(hi.data(), 0, M);
    w_.hi = upload(hi);
  }
  w_.at = M;
}

void FlashTower::mix_scan(const Block& B, int l, float* x, int M, bool back, int audio) {
  hipStream_t st = st_main();
  quant_act(w_.qa, x, D_, M, D_, kern::Pro::RMSNormW, B.n1.as<float>(), eps_, B.qkvz, act_, true);
  kern::DeltaArgs d;
  d.ldm = d.ldz = C + KD; d.ldab = 2 * NH; d.M = M; d.nk = d.nv = NH; d.dk = d.dv = 128; d.chunked = true; d.eps = eps_;
  const kern::Layout ol = kern::delta_fused(d) ? act_in_layout(B.o, act_, WT::BF16, false, nullptr, M) : kern::Layout::Rows;
  fit(w_.rows, (size_t)M * (C + KD) * 2);
  fit(w_.ab, (size_t)M * 2 * NH * 2);
  fit(w_.o, act_in_bytes(M, KD));
  kern::GemmOut go;
  go.out = w_.rows.get(); go.ldo = C + KD; go.mode = kern::OutMode::StoreBF16;
  linear(B.qkvz, w_.qa, go);
  if (w_.qa.ldb < 0) {  // (the projection's own rows, in fragments: QAct::ldb)
    QAct v;
    v.x = w_.qa.xbp; v.ld = -w_.qa.ldb; v.xl = kern::Layout::Frag; v.xt = WT::BF16; v.M = M; v.K = D_;
    kern::GemmOut g2;
    g2.out = w_.ab.get(); g2.ldo = 2 * NH; g2.mode = kern::OutMode::StoreBF16;
    linear(B.ab, v, g2);
  } else llm::lin_bf16(B.ab, w_.qa.xbp, w_.qa.ldb, M, w_.ab.get(), 2 * NH, kern::OutMode::StoreBF16);
  sched::recur_plan(d);
  if (d.free) fit(w_.ring, kern::delta_met_bytes(NH));
  const size_t nr = (size_t)kern::delta_rows(M);
  if (!d.free) {
    fit(w_.dq, nr * KD * 4);
    fit(w_.dk, nr * KD * 4);
    fit(w_.pre, kern::delta_pre_bytes((int64_t)nr, NH));
    fit(w_.ring, kern::delta_ring_bytes(NH));
  }
  const bool fused = d.free || kern::delta_fused(d);
  DBuf dv(fused ? 0 : nr * KD * 4), dqk(fused ? 0 : (size_t)M * NH * 4), dg(fused ? 0 : (size_t)M * NH * 8), dor(fused ? 0 : nr * KD * 4);
  int s = 0;
  for (int i = 0; i < l; i++) s += blocks_[i].scan;
  const size_t cb = (size_t)12 * C, rb = (size_t)NH * 128 * 128 * 4;
  uint8_t* const state = w_.state.as<uint8_t>() + s * (cb + rb);  // (zeros: run)
  d.mixed = w_.rows.as<bf16_t>(); d.z = d.mixed + C; d.ab = w_.ab.as<bf16_t>();
  d.conv_w = B.conv.as<float>(); d.conv_state = (float*)state; d.state = (float*)(state + cb);
  d.A_log = B.A_log.as<float>(); d.dt_bias = B.dt.as<float>(); d.norm_w = B.gnorm.as<float>();
  d.out = w_.o.as<bf16_t>(); d.ldo = KD; d.ol = ol;
  d.q = w_.dq.as<float>(); d.k = w_.dk.as<float>(); d.v = dv.as<float>(); d.qk = dqk.as<float>(); d.gates = dg.as<float>(); d.o = dor.as<float>();
  if (!device::on_hip(device::Family::Gdn)) d.pre = w_.pre.as<float>(), d.ring = w_.ring.as<float>();
  kern::delta_rule(d, st);
  quant_act(w_.qh, w_.o.get(), KD, M, KD, kern::Pro::BF16, nullptr, 0.f, B.o, act_, false, ol);
  go.out = x; go.ldo = D_; go.mode = kern::OutMode::AddF32;
  linear(B.o, w_.qh, go);
  if (B.rkey) {
    kern::RefinerRead r;
    const int r0 = back ? 0 : audio;   // (the audio rows come first in a scan from the end)
    r.x = x + (size_t)r0 * D_; r.ldx = D_; r.q = d.mixed + (size_t)r0 * (C + KD); r.ldq = C + KD; r.conv = B.conv.as<float>();
    r.key = B.rkey.as<float>(); r.value = B.rval.as<float>(); r.scale = B.rscale; r.ss = 1.f / std::sqrt(128.f); r.n = M - audio; r.H = KD; r.D = 128; r.before = r0;
    kern::refiner_read(r, st);
  }
}

void FlashTower::mix_attention(const Block& B, float* x, int M, int audio) {
  hipStream_t st = st_main();
  const int np = (M + kern::KV_PAGE - 1) / kern::KV_PAGE;
  quant_act(w_.qa, x, D_, M, D_, kern::Pro::RMSNormW, B.n1.as<float>(), eps_, B.qkvg, act_);
  fit(w_.rows, (size_t)M * W * 2);
  fit(w_.q, (size_t)M * DQ * 2);
  for (DBuf* b : {&w_.k, &w_.v})       // (the attention loads whole pages and gives what lies behind the last row a weight of 0: it has to be numbers)
    if (const size_t n = (size_t)np * kern::KV_PAGE * DK * 2; b->size() < n) *b = DBuf(n), b->zero();
  fit(w_.o, act_in_bytes(M, DQ));
  kern::GemmOut go;
  go.out = w_.rows.get(); go.ldo = W; go.mode = kern::OutMode::StoreBF16;
  linear(B.qkvg, w_.qa, go);
  kern::QkvW a;
  a.x = w_.rows.as<bf16_t>(); a.ld = W; a.M = M; a.heads = HQ; a.kv_heads = HK; a.D = a.rot = HD; a.pairs = kTurn; a.eps = eps_; a.cs = w_.cs.as<float>();
  a.qw = B.qn.as<float>(); a.kw = B.kn.as<float>(); a.slot = w_.slot.as<int>(); a.pos = w_.pos.as<int>(); a.q_out = w_.q.as<bf16_t>(); a.ldq = DQ;
  a.kv.k = w_.k.as<bf16_t>(); a.kv.v = w_.v.as<bf16_t>(); a.kv.ptab = w_.pages.as<int>(); a.kv.maxp = np; a.kv.kv_heads = HK;
  kern::qkv_cache_w(a, st);
  kern::AttnPreW p;
  p.q = w_.q.as<bf16_t>(); p.ldq = DQ; p.kv = a.kv; p.n = M; p.heads = HQ; p.D = HD; p.scale = 1.f / 16.f; p.out = w_.o.as<bf16_t>(); p.ldo = DQ;
  if (both_) p.hi = w_.hi.as<int>();
  sched::attn_pre_w_plan(p);
  kern::attn_prefill_w(p, st);
  kern::sigmoid_gate(w_.o.as<bf16_t>(), DQ, w_.rows.as<bf16_t>() + DQ + 2 * DK, W, HD, M, HQ, HD, st);
  quant_act(w_.qh, w_.o.get(), DQ, M, DQ, kern::Pro::BF16, nullptr, 0.f, B.o, act_);
  go.out = x; go.ldo = D_; go.mode = kern::OutMode::AddF32;
  linear(B.o, w_.qh, go);
  if (B.rkey) {
    kern::RefinerRead r;
    r.x = x + (size_t)audio * D_; r.ldx = D_; r.q = w_.q.as<bf16_t>() + (size_t)audio * DQ; r.ldq = DQ;
    r.key = B.rkey.as<float>(); r.value = B.rval.as<float>(); r.scale = B.rscale; r.ss = 1.f / 16.f; r.n = M - audio; r.H = DQ; r.D = HD;
    kern::refiner_read(r, st);
  }
}

void FlashTower::feed_forward(const Block& B, float* x, int M) {
  constexpr int kChunk = 8192;         // (rows: the gated rows of a long song would take gigabytes)
  for (int r = 0; r < M; r += kChunk) {
    const int n = std::min(kChunk, M - r);
    float* const xr = x + (size_t)r * D_;
    quant_act(w_.qa, xr, D_, n, D_, kern::Pro::RMSNormW, B.n2.as<float>(), eps_, B.gate_up, act_);
    const kern::Layout hl = act_in_layout(B.down, act_, WT::BF16, false, &B.gate_up, n);
    fit(w_.h, act_in_bytes(n, F_));
    linear_swiglu(B.gate_up, w_.qa, w_.h.get(), F_, false, hl);
    quant_act(w_.qh, w_.h.get(), F_, n, F_, kern::Pro::BF16, nullptr, 0.f, B.down, act_, false, hl);
    kern::GemmOut go;
    go.out = xr; go.ldo = D_; go.mode = kern::OutMode::AddF32;
    linear(B.down, w_.qh, go);
  }
}

void FlashTower::run(DBuf& x, int M, int audio) {
  if (!loaded()) FAIL("%s: not loaded", what_);
  if (M < 1 || (both_ && (audio < 0 || audio >= M))) FAIL("%s: %d rows, the sound's from %d on", what_, M, audio);
  places(M);
  fit(w_.state, (size_t)n_scan_ * ((size_t)12 * C + (size_t)NH * 128 * 128 * 4));
  w_.state.zero();
  bool back = false;
  auto turn = [&] {
    fit(w_.turned, (size_t)M * D_ * 4);
    kern::gather_rows_d(x.get(), w_.turned.get(), w_.back.as<int>(), M, (int64_t)D_ * 4, st_main());
    std::swap(x, w_.turned);
    back = !back;
  };
  for (int l = 0; l < layers(); l++) {
    const Block& B = blocks_[l];
    stack_.acquire(l);
    if (back != (both_ && B.scan && l % 2)) turn();
    if (B.scan) mix_scan(B, l, x.as<float>(), M, back, audio);
    else mix_attention(B, x.as<float>(), M, audio);
    feed_forward(B, x.as<float>(), M);
    stack_.release(l);
    dump(l, x.as<float>(), M, back);
  }
  if (back) turn();
}

}  // namespace korat
