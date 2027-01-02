// The routed experts on NVIDIA cards (arch/moe_pass.h): all of a layer's in one call where VRAM holds them, else a batch as it lands, a routed row being a token with one expert. Their weights lie in an
// order that only those kernels read (moe_pack), so a model with it (pass_) goes no other way. Where VRAM has room for every expert they are arrays by layer, and there is no cache.
#include <immintrin.h>
#include <algorithm>
#include <cstring>

#include "llm/moe.h"
#include "arch/llm_kernels.h"
#include "core/common.h"
#include "core/parallel.h"
#include "llm/model.h"
#include "runtime/runtime.h"
#include "runtime/sched/moe.h"

namespace korat::llm {

using kern::DT;

bool Moe::pass_plan(DT wt) {
  pass_ = (!relu2_ || cap_ == 16.f) && kern::moe_pass_ok(wt, at_, gs_, H_, I_, k_, relu2_);
  if (!pass_) return false;
  pwt_ = wt;
  pk_ = kern::moe_pack_plan(wt, at_, gs_, H_, I_, relu2_);
  wl_ = kern::Layout::Rows;
  // (rows a quantiser writes on their way into that order: the larger matrix and its scales)
  if (kern::dt_quantized(wt)) g4_rows_ = DBuf(std::max(pass_rows(GU_, H_), pass_rows(H_, I_)) + (size_t)std::max(GU_, H_) * (gs_ ? std::max(H_, I_) / gs_ : 1) * 4, false);
  return true;
}
// what the module keeps for passes of so many rows, by the types a load would choose (load). 0: a module that keeps nothing (RDNA4's)
size_t Moe::pass_memory(const Config& c, const LoadOpts& o, int rows) {
  if (!c.moe() || c.moe_ffn <= 0) return 0;
  kern::MoePassA a;
  a.M = rows; a.k = c.topk; a.E = c.experts; a.H = c.ssm.latent ? c.ssm.latent : c.hidden; a.I = c.moe_ffn;
  a.capped = c.ssm.on && c.ssm.relu2;
  a.wt = o.experts.file && c.chonk.on ? DT::MXF4 : o.experts.conv(DT::BF16).to;
  if (c.frames.on && (o.experts.file || a.wt == DT::FP8) && !(o.experts.a && kern::dt_quantized(*o.experts.a))) a.wt = DT::FP8, a.gs = 128;  // (moe_fp8.cpp)
  if (o.experts.a && a.wt != DT::MXF4 && kern::dt_quantized(act_for(a.wt, *o.experts.a))) a.xt = act_for(a.wt, *o.experts.a);
  if (a.wt == DT::I4 && a.xt == DT::BF16) a.gs = 64;
  if (a.xt != DT::BF16 && (a.wt == DT::I8 || a.wt == DT::I4)) a.turn = a.I % 256 == 0 ? 256 : 64;
  // (experts that may stay in their file's blocks: which of the two it is shows the file)
  const int b8 = o.experts.a && kern::dt_bits(*o.experts.a) == 8;
  const size_t blocks = o.experts.file || (c.frames.on && b8) ? kern::moe_blocks_memory(rows, a.k, a.H, a.I, b8 ? 8 : 16) : 0;
  return std::max(kern::moe_pass_memory(a), blocks);
}
size_t Moe::pass_rows(int N, int K) const { return align_up((size_t)N * K * kern::dt_bits(pwt_) / 8, 256); }

// an expert as its source has it (bf16 rows of gate / up and of down; NemoChonk's codes and exponents, chonk_moe.cpp; Drama 3's codes and block scales, moe_fp8.cpp) -> its two matrices and their scales
void Moe::pass_parts(const uint8_t* src, uint8_t* const (&parts)[2], uint8_t* const (&scales)[2], hipStream_t st) const {
  for (int d = 0; d < 2; d++) {
    const int N = d ? H_ : GU_, K = d ? I_ : H_;
    uint8_t* const to = parts[d];
    float* const ts = (float*)scales[d];
    if (mx_) {
      const size_t half = (size_t)I_ * H_ / 2;
      const uint8_t* const c = src + d * (half + (size_t)I_ * H_ / 32);
      kern::moe_pack(c, nullptr, c + half, pwt_, at_, 0, N, K, d, to, nullptr, st);
      continue;
    }
    if (fp8_) {  // (gate's rows, up's: into sixteens among each other)
      const size_t part = (size_t)I_ * H_;
      const float* const b = (const float*)(src + 3 * part);
      const uint8_t* c = src + 2 * part;
      if (!d) {
        kern::gather_bf16((const bf16_t*)src, H_ / 2, bmap_.as<int>(), N, H_ / 2, g4_rows_.as<bf16_t>(), H_ / 2, st);
        c = g4_rows_.as<uint8_t>();
      }
      kern::moe_pack(c, d ? b + 2 * (I_ / 128) * (H_ / 128) : b, nullptr, pwt_, at_, gs_, N, K, d, to, ts, st);
      continue;
    }
    const bf16_t* const w = (const bf16_t*)src + (d ? (size_t)GU_ * H_ : 0);
    if (pwt_ == DT::BF16) {
      kern::moe_pack(w, nullptr, nullptr, pwt_, at_, 0, N, K, d, to, ts, st);
      continue;
    }
    uint8_t* const q = g4_rows_.as<uint8_t>();
    float* const s = (float*)(q + pass_rows(N, K));
    if (gs_) kern::quant_rows_g4(w, N, K, gs_, q, s, st, i4_search_);
    else kern::quant_weight_rows(w, N, K, d ? rot_dn_ : rot_gu_, pwt_, q, s, st);
    kern::moe_pack(q, s, nullptr, pwt_, at_, gs_, N, K, d, to, ts, st);
  }
}

void Moe::pass_expert(const bf16_t* src, uint8_t* b, hipStream_t st) const { pass_parts((const uint8_t*)src, {b, b + pk_.dn}, {b + pk_.sgu, b + pk_.sdn}, st); }

// Where VRAM holds all experts: loaded once, layer by layer, by the readers of a cache's source. false: not enough room, or a source that is not read so
bool Moe::pass_whole(const Source& s, const datapath::ExpertCache::Opts& all, const LoadOpts& o, size_t vram) {
  static const bool on = !getenv("KORAT_MOE_WHOLE") || atoi(getenv("KORAT_MOE_WHOLE")) != 0;  // (0: the cache in any case)
  datapath::ExpertCache::Opts co = all;
  if (mx_) mx_source(s, co);
  if (fp8_) fp8_source(s, "mlp.experts", co);
  if (!on || !pass_ || !co.ckpt || o.expert_vram) return false;
  const size_t src = align_up(mx_ ? (size_t)2 * I_ * H_ * 17 / 32 : fp8_ ? (size_t)3 * I_ * H_ + (size_t)(I_ / 128) * (H_ / 128) * 12 : (size_t)2 * (GU_ + I_) * H_, 4096);
  const int each = (int)std::clamp<size_t>(((size_t)128 << 20) / src, 1, 32);  // experts read at a time, two lots under way
  auto part = [&](int64_t n) { return align_up((size_t)n * E_, 256); };
  const size_t layer = part(pk_.n1) + part(pk_.n2) + part(pk_.m1) + part(pk_.m2);
  if (layer * c_.layers + 2 * each * src > vram) return false;
  Timer t;
  whole_ = DBuf(layer * c_.layers, false);
  std::vector<std::pair<int, int>> todo;
  for (int l = 0; l < c_.layers; l++) {
    kern::MoeArrays a;
    a.w1 = whole_.as<uint8_t>() + layer * l; a.w2 = a.w1 + part(pk_.n1); a.s1 = a.w2 + part(pk_.n2); a.s2 = a.s1 + part(pk_.m1);
    arr_.push_back(a);
    for (int e = 0; e < (there_.empty() ? E_ : there_[l]); e++) todo.push_back({l, e});
  }
  struct Lot {
    uint8_t* h = nullptr; DBuf d; hipEvent_t ev = nullptr; bool out = false;
    ~Lot() { if (h) hip_host_free(h); if (ev) (void)hipEventDestroy(ev); }
  } lot[2];
  for (Lot& q : lot) {
    HIP_CHECK(hip_host_malloc((void**)&q.h, src * each));
    q.d = DBuf(src * each, false);
    HIP_CHECK(hipEventCreateWithFlags(&q.ev, hipEventDisableTiming));
  }
  for (size_t i0 = 0, n = 0; i0 < todo.size(); i0 += each, n++) {
    Lot& q = lot[n & 1];
    const int m = (int)std::min<size_t>(each, todo.size() - i0);
    if (q.out) HIP_CHECK(hipEventSynchronize(q.ev));
    parallel_for(m, 0, [&](int64_t i) { co.ckpt(todo[i0 + i].first, todo[i0 + i].second, q.h + src * i); });
    HIP_CHECK(hipMemcpyAsync(q.d.get(), q.h, src * m, hipMemcpyHostToDevice, st_main()));
    for (int i = 0; i < m; i++) {
      const auto [l, e] = todo[i0 + i];
      const kern::MoeArrays& a = arr_[l];
      pass_parts(q.d.as<uint8_t>() + src * i, {a.w1 + pk_.n1 * e, a.w2 + pk_.n2 * e}, {a.s1 + pk_.m1 * e, a.s2 + pk_.m2 * e}, st_main());
    }
    HIP_CHECK(hipEventRecord(q.ev, st_main()));
    q.out = true;
  }
  HIP_CHECK(hipStreamSynchronize(st_main()));
  LOGI("experts loaded in %.1f s: %s", t.ms() / 1000, desc().c_str());
  return true;
}

namespace {
// rows one after another, if they are not: the kernels read no others
const void* tight(const void* p, size_t pitch, size_t row, int M, DBuf& own) {
  if (pitch == row || M == 1) return p;
  own = DBuf((size_t)M * row);
  HIP_CHECK(hipMemcpy2DAsync(own.get(), row, p, pitch, row, M, hipMemcpyDeviceToDevice, st_main()));
  return own.get();
}
}  // namespace

// a call's room for lists, pinned and on the card, of which the first pass_used_ bytes are taken: the next call writes it behind its routing's signal, behind everything queued here
void Moe::pass_room(size_t most) {
  if (most <= lay_cap_) return;
  if (h_lay_) hip_host_free(h_lay_);
  lay_cap_ = most * 5 / 4 + 65536;
  HIP_CHECK(hip_host_malloc((void**)&h_lay_, lay_cap_));
  d_lay_ = DBuf(lay_cap_, false);
}

kern::MoePassA Moe::pass_call(int M, int k, int E) const {
  kern::MoePassA a;
  a.M = M; a.k = k; a.E = E; a.H = H_; a.I = I_; a.wt = pwt_; a.xt = at_; a.gs = gs_; a.capped = relu2_; a.turn = rot_dn_;
  a.free = sched::moe_free(pwt_, gs_);
  a.host = h_lay_ + pass_used_; a.dev = d_lay_.as<uint8_t>() + pass_used_; a.room = kern::moe_pass_room(M, k, E);
  if (pass_used_ + a.room > lay_cap_) FAIL("moe: %zu bytes of lists past %zu", pass_used_ + a.room, lay_cap_);
  return a;
}

// every expert of the call and their sum. x: the call's rows, or their codes with scales
void Moe::pass_all(const std::vector<const uint8_t*>& at, const kern::MoeArrays& arr, const void* x, int64_t ldx, const float* sx, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh) {
  pass_used_ = 0;
  pass_room(kern::moe_pass_room(M, k_, E_));
  kern::MoePassA a = pass_call(M, k_, E_);
  DBuf tx, tg, to;
  const size_t xb = kern::dt_bits(at_), row = (size_t)H_ * 4;
  a.idx = h_idx_; a.at = at.data(); a.arr = arr;
  a.x = tight(x, (size_t)ldx * xb / 8, (size_t)H_ * xb / 8, M, tx); a.sx = sx; a.w = w;
  if (sh) a.src = sh->src, a.g = (const float*)tight(sh->g, (size_t)sh->ldg * 4, 4, M, tg);
  const bool own = ldo != H_ && M > 1;
  if (own) to = DBuf((size_t)M * row);
  a.out = own ? to.as<float>() : out; a.init = out_zero;
  if (own && !out_zero) HIP_CHECK(hipMemcpy2DAsync(a.out, row, out, (size_t)ldo * 4, row, M, hipMemcpyDeviceToDevice, st_main()));
  kern::moe_pass(a, st_main());
  if (own) HIP_CHECK(hipMemcpy2DAsync(out, (size_t)ldo * 4, a.out, row, row, M, hipMemcpyDeviceToDevice, st_main()));
}

// a layer whose experts are all in VRAM: routing, what may run beside the host's wait for it, one call
void Moe::forward_whole(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo, bool out_zero, const std::function<void()>& between, const Shared* sh) {
  Timer tt;
  ensure_rows(M);
  const int P = M * k_;
  DBuf didx((size_t)P * 4), dw((size_t)P * 4), xq, xs;
  (void)route(layer, logits, M, h_idx_, didx, dw.as<float>());
  HIP_CHECK(hipEventRecord(ev_route_, st_main()));
  if (between) between();
  const bool qa = at_ != DT::BF16;
  if (qa) {
    xq = DBuf((size_t)M * H_ * kern::dt_bits(at_) / 8);
    xs = DBuf((size_t)M * 4);
    kern::QuantArgs q;
    q.x = xn; q.ldx = ldn; q.M = M; q.K = H_; q.pro = kern::Pro::BF16; q.group = rot_gu_; q.q = xq.get(); q.ldq = H_; q.qt = at_; q.sq = xs.as<float>();
    kern::quant_rows(q, st_main());
  }
  Timer tw;
  for (unsigned n = 1; hipEventQuery(ev_route_) == hipErrorNotReady; n++) {
    _mm_pause();
    if (!(n & 4095) && tw.ms() > 15000) FAIL("moe: layer %d: the GPU stands still in front of the routing", layer);
  }
  own_.route_wait_ms += tw.ms();
  lay_n_.assign(E_, 0);
  for (int p = 0; p < P; p++) {
    if ((unsigned)h_idx_[p] >= (unsigned)E_) FAIL("layer %d: the router's values are no numbers (damaged weights?)", file_layer(layer));
    own_.expert_uses += !lay_n_[h_idx_[p]]++;
  }
  own_.calls++;
  own_.uses += P;
  own_.vram_hits += std::count_if(lay_n_.begin(), lay_n_.end(), [](int n) { return n > 0; });
  pass_all({}, arr_[layer], qa ? xq.get() : (const void*)xn, qa ? H_ : ldn, qa ? xs.as<float>() : nullptr, M, dw.as<float>(), out, ldo, out_zero, sh);
  if (datapath::moe_watching()) datapath::moe_watch(st_main(), nullptr, layer, M, "experts and their sum in one call");
  own_.ms_total += tt.ms();
}

// whether a cache holds every expert the call asks for: their places by number
bool Moe::pass_resident(int layer, int M, std::vector<const uint8_t*>& at) {
  lay_n_.assign(E_, 0);
  for (int p = 0; p < M * k_; p++) {
    if ((unsigned)h_idx_[p] >= (unsigned)E_) return false;  // (the caller says what is wrong)
    lay_n_[h_idx_[p]]++;
  }
  lay_ids_.clear();
  lay_tok_.clear();
  for (int e = 0; e < E_; e++)
    if (lay_n_[e]) lay_ids_.push_back(e), lay_tok_.push_back(lay_n_[e]);
  if (!cache(layer).resident(where_[layer].layer, lay_ids_, lay_at_)) return false;
  at.assign(E_, nullptr);
  for (size_t i = 0; i < lay_ids_.size(); i++) at[lay_ids_[i]] = lay_at_[i];
  return true;
}

// ... if a cache holds every one the call asks for. false: nothing done
bool Moe::pass_layer(int layer, const void* x, int64_t ldx, const float* sx, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh) {
  std::vector<const uint8_t*> at;
  if (!pass_resident(layer, M, at)) return false;
  pass_all(at, {}, x, ldx, sx, M, w, out, ldo, out_zero, sh);
  if (datapath::moe_watching()) datapath::moe_watch(st_main(), nullptr, layer, M, "experts and their sum in one call");
  cache(layer).begin(where_[layer].layer, lay_ids_, lay_tok_, M);
  cache(layer).end();
  return true;
}

// xq: the rows' codes (blocks_act)
bool Moe::pass_blocks(int layer, const uint8_t* xq, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh) {
  const auto& f = bfmt_[layer];
  const int fg = free_fmt(layer, 0), fd = free_fmt(layer, 1);
  std::vector<const uint8_t*> at;
  if ((fp8_ && bbits_ != 8) || f[0] != f[2] || (relu2_ && cap_ != 16.f) || (ldo != H_ && M > 1) || !kern::moe_blocks_ok(fg, fd, H_, I_, k_) || !pass_resident(layer, M, at)) return false;
  pass_used_ = 0;
  pass_room(kern::moe_pass_room(M, k_, E_));
  DBuf tg;
  kern::MoeBlocksA a;
  a.idx = h_idx_; a.at = at.data(); a.M = M; a.k = k_; a.E = E_; a.H = H_; a.I = I_; a.fg = fg; a.fd = fd; a.dn = (int64_t)bdn_[layer]; a.capped = relu2_; a.bits = bbits_;
  a.x = xq; a.w = w; a.out = out; a.init = out_zero; a.host = h_lay_; a.dev = d_lay_.as<uint8_t>(); a.room = lay_cap_;
  if (sh) a.src = sh->src, a.g = (const float*)tight(sh->g, (size_t)sh->ldg * 4, 4, M, tg);
  if (!kern::moe_blocks(a, st_main())) return false;
  if (datapath::moe_watching()) datapath::moe_watch(st_main(), nullptr, layer, M, "experts in blocks and their sum");
  cache(layer).begin(where_[layer].layer, lay_ids_, lay_tok_, M);
  cache(layer).end();
  return true;
}

// some of the call's experts, in device memory, with their pairs (token k_ + place) -> those rows of y [pairs][H]. x: the call's rows, or their codes with scales
void Moe::pass_batch(const std::vector<std::pair<const uint8_t*, std::vector<int>*>>& js, const void* x, int64_t ldx, const float* sx, int P, float* y) {
  int n = 0;
  for (auto& j : js) n += (int)j.second->size();
  if (!n) return;
  if (!pass_used_) pass_room((size_t)P * 384 + (size_t)std::min(E_, P) * 2048);  // (all batches there can be)
  kern::MoePassA a = pass_call(n, 1, (int)js.size());
  std::vector<int> idx;
  std::vector<const uint8_t*> at;
  int* const rows = (int*)(a.host + a.room);
  int* const pair = rows + n;
  pass_used_ += align_up(a.room + (size_t)n * 8, 256);
  if (pass_used_ > lay_cap_) FAIL("moe: %zu bytes of lists past %zu", pass_used_, lay_cap_);
  int r = 0;
  for (size_t i = 0; i < js.size(); i++) {
    at.push_back(js[i].first);
    for (int p : *js[i].second) idx.push_back((int)i), rows[r] = p / k_, pair[r++] = p;
  }
  const int* const drows = (const int*)(a.dev + a.room);
  HIP_CHECK(hipMemcpyAsync((void*)drows, rows, (size_t)n * 8, hipMemcpyHostToDevice, st_main()));
  if (ones_.size() < (size_t)n * 4) {
    const std::vector<float> v((size_t)std::max(n, 4096) * 2, 1.f);
    ones_ = DBuf(v.size() * 4, false);
    HIP_CHECK(hipMemcpy(ones_.get(), v.data(), v.size() * 4, hipMemcpyHostToDevice));
  }
  // (rows of any type as pairs of bytes)
  const int hw = H_ * kern::dt_bits(at_) / 16;
  DBuf gx((size_t)n * hw * 2), gs, out((size_t)n * H_ * 4);
  kern::gather_bf16((const bf16_t*)x, ldx * kern::dt_bits(at_) / 16, drows, n, hw, gx.as<bf16_t>(), hw, st_main());
  if (sx) {
    gs = DBuf((size_t)n * 4);
    kern::gather_bf16((const bf16_t*)sx, 2, drows, n, 2, gs.as<bf16_t>(), 2, st_main());
  }
  a.idx = idx.data(); a.at = at.data(); a.x = gx.get(); a.sx = sx ? gs.as<float>() : nullptr; a.w = ones_.as<float>(); a.out = out.as<float>(); a.init = true;
  kern::moe_pass(a, st_main());
  kern::scatter_rows(a.out, H_, drows + n, n, y, H_, H_, st_main());
}

}  // namespace korat::llm
