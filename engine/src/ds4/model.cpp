#include "ds4/ds4.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "ds4/engram.h"
#include "ds4/experts.h"
#include "arch/kernels.h"
#include "runtime/ds4_ops.h"
#include "runtime/llm_ops.h"

namespace korat::ds4 {

using json = nlohmann::json;
using namespace kern::ds4;

// ---------------------------------------------------------------------------------------------- config / checkpoint
bool Config::is_kv_src(int l) const { return std::find(kv_src.begin(), kv_src.end(), l) != kv_src.end(); }
bool Config::is_idx_src(int l) const { return std::find(idx_src.begin(), idx_src.end(), l) != idx_src.end(); }

Config load_config(const std::string& hf) {
  std::ifstream f(hf + "/inference/config.json");
  if (!f) FAIL("cannot open %s/inference/config.json", hf.c_str());
  json j = json::parse(f);
  Config c;
  c.dim = j.at("dim"); c.layers = j.at("n_layers"); c.vocab = j.at("vocab_size"); c.heads = j.at("n_heads");
  c.head_dim = j.at("head_dim"); c.rope_dim = j.at("rope_head_dim"); c.q_lora = j.at("q_lora_rank");
  c.o_groups = j.at("o_groups"); c.o_lora = j.at("o_lora_rank"); c.window = j.at("window_size");
  c.experts = j.at("n_routed_experts"); c.topk = j.at("n_activated_experts"); c.inter = j.at("moe_inter_dim");
  c.route_scale = j.at("route_scale"); c.swiglu_limit = j.at("swiglu_limit"); c.eps = j.at("norm_eps");
  c.ratio = j.at("compress_ratios").get<std::vector<int>>();
  c.kv_src = j.at("kv_source_layers").get<std::vector<int>>();
  c.idx_src = j.at("index_source_layers").get<std::vector<int>>();
  c.cand_src = j.at("candidate_source_layer"); c.cand_blocks = j.at("candidate_topk_blocks");
  c.cand_bs = j.at("candidate_block_size");
  c.idx_heads = j.at("index_n_heads"); c.idx_dim = j.at("index_head_dim"); c.idx_topk = j.at("index_topk");
  c.hc = j.at("hc_mult"); c.sinkhorn = j.at("hc_sinkhorn_iters"); c.hc_eps = j.at("hc_eps");
  c.rope_theta = j.at("rope_theta"); c.compress_theta = j.at("compress_rope_theta"); c.rope_factor = j.at("rope_factor");
  c.orig_seq = j.at("original_seq_len"); c.beta_fast = j.at("beta_fast"); c.beta_slow = j.at("beta_slow");
  c.engram_layers = j.at("engram_layer_ids").get<std::vector<int>>();
  if (c.dim != 5120 || c.head_dim != 512 || c.rope_dim != 64 || c.hc != 4 || c.idx_dim != 128 || c.inter % 32)
    FAIL("ds4: unexpected shapes in config");
  return c;
}

Ckpt::Ckpt(const std::string& hf, const std::string& sdir) : sdir_(sdir) {
  std::ifstream f(hf + "/model.safetensors.index.json");
  if (!f) FAIL("cannot open %s/model.safetensors.index.json", hf.c_str());
  json j = json::parse(f);
  for (auto& [k, v] : j.at("weight_map").items()) map_[k] = v.get<std::string>();
}

const SafeTensors& Ckpt::file(const std::string& n) const {
  auto it = map_.find(n);
  if (it == map_.end()) FAIL("ckpt: no tensor %s", n.c_str());
  auto& p = files_[it->second];
  if (!p) p = std::make_unique<SafeTensors>(sdir_ + "/" + it->second);
  return *p;
}

DBuf Ckpt::upload(const std::string& n) const {
  const SafeTensors& f = file(n);
  const TInfo& t = f.info(n);
  DBuf b(t.nbytes, false);
  if (t.nbytes >= (1u << 20)) Uploader::get().copy_file(b.get(), f.file(), f.file_offset(t), t.nbytes);
  else h2d(b.get(), f.data(t), t.nbytes);
  return b;
}

std::vector<float> Ckpt::f32(const std::string& n) const {
  const SafeTensors& f = file(n);
  const TInfo& t = f.info(n);
  const uint8_t* p = f.data(t);
  std::vector<float> v(t.numel());
  if (t.dt == DT::F32) memcpy(v.data(), p, v.size() * 4);
  else if (t.dt == DT::BF16)
    for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(((const bf16_t*)p)[i]);
  else FAIL("ckpt: %s is not f32 / bf16", n.c_str());
  return v;
}

DBuf Ckpt::upload_f32(const std::string& n) const { return ::korat::upload(f32(n), false); }

// ---------------------------------------------------------------------------------------------- rope frequencies
static std::vector<float> rope_freqs(int dim, int orig, double base, double factor, int bfast, int bslow) {
  std::vector<float> f(dim / 2);
  for (int i = 0; i < dim / 2; i++) {
    const float ex = (float)(2 * i) / (float)dim;
    f[i] = 1.0f / (float)std::pow(base, (double)ex);
  }
  if (orig > 0) {
    auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(corr(bfast)), 0.0);
    const double high = std::min(std::ceil(corr(bslow)), (double)(dim - 1));
    for (int i = 0; i < dim / 2; i++) {
      const float ramp = std::min(1.f, std::max(0.f, ((float)i - (float)low) / (float)std::max(high - low, 1e-3)));
      const float smooth = 1.f - ramp;
      f[i] = f[i] / (float)factor * (1.f - smooth) + f[i] * smooth;
    }
  }
  return f;
}

// ---------------------------------------------------------------------------------------------- loading
Lin Model::load_lin(const std::string& name, bool) {
  Lin L;
  const TInfo& t = ck_->info(name + ".weight");
  if (t.shape.size() != 2) FAIL("%s: not 2D", name.c_str());
  L.d.N = (int)t.shape[0];
  L.d.K = (int)t.shape[1];
  L.w = ck_->upload(name + ".weight");
  L.d.w = L.w.as<uint8_t>();
  if (ck_->has(name + ".scale")) {
    if (t.dt != DT::F8E4M3) FAIL("%s: scaled weight is not e4m3", name.c_str());
    L.s = ck_->upload(name + ".scale");
    L.d.s = L.s.as<uint8_t>();
    L.d.f = WF::FP8B;
  } else {
    if (t.dt != DT::BF16) FAIL("%s: expected bf16", name.c_str());
    L.d.f = WF::BF16;
  }
  return L;
}

// two FP8 32x32-scaled matrices with the same K stacked along N (N of the first a multiple of 32)
Lin Model::load_lin_cat(const std::string& a, const std::string& b) {
  const TInfo& ta = ck_->info(a + ".weight");
  const TInfo& tb = ck_->info(b + ".weight");
  const TInfo& sa = ck_->info(a + ".scale");
  const TInfo& sb = ck_->info(b + ".scale");
  if (ta.shape[1] != tb.shape[1] || ta.shape[0] % 32) FAIL("cat %s %s", a.c_str(), b.c_str());
  Lin L;
  L.d.f = WF::FP8B;
  L.d.N = (int)(ta.shape[0] + tb.shape[0]);
  L.d.K = (int)ta.shape[1];
  L.w = DBuf(ta.nbytes + tb.nbytes, false);
  L.s = DBuf(sa.nbytes + sb.nbytes, false);
  auto cp = [&](const std::string& n, uint8_t* dst) {
    const SafeTensors& f = ck_->file(n);
    const TInfo& t = f.info(n);
    Uploader::get().copy_file(dst, f.file(), f.file_offset(t), t.nbytes);
  };
  cp(a + ".weight", L.w.as<uint8_t>());
  cp(b + ".weight", L.w.as<uint8_t>() + ta.nbytes);
  h2d(L.s.as<uint8_t>(), ck_->data(a + ".scale"), sa.nbytes);
  h2d(L.s.as<uint8_t>() + sa.nbytes, ck_->data(b + ".scale"), sb.nbytes);
  L.d.w = L.w.as<uint8_t>();
  L.d.s = L.s.as<uint8_t>();
  return L;
}

void Model::load_layer(int l, Layer& L) {
  const std::string p = strf("layers.%d.", l);
  L.id = l;
  L.ratio = c_.ratio[l];
  L.kv_src = c_.is_kv_src(l);
  L.idx_src = c_.is_idx_src(l);
  L.engram = std::find(c_.engram_layers.begin(), c_.engram_layers.end(), l) != c_.engram_layers.end() && o_.engram;
  L.attn_norm = ck_->upload_f32(p + "attn_norm.weight");
  L.ffn_norm = ck_->upload_f32(p + "ffn_norm.weight");
  const char* which[2] = {"attn", "ffn"};
  for (int i = 0; i < 2; i++) {
    L.hc_fn[i] = ck_->upload_f32(p + "hc_" + which[i] + "_fn");
    L.hc_scale[i] = ck_->upload_f32(p + "hc_" + which[i] + "_scale");
    L.hc_base[i] = ck_->upload_f32(p + "hc_" + which[i] + "_base");
  }
  const std::string a = p + "attn.";
  L.wq_a = load_lin(a + "wq_a");
  L.q_norm = ck_->upload_f32(a + "q_norm.weight");
  L.wq_b = load_lin(a + "wq_b");
  L.wkv = load_lin(a + "wkv");
  L.kv_norm = ck_->upload_f32(a + "kv_norm.weight");
  L.wo_a = load_lin(a + "wo_a");
  L.wo_b = load_lin(a + "wo_b");
  L.sink = ck_->upload_f32(a + "attn_sink");
  if (L.kv_src) {
    L.c_wkv = load_lin(a + "compressor.wkv");
    if (L.ratio > 1) L.c_wgate = load_lin(a + "compressor.wgate");
    L.c_norm = ck_->upload_f32(a + "compressor.norm.weight");
    L.i_wk = load_lin(a + "indexer.wk");
    L.i_knorm = ck_->upload_f32(a + "indexer.k_norm.weight");
    const int cm = cmax_ / L.ratio + 8;
    L.comp = DBuf((size_t)cm * c_.head_dim * 2, false);
    L.idxk = DBuf((size_t)cm * c_.idx_dim * 2, false);
    if (L.ratio > 1) L.craw = DBuf((size_t)4 * c_.head_dim * 4, false);  // kv rows 0, 1, score rows 0, 1
  }
  if (L.idx_src) {
    L.i_wq_b = load_lin(a + "indexer.wq_b");
    L.i_wproj = load_lin(a + "indexer.weights_proj");
  }
  L.ring = DBuf((size_t)R_ * c_.head_dim * 2, false);
  L.gate = load_lin(p + "ffn.gate");
  L.gate_bias = ck_->upload_f32(p + "ffn.gate.bias");
  L.sh13 = load_lin_cat(p + "ffn.shared_experts.w1", p + "ffn.shared_experts.w3");
  L.sh2 = load_lin(p + "ffn.shared_experts.w2");
  if (L.engram) {
    L.e_wkv = load_lin(p + "engram.wkv");
    auto qw = ck_->f32(p + "engram.q_weight");
    auto kw = ck_->f32(p + "engram.k_weight");
    for (size_t i = 0; i < qw.size(); i++) qw[i] *= kw[i];
    L.e_w = upload(qw, false);
  }
}

Model::Model(const std::string& hf, const std::string& sdir, const RunOpts& o) : o_(o) {
  c_ = load_config(hf);
  ck_ = std::make_unique<Ckpt>(hf, sdir);
  f0_ = std::max(0, o.first_layer);
  nl_ = o.layers > 0 ? std::min(o.layers, c_.layers - f0_) : c_.layers - f0_;
  if (const char* e = getenv("DS4_CAND_BLOCKS")) c_.cand_blocks = atoi(e);  // testing: exercise candidate filtering
  // testing: a smaller indexer top-k (keep DS4_CAND_BLOCKS * block size >= it: the official top-k then never has to
  // take -inf scored entries, whose choice is torch's unspecified tie order)
  if (const char* e = getenv("DS4_INDEX_TOPK")) c_.idx_topk = atoi(e);
  chunk_ = std::max(1, o.chunk);
  R_ = c_.window + chunk_;
  cmax_ = o.max_ctx;
  if (const char* e = getenv("KORAT_PROFILE")) prof_on_ = atoi(e) == 2 ? 2 : 1;
  fixed_experts_ = getenv("KORAT_DS4_FIXED_EXPERTS") != nullptr;
  if (const char* e = getenv("KORAT_DS4_DEC")) dec_fused_ = strcmp(e, "old") != 0;
  if (const char* e = getenv("KORAT_DS4_HC_SLICES")) hc_slices_ = atoi(e);
  if (const char* e = getenv("KORAT_DS4_ATTN")) attn_mma_ = strcmp(e, "scalar") != 0;
  dq_path_ = getenv("KORAT_DS4_DQ") && atoi(getenv("KORAT_DS4_DQ"));
  Timer t;
  freq0_ = rope_freqs(c_.rope_dim, 0, c_.rope_theta, 1, c_.beta_fast, c_.beta_slow);
  freq1_ = rope_freqs(c_.rope_dim, c_.orig_seq, c_.compress_theta, c_.rope_factor, c_.beta_fast, c_.beta_slow);
  dfreq0_ = upload(freq0_, false);
  dfreq1_ = upload(freq1_, false);
  L_.resize(nl_);
  for (int l = 0; l < nl_; l++) load_layer(f0_ + l, L_[l]);
  if (f0_ == 0 && nl_ == c_.layers) {
    final_norm_ = ck_->upload_f32("norm.weight");
    head_ = load_lin("head");
  }
  {
    const SafeTensors& f = ck_->file("embed.weight");
    emb_ = f.data("embed.weight");
  }
  bool any_engram = false;
  for (auto& L : L_) any_engram |= L.engram;
  if (any_engram) eg_ = std::make_unique<Engram>(o_.engram_json, *ck_, c_);
  Uploader::get().flush();
  sync();
  // every small tensor is on the GPU now: the shards' small-tensor caches (mostly expert scales, ~17 GB for 40
  // layers) would otherwise sit in RAM the expert RAM tier below is sized from
  ck_->release_small();
  // activations
  const int C = chunk_, D = c_.dim;
  auto B = [](size_t bytes) { return DBuf(std::max<size_t>(bytes, 256), false); };
  h_ = B((size_t)C * 4 * D * 2);
  h2_ = B((size_t)C * 4 * D * 2);  // swapped with h_ by the decode path's hc steps: same size
  hcs_ = B(hc_dec_scratch_floats(D, std::max(80, hc_slices_)) * 4);
  cnt_ = B(256);
  cnt_.zero();
  mixb_ = B(32 * 4);
  asc_ = B(attn_dec_scratch(c_.heads, c_.window, c_.idx_topk) * 4);
  x_ = B((size_t)C * D * 2);
  xq_ = B((size_t)C * D * 2);
  y_ = B((size_t)C * D * 2);
  yf_ = B((size_t)C * D * 4);
  emb_d_ = B((size_t)C * D * 2);
  qa_ = B((size_t)C * c_.q_lora * 2);
  qr_ = B((size_t)C * c_.q_lora * 2);
  qrq_ = B((size_t)C * c_.q_lora * 2);
  q_ = B((size_t)C * std::max(c_.heads * c_.head_dim, 5 * D) * 2);
  kv_ = B((size_t)C * c_.head_dim * 2);
  ao_ = B((size_t)C * c_.heads * c_.head_dim * 2);
  oa_ = B((size_t)C * c_.o_groups * c_.o_lora * 2);
  oaq_ = B((size_t)C * c_.o_groups * c_.o_lora * 2);
  ikn_ = B((size_t)(C + 8) * c_.idx_dim * 2);
  iq_ = B((size_t)C * c_.idx_heads * c_.idx_dim * 2);
  wt_ = B((size_t)C * c_.idx_heads * 2);
  score_ = B((size_t)C * cmax_ * 4);
  tk_ = B((size_t)C * c_.idx_topk * 4);
  const int nbk = cmax_ / c_.cand_bs + 2;
  cand_ = B((size_t)C * nbk);
  cscr_ = B((size_t)C * (nbk + c_.cand_blocks) * 4);
  gu_ = B((size_t)C * 2 * c_.inter * 2);
  hq_ = B((size_t)C * c_.inter * 2);
  so_ = B((size_t)C * D * 2);
  logits_ = B(std::max((size_t)std::min(C, kHeadRows) * c_.vocab, (size_t)C * c_.experts) * 4);
  part_ = B((size_t)C * hc_mix_slices(D) * 25 * 4);
  for (DBuf* b : {&pre_mix_, &apre_, &apost_, &fpre_, &fpost_}) *b = B((size_t)C * 4 * 4);
  acomb_ = B((size_t)C * 16 * 4);
  fcomb_ = B((size_t)C * 16 * 4);
  ridx_ = B((size_t)C * c_.topk * 4);
  rw_ = B((size_t)C * c_.topk * 4);
  craw_kv_ = B((size_t)(C + 2) * c_.head_dim * 4);
  craw_sc_ = B((size_t)(C + 2) * c_.head_dim * 4);
  dq_ = B((size_t)64 << 20);
  probs_ = B(64 * sizeof(kern::GemmProb));
  // the first launch of a kern::gemm kernel loads that code object (~0.25 s): here, not in the first prompt's prefill
  rt::gemm_bf16(x_.as<bf16_t>(), 64, y_.as<bf16_t>(), 64, 16, 16, 64,
                  kern::GemmOut{so_.get(), 16, kern::OutMode::StoreBF16}, st_main());
  HIP_CHECK(hipStreamSynchronize(st_main()));
  nexttok_ = B(64);
  // layer-major prefill (whole prompt per layer)
  maxpf_ = std::max(chunk_, o_.max_prefill);
  {
    const size_t P = maxpf_;
    hA_ = B(P * 4 * D * 2);
    preA_ = B(P * 4 * 4);
    preB_ = B(P * 4 * 4);
    fpostA_ = B(P * 4 * 4);
    fcombA_ = B(P * 16 * 4);
    xA_ = B(P * D * 2);
    xqA_ = B(P * D * 2);
    yfA_ = B(P * D * 4);
    lgA_ = B(P * c_.experts * 4);
    tkA_ = B(P * c_.idx_topk * 4);
    candA_ = B(P * (size_t)(cmax_ / c_.cand_bs + 2));
    ridx_ = B(P * c_.topk * 4);
    rw_ = B(P * c_.topk * 4);
  }
  rpk_off_ = align_up((size_t)C * D * 2 + (size_t)C * 24 * 264 * 2, 256);
  pin_bytes_ = rpk_off_ + (size_t)3 * 8 * c_.topk * 4;
  pin_.reserve(pin_bytes_);  // pinned now; forward() holds it
  pin_.done(nullptr);
  sync();
  // expert cache: what is left of VRAM
  size_t free_b = device_free_mem();
  size_t reserve = (size_t)1536 << 20;
  size_t budget = o_.expert_vram_gb > 0 ? (size_t)(o_.expert_vram_gb * 1e9)
                                        : (free_b > reserve + Experts::kBytes * 8 ? free_b - reserve : Experts::kBytes * 8);
  // expert RAM tier: grows and shrinks with the host's free memory (at most --expert-ram-gb when given)
  const size_t ram_cap = o_.expert_ram_gb > 0 ? (size_t)(o_.expert_ram_gb * 1e9) : 0;
  ex_ = std::make_unique<Experts>(*ck_, c_, nl_, o_, budget, ram_cap);
  // idle-window prefetch: up to this many of the next layer's pre-gated experts (top-1 is 78-98% precise)
  prefetch_ = getenv("KORAT_DS4_PREFETCH") ? atoi(getenv("KORAT_DS4_PREFETCH")) : 1;
  pidx_ = B((size_t)C * c_.topk * 4);
  pw_ = B((size_t)C * c_.topk * 4);
  rpk_ = B((size_t)3 * 8 * c_.topk * 4);
  HIP_CHECK(hipEventCreateWithFlags(&rev_, hipEventDisableTiming));
  if (!o_.trace.empty()) {
    trace_ = fopen(o_.trace.c_str(), "wb");
    if (!trace_) FAIL("cannot write %s", o_.trace.c_str());
  }
  if (!o_.dump_dir.empty()) dump_h_.resize(nl_);
  LOGI("ds4: %d layers loaded in %.1f s, %s, VRAM free %.2f GB", nl_, t.ms() / 1e3, ex_->desc().c_str(),
       device_free_mem() / 1e9);
}

Model::~Model() {
  if (trace_) fclose(trace_);
  if (rev_) (void)hipEventDestroy(rev_);
}

void Model::reset() {
  len_ = 0;
  tokens_.clear();
  if (eg_) eg_->reset();
  for (auto& L : L_) {
    L.comp_len = 0;
    L.craw_first = -1;
  }
}

void Model::prof(const char* name) {
  if (!prof_on_) return;
  if (prof_on_ == 2) {
    if (prof_pool_.empty()) {
      hipEvent_t e;
      HIP_CHECK(hipEventCreate(&e));
      prof_pool_.push_back(e);
    }
    hipEvent_t e = prof_pool_.back();
    prof_pool_.pop_back();
    HIP_CHECK(hipEventRecord(e, st_main()));
    prof_ev_.push_back({name, e});
    if (prof_ev_.size() > 8192) prof_flush();
    return;
  }
  sync();
  auto& p = prof_[name];
  p.first += prof_t_.ms();
  p.second++;
  prof_t_.reset();
}

void Model::prof_start() {
  prof_t_.reset();
  if (prof_on_ == 2) prof(nullptr);
}

// GPU time between consecutive section events of the main stream (a null name starts a new forward)
void Model::prof_flush() {
  if (prof_ev_.empty()) return;
  HIP_CHECK(hipEventSynchronize(prof_ev_.back().second));
  for (size_t i = 1; i < prof_ev_.size(); i++) {
    if (!prof_ev_[i].first) continue;
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, prof_ev_[i - 1].second, prof_ev_[i].second));
    auto& p = prof_[prof_ev_[i].first];
    p.first += ms;
    p.second++;
  }
  const auto last = prof_ev_.back();
  for (size_t i = 0; i + 1 < prof_ev_.size(); i++) prof_pool_.push_back(prof_ev_[i].second);
  prof_ev_.assign(1, {nullptr, last.second});  // later sections of this forward measure from here
}

std::string Model::prof_report() {
  prof_flush();
  if (!prof_ev_.empty()) {
    prof_pool_.push_back(prof_ev_.back().second);
    prof_ev_.clear();
  }
  std::string s;
  double tot = 0;
  for (auto& [k, v] : prof_) tot += v.first;
  for (auto& [k, v] : prof_) s += strf("  %-14s %9.2f ms  %5.1f%%  (%" PRId64 ")\n", k.c_str(), v.first, 100 * v.first / tot, v.second);
  prof_.clear();
  return s;
}

// ---------------------------------------------------------------------------------------------- linear
void Model::lin(const Lin& Wl, const bf16_t* x, int64_t ldx, int M, bf16_t* ob, float* of, int64_t ldo, int xgrp, bool add) {
  const hipStream_t st = st_main();
  if (M <= 8) {
    GemvA g;
    g.x = x; g.ldx = ldx; g.w = Wl.d; g.M = M; g.xgrp = xgrp; g.ob = ob; g.of = of; g.ldo = ldo; g.add = add;
    gemv(g, st);
    return;
  }
  const int N = Wl.d.N, K = Wl.d.K;
  const kern::OutMode mode = of ? (add ? kern::OutMode::AddF32 : kern::OutMode::StoreF32) : kern::OutMode::StoreBF16;
  if (Wl.d.f == WF::BF16 && !xgrp) {
    rt::gemm_bf16(x, ldx, (const bf16_t*)Wl.d.w, K, M, N, K,
                    kern::GemmOut{of ? (void*)of : (void*)ob, ldo, mode}, st);
    return;
  }
  // FP8 block-scaled weights read in place by kern::gemm (DT::FP8B: widened to bf16 exactly in the K loop, bit-identical
  // to the bf16 GEMM on the dequantised matrix); the block-diagonal xgrp case as one grouped launch
  const bool grp = xgrp && N / xgrp > 1 && N % xgrp == 0 && !add;
  if (Wl.d.f == WF::FP8B && !dq_path_ && K % 32 == 0 && (xgrp ? xgrp : N) % 32 == 0) {
    const int64_t ldw = Wl.d.ldw ? Wl.d.ldw : K, ldsc = Wl.d.lds ? Wl.d.lds : K / 32;
    if (grp) {
      const int G = N / xgrp, tiles = rt::gemm_grouped_tiles(M, xgrp);
      void* out = of ? (void*)of : (void*)ob;
      grouped_probs(probs_.get(), G, x, (int64_t)K * 2, Wl.d.w, (int64_t)xgrp * ldw, Wl.d.s, (int64_t)(xgrp / 32) * ldsc, out,
                    xgrp * (of ? int64_t(4) : int64_t(2)), M, tiles, st);
      kern::GemmA ga{nullptr, ldx, kern::DT::BF16, nullptr, nullptr, ldw, kern::DT::FP8B, nullptr, M, xgrp, K};
      ga.ldsc = ldsc;
      rt::gemm_grouped(ga, (const kern::GemmProb*)probs_.get(), G, G * tiles, false, kern::GemmOut{nullptr, ldo, mode}, st);
      return;
    }
    for (int n0 = 0; n0 < N; n0 += (xgrp ? xgrp : N)) {
      const int n = xgrp ? std::min(xgrp, N - n0) : N;
      kern::GemmA ga{x + (xgrp ? (int64_t)(n0 / xgrp) * K : 0), ldx, kern::DT::BF16, nullptr, Wl.d.w + (int64_t)n0 * ldw, ldw,
                     kern::DT::FP8B, nullptr, M, n, K};
      ga.wsc = Wl.d.s + (int64_t)(n0 / 32) * ldsc;
      ga.ldsc = ldsc;
      rt::gemm(ga, kern::GemmOut{of ? (void*)(of + n0) : (void*)(ob + n0), ldo, mode}, st);
    }
    return;
  }
  // KORAT_DS4_DQ=1: whole matrix dequantised once and kept while it fits the cache (the layer-major prefill runs every
  // attention piece of a layer against the same weights)
  if (Wl.d.f == WF::FP8B && (size_t)N * K * 2 <= dqc_limit_) {
    bf16_t* dw = dq_cached(Wl);
    if (grp) {  // block-diagonal: one grouped launch (bit-identical)
      const int G = N / xgrp, tiles = rt::gemm_grouped_tiles(M, xgrp);
      void* out = of ? (void*)of : (void*)ob;
      grouped_probs(probs_.get(), G, x, (int64_t)K * 2, dw, (int64_t)xgrp * K * 2, nullptr, 0, out, xgrp * (of ? int64_t(4) : int64_t(2)), M,
                    tiles, st);
      kern::GemmA ga{nullptr, ldx, kern::DT::BF16, nullptr, nullptr, K, kern::DT::BF16, nullptr, M, xgrp, K};
      rt::gemm_grouped(ga, (const kern::GemmProb*)probs_.get(), G, G * tiles, false, kern::GemmOut{nullptr, ldo, mode}, st);
      return;
    }
    for (int n0 = 0; n0 < N; n0 += (xgrp ? xgrp : N)) {
      const int n = xgrp ? std::min(xgrp, N - n0) : N;
      const bf16_t* xs = x + (xgrp ? (int64_t)(n0 / xgrp) * K : 0);
      void* out = of ? (void*)(of + n0) : (void*)(ob + n0);
      rt::gemm_bf16(xs, ldx, dw + (size_t)n0 * K, K, M, n, K, kern::GemmOut{out, ldo, mode}, st);
    }
    return;
  }
  // dequantise row blocks into the scratch and run bf16 GEMMs (block-diagonal: one block per group)
  int nb = (int)std::min<int64_t>(N, (int64_t)(dq_.size() / ((size_t)K * 2)) / 32 * 32);
  if (xgrp) nb = std::min(nb, xgrp);
  for (int n0 = 0; n0 < N; n0 += nb) {
    const int n = std::min(nb, N - n0);
    kern::ds4::W sub = Wl.d;
    const int64_t ldw = Wl.d.f == WF::FP8B ? K : int64_t(2) * K;
    sub.w = Wl.d.w + (int64_t)n0 * ldw;
    if (Wl.d.f == WF::FP8B) sub.s = Wl.d.s + (int64_t)(n0 / 32) * (K / 32);
    sub.N = n;
    if (Wl.d.f == WF::BF16) {
      HIP_CHECK(hipMemcpyAsync(dq_.get(), sub.w, (size_t)n * K * 2, hipMemcpyDeviceToDevice, st));
    } else {
      dequant_bf16(sub, dq_.as<bf16_t>(), st);
    }
    const bf16_t* xs = x + (xgrp ? (int64_t)(n0 / xgrp) * K : 0);
    void* out = of ? (void*)(of + n0) : (void*)(ob + n0);
    rt::gemm_bf16(xs, ldx, dq_.as<bf16_t>(), K, M, n, K, kern::GemmOut{out, ldo, mode}, st);
  }
}

bf16_t* Model::dq_cached(const Lin& Wl) {
  auto it = dqc_.find(Wl.d.w);
  if (it != dqc_.end()) {
    it->second.last = ++dqc_tick_;
    return it->second.buf.as<bf16_t>();
  }
  const size_t bytes = (size_t)Wl.d.N * Wl.d.K * 2;
  {  // every layer has the same shapes: take over the least recent buffer of this size (hipFree / hipMalloc would
     // wait for the device and drain the queue at each layer change)
    auto v = dqc_.end();
    for (auto j = dqc_.begin(); j != dqc_.end(); ++j)
      if (j->second.buf.size() == bytes && (v == dqc_.end() || j->second.last < v->second.last)) v = j;
    if (v != dqc_.end() && (dqc_bytes_ + bytes > dqc_limit_ || v->second.last < dqc_tick_ - 64)) {
      DqEnt e = std::move(v->second);
      dqc_.erase(v);
      e.last = ++dqc_tick_;
      dequant_bf16(Wl.d, e.buf.as<bf16_t>(), st_main());
      return (dqc_[Wl.d.w] = std::move(e)).buf.as<bf16_t>();
    }
  }
  while (dqc_bytes_ + bytes > dqc_limit_ && !dqc_.empty()) {
    auto v = dqc_.begin();
    for (auto j = dqc_.begin(); j != dqc_.end(); ++j)
      if (j->second.last < v->second.last) v = j;
    dqc_bytes_ -= v->second.buf.size();
    dqc_.erase(v);
  }
  DqEnt& e = dqc_[Wl.d.w];
  e.buf = DBuf(bytes, true);
  e.last = ++dqc_tick_;
  dqc_bytes_ += bytes;
  dequant_bf16(Wl.d, e.buf.as<bf16_t>(), st_main());
  return e.buf.as<bf16_t>();
}

// linear on act_quant(x): fused into the decode GEMV when possible, else quantised into `xq` first
void Model::lin_q(const Lin& Wl, const bf16_t* x, int64_t ldx, int M, bf16_t* xq, bf16_t* ob, float* of, int64_t ldo,
                  int xgrp) {
  if (gemv_qx_ok(Wl.d, M, xgrp)) {
    GemvA g;
    g.x = x; g.ldx = ldx; g.w = Wl.d; g.M = M; g.xgrp = xgrp; g.ob = ob; g.of = of; g.ldo = ldo; g.qx = true;
    gemv(g, st_main());
    return;
  }
  const int K = xgrp ? (int)ldx : Wl.d.K;
  act_quant(x, nullptr, ldx, M, K, xq, ldx, st_main());
  lin(Wl, xq, ldx, M, ob, of, ldo, xgrp);
}

// ---------------------------------------------------------------------------------------------- attention
void Model::attention(Layer& L, int T) {
  const hipStream_t st = st_main();
  const int D = c_.dim, HD = c_.head_dim, H = c_.heads, p0 = pos_cur_;
  const float* freq = L.ratio ? dfreq1_.as<float>() : dfreq0_.as<float>();
  bf16_t* x = x_.as<bf16_t>();
  lin_q(L.wq_a, x, D, T, xq_.as<bf16_t>(), qa_.as<bf16_t>(), nullptr, c_.q_lora);
  rmsnorm(qa_.as<bf16_t>(), c_.q_lora, T, c_.q_lora, L.q_norm.as<float>(), c_.eps, qr_.as<bf16_t>(), c_.q_lora, st);
  prof("attn.qa");
  bf16_t* q = q_.as<bf16_t>();
  lin_q(L.wq_b, qr_.as<bf16_t>(), c_.q_lora, T, qrq_.as<bf16_t>(), q, nullptr, (int64_t)H * HD);
  prof("attn.qb");
  rope(q, (int64_t)H * HD, T, H, HD, freq, p0, 1, nullptr, false, st);
  prof("attn.qrope");
  dbg_dump("q", L.id, q, T, H * HD);
  if (T == 1) ddump("q", L.id, q, (size_t)H * HD * 2), ddump("qr", L.id, qr_.get(), c_.q_lora * 2);
  bf16_t* kv = kv_.as<bf16_t>();
  lin_q(L.wkv, x, D, T, xq_.as<bf16_t>(), kv, nullptr, HD);
  rmsnorm(kv, HD, T, HD, L.kv_norm.as<float>(), c_.eps, kv, HD, st);
  rope(kv, HD, T, 1, HD, freq, p0, 1, nullptr, false, st);
  act_quant(kv, nullptr, HD, T, HD, kv, HD, st);
  ring_write(kv, T, HD, L.ring.as<bf16_t>(), R_, p0, st);
  dbg_dump("kv", L.id, kv, T, HD);
  if (T == 1) ddump("kv", L.id, kv, HD * 2);
  prof("attn.qkv");
  int nc = 0;
  if (L.ratio) {
    if (L.kv_src) {
      kvs_ = &L;
      const int r = L.ratio;
      const int g0 = L.comp_len, g1 = (p0 + T) / r, ng = g1 - g0;
      if (g1 > cmax_ / r + 8) FAIL("context %d exceeds --ctx %d", p0 + T, cmax_);
      bf16_t* lat = L.comp.as<bf16_t>() + (size_t)g0 * HD;
      if (r == 1) {
        lin(L.c_wkv, x, D, T, lat, nullptr, HD);
        rmsnorm(lat, HD, ng, HD, L.c_norm.as<float>(), c_.eps, lat, HD, st);
      } else {
        // raw rows: optional pending row (position p0 - 1) then this chunk
        const int pend = L.craw_first >= 0 ? 1 : 0;
        float* kvr = craw_kv_.as<float>();
        float* scr = craw_sc_.as<float>();
        if (pend) {
          HIP_CHECK(hipMemcpyAsync(kvr, L.craw.as<float>(), HD * 4, hipMemcpyDeviceToDevice, st));
          HIP_CHECK(hipMemcpyAsync(scr, L.craw.as<float>() + 2 * HD, HD * 4, hipMemcpyDeviceToDevice, st));
        }
        lin(L.c_wkv, x, D, T, nullptr, kvr + (size_t)pend * HD, HD);
        lin(L.c_wgate, x, D, T, nullptr, scr + (size_t)pend * HD, HD);
        const int first = p0 - pend;
        if (first != g0 * r) FAIL("compressor state: first %d, groups %d", first, g0);
        compress_pool(kvr, scr, HD, first, g0, ng, HD, L.c_norm.as<float>(), c_.eps, lat, st);
        const int rows = pend + T, left = rows - ng * r;
        if (left > 1) FAIL("compressor: %d rows left", left);
        if (left == 1) {
          HIP_CHECK(hipMemcpyAsync(L.craw.as<float>(), kvr + (size_t)(rows - 1) * HD, HD * 4, hipMemcpyDeviceToDevice, st));
          HIP_CHECK(hipMemcpyAsync(L.craw.as<float>() + 2 * HD, scr + (size_t)(rows - 1) * HD, HD * 4, hipMemcpyDeviceToDevice, st));
          L.craw_first = p0 + T - 1;
        } else {
          L.craw_first = -1;
        }
      }
      compress_tail(L, T, g0, ng, lat);
      if (T == 1 && ng > 0)
        ddump("lat", L.id, lat, (size_t)ng * HD * 2),
            ddump("idxk", L.id, L.idxk.as<bf16_t>() + (size_t)g0 * c_.idx_dim, (size_t)ng * c_.idx_dim * 2);
      L.comp_len = g1;
      dbg_dump("comp", L.id, L.comp.as<bf16_t>(), g1, HD);
      dbg_dump("idxk", L.id, L.idxk.as<bf16_t>(), g1, c_.idx_dim);
      prof("attn.compress");
    }
    if (!kvs_) FAIL("layer %d: no kv source", L.id);
    const int ncomp = kvs_->comp_len;
    if (L.idx_src) {
      if (ncomp > 0) {
        const int IH = c_.idx_heads, ID = c_.idx_dim;
        bf16_t* iq = iq_.as<bf16_t>();
        lin_q(L.i_wq_b, qr_.as<bf16_t>(), c_.q_lora, T, qrq_.as<bf16_t>(), iq, nullptr, (int64_t)IH * ID);
        rope(iq, (int64_t)IH * ID, T, IH, ID, freq, p0, 1, nullptr, false, st);
        fp4_quant(iq, (int64_t)IH * ID, T, IH * ID, false, st);
        bf16_t* wt = wt_.as<bf16_t>();
        lin(L.i_wproj, x, D, T, wt, nullptr, IH);
        scale_bf16(wt, (int64_t)T * IH, 1.0f / std::sqrt((float)(ID * IH)), st);
        const bool uses_cand = c_.cand_src >= 0 && L.id > c_.cand_src;
        const int64_t ldcand = cmax_ / c_.cand_bs + 2;
        IdxScoreA s;
        s.q = iq; s.k = kvs_->idxk.as<bf16_t>(); s.wt = wt; s.M = T; s.H = IH; s.D = ID; s.ncomp = ncomp;
        s.ratio = L.ratio; s.pos0 = p0; s.cand = uses_cand ? cand_cur_ : nullptr; s.ldcand = ldcand;
        s.score = score_.as<float>(); s.lds = cmax_;
        index_score(s, st);
        if (L.id == c_.cand_src)
          candidate_blocks(score_.as<float>(), cmax_, T, ncomp, L.ratio, p0, c_.cand_bs, c_.cand_blocks,
                           cand_cur_, ldcand, cscr_.as<float>(), st);
        nc_ = std::min(c_.idx_topk, ncomp);
        topk_sorted(score_.as<float>(), cmax_, T, ncomp, nc_, tk_cur_, c_.idx_topk, st);
        if (T == 1) ddump("score", L.id, score_.get(), (size_t)ncomp * 4), ddump("topk", L.id, tk_cur_, (size_t)nc_ * 4);
        if (getenv("KORAT_DS4_SUBDUMP")) {
          std::vector<float> sc((size_t)T * ncomp);
          HIP_CHECK(hipMemcpy2DAsync(sc.data(), ncomp * 4, score_.get(), cmax_ * 4, ncomp * 4, T, hipMemcpyDeviceToHost, st));
          std::vector<int> ti((size_t)T * c_.idx_topk);
          HIP_CHECK(hipMemcpyAsync(ti.data(), tk_cur_, ti.size() * 4, hipMemcpyDeviceToHost, st));
          HIP_CHECK(hipStreamSynchronize(st));
          // appended per call: int32 {p0, T, ncomp} then the rows (scores [T][ncomp], top-k [T][idx_topk])
          const int32_t hd[3] = {p0, T, ncomp}, hk[3] = {p0, T, c_.idx_topk};
          FILE* f = fopen(strf("%s/score%d.f32", getenv("KORAT_DS4_SUBDUMP"), L.id).c_str(), "ab");
          fwrite(hd, 4, 3, f); fwrite(sc.data(), 4, sc.size(), f); fclose(f);
          f = fopen(strf("%s/topk%d.i32", getenv("KORAT_DS4_SUBDUMP"), L.id).c_str(), "ab");
          fwrite(hk, 4, 3, f); fwrite(ti.data(), 4, ti.size(), f); fclose(f);
          dbg_dump("iq", L.id, iq, T, IH * ID);
          dbg_dump("wt", L.id, wt, T, IH);
        }
      } else {
        nc_ = 0;
        HIP_CHECK(hipMemsetAsync(tk_cur_, 0xff, (size_t)T * c_.idx_topk * 4, st));  // no entries (-1) for later readers
      }
      prof("attn.index");
    }
    nc = nc_;
  }
  AttnA aa;
  aa.q = q; aa.ring = L.ring.as<bf16_t>(); aa.R = R_; aa.win = c_.window;
  aa.comp = L.ratio ? kvs_->comp.as<bf16_t>() : nullptr;
  aa.cidx = tk_cur_; aa.nc = nc; aa.ldc = c_.idx_topk;
  aa.sink = L.sink.as<float>(); aa.M = T; aa.H = H; aa.D = HD; aa.pos0 = p0;
  aa.scale = 1.0f / std::sqrt((float)HD);
  aa.pf_len = pf_len_;
  aa.mma = attn_mma_ && T > 1;  // one-row calls keep the per-lane chains of the fused decode path
  bf16_t* o = ao_.as<bf16_t>();
  aa.out = o;
  sparse_attn(aa, st);
  prof("attn.core");
  dbg_dump("o", L.id, o, T, H * HD);
  rope(o, (int64_t)H * HD, T, H, HD, freq, p0, 1, nullptr, true, st);
  const int OA = c_.o_groups * c_.o_lora;
  lin_q(L.wo_a, o, (int64_t)H * HD, T, o, oa_.as<bf16_t>(), nullptr, OA, c_.o_lora);
  dbg_dump("oa", L.id, oa_.as<bf16_t>(), T, OA);
  if (T == 1) ddump("oa", L.id, oa_.get(), (size_t)OA * 2);
  lin_q(L.wo_b, oa_.as<bf16_t>(), OA, T, oaq_.as<bf16_t>(), y_.as<bf16_t>(), nullptr, D);
  prof("attn.out");
}

// completed compressed groups g0 .. g0 + ng - 1 (latents normed in lat): index keys, then RoPE + FP4 of both
void Model::compress_tail(Layer& L, int, int g0, int ng, bf16_t* lat) {
  if (ng <= 0) return;
  const hipStream_t st = st_main();
  const int HD = c_.head_dim, r = L.ratio;
  const float* freq = L.ratio ? dfreq1_.as<float>() : dfreq0_.as<float>();
  bf16_t* ik = L.idxk.as<bf16_t>() + (size_t)g0 * c_.idx_dim;
  lin(L.i_wk, lat, HD, ng, ik, nullptr, c_.idx_dim);
  rmsnorm(ik, c_.idx_dim, ng, c_.idx_dim, L.i_knorm.as<float>(), c_.eps, ik, c_.idx_dim, st);
  rope(ik, c_.idx_dim, ng, 1, c_.idx_dim, freq, g0 * r, r, nullptr, false, st);
  fp4_quant(ik, c_.idx_dim, ng, c_.idx_dim, false, st);
  rope(lat, HD, ng, 1, HD, freq, g0 * r, r, nullptr, false, st);
  fp4_quant(lat, HD, ng, HD, true, st);
}

// ---------------------------------------------------------------------------------------------- MoE
void Model::moe(Layer& L, int T) {
  const hipStream_t st = st_main();
  const int D = c_.dim, F = c_.inter, E = c_.experts, k = c_.topk;
  bf16_t* x = x_.as<bf16_t>();
  act_quant(x, nullptr, D, T, D, xq_.as<bf16_t>(), D, st);
  // decode: the routing goes to the host in one pinned copy
  const bool small = T <= 8;
  int* ridx = small ? rpk_.as<int>() : ridx_.as<int>();
  float* rw = small ? (float*)(rpk_.as<int>() + 8 * k) : rw_.as<float>();
  int* pidx = small ? rpk_.as<int>() + 16 * k : pidx_.as<int>();
  float* lg = logits_.as<float>();
  lin(L.gate, x, D, T, nullptr, lg, E);
  moe_route(lg, L.gate_bias.as<float>(), T, E, k, c_.route_scale, ridx, rw, st);
  // pre-gating: the next layer's router on this layer's ffn input predicts its experts (decode only)
  const bool pre = prefetch_ && T <= 8 && L.id + 1 - f0_ < nl_;
  if (pre) {
    Layer& N = L_[L.id + 1 - f0_];
    lin(N.gate, x, D, T, nullptr, lg, E);
    moe_route(lg, N.gate_bias.as<float>(), T, E, k, c_.route_scale, pidx, pw_.as<float>(), st);
  }
  h_idx_.resize((size_t)T * k);
  h_w_.resize((size_t)T * k);
  h_pidx_.resize((size_t)T * k);
  if (small) {
    HIP_CHECK(hipMemcpyAsync(h_rpk_, rpk_.get(), (size_t)3 * 8 * k * 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipEventRecord(rev_, st));
  } else {
    HIP_CHECK(hipMemcpyAsync(h_idx_.data(), ridx_.get(), (size_t)T * k * 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(h_w_.data(), rw_.get(), (size_t)T * k * 4, hipMemcpyDeviceToHost, st));
    if (pre) HIP_CHECK(hipMemcpyAsync(h_pidx_.data(), pidx_.get(), (size_t)T * k * 4, hipMemcpyDeviceToHost, st));
  }
  prof("moe.route");
  // the shared expert needs no routing: the GPU runs it while the host waits for the routing and plans the experts
  bf16_t* gu = gu_.as<bf16_t>();
  lin(L.sh13, xq_.as<bf16_t>(), D, T, gu, nullptr, 2 * F);
  swiglu_quant(gu, gu + F, int64_t(2) * F, T, F, c_.swiglu_limit, nullptr, hq_.as<bf16_t>(), F, st);
  lin(L.sh2, hq_.as<bf16_t>(), F, T, so_.as<bf16_t>(), nullptr, D);
  float* yf = yf_.as<float>();
  HIP_CHECK(hipMemsetAsync(yf, 0, (size_t)T * D * 4, st));
  prof("moe.shared");
  if (small) {
    HIP_CHECK(hipEventSynchronize(rev_));
    memcpy(h_idx_.data(), h_rpk_, (size_t)T * k * 4);
    memcpy(h_w_.data(), h_rpk_ + 8 * k, (size_t)T * k * 4);
    if (pre) memcpy(h_pidx_.data(), h_rpk_ + 16 * k, (size_t)T * k * 4);
  } else {
    HIP_CHECK(hipStreamSynchronize(st));
  }
  if (fixed_experts_) {  // timing tests only: experts 0..k-1 everywhere (all VRAM hits once warm, no NVMe)
    for (int t = 0; t < T; t++)
      for (int j = 0; j < k; j++) h_idx_[(size_t)t * k + j] = h_pidx_[(size_t)t * k + j] = j;
  }
  // the next layer's predicted experts (best first) are read in the NVMe idle window after this layer's misses
  if (pre) ex_->set_idle_prefetch(L.id + 1, h_pidx_.data(), k, prefetch_);
  if (trace_) {
    for (int t = 0; t < T; t++) {
      int32_t rec[2] = {pos_cur_ + t, L.id};
      fwrite(rec, 4, 2, trace_);
      std::vector<int16_t> e(k);
      for (int j = 0; j < k; j++) e[j] = (int16_t)h_idx_[(size_t)t * k + j];
      fwrite(e.data(), 2, k, trace_);
    }
  }
  ex_->set_now(pos_cur_ + T - 1);
  ex_->forward(L.id, xq_.as<bf16_t>(), D, h_idx_.data(), h_w_.data(), T, yf, D);
  // expert sum, then the shared expert (the order the official code adds them)
  add_bf16_f32(so_.as<bf16_t>(), D, nullptr, T, D, yf, D, st);
  f32_to_bf16_rows(yf, D, T, D, y_.as<bf16_t>(), D, st);
  prof("moe.experts");
}

// KORAT_DS4_SUBDUMP=dir: append bf16 rows of sublayer inputs / outputs as fp32 (<name><layer>.f32)
void Model::dbg_dump(const char* name, int l, const bf16_t* x, int T, int N) {
  static const char* dir = getenv("KORAT_DS4_SUBDUMP");
  if (!dir) return;
  std::vector<bf16_t> hb((size_t)T * N);
  HIP_CHECK(hipMemcpyAsync(hb.data(), x, hb.size() * 2, hipMemcpyDeviceToHost, st_main()));
  HIP_CHECK(hipStreamSynchronize(st_main()));
  std::vector<float> v(hb.size());
  for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(hb[i]);
  FILE* f = fopen(strf("%s/%s%d.f32", dir, name, l).c_str(), "ab");
  if (!f) FAIL("subdump");
  fwrite(v.data(), 4, v.size(), f);
  fclose(f);
}

// KORAT_DS4_DDUMP=dir and KORAT_DS4_DDUMP_POS=p: raw bytes of decode-step tensors at position p (both paths)
void Model::ddump(const char* name, int l, const void* x, size_t bytes) {
  static const char* dir = getenv("KORAT_DS4_DDUMP");
  static const int pos = getenv("KORAT_DS4_DDUMP_POS") ? atoi(getenv("KORAT_DS4_DDUMP_POS")) : -1;
  if (!dir || pos_cur_ != pos || !x) return;
  std::vector<uint8_t> hb(bytes);
  HIP_CHECK(hipMemcpyAsync(hb.data(), x, bytes, hipMemcpyDeviceToHost, st_main()));
  HIP_CHECK(hipStreamSynchronize(st_main()));
  FILE* f = fopen(strf("%s/%s.%d", dir, name, l).c_str(), "wb");
  if (!f) FAIL("ddump");
  fwrite(hb.data(), 1, bytes, f);
  fclose(f);
}

// ---------------------------------------------------------------------------------------------- one-token decode
// The same operations as layer_fwd(T = 1) in ~12 launches per layer (kernels in arch/ds4_dec.hip):
//   hc step (previous layer's MoE added here) | attention inputs (wq_a, wkv, compressor; q / kv norms, kv rope +
//   quant + ring in its last workgroup; the hc step's sinkhorn beside them) | wq_b (+ q rope) [+ indexer] |
//   attention (+ inverse rope) | wo_a | wo_b | hc step | routers (+ top-k in the last workgroup; sinkhorn beside) |
//   shared w1|w3 (+ SwiGLU + act_quant) | shared w2 | experts (w1|w3 + SwiGLU + act_quant, w2; up to 8 per launch)
// Every rounding point and every fp32 order is the separate kernels' one: the outputs are bit-identical to
// layer_fwd's (KORAT_DS4_DEC=old). Only KORAT_DS4_HC_SLICES=40 / 80 changes the mixes' summation order.
void Model::hc_step(int post, const bf16_t* y, const float* post_prev, const float* comb_prev, const Layer* L, int which,
                    float* pre, float* post_o, float* comb, const float* pre_x, const float* w, bf16_t* x, bf16_t* xq,
                    bool post_only) {
  if (fin_pend_.mix) FAIL("hc step: the previous finish was not run");
  HcDecA a;
  a.h = h_.as<bf16_t>();
  a.h_out = h2_.as<bf16_t>();
  a.D = c_.dim;
  a.post = post;
  a.y = y;
  if (post == 2) {
    a.neo = c_.topk;
    for (int j = 0; j < c_.topk; j++) a.eo[j] = ex_->eo(j);
    a.so = so_.as<bf16_t>();
  }
  a.post_prev = post_prev;
  a.comb_prev = comb_prev;
  a.post_only = post_only;
  if (L) {
    a.fn = L->hc_fn[which].as<float>();
    a.scale = L->hc_scale[which].as<float>();
    a.base = L->hc_base[which].as<float>();
  }
  a.eps = c_.eps;
  a.hc_eps = c_.hc_eps;
  a.iters = c_.sinkhorn;
  a.pre = pre;
  a.post_o = post_o;
  a.comb = comb;
  if (!post_only) {
    a.pre_x = pre_x;
    a.w = w;
    a.x = x;
    a.xq = xq;
  }
  a.slices = hc_slices_;
  a.part = hcs_.as<float>();
  a.v = hcs_.as<float>() + (size_t)hc_slices_ * 25;
  a.counter = cnt_.as<unsigned>();
  if (L && !post_only) {  // the finish runs beside the next GEMV group (attention inputs / routers)
    a.mix_out = mixb_.as<float>();
    HcFin& f = fin_pend_;
    f.mix = a.mix_out; f.scale = a.scale; f.base = a.base; f.eps = a.eps; f.hc_eps = a.hc_eps; f.iters = a.iters;
    f.D = a.D; f.pre = pre; f.post = post_o; f.comb = comb;
  }
  hc_dec(a, st_main());
  if (post) std::swap(h_, h2_);
}

void Model::attention_dec(Layer& L) {
  const hipStream_t st = st_main();
  const int D = c_.dim, HD = c_.head_dim, H = c_.heads, p0 = pos_cur_;
  const float* freq = L.ratio ? dfreq1_.as<float>() : dfreq0_.as<float>();
  bf16_t* x = x_.as<bf16_t>();
  // attention inputs: wq_a, wkv (act_quant on the fly), the compressor's rows (plain x) in one launch
  GGemv g;
  g.fin = take_fin();
  {
    GSeg& a = g.s[g.n++];
    a.w = L.wq_a.d; a.x = x; a.qx = true; a.ob = qa_.as<bf16_t>();
    GSeg& b = g.s[g.n++];
    b.w = L.wkv.d; b.x = x; b.qx = true; b.ob = kv_.as<bf16_t>();
  }
  int g0 = 0, g1 = 0, pend = 0;
  bf16_t* lat = nullptr;
  if (L.ratio && L.kv_src) {
    kvs_ = &L;
    const int r = L.ratio;
    g0 = L.comp_len;
    g1 = (p0 + 1) / r;
    if (g1 > cmax_ / r + 8) FAIL("context %d exceeds --ctx %d", p0 + 1, cmax_);
    lat = L.comp.as<bf16_t>() + (size_t)g0 * HD;
    GSeg& a = g.s[g.n++];
    a.w = L.c_wkv.d; a.x = x;
    if (r == 1) {
      a.ob = lat;
    } else {  // the raw row lands next to the pending one (craw rows: kv 0, 1, score 0, 1)
      pend = L.craw_first >= 0 ? 1 : 0;
      if (p0 - pend != g0 * r) FAIL("compressor state: first %d, groups %d", p0 - pend, g0);
      a.of = L.craw.as<float>() + (size_t)pend * HD;
      GSeg& b = g.s[g.n++];
      b.w = L.c_wgate.d; b.x = x; b.of = L.craw.as<float>() + (size_t)(2 + pend) * HD;
    }
  }
  g.tail = GT_ATTN_IN;
  g.ta.qa = qa_.as<bf16_t>(); g.ta.qnorm = L.q_norm.as<float>(); g.ta.qr = qr_.as<bf16_t>(); g.ta.qdim = c_.q_lora;
  g.ta.kv = kv_.as<bf16_t>(); g.ta.kvnorm = L.kv_norm.as<float>(); g.ta.freq = freq; g.ta.pos = p0; g.ta.kvdim = HD;
  g.ta.ring_row = L.ring.as<bf16_t>() + (size_t)(p0 % R_) * HD;
  g.ta.eps = c_.eps;
  g.counter = cnt_.as<unsigned>() + 1;
  rt::ds4::gemv_group(g, st);
  prof("attn.in");
  ddump("kv", L.id, kv_.get(), HD * 2);
  ddump("qr", L.id, qr_.get(), c_.q_lora * 2);
  if (L.ratio && L.kv_src) {
    const int ng = g1 - g0;
    if (L.ratio == 1) {
      rmsnorm(lat, HD, ng, HD, L.c_norm.as<float>(), c_.eps, lat, HD, st);
    } else {
      float* cr = L.craw.as<float>();
      if (ng > 0) compress_pool(cr, cr + 2 * HD, HD, p0 - pend, g0, ng, HD, L.c_norm.as<float>(), c_.eps, lat, st);
      L.craw_first = ng > 0 ? -1 : p0;
    }
    compress_tail(L, 1, g0, ng, lat);
    if (ng > 0)
      ddump("lat", L.id, lat, (size_t)ng * HD * 2),
          ddump("idxk", L.id, L.idxk.as<bf16_t>() + (size_t)g0 * c_.idx_dim, (size_t)ng * c_.idx_dim * 2);
    L.comp_len = g1;
    prof("attn.compress");
  }
  // wq_b (+ q rope) and the indexer's wq_b in one launch
  bf16_t* q = q_.as<bf16_t>();
  int nc = 0;
  const int ncomp = L.ratio ? (kvs_ ? kvs_->comp_len : -1) : 0;
  if (L.ratio && !kvs_) FAIL("layer %d: no kv source", L.id);
  const bool idx = L.ratio && L.idx_src && ncomp > 0;
  {
    GGemv gq;
    GSeg& a = gq.s[gq.n++];
    a.w = L.wq_b.d; a.x = qr_.as<bf16_t>(); a.qx = true; a.epi = GE_ROPE; a.pos = p0; a.freq = freq; a.ob = q;
    if (idx) {
      GSeg& b = gq.s[gq.n++];
      b.w = L.i_wq_b.d; b.x = qr_.as<bf16_t>(); b.qx = true; b.ob = iq_.as<bf16_t>();
    }
    rt::ds4::gemv_group(gq, st);
  }
  prof("attn.qb");
  ddump("q", L.id, q, (size_t)H * HD * 2);
  if (L.ratio) {
    if (L.idx_src) {
      if (idx) {
        const int IH = c_.idx_heads, ID = c_.idx_dim;
        GGemv gw;
        GSeg& a = gw.s[gw.n++];
        a.w = L.i_wproj.d; a.x = x; a.ob = wt_.as<bf16_t>();
        rt::ds4::gemv_group(gw, st);
        const bool uses_cand = c_.cand_src >= 0 && L.id > c_.cand_src;
        const int64_t ldcand = cmax_ / c_.cand_bs + 2;
        IdxScoreA s;
        s.q = iq_.as<bf16_t>(); s.k = kvs_->idxk.as<bf16_t>(); s.wt = wt_.as<bf16_t>(); s.M = 1; s.H = IH; s.D = ID;
        s.ncomp = ncomp; s.ratio = L.ratio; s.pos0 = p0; s.cand = uses_cand ? cand_cur_ : nullptr; s.ldcand = ldcand;
        s.score = score_.as<float>(); s.lds = cmax_;
        s.qfreq = freq; s.wt_scale = 1.0f / std::sqrt((float)(ID * IH));
        index_score(s, st);
        if (L.id == c_.cand_src)
          candidate_blocks(score_.as<float>(), cmax_, 1, ncomp, L.ratio, p0, c_.cand_bs, c_.cand_blocks, cand_cur_,
                           ldcand, cscr_.as<float>(), st);
        nc_ = std::min(c_.idx_topk, ncomp);
        topk_sorted(score_.as<float>(), cmax_, 1, ncomp, nc_, tk_cur_, c_.idx_topk, st);
        ddump("score", L.id, score_.get(), (size_t)ncomp * 4), ddump("topk", L.id, tk_cur_, (size_t)nc_ * 4);
      } else {
        nc_ = 0;
      }
      prof("attn.index");
    }
    nc = nc_;
  }
  AttnA aa;
  aa.q = q; aa.ring = L.ring.as<bf16_t>(); aa.R = R_; aa.win = c_.window;
  aa.comp = L.ratio ? kvs_->comp.as<bf16_t>() : nullptr;
  aa.cidx = tk_cur_; aa.nc = nc; aa.ldc = c_.idx_topk;
  aa.sink = L.sink.as<float>(); aa.M = 1; aa.H = H; aa.D = HD; aa.pos0 = p0;
  aa.scale = 1.0f / std::sqrt((float)HD);
  aa.pf_len = pf_len_;
  aa.rope_inv = freq;
  aa.out = ao_.as<bf16_t>();
  aa.scratch = asc_.as<float>();
  sparse_attn_dec(aa, st);
  prof("attn.core");
  {
    GGemv go;
    GSeg& a = go.s[go.n++];
    a.w = L.wo_a.d; a.x = ao_.as<bf16_t>(); a.xgrp = c_.o_lora; a.qx = true; a.ob = oa_.as<bf16_t>();
    rt::ds4::gemv_group(go, st);
    ddump("oa", L.id, oa_.get(), (size_t)c_.o_groups * c_.o_lora * 2);
    GGemv gb;
    GSeg& b = gb.s[gb.n++];
    b.w = L.wo_b.d; b.x = oa_.as<bf16_t>(); b.qx = true; b.ob = y_.as<bf16_t>();
    rt::ds4::gemv_group(gb, st);
  }
  (void)D;
  prof("attn.out");
}

void Model::moe_dec(Layer& L) {
  const hipStream_t st = st_main();
  const int E = c_.experts, k = c_.topk, F = c_.inter;
  int* ridx = rpk_.as<int>();
  float* rw = (float*)(rpk_.as<int>() + 8 * k);
  int* pidx = rpk_.as<int>() + 16 * k;
  float* lg = logits_.as<float>();
  // this layer's router and the next one's (pre-gating) on x, top-k of both in the last workgroup
  const bool pre = prefetch_ && L.id + 1 - f0_ < nl_;
  {
    GGemv g;
    g.fin = take_fin();
    GSeg& a = g.s[g.n++];
    a.w = L.gate.d; a.x = x_.as<bf16_t>(); a.of = lg;
    g.tail = GT_ROUTE;
    g.tr.logits = lg; g.tr.bias[0] = L.gate_bias.as<float>(); g.tr.idx[0] = ridx; g.tr.w[0] = rw;
    g.tr.n = 1; g.tr.E = E; g.tr.k = k; g.tr.scale = c_.route_scale;
    if (pre) {
      Layer& N = L_[L.id + 1 - f0_];
      GSeg& b = g.s[g.n++];
      b.w = N.gate.d; b.x = x_.as<bf16_t>(); b.of = lg + E;
      g.tr.bias[1] = N.gate_bias.as<float>(); g.tr.idx[1] = pidx; g.tr.w[1] = pw_.as<float>(); g.tr.n = 2;
    }
    g.counter = cnt_.as<unsigned>() + 2;
    rt::ds4::gemv_group(g, st);
  }
  HIP_CHECK(hipMemcpyAsync(h_rpk_, rpk_.get(), (size_t)3 * 8 * k * 4, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipEventRecord(rev_, st));
  prof("moe.route");
  // the shared expert while the host waits for the routing: w1|w3 with the SwiGLU on their outputs, w2 with act_quant
  {
    GGemv g;
    GSeg& a = g.s[g.n++];
    a.w = L.sh13.d; a.x = xq_.as<bf16_t>(); a.epi = GE_SWIGLU; a.lim = c_.swiglu_limit; a.ob = hq_.as<bf16_t>();
    g.tail = GT_QUANT;
    g.counter = cnt_.as<unsigned>() + 3;
    rt::ds4::gemv_group(g, st);
    GGemv g2;
    GSeg& b = g2.s[g2.n++];
    b.w = L.sh2.d; b.x = hq_.as<bf16_t>(); b.ob = so_.as<bf16_t>();  // act-quantised by the tail above
    rt::ds4::gemv_group(g2, st);
  }
  (void)F;
  prof("moe.shared");
  HIP_CHECK(hipEventSynchronize(rev_));
  h_idx_.assign(h_rpk_, h_rpk_ + k);
  h_w_.assign((float*)(h_rpk_ + 8 * k), (float*)(h_rpk_ + 8 * k) + k);
  h_pidx_.assign(h_rpk_ + 16 * k, h_rpk_ + 17 * k);
  if (fixed_experts_)
    for (int j = 0; j < k; j++) h_idx_[j] = h_pidx_[j] = j;
  if (pre) ex_->set_idle_prefetch(L.id + 1, h_pidx_.data(), k, prefetch_);
  if (trace_) {
    int32_t rec[2] = {pos_cur_, L.id};
    fwrite(rec, 4, 2, trace_);
    std::vector<int16_t> e(k);
    for (int j = 0; j < k; j++) e[j] = (int16_t)h_idx_[j];
    fwrite(e.data(), 2, k, trace_);
  }
  ex_->set_now(pos_cur_);
  ex_->forward_dec(L.id, xq_.as<bf16_t>(), h_idx_.data(), h_w_.data());
  moe_pend_ = true;
  prof("moe.experts");
}

void Model::layer_dec(Layer& L) {
  if (L.engram && eg_) {  // the engram goes onto the residual streams after the previous MoE output
    if (moe_pend_) hc_step(2, nullptr, fpost_.as<float>(), fcomb_.as<float>(), nullptr, 0, nullptr, nullptr, nullptr,
                           nullptr, nullptr, nullptr, nullptr, true);
    moe_pend_ = false;
    engram_rows(L, 1);
  }
  hc_step(moe_pend_ ? 2 : 0, nullptr, fpost_.as<float>(), fcomb_.as<float>(), &L, 0, apre_.as<float>(),
          apost_.as<float>(), acomb_.as<float>(), pre_mix_.as<float>(), L.attn_norm.as<float>(), x_.as<bf16_t>(), nullptr,
          false);
  moe_pend_ = false;
  prof("hc");
  ddump("ain", L.id, x_.get(), c_.dim * 2);
  attention_dec(L);
  ddump("aout", L.id, y_.get(), c_.dim * 2);
  hc_step(1, y_.as<bf16_t>(), apost_.as<float>(), acomb_.as<float>(), &L, 1, fpre_.as<float>(), fpost_.as<float>(),
          fcomb_.as<float>(), apre_.as<float>(), L.ffn_norm.as<float>(), x_.as<bf16_t>(), xq_.as<bf16_t>(), false);
  prof("hc");
  ddump("fin", L.id, x_.get(), c_.dim * 2);
  moe_dec(L);
  std::swap(pre_mix_, fpre_);
}

// ---------------------------------------------------------------------------------------------- layer / forward
// engram of a token-major chunk on h_ (rows read into the pinned buffer in the background by run_chunk)
void Model::engram_rows(Layer& L, int T) {
  const hipStream_t st = st_main();
  const int D = c_.dim;
  bf16_t* h = h_.as<bf16_t>();
  const int li = eg_->index_of(L.id);
  const size_t nrow = (size_t)T * Engram::kCols;
  uint8_t* hw = (uint8_t*)h_pin_ + (size_t)chunk_ * D * 2;
  auto& rb = eng_rows_[li];
  rb.fut.get();  // rows read in the background since the chunk started
  HIP_CHECK(hipStreamSynchronize(st));  // the pinned staging area may still feed an earlier copy
  memcpy(hw, rb.w.data(), nrow * (Engram::kDim + Engram::kDim / 32));
  uint8_t* dw = (uint8_t*)oa_.get();  // scratch: rows (fits: C*24*264 <= C*8192*2)
  HIP_CHECK(hipMemcpyAsync(dw, hw, nrow * (Engram::kDim + Engram::kDim / 32), hipMemcpyHostToDevice, st));
  bf16_t* e = ao_.as<bf16_t>();  // [T][6144]
  engram_dequant(dw, dw + nrow * Engram::kDim, (int)nrow, e, st);
  act_quant(e, nullptr, Engram::kCols * Engram::kDim, T, Engram::kCols * Engram::kDim, e, Engram::kCols * Engram::kDim, st);
  bf16_t* kvb = q_.as<bf16_t>();  // [T][5 D]
  lin(L.e_wkv, e, Engram::kCols * Engram::kDim, T, kvb, nullptr, int64_t(5) * D);
  if (getenv("KORAT_DS4_SUBDUMP")) dbg_dump("pre_eng", L.id, h, T, 4 * D);
  engram_gate(h, kvb, L.e_w.as<float>(), T, D, c_.eps, st);
  if (getenv("KORAT_DS4_SUBDUMP")) dbg_dump("post_eng", L.id, h, T, 4 * D);
  HIP_CHECK(hipStreamSynchronize(st));
  prof("engram");
}

void Model::layer_fwd(Layer& L, int T) {
  const hipStream_t st = st_main();
  const int D = c_.dim, nsl = hc_mix_slices(D);
  bf16_t* h = h_.as<bf16_t>();
  if (L.engram && eg_) engram_rows(L, T);
  float* part = part_.as<float>();
  hc_mix_partial(h, T, D, L.hc_fn[0].as<float>(), part, st);
  hc_finish(part, T, D, nsl, L.hc_scale[0].as<float>(), L.hc_base[0].as<float>(), c_.eps, c_.hc_eps, c_.sinkhorn,
            apre_.as<float>(), apost_.as<float>(), acomb_.as<float>(), st);
  hc_pre_norm(h, pre_mix_.as<float>(), T, D, L.attn_norm.as<float>(), c_.eps, x_.as<bf16_t>(), st);
  prof("hc");
  dbg_dump("ain", L.id, x_.as<bf16_t>(), T, D);
  if (T == 1) ddump("ain", L.id, x_.get(), D * 2);
  attention(L, T);
  dbg_dump("aout", L.id, y_.as<bf16_t>(), T, D);
  if (T == 1) ddump("aout", L.id, y_.get(), D * 2);
  hc_post(h, y_.as<bf16_t>(), apost_.as<float>(), acomb_.as<float>(), T, D, st);
  hc_mix_partial(h, T, D, L.hc_fn[1].as<float>(), part, st);
  hc_finish(part, T, D, nsl, L.hc_scale[1].as<float>(), L.hc_base[1].as<float>(), c_.eps, c_.hc_eps, c_.sinkhorn,
            fpre_.as<float>(), fpost_.as<float>(), fcomb_.as<float>(), st);
  hc_pre_norm(h, apre_.as<float>(), T, D, L.ffn_norm.as<float>(), c_.eps, x_.as<bf16_t>(), st);
  prof("hc");
  dbg_dump("fin", L.id, x_.as<bf16_t>(), T, D);
  if (T == 1) ddump("fin", L.id, x_.get(), D * 2);
  moe(L, T);
  dbg_dump("fout", L.id, y_.as<bf16_t>(), T, D);
  hc_post(h, y_.as<bf16_t>(), fpost_.as<float>(), fcomb_.as<float>(), T, D, st);
  std::swap(pre_mix_, fpre_);
  prof("hc");
}

void Model::run_chunk(const int* toks, int T, bool want_all, std::vector<float>* all_logits,
                      std::vector<float>* last_logits) {
  const hipStream_t st = st_main();
  const int D = c_.dim;
  // embeddings (host gather from the mapping)
  bf16_t* he = (bf16_t*)h_pin_;
  for (int t = 0; t < T; t++) memcpy(he + (size_t)t * D, emb_ + (size_t)toks[t] * D * 2, (size_t)D * 2);
  HIP_CHECK(hipMemcpyAsync(emb_d_.get(), he, (size_t)T * D * 2, hipMemcpyHostToDevice, st));
  if (f0_ == 0) hc_expand(emb_d_.as<bf16_t>(), T, D, h_.as<bf16_t>(), st);
  if (f0_ > 0) {  // layer-range mode: the residual stream and pre-mix of layer f0's input come from files
    if (in_h_.empty()) {
      auto rd = [](const std::string& p) {
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) FAIL("cannot open %s", p.c_str());
        fseek(f, 0, SEEK_END);
        std::vector<float> v(ftell(f) / 4);
        fseek(f, 0, SEEK_SET);
        if (fread(v.data(), 4, v.size(), f) != v.size()) FAIL("read %s", p.c_str());
        fclose(f);
        return v;
      };
      in_h_ = rd(o_.input + ".h.f32");
      in_pre_ = rd(o_.input + ".pre.f32");
    }
    std::vector<bf16_t> hb((size_t)T * 4 * D);
    for (size_t i = 0; i < hb.size(); i++) hb[i] = f2bf(in_h_.at((size_t)len_ * 4 * D + i));
    HIP_CHECK(hipMemcpyAsync(h_.get(), hb.data(), hb.size() * 2, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipStreamSynchronize(st));
  }
  if (eg_) {
    eg_->hash(toks, T, eng_ids_);
    // read every engram layer's rows now, in the background (layer 0 runs meanwhile)
    const int nlay = eg_->n_layers();
    const size_t nrow = (size_t)T * Engram::kCols;
    eng_rows_.resize(nlay);
    for (int li = 0; li < nlay; li++) {
      auto& b = eng_rows_[li];
      b.ids.resize(nrow);
      for (int t = 0; t < T; t++)
        for (int j = 0; j < Engram::kCols; j++)
          b.ids[(size_t)t * Engram::kCols + j] = eng_ids_[((size_t)t * nlay + li) * Engram::kCols + j];
      b.w.resize(nrow * Engram::kDim + nrow * (Engram::kDim / 32));
      b.fut = std::async(std::launch::async, [this, li, nrow] {
        auto& bb = eng_rows_[li];
        eg_->read_rows(li, bb.ids.data(), 1, (int)nrow, bb.w.data(), bb.w.data() + nrow * Engram::kDim);
      });
    }
  }
  // identity pre-mix for layer 0
  std::vector<float> pm((size_t)T * 4, 0.f);
  for (int t = 0; t < T; t++) pm[(size_t)t * 4] = 1.f;
  if (f0_ > 0) pm.assign(in_pre_.begin() + (size_t)len_ * 4, in_pre_.begin() + (size_t)(len_ + T) * 4);
  HIP_CHECK(hipMemcpyAsync(pre_mix_.get(), pm.data(), pm.size() * 4, hipMemcpyHostToDevice, st));
  HIP_CHECK(hipStreamSynchronize(st));
  prof_start();
  kvs_ = nullptr;
  pos_cur_ = len_;
  tk_cur_ = tk_.as<int>();
  cand_cur_ = cand_.as<uint8_t>();
  const bool dec = T == 1 && dec_fused_ && dump_h_.empty() && !getenv("KORAT_DS4_SUBDUMP");
  moe_pend_ = false;
  for (int l = 0; l < nl_; l++) {
    if (dec) layer_dec(L_[l]);
    else layer_fwd(L_[l], T);
    if (!dump_h_.empty()) {
      std::vector<float> hv((size_t)T * 4 * D);
      std::vector<bf16_t> hb((size_t)T * 4 * D);
      HIP_CHECK(hipMemcpyAsync(hb.data(), h_.get(), hb.size() * 2, hipMemcpyDeviceToHost, st));
      HIP_CHECK(hipStreamSynchronize(st));
      for (size_t i = 0; i < hb.size(); i++) hv[i] = bf2f(hb[i]);
      dump_h_[l].insert(dump_h_[l].end(), hv.begin(), hv.end());
    }
  }
  len_ += T;
  tokens_.insert(tokens_.end(), toks, toks + T);
  const bool head = nl_ == c_.layers && (want_all || last_logits);
  if (moe_pend_) {  // the last layer's MoE output: added by the final norm's hc step (or alone)
    if (head)
      hc_step(2, nullptr, fpost_.as<float>(), fcomb_.as<float>(), nullptr, 0, nullptr, nullptr, nullptr,
              pre_mix_.as<float>(), final_norm_.as<float>(), x_.as<bf16_t>(), nullptr, false);
    else
      hc_step(2, nullptr, fpost_.as<float>(), fcomb_.as<float>(), nullptr, 0, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, true);
  }
  if (!head) {
    moe_pend_ = false;
    return;
  }
  // final collapse + norm + head
  const int rows = want_all ? T : 1;
  const int r0 = T - rows;
  bf16_t* xs = x_.as<bf16_t>();
  if (!moe_pend_) {
    hc_pre(h_.as<bf16_t>() + (size_t)r0 * 4 * D, pre_mix_.as<float>() + (size_t)r0 * 4, rows, D, xs, st);
    rmsnorm(xs, D, rows, D, final_norm_.as<float>(), c_.eps, xs, D, st);
  }
  moe_pend_ = false;
  float* lg = logits_.as<float>();
  std::vector<float> lv((size_t)rows * c_.vocab);
  // the head in near-equal pieces of at most kHeadRows rows (logits_ holds that many): no piece is a GEMV-sized one
  // unless the whole call is, so every row gets the same kernel as an unsplit head
  const int np = (rows + kHeadRows - 1) / kHeadRows;
  for (int i = 0, a = 0; i < np; i++) {
    const int n = (rows - a) / (np - i);
    lin(head_, xs + (size_t)a * D, D, n, nullptr, lg, c_.vocab);
    HIP_CHECK(hipMemcpyAsync(lv.data() + (size_t)a * c_.vocab, lg, (size_t)n * c_.vocab * 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    a += n;
  }
  prof("head");
  if (all_logits) all_logits->insert(all_logits->end(), lv.begin(), lv.end());
  if (last_logits) last_logits->assign(lv.end() - c_.vocab, lv.end());
}

void Model::forward(const std::vector<int>& tokens, std::vector<float>* last_logits, std::vector<float>* all_logits) {
  const int n = (int)tokens.size();
  PinnedStage::Use pin(pin_, pin_bytes_, st_main());  // pinned again if the governor took it while idle
  h_pin_ = (float*)pin.get();
  h_rpk_ = (int*)(pin.get() + rpk_off_);
  if (len_ == 0) pf_len_ = n;  // the official model prefills the prompt in one call, then decodes one token per call
  if (n > chunk_ && n <= maxpf_ && !all_logits && f0_ == 0) {
    run_prefill_lm(tokens.data(), n, last_logits);
    write_dumps();
    return;
  }
  for (int a = 0; a < n; a += chunk_) {
    const int T = std::min(chunk_, n - a);
    const bool last = a + T == n;
    run_chunk(tokens.data() + a, T, all_logits != nullptr, all_logits, last ? last_logits : nullptr);
  }
  write_dumps();
}

void Model::write_dumps() {
  if (!dump_h_.empty()) {
    for (int l = 0; l < nl_; l++) {
      const std::string p = o_.dump_dir + strf("/h%d.f32", f0_ + l);
      FILE* f = fopen(p.c_str(), "ab");
      if (!f) FAIL("cannot write %s", p.c_str());
      fwrite(dump_h_[l].data(), 4, dump_h_[l].size(), f);
      fclose(f);
      dump_h_[l].clear();
    }
  }
}

// ---------------------------------------------------------------------------------------------- layer-major prefill
// The whole prompt goes through one layer at a time: attention in chunk-sized pieces (causal state carries over), the
// MoE once over all tokens, so each expert is read at most once per layer and prompt (instead of once per chunk).
void Model::run_prefill_lm(const int* toks, int T, std::vector<float>* last_logits) {
  const hipStream_t st = st_main();
  const int D = c_.dim, nsl = hc_mix_slices(D), C = chunk_, k = c_.topk, F = c_.inter, E = c_.experts;
  if (T > maxpf_) FAIL("prefill %d > %d", T, maxpf_);
  bf16_t* hA = hA_.as<bf16_t>();
  // embeddings
  for (int a = 0; a < T; a += C) {
    const int n = std::min(C, T - a);
    bf16_t* he = (bf16_t*)h_pin_;
    for (int t = 0; t < n; t++) memcpy(he + (size_t)t * D, emb_ + (size_t)toks[a + t] * D * 2, (size_t)D * 2);
    HIP_CHECK(hipMemcpyAsync(emb_d_.get(), he, (size_t)n * D * 2, hipMemcpyHostToDevice, st));
    hc_expand(emb_d_.as<bf16_t>(), n, D, hA + (size_t)a * 4 * D, st);
    HIP_CHECK(hipStreamSynchronize(st));
  }
  // every engram row of the prompt, read in the background from here (layer 14's behind layers 0..13)
  struct PfRows {
    std::vector<uint8_t> w, s;
    std::future<void> fut;
  };
  std::vector<PfRows> pfr;
  if (eg_) {
    eg_->hash(toks, T, eng_ids_);
    const int nlay = eg_->n_layers();
    pfr.resize(nlay);
    for (int li = 0; li < nlay; li++) {
      const size_t nrow = (size_t)T * Engram::kCols;
      PfRows& r = pfr[li];
      r.w.resize(nrow * Engram::kDim);
      r.s.resize(nrow * (Engram::kDim / 32));
      std::vector<int64_t> ids(nrow);
      for (int t = 0; t < T; t++)
        for (int j = 0; j < Engram::kCols; j++)
          ids[(size_t)t * Engram::kCols + j] = eng_ids_[((size_t)t * nlay + li) * Engram::kCols + j];
      r.fut = std::async(std::launch::async, [this, li, &r, ids = std::move(ids), nrow] {
        eg_->read_rows(li, ids.data(), 1, (int)nrow, r.w.data(), r.s.data());
      });
    }
  }
  {
    std::vector<float> pm((size_t)T * 4, 0.f);
    for (int t = 0; t < T; t++) pm[(size_t)t * 4] = 1.f;
    HIP_CHECK(hipMemcpyAsync(preA_.get(), pm.data(), pm.size() * 4, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipStreamSynchronize(st));
  }
  prof_start();
  kvs_ = nullptr;
  const int64_t ldcand = cmax_ / c_.cand_bs + 2;
  std::vector<int> all_idx;
  std::vector<float> all_w;
  for (int l = 0; l < nl_; l++) {
    Layer& L = L_[l];
    // a prompt of T tokens touches 1 - (1 - 6/384)^T of a layer's experts (98% at T = 256): read whole layers ahead
    if (T >= 256 && !fixed_experts_) {
      ex_->prefetch_layer(L.id);
      if (l + 1 < nl_) ex_->prefetch_layer(L_[l + 1].id);
    }
    for (int a = 0; a < T; a += C) {
      const int n = std::min(C, T - a);
      bf16_t* h = hA + (size_t)a * 4 * D;
      if (L.engram && eg_) {
        const int li = eg_->index_of(L.id);
        const size_t nrow = (size_t)n * Engram::kCols;
        uint8_t* hw = (uint8_t*)h_pin_ + (size_t)C * D * 2;
        uint8_t* hs = hw + nrow * Engram::kDim;
        PfRows& r = pfr[li];
        if (r.fut.valid()) r.fut.get();
        HIP_CHECK(hipStreamSynchronize(st));  // the pinned staging area may still feed an earlier copy
        memcpy(hw, r.w.data() + (size_t)a * Engram::kCols * Engram::kDim, nrow * Engram::kDim);
        memcpy(hs, r.s.data() + (size_t)a * Engram::kCols * (Engram::kDim / 32), nrow * (Engram::kDim / 32));
        prof("engram.read");
        uint8_t* dw = (uint8_t*)oa_.get();
        HIP_CHECK(hipMemcpyAsync(dw, hw, nrow * (Engram::kDim + Engram::kDim / 32), hipMemcpyHostToDevice, st));
        bf16_t* e = ao_.as<bf16_t>();
        engram_dequant(dw, dw + nrow * Engram::kDim, (int)nrow, e, st);
        act_quant(e, nullptr, Engram::kCols * Engram::kDim, n, Engram::kCols * Engram::kDim, e, Engram::kCols * Engram::kDim, st);
        bf16_t* kvb = q_.as<bf16_t>();
        lin(L.e_wkv, e, Engram::kCols * Engram::kDim, n, kvb, nullptr, int64_t(5) * D);
        engram_gate(h, kvb, L.e_w.as<float>(), n, D, c_.eps, st);
        HIP_CHECK(hipStreamSynchronize(st));
        prof("engram");
      }
      float* part = part_.as<float>();
      hc_mix_partial(h, n, D, L.hc_fn[0].as<float>(), part, st);
      hc_finish(part, n, D, nsl, L.hc_scale[0].as<float>(), L.hc_base[0].as<float>(), c_.eps, c_.hc_eps, c_.sinkhorn,
                apre_.as<float>(), apost_.as<float>(), acomb_.as<float>(), st);
      hc_pre_norm(h, preA_.as<float>() + (size_t)a * 4, n, D, L.attn_norm.as<float>(), c_.eps, x_.as<bf16_t>(), st);
      prof("hc");
      pos_cur_ = len_ + a;
      tk_cur_ = tkA_.as<int>() + (size_t)a * c_.idx_topk;
      cand_cur_ = candA_.as<uint8_t>() + (size_t)a * ldcand;
      attention(L, n);
      hc_post(h, y_.as<bf16_t>(), apost_.as<float>(), acomb_.as<float>(), n, D, st);
      hc_mix_partial(h, n, D, L.hc_fn[1].as<float>(), part, st);
      hc_finish(part, n, D, nsl, L.hc_scale[1].as<float>(), L.hc_base[1].as<float>(), c_.eps, c_.hc_eps, c_.sinkhorn,
                preB_.as<float>() + (size_t)a * 4, fpostA_.as<float>() + (size_t)a * 4, fcombA_.as<float>() + (size_t)a * 16, st);
      hc_pre_norm(h, apre_.as<float>(), n, D, L.ffn_norm.as<float>(), c_.eps, xA_.as<bf16_t>() + (size_t)a * D, st);
      prof("hc");
    }
    // MoE over all T tokens
    bf16_t* xA = xA_.as<bf16_t>();
    bf16_t* xqA = xqA_.as<bf16_t>();
    act_quant(xA, nullptr, D, T, D, xqA, D, st);
    float* lg = lgA_.as<float>();
    lin(L.gate, xA, D, T, nullptr, lg, E);
    moe_route(lg, L.gate_bias.as<float>(), T, E, k, c_.route_scale, ridx_.as<int>(), rw_.as<float>(), st);
    all_idx.resize((size_t)T * k);
    all_w.resize((size_t)T * k);
    HIP_CHECK(hipMemcpyAsync(all_idx.data(), ridx_.get(), (size_t)T * k * 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(all_w.data(), rw_.get(), (size_t)T * k * 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    if (fixed_experts_)
      for (int t = 0; t < T; t++)
        for (int j = 0; j < k; j++) all_idx[(size_t)t * k + j] = j;
    prof("moe.route");
    if (trace_) {
      for (int t = 0; t < T; t++) {
        int32_t rec[2] = {len_ + t, L.id};
        fwrite(rec, 4, 2, trace_);
        std::vector<int16_t> e(k);
        for (int j = 0; j < k; j++) e[j] = (int16_t)all_idx[(size_t)t * k + j];
        fwrite(e.data(), 2, k, trace_);
      }
    }
    float* yf = yfA_.as<float>();
    HIP_CHECK(hipMemsetAsync(yf, 0, (size_t)T * D * 4, st));
    ex_->set_now(len_ + T - 1);
    ex_->forward(L.id, xqA, D, all_idx.data(), all_w.data(), T, yf, D);
    prof("moe.experts");
    for (int a = 0; a < T; a += C) {  // shared expert in chunk-sized pieces (scratch buffers)
      const int n = std::min(C, T - a);
      bf16_t* gu = gu_.as<bf16_t>();
      lin(L.sh13, xqA + (size_t)a * D, D, n, gu, nullptr, 2 * F);
      swiglu_quant(gu, gu + F, int64_t(2) * F, n, F, c_.swiglu_limit, nullptr, hq_.as<bf16_t>(), F, st);
      lin(L.sh2, hq_.as<bf16_t>(), F, n, so_.as<bf16_t>(), nullptr, D);
      add_bf16_f32(so_.as<bf16_t>(), D, nullptr, n, D, yf + (size_t)a * D, D, st);
      f32_to_bf16_rows(yf + (size_t)a * D, D, n, D, y_.as<bf16_t>(), D, st);
      hc_post(hA + (size_t)a * 4 * D, y_.as<bf16_t>(), fpostA_.as<float>() + (size_t)a * 4,
              fcombA_.as<float>() + (size_t)a * 16, n, D, st);
    }
    std::swap(preA_, preB_);
    prof("moe.shared");
    if (!dump_h_.empty()) {
      std::vector<bf16_t> hb((size_t)T * 4 * D);
      HIP_CHECK(hipMemcpyAsync(hb.data(), hA, hb.size() * 2, hipMemcpyDeviceToHost, st));
      HIP_CHECK(hipStreamSynchronize(st));
      auto& v = dump_h_[l];
      for (size_t i = 0; i < hb.size(); i++) v.push_back(bf2f(hb[i]));
    }
  }
  len_ += T;
  tokens_.insert(tokens_.end(), toks, toks + T);
  // decode continues from here: last row's residual stream and pre-mix into the token-major buffers
  HIP_CHECK(hipMemcpyAsync(pre_mix_.get(), preA_.as<float>() + (size_t)(T - 1) * 4, 16, hipMemcpyDeviceToDevice, st));
  if (nl_ < c_.layers || !last_logits) return;
  bf16_t* xs = x_.as<bf16_t>();
  hc_pre(hA + (size_t)(T - 1) * 4 * D, preA_.as<float>() + (size_t)(T - 1) * 4, 1, D, xs, st);
  rmsnorm(xs, D, 1, D, final_norm_.as<float>(), c_.eps, xs, D, st);
  float* lgh = logits_.as<float>();
  lin(head_, xs, D, 1, nullptr, lgh, c_.vocab);
  last_logits->resize(c_.vocab);
  HIP_CHECK(hipMemcpyAsync(last_logits->data(), lgh, (size_t)c_.vocab * 4, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipStreamSynchronize(st));
  prof("head");
}

int Model::argmax(const std::vector<float>& lg) const {
  return (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
}

}  // namespace korat::ds4
