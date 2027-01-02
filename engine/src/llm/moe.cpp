#include "llm/moe.h"
#include "arch/gemma.h"
#include "arch/wide.h"
#include "arch/gemm_tile.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <map>
#include "arch/llm_kernels.h"
#include "runtime/datapath/copy.h"
#include "runtime/datapath/shape.h"
#include "runtime/datapath/uploader.h"
#include "llm/cpu.h"
#include "llm/model.h"
#include "runtime/llm_ops.h"
#include "runtime/seg.h"

namespace korat::llm {

using kern::DT;
using datapath::moe_watch;
// an expert of one call as its computing side sees it: its blob (device or host memory) and its pairs (t * topk + j)
using ExpertRef = std::pair<const uint8_t*, std::vector<int>*>;

Moe::Moe() = default;
Moe::~Moe() {
  for (void* p : {(void*)h_idx_, (void*)h_idx_next_, (void*)h_x_, (void*)h_y_, (void*)h_sel_, (void*)h_ent_, (void*)h_sk_,
                  (void*)h_flag_, (void*)h_bent_, (void*)h_lay_})
    if (p) hip_host_free(p);
  if (ev_route_) (void)hipEventDestroy(ev_route_);
}

double Moe::CpuCost::cpu(int n) const {
  static const int pts[7] = {1, 2, 4, 8, 16, 32, 64};
  double t;
  if (n <= 1) t = cpu_us[0];
  else if (n >= 64) t = cpu_us[6] + (cpu_us[6] - cpu_us[5]) / 32.0 * (n - 64);
  else {
    int i = 0;
    while (pts[i + 1] < n) i++;
    const double f = (double)(n - pts[i]) / (pts[i + 1] - pts[i]);
    t = cpu_us[i] + f * (cpu_us[i + 1] - cpu_us[i]);
  }
  return t * scale * 1e-6;
}

void Moe::plan_layout() {
  if (pass_) {
    off_dn_ = (size_t)pk_.dn; off_sgu_ = (size_t)pk_.sgu; off_sdn_ = (size_t)pk_.sdn; wbytes_ = off_sgu_;
    blob_ = align_up((size_t)pk_.bytes, 4096);
    return;
  }
  const size_t rgu = (size_t)H_ * kern::dt_bits(wt_) / 8, rdn = (size_t)I_ * kern::dt_bits(wt_) / 8;
  off_dn_ = align_up((size_t)kern::lay_bytes(wl_, GU_, (int64_t)rgu), 256);
  wbytes_ = off_dn_ + (size_t)kern::lay_bytes(wl_, H_, (int64_t)rdn);
  off_sgu_ = align_up(wbytes_, 256);
  off_sdn_ = align_up(off_sgu_ + (size_t)GU_ * (gs_ ? H_ / gs_ : 1) * 4, 256);
  blob_ = align_up(off_sdn_ + (size_t)H_ * (gs_ ? I_ / gs_ : 1) * 4, 4096);
}

// bf16 expert [gate_up (swiglu rows) | down] -> blob in the compute format
void Moe::quant_expert(const bf16_t* src, uint8_t* b, hipStream_t st) const {
  if (pass_) return pass_expert(src, b, st);
  if (gs_) {
    const bool fr = wl_ == kern::Layout::Frag;  // (the quantiser writes rows)
    uint8_t* const t = fr ? g4_rows_.as<uint8_t>() : b;
    kern::quant_rows_g4(src, GU_, H_, gs_, t, (float*)(b + off_sgu_), st, i4_search_);
    if (fr) datapath::shape_device(b, wl_, t, GU_, (size_t)H_ / 2, nullptr, st);
    kern::quant_rows_g4(src + (size_t)GU_ * H_, H_, I_, gs_, fr ? t : b + off_dn_, (float*)(b + off_sdn_), st, i4_search_);
    if (fr) datapath::shape_device(b + off_dn_, wl_, t, H_, (size_t)I_ / 2, nullptr, st);
  } else {
    kern::quant_weight_rows(src, GU_, H_, rot_gu_, wt_, b, (float*)(b + off_sgu_), st, wl_);
    kern::quant_weight_rows(src + (size_t)GU_ * H_, H_, I_, rot_dn_, wt_, b + off_dn_, (float*)(b + off_sdn_), st, wl_);
  }
}

std::string Moe::desc() const {
  std::string a;
  std::string d;
  if (!arr_.empty()) d = strf("all %d x %d in VRAM (%.2f GB)", c_.layers, E_, whole_.size() / 1e9);
  else if (caches_.size() == 1) d = caches_[0]->desc();
  else {  // (several sizes of experts: the sum)
    datapath::ExpertCache::Holds h;
    for (auto& c : caches_) {
      const auto x = c->holds();
      h.vram += x.vram; h.ram += x.ram; h.all += x.all; h.vram_b += x.vram_b; h.ram_b += x.ram_b;
    }
    d = strf("%zu sizes: VRAM %d slots (%.2f GB, %.1f%%), RAM %d slots now (%.2f GB, %.1f%%) of %d", caches_.size(), h.vram, h.vram_b / 1e9, 100.0 * h.vram / h.all, h.ram, h.ram_b / 1e9, 100.0 * h.ram / h.all, h.all);
  }
  if (fp8_) return strf("experts W fp8 / A %s, scales per 128: %s", bbits_ == 8 ? "fp8" : "bf16", d.c_str());
  if (blk_) {
    std::map<std::string, int> n;  // (types, in how many layers)
    for (auto& f : bfmt_) n[std::string(kern::bq::name(f[0])) + (f[2] == f[0] ? "" : std::string(" + ") + kern::bq::name(f[2])) + " / " + kern::bq::name(f[1])]++;
    std::string t;
    for (auto& [k, v] : n) t += (t.empty() ? "" : ", ") + k + (n.size() > 1 ? strf(" x%d", v) : "");
    return strf("experts W gguf %s / A %d bits, a scale per 128: %s", t.c_str(), bbits_, d.c_str());
  }
  if (at_ != DT::BF16) a = strf(" / A %s", kern::dt_name(at_));
  if (rot_gu_) a += strf(" +rot%d", rot_gu_);
  return strf("experts %s%s%s: %s", kern::dt_name(wt_), gs_ ? strf(" g%d", gs_).c_str() : "", a.c_str(),
              d.c_str());
}

// Hadamard group of a row length (as the dense layers pick it)
static int rot_group(int K) { return K % 256 == 0 ? 256 : K % 64 == 0 ? 64 : K % 16 == 0 ? 16 : 0; }
size_t Moe::vram_bytes() const {
  size_t n = deq_.size() + whole_.size();
  for (auto& c : caches_) n += c->vram_bytes();
  return n;
}
bool Moe::prefetching() const {
  for (auto& c : caches_) if (c->may_miss()) return true;
  return false;
}
MoeStats Moe::stats() const {
  MoeStats s = own_;
  for (auto& c : caches_) s += c->stats();
  return s;
}
void Moe::reset_stats() {
  own_ = MoeStats();
  for (auto& c : caches_) c->stats() = MoeStats();
}
void Moe::save_usage(const std::string& path) const {
  if (!arr_.empty()) return;  // (every expert is there: no order to learn)
  if (caches_.size() == 1) caches_[0]->save_usage(path);
  else LOGW("no usage file: the experts of this model have several sizes");
}

void Moe::load(const Source& s, const Config& c, const LoadOpts& o, size_t vram_budget) {
  Timer t;
  c_ = c;
  const char* const ex = "mlp.experts";  // (the tensors' place in a layer)
  if (c.ssm.on) c_.layers = (int)(std::lower_bound(c.ssm.moe_at.begin(), c.ssm.moe_at.end(), c.layers) - c.ssm.moe_at.begin());
  if (c.routed()) first_ = c.ssm.on ? 0 : c.mla.dense, c_.layers -= first_, load_bias(s);
  E_ = c.experts;
  I_ = c.moe_ffn;
  relu2_ = c.ssm.on && c.ssm.relu2;
  cap_ = c.chonk.on ? c.chonk.cap : 0.f;
  GU_ = relu2_ ? I_ : 2 * I_;
  H_ = c.ssm.latent ? c.ssm.latent : c.hidden;
  k_ = c.topk;
  count_experts(s, ex);
  const WConv conv = o.experts.conv(DT::BF16);
  wt_ = conv.to;
  // activations: the A of --experts W/A where the weights pair with it (act_for: 8-bit weights keep their own type,
  // int4 weights take an int8 / fp8 / int4 request, 16-bit weights run 16-bit); a 16-bit A runs bf16 rows as always
  if (o.experts.a) {
    const DT a = act_for(wt_, *o.experts.a);
    if (kern::dt_quantized(a)) at_ = a;
  }
  // fp16 experts never had a conversion: the expert quantiser (quant_weight_rows) has no fp16 target, and before the
  // scheduler moved to runtime/datapath/ the resident experts got the checkpoint's bf16 bits as they were
  if (wt_ != DT::BF16 && !kern::dt_quantized(wt_)) FAIL("experts: %s not supported (bf16 i8 fp8 i4)", kern::dt_name(wt_));
  if (H_ % 32 || I_ % 32) FAIL("expert dims %d / %d", H_, I_);
  // int4 experts use one scale per 64 weights of a row (per-row int4 is too coarse for these experts:
  // Qwen4 full model KL 0.21 vs 0.03 for int8); KORAT_MOE_I4_GROUP=0 keeps the per-row format
  // With quantised activations int4 weights are per row: the integer / fp8 dot products have no group scales.
  if (wt_ == DT::I4) {
    gs_ = at_ == DT::BF16 ? 64 : 0;
    if (const char* e = getenv("KORAT_MOE_I4_GROUP")) gs_ = atoi(e);
    if (gs_ && (gs_ != 64 || H_ % 64 || I_ % 64)) FAIL("int4 expert group %d unsupported", gs_);
    if (gs_ && at_ != DT::BF16) FAIL("int4 experts with group scales need 16-bit activations (A %s)", kern::dt_name(at_));
    if (const char* e = getenv("KORAT_MOE_I4_SEARCH")) i4_search_ = atoi(e) != 0;
  }
  // quantised activations against int8 / int4 weights: Hadamard-rotated rows on both sides (the dense layers' convrot
  // recipe; fp8 is not rotated). 16-bit activations keep the experts unrotated, as before.
  if (at_ != DT::BF16 && (wt_ == DT::I8 || wt_ == DT::I4) && conv.rotate) {
    rot_gu_ = rot_group(H_);
    rot_dn_ = rot_group(I_);
  }
  if (at_ != DT::BF16 && (!kern::moe_gemv_supported(at_, wt_, H_) || !kern::moe_gemv_supported(at_, wt_, I_)))
    FAIL("experts: W %s / A %s not supported", kern::dt_name(wt_), kern::dt_name(at_));
  // CPU compute of RAM experts: opt-in (its rounding differs from the GPU kernels'; results would depend on where
  // an expert happens to be)
  bool cpu_on = getenv("KORAT_MOE_CPU") && atoi(getenv("KORAT_MOE_CPU")) != 0 && !relu2_;  // (the CPU kernels have the SiLU gate)
  if (cpu_on && !cpu_has_avx512bf16()) LOGW("KORAT_MOE_CPU=1 ignored: no AVX-512 BF16");
  if (cpu_on && at_ != DT::BF16) {  // (the CPU kernels take bf16 rows)
    LOGW("KORAT_MOE_CPU=1 ignored: expert activations %s", kern::dt_name(at_));
    cpu_on = false;
  }
  // the layout of the blobs' matrices: the scheduler's; rows for the CPU kernels, the group-scaled int4 (its prefill
  // dequantises rows) and shapes that do not fill whole tiles (a bf16 slot is exactly the checkpoint's rows)
  wl_ = sched::weight_layout(sched::WeightUse::Expert, wt_, (int64_t)std::min(H_, I_) * kern::dt_bits(wt_) / 8, at_);
  // (the group-scaled int4 as fragments where every pass of many rows takes kern::moe_free, which reads a line of them at once; it is the only one that takes them and more than 8 rows)
  auto takes = [&](kern::Layout l) {
    kern::MoeFreeA g, d;
    g.wt = d.wt = wt_; g.gs = d.gs = gs_; g.wl = d.wl = l;
    g.N = GU_; g.K = g.ldx = H_; g.ldo = I_; g.swiglu = true; d.N = d.ldo = H_; d.K = d.ldx = I_;
    return !relu2_ && at_ == DT::BF16 && kern::moe_free_ok(g) && kern::moe_free_ok(d);
  };
  const bool g4_frag = gs_ && sched::moe_free(wt_, gs_) && !c.routed() && !cpu_on && takes(kern::Layout::Frag);
  if (cpu_on || (gs_ && !g4_frag) || GU_ % kern::kFragRows || H_ % kern::kFragRows) wl_ = kern::Layout::Rows;
  else if (g4_frag) wl_ = kern::Layout::Frag;
  free_ok_ = takes(wl_) && (!gs_ || wl_ == kern::Layout::Frag);
  if (blocks_plan(s, ex, o) || fp8_plan(s, ex, o)) cpu_on = false;
  else {
    if (!cpu_on) pass_plan(wt_);
    plan_layout();
  }
  {

    static const double bf16[7] = {122.7, 118.8, 113.5, 124.0, 142.7, 230.6, 329.0};
    static const double i8[7] = {58.0, 58.2, 62.3, 78.6, 114.8, 187.5, 328.1};
    static const double f8[7] = {62.3, 61.8, 61.8, 69.8, 112.5, 185.5, 360.6};
    static const double i4[7] = {29.5, 31.7, 35.9, 60.3, 80.6, 144.3, 264.7};
    static const double i4g[7] = {32.6, 33.2, 41.1, 57.1, 96.1, 179.9, 336.4};  // g64 scales included
    const double* tb = wt_ == DT::BF16 ? bf16 : wt_ == DT::I8 ? i8 : wt_ == DT::FP8 ? f8 : gs_ ? i4g : i4;
    for (int i = 0; i < 7; i++) cost.cpu_us[i] = tb[i];
    cost.scale = (double)H_ * I_ / (2048.0 * 512.0);
  }
  datapath::ExpertCache::Opts co;
  co.layers = c_.layers;
  co.experts = E_;
  co.topk = k_;
  co.count = there_;
  co.slot = blob_;
  co.inter = I_;
  co.hidden = H_;
  co.gu_rows = swiglu_map(I_);
  if (relu2_) co.src_size = (size_t)2 * (GU_ + I_) * H_;
  if (blk_) {  // (blocks_source, mx_source, fp8_source, by the experts' size)
  } else if (wt_ == DT::BF16 && !pass_) {  // the compute layout is the bf16 rows themselves, laid out by the decoder / the reads
    co.layout = wl_;
    if (off_dn_ != (size_t)2 * GU_ * H_ || wbytes_ != (size_t)2 * (GU_ + I_) * H_) FAIL("moe: a bf16 slot must hold the bf16 rows as they are");
  } else {
    co.convert = [this](const uint16_t* src, uint8_t* b, hipStream_t st) { quant_expert(src, b, st); };
  }
  // the sources: the store's x16 master, else the checkpoint's bf16 tensors (rows put in slot order on the host)
  if (blk_) {
  } else if (s.has_x16(strf("layers.0.%s.gate_up_proj", ex))) {
    for (int l = 0; l < c.layers; l++) {
      co.x16_gu.push_back(s.x16_path(strf("layers.%d.%s.gate_up_proj", l, ex)));
      co.x16_dn.push_back(s.x16_path(strf("layers.%d.%s.down_proj", l, ex)));
    }
  } else if (c.chonk.on && !s.gguf()) {
    co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
    co.ckpt = mx_reader(s);
  } else if (!forms_.empty() || s.has(strf("layers.%d.mlp.experts.0.gate_proj.weight", first_))) {
    co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
    co.ckpt = split_reader(s);
  } else if (s.gguf()) {
    co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
    co.ckpt = gguf_reader(s, ex);
  } else {
    for (int l = 0; l < c.layers; l++)
      for (const char* n : {"gate_up_proj", "down_proj"})
        if (s.info(strf("layers.%d.%s.%s", l, ex, n)).dt != korat::DT::BF16) FAIL("experts must be bf16 in the checkpoint");
    co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
    const Source* sp = &s;
    // the gate / up rows land interleaved and the down rows behind them by the addresses the reads carry, in the
    // slots' layout when nothing converts them
    co.ckpt = [this, sp, ex, map = co.gu_rows, wl = co.layout](int l, int e, uint8_t* dst) {
      const std::string ngu = strf("layers.%d.%s.gate_up_proj", l, ex), ndn = strf("layers.%d.%s.down_proj", l, ex);
      const SafeTensors& fg = sp->file(ngu);
      const SafeTensors& fd = sp->file(ndn);
      const TInfo& tg = sp->info(ngu);  // (by the source's names: the file may have a prefix before them)
      const TInfo& td = sp->info(ndn);
      const size_t row = (size_t)H_ * 2;
      RowDst d;
      d.base = dst;
      d.device = false;
      d.pitch = row;
      d.map = map;
      d.layout = wl;
      Uploader::get().read_rows(fg.file(tg), fg.file_offset(tg) + (size_t)e * GU_ * row, GU_, row, d);
      RowDst w;
      w.base = dst + (size_t)GU_ * row;
      w.device = false;
      w.pitch = (size_t)I_ * 2;
      w.layout = wl;
      Uploader::get().read_rows(fd.file(td), fd.file_offset(td) + (size_t)e * H_ * I_ * 2, H_, w.pitch, w);
    };
  }
  if (!s.expert_changes.empty()) {
    if (mx_) FAIL("an adapter changes the routed experts, whose 4 bits have no room for it: --experts i8 (or fp8, i4, bf16) makes them of that type with the change in them");
    if (blk_ || !co.ckpt) FAIL("an adapter that changes the routed experts is merged while they are read from the published folder, not from %s", blk_ ? "a file of blocks" : "a store of x16 files");
    std::vector<std::vector<ExpertChange>> by(c_.layers);  // (the layers with experts)
    for (int l = 0; l < c_.layers; l++)
      if (file_layer(l) < (int)s.expert_changes.size()) by[l] = s.expert_changes[file_layer(l)];
    co.ckpt = changed_experts(std::move(co.ckpt), std::move(by), E_, H_, I_, GU_, relu2_ ? nullptr : co.gu_rows, co.layout);
  }
  co.usage = s.dir() + "/expert_usage.bin";
  if (pass_) {  // (pass_plan)
  } else if (gs_ && wl_ == kern::Layout::Frag) {
    g4_rows_ = DBuf((size_t)std::max(GU_ * H_, H_ * I_) / 2, false);
  } else if (gs_) {
    // int4 g64 prefill: the grouped GEMM has no group scales, experts are dequantized to bf16 in batches of 16
    ndeq_ = 16;
    deq_ = DBuf((size_t)ndeq_ * (GU_ + I_) * H_ * 2, false);
  }
  co.vram = vram_budget > deq_.size() ? vram_budget - deq_.size() : 0;
  co.vram_slots = o.expert_vram;
  co.ram_cap = o.expert_ram;
  co.cpu = cpu_on && cpu_has_avx512bf16();
  cpu_ = co.cpu;
  if (pass_whole(s, co, o, vram_budget)) {
    HIP_CHECK(hipEventCreateWithFlags(&ev_route_, hipEventDisableTiming));
    return;
  }
  if (blk_) {
    blocks_caches(s, ex, co);
  } else {
    caches_.push_back(std::make_unique<datapath::ExpertCache>(co));
    for (int l = 0; l < c_.layers; l++) where_.push_back({0, l});
  }
  HIP_CHECK(hipEventCreateWithFlags(&ev_route_, hipEventDisableTiming));
  int th = std::max(1, (int)std::thread::hardware_concurrency() / 2);
  if (const char* e = getenv("KORAT_MOE_THREADS")) th = atoi(e);
  if (co.cpu) {
    pool_ = std::make_unique<CpuPool>(th);
    datapath::ExpertCache::Cpu cpu;
    cpu.time = [this](int n) { return cost.cpu(n); };
    if (const char* e = getenv("KORAT_MOE_STREAM_MIN")) cpu.stream_min = atoi(e);
    caches_[0]->set_cpu(cpu);  // (never with blocks)
    LOGI("experts loaded in %.1f s: %s; CPU %d threads; one RAM expert streams instead of CPU from %d tokens on",
         t.ms() / 1000, desc().c_str(), th, caches_[0]->crossover());
  } else {
    LOGI("experts loaded in %.1f s: %s", t.ms() / 1000, desc().c_str());
  }
}

void Moe::ensure_rows(int M) {
  if (M <= cap_rows_) return;
  for (void* p : {(void*)h_idx_, (void*)h_x_, (void*)h_y_, (void*)h_sel_, (void*)h_ent_, (void*)h_idx_next_, (void*)h_sk_, (void*)h_bent_})
    if (p) hip_host_free(p);
  cap_rows_ = std::max(M, 64);
  const size_t P = (size_t)cap_rows_ * k_;
  HIP_CHECK(hip_host_malloc((void**)&h_idx_, P * 4));
  HIP_CHECK(hip_host_malloc((void**)&h_idx_next_, P * 4));
  HIP_CHECK(hip_host_malloc((void**)&h_x_, (size_t)cap_rows_ * H_ * 2));
  HIP_CHECK(hip_host_malloc((void**)&h_y_, P * H_ * 4));
  HIP_CHECK(hip_host_malloc((void**)&h_sel_, P));
  ent_cap_ = (int)P + E_;
  HIP_CHECK(hip_host_malloc((void**)&h_ent_, (size_t)ent_cap_ * sizeof(kern::MoeEntry) * 2));
  d_ent_ = DBuf((size_t)ent_cap_ * sizeof(kern::MoeEntry) * 2 + 16, false);
  // one gate / up and one down entry per expert of a call (at most one per pair), each group of them starting on an
  // even entry (16-byte aligned, which the segment's copy needs) and one more for the copy's 16-byte rounding
  sk_cap_ = 3 * (int)P + 2;
  HIP_CHECK(hip_host_malloc((void**)&h_sk_, (size_t)sk_cap_ * sizeof(kern::MoeSkEntry)));
  d_sk_ = DBuf((size_t)sk_cap_ * sizeof(kern::MoeSkEntry), false);
  if (blk_) {  // (an entry has 16 rows; every expert of a call may end with a short one)
    bent_cap_ = 3 * ((int)P / kern::bq::kEntRows + std::min(E_, (int)P)) + 2;
    HIP_CHECK(hip_host_malloc((void**)&h_bent_, (size_t)bent_cap_ * sizeof(kern::bq::Ent)));
    d_bent_ = DBuf((size_t)bent_cap_ * sizeof(kern::bq::Ent), false);
  }
  if (!h_flag_) {
    HIP_CHECK(hip_host_malloc((void**)&h_flag_, 64));
    *h_flag_ = flag_seq_ = 0;
  }
}

bool Moe::route(int layer, const float* logits, int M, int* idx, DBuf& di, float* w) {
  if (!there_.empty() && (there_[layer] < E_ || E_ % 16)) {  // (the router's rows are filled up to 16s: those behind the last expert must not come)
    const int E = there_[layer], ld = (E + 15) / 16 * 16;
    if (c_.routed()) FAIL("a router with a bias over %d experts", E);
    DBuf t;
    if (M > 1 && ld != E) {
      t = DBuf((size_t)M * E * 4);
      HIP_CHECK(hipMemcpy2DAsync(t.get(), (size_t)E * 4, logits, (size_t)ld * 4, (size_t)E * 4, M, hipMemcpyDeviceToDevice, st_main()));
      logits = t.as<float>();
    }
    kern::moe_route(logits, M, E, k_, c_.norm_topk, di.as<int>(), w, st_main());
    HIP_CHECK(hipMemcpyAsync(idx, di.get(), (size_t)M * k_ * 4, hipMemcpyDeviceToHost, st_main()));
    return false;
  }
  if (!c_.routed() || c_.mla.softmax) {
    if (rt::seg_route(logits, M, E_, k_, c_.norm_topk, idx, w)) return true;
    kern::moe_route(logits, M, E_, k_, c_.norm_topk, di.as<int>(), w, st_main());
  } else {
    kern::RouteSigA a;
    a.logits = logits; a.bias = bias_[layer].as<float>(); a.M = M; a.E = E_; a.k = k_;
    a.groups = c_.mla.groups; a.keep = c_.mla.keep; a.renorm = c_.norm_topk; a.scale = c_.mla.route_scale;
    a.idx = idx; a.w = w;
    if (rt::seg_route_sig(a)) return true;
    a.idx = di.as<int>();
    kern::moe_route_sig(a, st_main());
  }
  HIP_CHECK(hipMemcpyAsync(idx, di.get(), (size_t)M * k_ * 4, hipMemcpyDeviceToHost, st_main()));
  return false;
}

// All experts of a pass, their sum and the shared expert's in one launch (kern::moe_layer), where VRAM holds every one of them: what the host does between the router and the launch is all the
// card waits for here, so the books of the cache come behind it. false: nothing done
bool Moe::layer_launch(int layer, const bf16_t* xn, int64_t ldn, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh, const void* xq, const float* xs) {
  if (pass_) return pass_layer(layer, at_ != DT::BF16 ? xq : (const void*)xn, at_ != DT::BF16 ? H_ : ldn, at_ != DT::BF16 ? xs : nullptr, M, w, out, ldo, out_zero, sh);
  if (blk_ && xq && pass_blocks(layer, (const uint8_t*)xq, M, w, out, ldo, out_zero, sh)) return true;
  if (blk_ ? !blocks_free(layer, M) : cpu_ || relu2_ || cap_ > 0.f || sched::lossy().moe_bf16 || !sched::moe_free(wt_, gs_) || (gs_ && wl_ != kern::Layout::Frag)) return false;
  const bool qa = !blk_ && at_ != DT::BF16;  // (codes: the hidden rows get theirs between two launches)
  const sched::MoeLayerPlan pl = blk_ ? sched::moe_layer_blocks(M) : sched::moe_layer_plan(M, gs_);
  if (!pl.on) return false;
  const int P = M * k_;
  const bool two = blk_ && bfmt_[layer][0] != bfmt_[layer][1];  // (down in another format than gate and up: a launch each)
  kern::MoeLayerA a;
  a.x = qa ? xq : (const void*)xn; a.ldx = qa ? H_ : ldn; a.xt = at_; a.sx = xs; a.parts = qa ? 1 : 3;
  a.M = M; a.k = k_; a.H = H_; a.I = I_; a.wt = wt_; a.gs = gs_; a.wl = wl_; a.out = out; a.ldo = ldo; a.init = out_zero;
  if (blk_) a.x = xn, a.ldx = ldn, a.xt = DT::BF16, a.fg = free_fmt(layer, 0), a.fd = free_fmt(layer, 1), a.capped = relu2_, a.gs = 0, a.wt = DT::BF16, a.wl = kern::Layout::Rows, a.parts = two ? 1 : 3;
  if (sh) a.src = sh->src, a.lds = H_, a.g = sh->g, a.ldg = sh->ldg;
  const int follow = a.parts == 3 && I_ > H_ && H_ / 256 <= 4 ? pl.follow : -1;
  a.ring = follow >= 0 ? H_ / 256 : std::min(pl.ring, H_ / 256); a.rows1 = pl.rows1;
  if (!kern::moe_layer_ok(a)) return false;
  lay_n_.assign(E_, 0);
  for (int p = 0; p < P; p++) {
    if ((unsigned)h_idx_[p] >= (unsigned)E_) return false;  // (the caller says what is wrong)
    lay_n_[h_idx_[p]]++;
  }
  lay_ids_.clear();
  lay_tok_.clear();
  int ne = 0;
  for (int e = 0; e < E_; e++)
    if (const int n = lay_n_[e]) lay_ids_.push_back(e), lay_tok_.push_back(n), ne += (n + 63) / 64;
  datapath::ExpertCache& ec = cache(layer);
  if (!ec.resident(where_[layer].layer, lay_ids_, lay_at_)) return false;
  const std::vector<uint32_t> list = kern::moe_layer_list(ne, M, H_, GU_ / 2, a.ring, a.rows1, pl.lag, 3, follow);
  const size_t dn = blk_ ? bdn_[layer] : off_dn_;
  const int gu = ne * ((GU_ + 255) / 256);  // (the first ones: gate / up's)
  const size_t be = (size_t)ne * sizeof(kern::MoeFreeEnt), nc = (size_t)kern::moe_layer_counters(ne, H_), bytes = 2 * be + (2 * (size_t)P + list.size() + nc) * 4;
  if (bytes > lay_cap_) {
    if (h_lay_) hip_host_free(h_lay_);
    lay_cap_ = bytes * 5 / 4 + 65536;
    HIP_CHECK(hip_host_malloc((void**)&h_lay_, lay_cap_));
    d_lay_ = DBuf(lay_cap_, false);
  }
  if (d_ident_.size() < (size_t)P * 4) {
    std::vector<uint32_t> id((size_t)std::max(P, 4096 * k_));
    for (size_t i = 0; i < id.size(); i++) id[i] = (uint32_t)i;
    d_ident_ = DBuf(id.size() * 4, false);
    HIP_CHECK(hipMemcpy(d_ident_.get(), id.data(), id.size() * 4, hipMemcpyHostToDevice));
  }
  // (this call's own region of pinned memory: the next one writes it behind its routing's signal, behind everything queued here)
  auto* eg = (kern::MoeFreeEnt*)h_lay_;
  auto* ed = eg + ne;
  auto* rows = (uint32_t*)(h_lay_ + 2 * be);
  uint32_t *prs = rows + P, *hl = prs + P;
  lay_pos_.resize(E_);
  lay_ord_.resize(lay_ids_.size());
  for (size_t i = 0; i < lay_ord_.size(); i++) lay_ord_[i] = (int)i;
  if (pl.order) std::stable_sort(lay_ord_.begin(), lay_ord_.end(), [&](int x, int y) { return lay_tok_[x] > lay_tok_[y]; });
  if (pl.order == 2) {
    const std::vector<int> o = lay_ord_;
    for (size_t i = 0; i < o.size(); i++) lay_ord_[i] = i % 2 ? o[o.size() - 1 - i / 2] : o[i / 2];
  }
  for (size_t j0 = 0, at = 0, q = 0; j0 < lay_ids_.size(); j0++) {  // an expert's rows in entries of up to 64, as even as whole tiles of 16 allow
    const int i = lay_ord_[j0], n = lay_tok_[i], tiles = (n + 15) / 16, parts = (tiles + 3) / 4;
    const uint8_t* b = lay_at_[i];
    lay_pos_[lay_ids_[i]] = (int)at;
    for (int j = 0, t = 0; j < parts; j++, q++) {
      const int e = (int)((int64_t)tiles * (j + 1) / parts), r0 = 16 * t, r1 = std::min(n, 16 * e);
      eg[q] = {b, (const float*)(b + off_sgu_), (uint32_t)(r1 - r0), (uint32_t)at};
      ed[q] = {b + dn, (const float*)(b + off_sdn_), (uint32_t)(r1 - r0), (uint32_t)at};
      at += (size_t)(r1 - r0);
      t = e;
    }
  }
  for (int m = 0, p = 0; m < M; m++)
    for (int j = 0; j < k_; j++, p++) {
      const int q = lay_pos_[h_idx_[p]]++;
      rows[q] = (uint32_t)m;
      prs[q] = (uint32_t)p;
    }
  memcpy(hl, list.data(), list.size() * 4);
  memset(hl + list.size(), 0, nc * 4);
  uint8_t* d = d_lay_.as<uint8_t>();
  HIP_CHECK(hipMemcpyAsync(d, h_lay_, bytes, hipMemcpyHostToDevice, st_main()));
  DBuf h((size_t)P * I_ * 2), y((size_t)a.ring * P * 1024);
  a.gu = (const kern::MoeFreeEnt*)d; a.dn = a.gu + ne; a.ne = ne; a.rows = (const uint32_t*)(d + 2 * be); a.pairs = a.rows + P; a.slots = d_ident_.as<uint32_t>(); a.list = a.pairs + P; a.groups = (int)list.size();
  a.cnt = (uint32_t*)a.list + list.size(); a.h = h.as<bf16_t>(); a.y = y.as<float>(); a.w = w;
  DBuf hq, hs;
  if (qa) {
    a.groups = gu;
    kern::moe_layer(a, st_main());
    hq = DBuf((size_t)P * I_ * kern::dt_bits(at_) / 8);
    hs = DBuf((size_t)P * 4);
    kern::QuantArgs q;
    q.x = h.get(); q.ldx = I_; q.M = P; q.K = I_; q.pro = kern::Pro::BF16; q.group = rot_dn_; q.q = hq.get(); q.ldq = I_; q.qt = at_; q.sq = hs.as<float>(); q.wave_rows = true;
    kern::quant_rows(q, st_main());
    a.hq = hq.get(); a.hs = hs.as<float>(); a.parts = 2; a.list += gu; a.groups = (int)list.size() - gu;
  } else if (two) {
    a.groups = gu;
    kern::moe_layer(a, st_main());
    a.parts = 2; a.list += gu; a.groups = (int)list.size() - gu;
  }
  kern::moe_layer(a, st_main());
  if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, "experts and their sum in one launch");
  ec.begin(where_[layer].layer, lay_ids_, lay_tok_, M);
  ec.end();
  return true;
}

void Moe::forward(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo,
                  const float* logits_next, bool out_zero, const std::function<void()>& between, const Shared* sh) {
  if (!arr_.empty()) return forward_whole(layer, xn, ldn, logits, M, out, ldo, out_zero, between, sh);
  // (every launch below names st_main(): with a decode segment open, that launches the stages queued before it)
  Timer tt;
  ensure_rows(M);
  if (datapath::moe_watching()) moe_watch(st_main(), cache(layer).copy_stream(), layer, M, "the work before this MoE layer");
  const int P = M * k_;
  DBuf didx((size_t)P * 4), dw((size_t)P * 4);
  const bool pf = logits_next && layer + 1 < c_.layers && cache(layer + 1).may_miss() && M <= 16;
  datapath::ExpertCache& ec = cache(layer);
  DBuf dnx, dnw;
  if (pf) {
    dnx = DBuf((size_t)P * 4);
    dnw = DBuf((size_t)P * 4);
  }
  // routing: stages of the open segment, which write the indices straight into the pinned host buffers (else a copy
  // follows the kernel). Then the host learns of them: all in the segment, from its signal stage (the kernel goes on
  // with what `between` queues), else from an event behind them
  bool sig = true;
  if (!route(layer, logits, M, h_idx_, didx, dw.as<float>())) sig = false;
  if (pf && !route(layer + 1, logits_next, M, h_idx_next_, dnx, dnw.as<float>())) sig = false;
  if (cpu_) {  // (the CPU experts' rows)
    sig = false;
    HIP_CHECK(hipMemcpy2DAsync(h_x_, (size_t)H_ * 2, xn, (size_t)ldn * 2, (size_t)H_ * 2, M, hipMemcpyDeviceToHost, st_main()));
  }
  const unsigned seq = flag_seq_ + 1;
  sig = sig && rt::seg_signal((unsigned*)h_flag_, seq, M);
  if (sig) flag_seq_ = seq;
  else HIP_CHECK(hipEventRecord(ev_route_, st_main()));
  DBuf xq, xs;
  if (blk_ && !pass_ && !blocks_free(layer, M)) {  // (the experts' rows as codes: they do not ask which experts)
    if (fp8_) fp8_act(xn, ldn, M, H_, xq);
    else blocks_act(layer, xn, ldn, M, xq);
  }
  if (blk_) bent_used_ = 0;
  if (between) between();
  if (sig) rt::seg_kick();
  // quantised activations: the rows' codes and scales, once per call (every expert path's gate / up reads them)
  const bool qa = at_ != DT::BF16;
  const size_t xbits = kern::dt_bits(at_);
  if (qa) {
    xq = DBuf((size_t)M * H_ * xbits / 8);
    xs = DBuf((size_t)M * 4);
    kern::QuantArgs q;
    q.x = xn; q.ldx = ldn; q.M = M; q.K = H_; q.pro = kern::Pro::BF16; q.group = rot_gu_;
    q.q = xq.get(); q.ldq = H_; q.qt = at_; q.sq = xs.as<float>();
    kern::quant_rows(q, st_main());
  }
  {
    Timer tw;
    // (the GPU stands still in front of the routing: said first, giving up waits for it too)
    auto stands = [&](unsigned n) {
      if ((n & 4095) || tw.ms() <= 15000) return;
      LOGE("moe: layer %d: the GPU stands still in front of the routing: %s", layer, ec.waits().c_str());
      FAIL("moe: layer %d: the GPU stands still in front of the routing", layer);
    };
    if (sig) {
      // (a stream that ran dry without the signal is a fault, not a wait)
      for (unsigned n = 1; *h_flag_ != seq; n++) {
        _mm_pause();
        if (!(n & 4095) && hipStreamQuery(st_main()) == hipSuccess && *h_flag_ != seq)
          FAIL("moe: layer %d: the routing signal %u never came (%u)", layer, seq, *h_flag_);
        stands(n);
      }
      std::atomic_thread_fence(std::memory_order_acquire);
    } else {
      for (unsigned n = 1; hipEventQuery(ev_route_) == hipErrorNotReady; n++) {
        _mm_pause();
        stands(n);
      }
    }
    own_.route_wait_ms += tw.ms();
  }
  if (!pf && layer_launch(layer, xn, ldn, M, dw.as<float>(), out, ldo, out_zero, sh, xq.get(), xs.as<float>())) {
    own_.ms_total += tt.ms();
    return;
  }
  by_.resize(E_);  // (an expert's pairs in order; the vectors keep their room)
  for (auto& v : by_) v.clear();
  for (int p = 0; p < P; p++) {
    if ((unsigned)h_idx_[p] >= (unsigned)E_) FAIL("layer %d: the router's values are no numbers (damaged weights?)", file_layer(layer));
    by_[h_idx_[p]].push_back(p);
  }
  // a gate no stage has: the sums of slots [s0, s1) as fp32 rows, then the gate
  const bool own_gate = relu2_;
  bf16_t* h_base = nullptr;
  auto gate_rows = [&](int s0, int s1, const std::function<void(float*)>& sums) {
    if (s1 <= s0) return;
    DBuf gu((size_t)(s1 - s0) * GU_ * 4);
    sums(gu.as<float>() - (int64_t)s0 * GU_);  // (slot s's row at s x 2 I)
    square_rows(gu.as<float>(), GU_, s1 - s0, h_base + (size_t)s0 * I_, M);
  };
  // h: the SwiGLU rows (bf16), one per pair in the order the expert paths take them (slots; down reads them in that
  // order and writes its pair rows of y), hq / hs: their codes and scales with quantised activations. y is fp32, or
  // bf16 with the opt-in sched::lossy().moe_bf16 (half the bytes written by down and read by the combine; rounds
  // each expert's output to bf16 before the weighted sum)
  const bool yb = sched::lossy().moe_bf16 && !blk_ && !pass_;
  const kern::OutMode ymode = yb ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32;
  DBuf h((size_t)P * I_ * 2), y((size_t)P * H_ * (yb ? 2 : 4)), hq, hs;
  if (qa) {
    hq = DBuf((size_t)P * I_ * xbits / 8);
    hs = DBuf((size_t)P * 4);
  }
  const void* xg = qa ? xq.get() : (const void*)xn;  // gate / up input rows (by token) and their scales
  const int64_t ldg = qa ? H_ : ldn;
  const float* sxg = qa ? xs.as<float>() : nullptr;
  const void* xd = qa ? hq.get() : h.get();          // down input rows (by slot) and their scales
  const float* sxd = qa ? hs.as<float>() : nullptr;
  const size_t xdrb = (size_t)I_ * (qa ? xbits : 16) / 8;  // down input row bytes
  // codes of h rows [r0, r0 + n) once their gate / up launches are queued (before the down launches that read them)
  auto quant_h = [&](int r0, int n) {
    if (!qa || n <= 0) return;
    kern::QuantArgs q;
    q.x = h.as<bf16_t>() + (size_t)r0 * I_; q.ldx = I_; q.M = n; q.K = I_; q.pro = kern::Pro::BF16; q.group = rot_dn_;
    q.q = hq.as<uint8_t>() + (size_t)r0 * I_ * xbits / 8; q.ldq = I_; q.qt = at_; q.sq = hs.as<float>() + r0;
    q.wave_rows = true;
    kern::quant_rows(q, st_main());
  };
  int slot = 0;  // next h row
  h_base = h.as<bf16_t>();
  int ent_used = 0;
  // every expert of the set in one launch a projection (kern::moe_free; entries as in layer_launch): what streams in, a batch as it lands
  size_t lay_used = 0;
  pass_used_ = 0;
  auto compute_free = [&](const std::vector<ExpertRef>& js) {
    std::vector<kern::MoeFreeEnt> eg, ed;
    std::vector<uint32_t> rows, slots, prs;
    const size_t dn = blk_ ? bdn_[layer] : off_dn_;
    for (auto& [blob, pairs] : js) {
      const int n = (int)pairs->size(), tiles = (n + 15) / 16, parts = (tiles + 3) / 4;
      for (int i = 0, t = 0; i < parts; i++) {
        const int e = (int)((int64_t)tiles * (i + 1) / parts), r0 = 16 * t, r1 = std::min(n, 16 * e);
        eg.push_back({blob, (const float*)(blob + off_sgu_), (uint32_t)(r1 - r0), (uint32_t)rows.size()});
        ed.push_back({blob + dn, (const float*)(blob + off_sdn_), (uint32_t)(r1 - r0), (uint32_t)rows.size()});
        for (int r = r0; r < r1; r++) {
          rows.push_back((uint32_t)((*pairs)[r] / k_));
          slots.push_back((uint32_t)slot++);
          prs.push_back((uint32_t)(*pairs)[r]);
        }
        t = e;
      }
    }
    // (pinned -> device in stream order, this call's own region, as layer_launch's: a copy that waits for the stream would hold up what is still to come over the bus)
    const size_t be = eg.size() * sizeof(kern::MoeFreeEnt), bl = rows.size() * 4, bytes = align_up(2 * be + 3 * bl, 16);
    if (!lay_used) {
      const size_t most = std::min((size_t)E_, (size_t)P), all = (size_t)P * 12 + ((size_t)P / 64 + most) * 2 * sizeof(kern::MoeFreeEnt) + most * 16;
      if (all > lay_cap_) {
        if (h_lay_) hip_host_free(h_lay_);
        lay_cap_ = all * 5 / 4 + 65536;
        HIP_CHECK(hip_host_malloc((void**)&h_lay_, lay_cap_));
        d_lay_ = DBuf(lay_cap_, false);
      }
    }
    uint8_t *hp = h_lay_ + lay_used, *dp = d_lay_.as<uint8_t>() + lay_used;
    lay_used += bytes;
    if (lay_used > lay_cap_) FAIL("moe: %zu bytes of entries past %zu", lay_used, lay_cap_);
    memcpy(hp, eg.data(), be); memcpy(hp + be, ed.data(), be); memcpy(hp + 2 * be, rows.data(), bl); memcpy(hp + 2 * be + bl, slots.data(), bl); memcpy(hp + 2 * be + 2 * bl, prs.data(), bl);
    HIP_CHECK(hipMemcpyAsync(dp, hp, bytes, hipMemcpyHostToDevice, st_main()));
    const auto *dg = (const kern::MoeFreeEnt*)dp, *dd = dg + eg.size();
    const auto *dr = (const uint32_t*)(dp + 2 * be), *dl = dr + rows.size(), *dps = dl + rows.size();
    kern::MoeFreeA a;
    a.ne = (int)eg.size(); a.wt = wt_; a.gs = gs_; a.wl = wl_;
    if (blk_) a.wt = DT::BF16, a.gs = 0, a.wl = kern::Layout::Rows, a.fmt = free_fmt(layer, 0), a.capped = relu2_;
    a.ents = dg; a.rows = dr; a.outs = dl; a.x = xn; a.ldx = ldn; a.N = GU_; a.K = H_; a.swiglu = !a.capped; a.mode = kern::OutMode::StoreBF16; a.out = h.get(); a.ldo = I_;
    kern::moe_free(a, st_main());
    if (blk_) a.fmt = free_fmt(layer, 1), a.capped = false;
    a.ents = dd; a.rows = dl; a.outs = dps; a.x = h.get(); a.ldx = I_; a.N = H_; a.K = I_; a.swiglu = false; a.mode = ymode; a.out = y.get(); a.ldo = H_;
    kern::moe_free(a, st_main());
    if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, "experts in one launch");
  };
  // GPU compute of a set of experts whose blobs are in device memory
  // last: none of this call's is on its way any more
  auto compute = [&](const std::vector<ExpertRef>& js, bool last) {
    if (pass_) return pass_batch(js, xg, ldg, sxg, P, y.as<float>());
    if (blk_ && !xq) return compute_free(js);
    if (blk_) return blocks_compute(layer, js, xq.as<uint8_t>(), M, P, slot, h.as<bf16_t>(), y.as<float>(), last);
    if (!qa && !own_gate && free_ok_ && sched::moe_free(wt_, gs_) && sched::moe_free_rows(M, gs_)) return compute_free(js);
    // experts by routed rows (runtime/sched/moe.h moe_paths); int4 g64 has no skinny path
    const bool sk_ok = !gs_ && kern::moe_skinny_supported(wt_, GU_, H_, at_) && kern::moe_skinny_supported(wt_, H_, I_, at_);
    const sched::MoePaths paths = sched::moe_paths(wt_, sk_ok, at_);
    // (int4 in fragments, the switch turned off behind the load: the GEMM's dequantiser reads rows)
    const int gmin = gs_ && wl_ == kern::Layout::Frag ? INT_MAX : paths.gemm_min, skmin = paths.sk_min;
    std::vector<ExpertRef> gv, skx[3], gemm;  // GEMV entries / skinny by row tiles 1 / 2 / 4 / grouped GEMM
    for (auto& j : js) {
      const int n = (int)j.second->size();
      if (n >= gmin) gemm.push_back(j);
      else if (sk_ok && n >= skmin && n <= kern::kSkinnyMaxM) skx[n <= 16 ? 0 : n <= 32 ? 1 : 2].push_back(j);
      else gv.push_back(j);
    }
    if (!gv.empty()) {
      // gate / up entries: token rows -> h slots; down entries: h slots -> pair rows of y
      kern::MoeEntry* ent = h_ent_ + ent_used;
      std::vector<kern::MoeEntry> dn;
      const int s0 = slot;
      for (auto& [blob, pairs] : gv) {
        const int n = (int)pairs->size();
        for (int i0 = 0; i0 < n; i0 += 8) {
          kern::MoeEntry g{}, d{};
          g.w = blob; g.sw = (const float*)(blob + off_sgu_);
          d.w = blob + off_dn_; d.sw = (const float*)(blob + off_sdn_);
          g.n = d.n = std::min(8, n - i0);
          for (int i = 0; i < g.n; i++) {
            const int p = (*pairs)[i0 + i];
            g.row[i] = p / k_;
            g.out[i] = d.row[i] = slot++;
            d.out[i] = p;
          }
          ent[dn.size()] = g;
          dn.push_back(d);
        }
      }
      const int nent = (int)dn.size();
      std::copy(dn.begin(), dn.end(), ent + nent);
      // the entries: pinned host memory -> their device copy in stream order (a stage of the open segment, else a stream
      // copy; this call's own region of both - an even number of entries, 176 bytes - which the next layer reuses only
      // after its routing sync, behind everything queued before, as the skinny entries below)
      const kern::MoeEntry* dent = d_ent_.as<kern::MoeEntry>() + ent_used;
      const size_t eb = (size_t)nent * 2 * sizeof(kern::MoeEntry);
      ent_used += 2 * nent;
      const bool seg_gv = !qa && !gs_ && sched::moe_gemv_seg(M) && rt::seg_enabled();
      // (int4 with a scale per 64: its own asm entries, in a model with latent attention as stages; their gate is SiLU)
      const bool g4 = gs_ && !qa && !yb && P < 65536, g4_stage = g4 && relu2_ && sched::moe_g4_seg(M) && rt::seg_enabled(), seg_g4 = g4_stage || g4 && c_.routed() && !own_gate && sched::moe_g4_seg(M) && rt::seg_enabled();
      auto gemv_g4 = [&](bool gu) {
        kern::MoeG4A g;
        g.ents = gu ? dent : dent + nent; g.ne = nent; g.x = gu ? xn : h.as<bf16_t>(); g.ldx = gu ? ldn : I_;
        g.N = gu ? GU_ : H_; g.K = gu ? H_ : I_; g.swiglu = gu; g.out = gu ? h.get() : y.get(); g.ldo = gu ? I_ : H_;
        return seg_g4 && rt::seg_moe_g4(g, gu ? M : slot, gu ? slot : P, M);
      };
      // ... up alone, its sums as they are
      auto up_g4 = [&](float* gu) {
        kern::MoeG4A g;
        g.ents = dent; g.ne = nent; g.x = xn; g.ldx = ldn; g.N = GU_; g.K = H_; g.out = gu; g.ldo = GU_;
        return g4 && ((g4_stage && rt::seg_moe_g4(g, M, slot, M)) || kern::moe_gemv_g4(g, st_main()));
      };
      if (!((seg_gv || seg_g4) && rt::seg_copy_h2d((void*)dent, ent, eb, M)))
        HIP_CHECK(hipMemcpyAsync((void*)dent, ent, eb, hipMemcpyHostToDevice, st_main()));
      // as stages of the open segment where it takes them (bf16 experts: kern::seg_moe_gemv_ok), else the launches
      auto gv_gemv = [&](bool gu) {
        kern::GemvA g;
        g.M = 8; g.xt = at_; g.wt = wt_; g.wl = wl_; g.swiglu = gu; g.mode = gu ? kern::OutMode::StoreBF16 : ymode;
        g.x = gu ? xg : xd; g.ldx = gu ? ldg : I_; g.ldw = gu ? H_ : I_; g.N = gu ? GU_ : H_; g.K = gu ? H_ : I_;
        g.out = gu ? h.get() : y.get(); g.ldo = gu ? I_ : H_;
        if (gu && relu2_) g.swiglu = false, g.mode = kern::OutMode::StoreBF16, g.glu = 2;
        return g;
      };
      if (seg_gv && cap_ <= 0.f && rt::seg_moe_gemv(gv_gemv(true), dent, nent, M, slot, M)) {
      } else if (g4 && !own_gate && gemv_g4(true)) {
      } else if (own_gate)
        gate_rows(s0, slot, [&](float* gu) {
          if (relu2_ && up_g4(gu)) return;
          kern::moe_gemv(dent, nent, xg, ldg, wt_, GU_, H_, false, gu, GU_, kern::OutMode::StoreF32, st_main(), gs_, at_, sxg, wl_);
        });
      else
        kern::moe_gemv(dent, nent, xg, ldg, wt_, GU_, H_, true, h.get(), I_, kern::OutMode::StoreBF16, st_main(), gs_, at_, sxg, wl_);
      quant_h(s0, slot - s0);
      if (!(seg_gv && rt::seg_moe_gemv(gv_gemv(false), dent + nent, nent, slot, P, M)) && !(g4 && gemv_g4(false)))
        kern::moe_gemv(dent + nent, nent, xd, I_, wt_, H_, I_, false, y.get(), H_, ymode, st_main(), gs_, at_, sxd, wl_);
      if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, "expert GEMVs");
    }
    if (!skx[0].empty() || !skx[1].empty() || !skx[2].empty()) {
      std::vector<kern::MoeSkEntry> sk[3][2];  // [row tiles 1 / 2 / 4][gate_up, down]
      const int s0 = slot;
      for (int cl = 0; cl < 3; cl++)
        for (auto& [blob, pairs] : skx[cl]) {
          const int n = (int)pairs->size();
          kern::MoeSkEntry a{}, b{};
          a.w = blob; a.sw = (const float*)(blob + off_sgu_); a.n = n;
          b.w = blob + off_dn_; b.sw = (const float*)(blob + off_sdn_); b.n = n;
          for (int i = 0; i < n; i++) {
            a.row[i] = (*pairs)[i] / k_;
            a.out[i] = b.row[i] = slot++;
            b.out[i] = (*pairs)[i];
          }
          sk[cl][0].push_back(a);
          sk[cl][1].push_back(b);
        }
      // the entries: pinned host memory -> device memory in stream order (one copy, no wait: a stage of the open
      // segment, else a stream copy; this call's own region of both, from an even entry, which the next layer reuses
      // only after its routing sync, behind everything queued before)
      const kern::MoeSkEntry* ds[3][2] = {};
      // a pass without a segment (prefill): one of its own for these entries, so the one-row-tile ones are two stages of
      // one launch of the decode kernel (the other row tiles' launches go out ahead of it: other rows)
      std::optional<rt::SegScope> pre_seg;
      if (!qa && !rt::seg_scope_open() && sched::moe_sk_pre_seg(M)) pre_seg.emplace(true, false);
      // (quantised activations: codes of the weights' type, kern::seg_moe_skinny_ok. int4 weights on int8 rows have the same bits as stages, and are slower so: the best of 200 steps 1.03 to 1.15 of
      // the launches', 1 and 4 rows, Qwen3.5-35B-A3B's and Qwen4's shapes, twice in turns, 2026-12-29)
      const bool seg_sk = (!qa || (at_ == wt_ && sched::moe_sk8_seg(M))) && rt::seg_enabled();
      {
        sk_used_ += sk_used_ & 1;
        size_t n = 0;
        for (int cl = 0; cl < 3; cl++)
          for (int p = 0; p < 2; p++) n += sk[cl][p].size();
        if (sk_used_ + n > (size_t)sk_cap_) FAIL("moe: %zu skinny entries past %d", sk_used_ + n, sk_cap_);
        kern::MoeSkEntry* hs = h_sk_ + sk_used_;
        const kern::MoeSkEntry* dsk = d_sk_.as<kern::MoeSkEntry>() + sk_used_;
        size_t o = 0;
        for (int cl = 0; cl < 3; cl++)
          for (int p = 0; p < 2; p++)
            if (!sk[cl][p].empty()) {
              std::copy(sk[cl][p].begin(), sk[cl][p].end(), hs + o);
              ds[cl][p] = dsk + o;
              o += sk[cl][p].size();
            }
        if (!(seg_sk && rt::seg_copy_h2d((void*)dsk, hs, n * sizeof(kern::MoeSkEntry), M)))
          HIP_CHECK(hipMemcpyAsync((void*)dsk, hs, n * sizeof(kern::MoeSkEntry), hipMemcpyHostToDevice, st_main()));
        sk_used_ += n;
      }
      // as stages of the open segment where it takes them (M rows: the token rows / h slots they read, the h slots /
      // pairs they write)
      auto sk_gemv = [&](bool gu, int cl) {
        kern::GemvA g;
        g.M = 16 << cl; g.xt = at_; g.wt = wt_; g.wl = wl_; g.swiglu = gu; g.mode = gu ? kern::OutMode::StoreF32 : ymode;
        g.x = gu ? xg : xd; g.ldx = gu ? ldg : I_; g.ldw = gu ? H_ : I_; g.N = gu ? GU_ : H_; g.K = gu ? H_ : I_;
        g.sx = gu ? sxg : sxd;
        g.out = gu ? h.get() : y.get(); g.ldo = gu ? I_ : H_;
        if (gu && relu2_) g.swiglu = false, g.mode = kern::OutMode::StoreBF16, g.glu = 2;
        return g;
      };
      for (int cl = 0, at = s0; cl < 3; cl++)
        if (!sk[cl][0].empty()) {
          const int a0 = at;
          for (const kern::MoeSkEntry& e : sk[cl][0]) at += e.n;
          if (seg_sk && cap_ <= 0.f && rt::seg_moe_skinny(sk_gemv(true, cl), ds[cl][0], (int)sk[cl][0].size(), M, slot, M)) continue;
          if (own_gate)
            gate_rows(a0, at, [&](float* gu) {
              kern::moe_skinny(ds[cl][0], (int)sk[cl][0].size(), 16 << cl, xg, ldg, wt_, GU_, H_, false, gu, GU_, kern::OutMode::StoreF32, st_main(), at_, sxg, wl_);
            });
          else
          kern::moe_skinny(ds[cl][0], (int)sk[cl][0].size(), 16 << cl, xg, ldg, wt_, GU_, H_,
                           true, h.get(), I_, kern::OutMode::StoreBF16, st_main(), at_, sxg, wl_);
        }
      quant_h(s0, slot - s0);
      for (int cl = 0; cl < 3; cl++)
        if (!sk[cl][1].empty() &&
            !(seg_sk && rt::seg_moe_skinny(sk_gemv(false, cl), ds[cl][1], (int)sk[cl][1].size(), slot, P, M)))
          kern::moe_skinny(ds[cl][1], (int)sk[cl][1].size(), 16 << cl, xd, I_, wt_, H_, I_, false,
                           y.get(), H_, ymode, st_main(), at_, sxd, wl_);
      if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, "expert skinny");
    }
    if (!gemm.empty()) {
      // GEMM experts' rows in expert order: gate / up read their token rows of x by index (drows) and write h slots in
      // order, down reads those in order and writes its pair rows of y by index (dprs), so there is no gather or scatter
      // pass (bit-identical: rows are independent)
      std::vector<int> rows, prs;
      for (auto& [blob, pairs] : gemm)
        for (int p : *pairs) {
          rows.push_back(p / k_);
          prs.push_back(p);
        }
      const int ng = (int)rows.size(), s0 = slot;
      slot += ng;
      DBuf drows = upload(rows), dprs = upload(prs);
      // int4 g64: the GEMM has no group scales, so experts are dequantized to bf16 in batches of ndeq_
      const DT gwt = gs_ ? DT::BF16 : wt_;
      const bool qz = kern::dt_quantized(gwt);
      const size_t ebf = (size_t)(GU_ + I_) * H_;
      // (as fragments where the asm takes the shape: the asm grouped GEMMs read no others)
      const bool dfr = gs_ && kern::dequant_g4_frag_ok(GU_, H_, gs_) && kern::dequant_g4_frag_ok(H_, I_, gs_);
      const kern::Layout gwl = !gs_ ? wl_ : dfr ? kern::Layout::Frag : kern::Layout::Rows;
      const int batch = gs_ ? ndeq_ : (int)gemm.size();
      int64_t off = s0;
      for (size_t g0 = 0; g0 < gemm.size(); g0 += batch) {
        const size_t g1 = std::min(gemm.size(), g0 + batch);
        // one grouped GEMM per projection over the batch's experts (each expert's rows are a contiguous slice)
        std::vector<kern::GemmProb> pg, pd;
        int tg = 0, td = 0;
        const int64_t b0 = off;
        for (size_t gi = g0; gi < g1; gi++) {
          auto& [blob, pairs] = gemm[gi];
          const int n = (int)pairs->size();
          const uint8_t *wgu = blob, *wdn = blob + off_dn_;
          if (gs_) {
            bf16_t* d = deq_.as<bf16_t>() + (gi - g0) * ebf;
            const float *sgu = (const float*)(blob + off_sgu_), *sdn = (const float*)(blob + off_sdn_);
            bf16_t* dd = d + (size_t)GU_ * H_;
            if (dfr) rt::dequant_g4_frag(blob, sgu, GU_, H_, d, st_main()), rt::dequant_g4_frag(blob + off_dn_, sdn, H_, I_, dd, st_main());
            else rt::dequant_rows_g4(blob, sgu, GU_, H_, gs_, d, st_main()), rt::dequant_rows_g4(blob + off_dn_, sdn, H_, I_, gs_, dd, st_main());
            wgu = (const uint8_t*)d;
            wdn = (const uint8_t*)(d + (size_t)GU_ * H_);
          }
          pg.push_back({xg, wgu, qz ? (const float*)(blob + off_sgu_) : nullptr, h.as<bf16_t>() + off * I_, n, tg});
          pg.back().xrow = drows.as<int>() + (off - s0);
          pg.back().sx = sxg;
          pd.push_back({(const uint8_t*)xd + off * xdrb, wdn, qz ? (const float*)(blob + off_sdn_) : nullptr, y.get(), n, td});
          pd.back().orow = dprs.as<int>() + (off - s0);
          pd.back().sx = sxd ? sxd + off : nullptr;
          tg += rt::gemm_grouped_tiles(n, GU_, at_);
          td += rt::gemm_grouped_tiles(n, H_, at_);
          off += n;
        }
        DBuf dpg = upload(pg), dpd = upload(pd);
        kern::GemmA a{};
        a.xt = at_; a.ldx = ldg; a.wt = gwt; a.ldw = H_; a.N = GU_; a.K = H_; a.wl = gwl;
        kern::GemmOut og;
        og.ldo = I_;
        // (the rows the problems reach by index: the M token rows of x here, the P pair rows of y below)
        if (relu2_ && cap_ <= 0.f && sched::grouped_plan(at_, (int64_t)M * ldg * 2, tg).direct && kern::gemm_grouped_asm_ok(a, false, og)) {
          og.act = kern::Act::Relu2;
          rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tg, false, og, st_main(), (int64_t)M * ldg * 2);
        } else if (own_gate) {
          gate_rows((int)b0, (int)off, [&](float* gu) {
            for (size_t i = 0, r = (size_t)b0; i < pg.size(); r += pg[i++].M) pg[i].out = gu + r * GU_;
            DBuf dpf = upload(pg);
            og.ldo = GU_; og.mode = kern::OutMode::StoreF32;
            rt::gemm_grouped(a, dpf.as<kern::GemmProb>(), (int)pg.size(), tg, false, og, st_main(), (int64_t)M * ldg * 2);
          });
        } else
        rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tg, true, og, st_main(), (int64_t)M * ldg * 2);
        quant_h((int)b0, (int)(off - b0));
        kern::GemmA b{};
        b.xt = at_; b.ldx = I_; b.wt = gwt; b.ldw = I_; b.N = H_; b.K = I_; b.wl = gwl;
        kern::GemmOut od;
        od.ldo = H_; od.mode = ymode;
        rt::gemm_grouped(b, dpd.as<kern::GemmProb>(), (int)pd.size(), td, false, od, st_main(), (int64_t)P * H_ * (yb ? 2 : 4));
        if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, gs_ ? "dequant + grouped GEMMs" : "grouped GEMMs");
      }
    }
  };
  // CPU compute of the RAM experts the cache left on the CPU (overlapping the GPU work queued before)
  DBuf yc, dsel;
  auto compute_cpu = [&](const std::vector<ExpertRef>& cpu) {
    if (cpu.empty()) return;  // (no CPU rows: the combine takes every row from y)
    Timer tc;
    memset(h_sel_, 0, P);
    struct CJ {
      const uint8_t* blob;
      std::vector<int>* pairs;
      std::vector<bf16_t> x, hh;
      std::vector<float> yy;
    };
    std::vector<CJ> cj;
    for (auto& j : cpu) {
      CJ c{j.first, j.second, {}, {}, {}};
      const int n = (int)j.second->size();
      c.x.resize((size_t)n * H_);
      c.hh.resize((size_t)n * I_);
      c.yy.resize((size_t)n * H_);
      for (int i = 0; i < n; i++) memcpy(&c.x[(size_t)i * H_], h_x_ + (size_t)((*j.second)[i] / k_) * H_, (size_t)H_ * 2);
      for (int p : *j.second) h_sel_[p] = 1;
      cj.push_back(std::move(c));
    }
    const bool qz = kern::dt_quantized(wt_);
    const int f_chunk = 64, r_chunk = 256;
    const int nf = I_ / f_chunk, nr = (H_ + r_chunk - 1) / r_chunk;
    pool_->run((int)cj.size() * nf, [&](int i) {
      CJ& c = cj[i / nf];
      const int f0 = (i % nf) * f_chunk;
      cpu_swiglu(c.blob, wt_, qz ? (const float*)(c.blob + off_sgu_) : nullptr, H_, f0, f0 + f_chunk, c.x.data(), H_,
                 (int)c.pairs->size(), c.hh.data(), I_, gs_);
    });
    pool_->run((int)cj.size() * nr, [&](int i) {
      CJ& c = cj[i / nr];
      const int r0 = (i % nr) * r_chunk, r1 = std::min(H_, r0 + r_chunk);
      cpu_matvec(c.blob + off_dn_, wt_, qz ? (const float*)(c.blob + off_sdn_) : nullptr, I_, r0, r1, c.hh.data(), I_,
                 (int)c.pairs->size(), c.yy.data(), H_, gs_);
    });
    for (auto& c : cj)
      for (size_t t = 0; t < c.pairs->size(); t++)
        memcpy(h_y_ + (size_t)(*c.pairs)[t] * H_, c.yy.data() + t * H_, (size_t)H_ * 4);
    yc = DBuf((size_t)P * H_ * 4);
    dsel = DBuf((size_t)P);
    HIP_CHECK(hipMemcpyAsync(yc.get(), h_y_, (size_t)P * H_ * 4, hipMemcpyHostToDevice, st_main()));
    HIP_CHECK(hipMemcpyAsync(dsel.get(), h_sel_, (size_t)P, hipMemcpyHostToDevice, st_main()));
    own_.cpu_ms += tc.ms();
  };
  // the call's experts (increasing ids): VRAM hits first (the GPU works while the rest loads), then the misses
  // batch by batch as they land in device memory, then the ones left to the CPU; results go to y / yc per pair, so
  // the order does not change them
  std::vector<int> ids, ntok;
  std::vector<std::vector<int>*> prs;
  for (int e = 0; e < E_; e++)
    if (!by_[e].empty()) {
      ids.push_back(e);
      ntok.push_back((int)by_[e].size());
      prs.push_back(&by_[e]);
    }
  ec.begin(where_[layer].layer, ids, ntok, M);
  if (pf) {  // the next layer's predicted experts: NVMe reads behind this layer's demand reads
    std::vector<int> nx(h_idx_next_, h_idx_next_ + P);
    std::sort(nx.begin(), nx.end());
    nx.erase(std::unique(nx.begin(), nx.end()), nx.end());
    cache(layer + 1).prefetch(where_[layer + 1].layer, nx.data(), (int)nx.size());
  }
  sk_used_ = 0;
  size_t came = 0;
  {
    std::vector<ExpertRef> js;
    for (size_t i = 0; i < ids.size(); i++)
      if (ec.hit((int)i)) js.push_back({ec.ptr((int)i), prs[i]});
    came = js.size();
    if (!js.empty()) compute(js, came == ids.size());
    if (js.size() < ids.size()) rt::seg_kick();  // the hits run while the misses land
  }
  std::vector<std::pair<int, const uint8_t*>> ready;
  while (ec.next_ready(ready)) {
    std::vector<ExpertRef> js;
    for (auto& [i, p] : ready) js.push_back({p, prs[i]});
    came += js.size();
    compute(js, came == ids.size());
  }
  {
    std::vector<ExpertRef> cj;
    for (auto& [i, p] : ec.cpu_list()) cj.push_back({p, prs[i]});
    compute_cpu(cj);
  }
  ec.end();
  if (datapath::moe_watching()) moe_watch(st_main(), ec.copy_stream(), layer, M, "nvme + cpu experts");
  // out_zero: out is taken as zero (not read), as if zeroed before
  const bool cpu_rows = (bool)yc;
  kern::MoeSumA all;  // (both in one)
  all.y = y.get(); all.y16 = yb; all.yb = cpu_rows ? yc.as<float>() : nullptr; all.sel = cpu_rows ? dsel.as<uint8_t>() : nullptr; all.w = dw.as<float>();
  all.M = M; all.k = k_; all.H = H_; all.out = out; all.ldo = ldo; all.init = out_zero;
  if (sh) all.src = sh->src, all.g = sh->g, all.ldg = sh->ldg;
  if (sh && rt::seg_moe_sum(all)) {
    sh = nullptr;
  } else if (sh && kern::moe_sum_ok(all)) {
    kern::moe_sum(all, st_main());
    sh = nullptr;
  } else if (yb || ldo != H_ ||
      !rt::seg_combine(y.as<float>(), cpu_rows ? yc.as<float>() : nullptr, cpu_rows ? dsel.as<uint8_t>() : nullptr,
                       dw.as<float>(), M, k_, H_, out, out_zero) &&
          !((c_.routed() || c_.chonk.on || k_ % 8) && combine_any(y.as<float>(), cpu_rows ? yc.as<float>() : nullptr, cpu_rows ? dsel.as<uint8_t>() : nullptr, dw.as<float>(), M, out, out_zero))) {
    if (!cpu_rows) {
      dsel = DBuf((size_t)P);
      HIP_CHECK(hipMemsetAsync(dsel.get(), 0, (size_t)P, st_main()));
    }
    if (out_zero) HIP_CHECK(hipMemset2DAsync(out, (size_t)ldo * 4, 0, (size_t)H_ * 4, M, st_main()));
    if (yb)
      kern::moe_combine2(y.as<bf16_t>(), yc ? yc.as<float>() : nullptr, dsel.as<uint8_t>(), H_, dw.as<float>(), M, k_, H_,
                         out, ldo, st_main());
    else
      kern::moe_combine2(y.as<float>(), yc ? yc.as<float>() : y.as<float>(), dsel.as<uint8_t>(), H_, dw.as<float>(), M, k_,
                         H_, out, ldo, st_main());
  }
  if (sh && !rt::seg_add_sig(sh->src, sh->g, sh->ldg, M, H_, out)) kern::add_sigmoid_scaled(sh->src, H_, sh->g, sh->ldg, M, H_, out, ldo, st_main());
  if (datapath::moe_watching()) moe_watch(st_main(), nullptr, layer, M, "combine");
  own_.ms_total += tt.ms();
}

}  // namespace korat::llm
