#include "llm/moe.h"
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <map>
#include "arch/llm_kernels.h"
#include "runtime/datapath/copy.h"
#include "llm/cpu.h"
#include "llm/model.h"
#include "runtime/llm_ops.h"

namespace korat::llm {

using kern::DT;
using datapath::moe_watch;
// an expert of one call as its computing side sees it: its blob (device or host memory) and its pairs (t * topk + j)
using ExpertRef = std::pair<const uint8_t*, std::vector<int>*>;

Moe::Moe() = default;
Moe::~Moe() {
  for (void* p : {(void*)h_idx_, (void*)h_idx_next_, (void*)h_x_, (void*)h_y_, (void*)h_sel_, (void*)h_ent_})
    if (p) (void)hipHostFree(p);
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
  const size_t rgu = (size_t)H_ * kern::dt_bits(wt_) / 8, rdn = (size_t)I_ * kern::dt_bits(wt_) / 8;
  off_dn_ = align_up((size_t)2 * I_ * rgu, 256);
  wbytes_ = off_dn_ + (size_t)H_ * rdn;
  off_sgu_ = align_up(wbytes_, 256);
  off_sdn_ = align_up(off_sgu_ + (size_t)2 * I_ * (gs_ ? H_ / gs_ : 1) * 4, 256);
  blob_ = align_up(off_sdn_ + (size_t)H_ * (gs_ ? I_ / gs_ : 1) * 4, 4096);
}

// bf16 expert [gate_up (swiglu rows) | down] -> blob in the compute format
void Moe::quant_expert(const bf16_t* src, uint8_t* b, hipStream_t st) const {
  if (gs_) {
    kern::quant_rows_g4(src, 2 * I_, H_, gs_, b, (float*)(b + off_sgu_), st, i4_search_);
    kern::quant_rows_g4(src + (size_t)2 * I_ * H_, H_, I_, gs_, b + off_dn_, (float*)(b + off_sdn_), st, i4_search_);
  } else {
    kern::quant_weight_rows(src, 2 * I_, H_, rot_gu_, wt_, b, (float*)(b + off_sgu_), st);
    kern::quant_weight_rows(src + (size_t)2 * I_ * H_, H_, I_, rot_dn_, wt_, b + off_dn_, (float*)(b + off_sdn_), st);
  }
}

std::string Moe::desc() const {
  std::string a;
  if (at_ != DT::BF16) a = strf(" / A %s", kern::dt_name(at_));
  if (rot_gu_) a += strf(" +rot%d", rot_gu_);
  return strf("experts %s%s%s: %s", kern::dt_name(wt_), gs_ ? strf(" g%d", gs_).c_str() : "", a.c_str(),
              cache_->desc().c_str());
}

// Hadamard group of a row length (as the dense layers pick it)
static int rot_group(int K) { return K % 256 == 0 ? 256 : K % 64 == 0 ? 64 : K % 16 == 0 ? 16 : 0; }
size_t Moe::vram_bytes() const { return cache_->vram_bytes() + deq_.size(); }

void Moe::load(const Source& s, const Config& c, const LoadOpts& o, size_t vram_budget) {
  Timer t;
  c_ = c;
  E_ = c.experts;
  I_ = c.moe_ffn;
  H_ = c.hidden;
  k_ = c.topk;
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
  plan_layout();
  {
    // measured 2026-12-05 (bench-moe), us per expert at 1/2/4/8/16/32/64 tokens
    static const double bf16[7] = {122.7, 118.8, 113.5, 124.0, 142.7, 230.6, 329.0};
    static const double i8[7] = {58.0, 58.2, 62.3, 78.6, 114.8, 187.5, 328.1};
    static const double f8[7] = {62.3, 61.8, 61.8, 69.8, 112.5, 185.5, 360.6};
    static const double i4[7] = {29.5, 31.7, 35.9, 60.3, 80.6, 144.3, 264.7};
    static const double i4g[7] = {32.6, 33.2, 41.1, 57.1, 96.1, 179.9, 336.4};  // g64 scales included
    const double* tb = wt_ == DT::BF16 ? bf16 : wt_ == DT::I8 ? i8 : wt_ == DT::FP8 ? f8 : gs_ ? i4g : i4;
    for (int i = 0; i < 7; i++) cost.cpu_us[i] = tb[i];
    cost.scale = (double)H_ * I_ / (2048.0 * 512.0);
  }
  // CPU compute of RAM experts: opt-in (its rounding differs from the GPU kernels'; results would depend on where
  // an expert happens to be)
  bool cpu_on = getenv("KORAT_MOE_CPU") && atoi(getenv("KORAT_MOE_CPU")) != 0;
  if (cpu_on && !cpu_has_avx512bf16()) LOGW("KORAT_MOE_CPU=1 ignored: no AVX-512 BF16");
  if (cpu_on && at_ != DT::BF16) {  // (the CPU kernels take bf16 rows)
    LOGW("KORAT_MOE_CPU=1 ignored: expert activations %s", kern::dt_name(at_));
    cpu_on = false;
  }
  datapath::ExpertCache::Opts co;
  co.layers = c.layers;
  co.experts = E_;
  co.topk = k_;
  co.slot = blob_;
  co.inter = I_;
  co.hidden = H_;
  co.gu_rows = swiglu_map(I_);
  if (wt_ == DT::BF16) {  // the compute layout is the bf16 rows themselves
    if (off_dn_ != (size_t)4 * I_ * H_ || wbytes_ != (size_t)6 * I_ * H_) FAIL("moe: a bf16 slot must hold the bf16 rows as they are");
  } else {
    co.convert = [this](const uint16_t* src, uint8_t* b, hipStream_t st) { quant_expert(src, b, st); };
  }
  // the sources: the store's x16 master, else the checkpoint's bf16 tensors (rows put in slot order on the host)
  if (s.has_x16("layers.0.mlp.experts.gate_up_proj")) {
    for (int l = 0; l < c.layers; l++) {
      co.x16_gu.push_back(s.x16_path(strf("layers.%d.mlp.experts.gate_up_proj", l)));
      co.x16_dn.push_back(s.x16_path(strf("layers.%d.mlp.experts.down_proj", l)));
    }
  } else {
    for (int l = 0; l < c.layers; l++)
      for (const char* n : {"gate_up_proj", "down_proj"})
        if (s.info(strf("layers.%d.mlp.experts.%s", l, n)).dt != korat::DT::BF16) FAIL("experts must be bf16 in the checkpoint");
    co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
    const Source* sp = &s;
    co.ckpt = [this, sp, map = co.gu_rows](int l, int e, uint8_t* dst) {
      const std::string ngu = strf("layers.%d.mlp.experts.gate_up_proj", l), ndn = strf("layers.%d.mlp.experts.down_proj", l);
      const uint8_t* pg = sp->file(ngu).data(sp->info(ngu));
      const uint8_t* pd = sp->file(ndn).data(sp->info(ndn));
      const size_t row = (size_t)H_ * 2;
      for (int r = 0; r < 2 * I_; r++) memcpy(dst + (size_t)(*map)[r] * row, pg + ((size_t)e * 2 * I_ + r) * row, row);
      memcpy(dst + (size_t)2 * I_ * row, pd + (size_t)e * H_ * I_ * 2, (size_t)H_ * I_ * 2);
    };
  }
  co.usage = s.dir() + "/expert_usage.bin";
  if (gs_) {
    // int4 g64 prefill: the grouped GEMM has no group scales, experts are dequantized to bf16 in batches of 16
    ndeq_ = 16;
    deq_ = DBuf((size_t)ndeq_ * 3 * I_ * H_ * 2, false);
  }
  co.vram = vram_budget > deq_.size() ? vram_budget - deq_.size() : 0;
  co.vram_slots = o.expert_vram;
  co.ram_cap = o.expert_ram;
  co.cpu = cpu_on && cpu_has_avx512bf16();
  cache_ = std::make_unique<datapath::ExpertCache>(co);
  HIP_CHECK(hipEventCreateWithFlags(&ev_route_, hipEventDisableTiming));
  int th = std::max(1, (int)std::thread::hardware_concurrency() / 2);
  if (const char* e = getenv("KORAT_MOE_THREADS")) th = atoi(e);
  if (co.cpu) {
    pool_ = std::make_unique<CpuPool>(th);
    datapath::ExpertCache::Cpu cpu;
    cpu.time = [this](int n) { return cost.cpu(n); };
    if (const char* e = getenv("KORAT_MOE_STREAM_MIN")) cpu.stream_min = atoi(e);
    cache_->set_cpu(cpu);
    LOGI("experts loaded in %.1f s: %s; CPU %d threads; one RAM expert streams instead of CPU from %d tokens on",
         t.ms() / 1000, desc().c_str(), th, cache_->crossover());
  } else {
    LOGI("experts loaded in %.1f s: %s", t.ms() / 1000, desc().c_str());
  }
}

void Moe::ensure_rows(int M) {
  if (M <= cap_rows_) return;
  for (void* p : {(void*)h_idx_, (void*)h_x_, (void*)h_y_, (void*)h_sel_, (void*)h_ent_, (void*)h_idx_next_})
    if (p) (void)hipHostFree(p);
  cap_rows_ = std::max(M, 64);
  const size_t P = (size_t)cap_rows_ * k_;
  HIP_CHECK(hipHostMalloc((void**)&h_idx_, P * 4));
  HIP_CHECK(hipHostMalloc((void**)&h_idx_next_, P * 4));
  HIP_CHECK(hipHostMalloc((void**)&h_x_, (size_t)cap_rows_ * H_ * 2));
  HIP_CHECK(hipHostMalloc((void**)&h_y_, P * H_ * 4));
  HIP_CHECK(hipHostMalloc((void**)&h_sel_, P));
  ent_cap_ = (int)P + E_;
  HIP_CHECK(hipHostMalloc((void**)&h_ent_, (size_t)ent_cap_ * sizeof(kern::MoeEntry) * 2));
}

void Moe::forward(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo,
                  const float* logits_next) {
  Timer tt;
  ensure_rows(M);
  moe_watch(st_main(), cache_->copy_stream(), layer, M, "the work before this MoE layer");
  const int P = M * k_;
  hipStream_t st = st_main();
  DBuf didx((size_t)P * 4), dw((size_t)P * 4);
  kern::moe_route(logits, M, E_, k_, c_.norm_topk, didx.as<int>(), dw.as<float>(), st);
  HIP_CHECK(hipMemcpyAsync(h_idx_, didx.get(), (size_t)P * 4, hipMemcpyDeviceToHost, st));
  const bool pf = logits_next && cache_->may_miss() && layer + 1 < c_.layers && M <= 16;
  DBuf dnx, dnw;
  if (pf) {
    dnx = DBuf((size_t)P * 4);
    dnw = DBuf((size_t)P * 4);
    kern::moe_route(logits_next, M, E_, k_, c_.norm_topk, dnx.as<int>(), dnw.as<float>(), st);
    HIP_CHECK(hipMemcpyAsync(h_idx_next_, dnx.get(), (size_t)P * 4, hipMemcpyDeviceToHost, st));
  }
  HIP_CHECK(hipMemcpy2DAsync(h_x_, (size_t)H_ * 2, xn, (size_t)ldn * 2, (size_t)H_ * 2, M, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipEventRecord(ev_route_, st));
  // quantised activations: the rows' codes and scales, once per call (every expert path's gate / up reads them)
  const bool qa = at_ != DT::BF16;
  const size_t xbits = kern::dt_bits(at_);
  DBuf xq, xs;
  if (qa) {
    xq = DBuf((size_t)M * H_ * xbits / 8);
    xs = DBuf((size_t)M * 4);
    kern::QuantArgs q;
    q.x = xn; q.ldx = ldn; q.M = M; q.K = H_; q.pro = kern::Pro::BF16; q.group = rot_gu_;
    q.q = xq.get(); q.ldq = H_; q.qt = at_; q.sq = xs.as<float>();
    kern::quant_rows(q, st);
  }
  {
    Timer tw;
    while (hipEventQuery(ev_route_) == hipErrorNotReady) _mm_pause();
    stats().route_wait_ms += tw.ms();
  }
  std::map<int, std::vector<int>> by;
  for (int p = 0; p < P; p++) by[h_idx_[p]].push_back(p);
  // h: the SwiGLU rows (bf16), one per pair in the order the expert paths take them (slots; down reads them in that
  // order and writes its pair rows of y), hq / hs: their codes and scales with quantised activations. y is fp32, or
  // bf16 with the opt-in sched::lossy().moe_bf16 (half the bytes written by down and read by the combine; rounds
  // each expert's output to bf16 before the weighted sum)
  const bool yb = sched::lossy().moe_bf16;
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
    kern::quant_rows(q, st);
  };
  int slot = 0;  // next h row
  int ent_used = 0;
  // GPU compute of a set of experts whose blobs are in device memory
  auto compute = [&](const std::vector<ExpertRef>& js) {
    // experts by routed rows (runtime/sched/moe.h moe_paths); int4 g64 has no skinny path
    const bool sk_ok = !gs_ && kern::moe_skinny_supported(wt_, 2 * I_, H_, at_) && kern::moe_skinny_supported(wt_, H_, I_, at_);
    const sched::MoePaths paths = sched::moe_paths(wt_, sk_ok, at_);
    const int gmin = paths.gemm_min, skmin = paths.sk_min;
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
      ent_used += 2 * nent;
      DBuf de((size_t)nent * 2 * sizeof(kern::MoeEntry));
      HIP_CHECK(hipMemcpyAsync(de.get(), ent, (size_t)nent * 2 * sizeof(kern::MoeEntry), hipMemcpyHostToDevice, st));
      kern::moe_gemv(de.as<kern::MoeEntry>(), nent, xg, ldg, wt_, 2 * I_, H_, true, h.get(), I_, kern::OutMode::StoreBF16, st,
                     gs_, at_, sxg);
      quant_h(s0, slot - s0);
      kern::moe_gemv(de.as<kern::MoeEntry>() + nent, nent, xd, I_, wt_, H_, I_, false, y.get(), H_, ymode, st, gs_, at_,
                     sxd);
      moe_watch(st, nullptr, layer, M, "expert GEMVs");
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
      DBuf ds[3][2];
      for (int cl = 0; cl < 3; cl++)
        for (int p = 0; p < 2; p++)
          if (!sk[cl][p].empty()) ds[cl][p] = upload(sk[cl][p]);
      for (int cl = 0; cl < 3; cl++)
        if (!sk[cl][0].empty())
          kern::moe_skinny(ds[cl][0].as<kern::MoeSkEntry>(), (int)sk[cl][0].size(), 16 << cl, xg, ldg, wt_, 2 * I_, H_,
                           true, h.get(), I_, kern::OutMode::StoreBF16, st, at_, sxg);
      quant_h(s0, slot - s0);
      for (int cl = 0; cl < 3; cl++)
        if (!sk[cl][1].empty())
          kern::moe_skinny(ds[cl][1].as<kern::MoeSkEntry>(), (int)sk[cl][1].size(), 16 << cl, xd, I_, wt_, H_, I_, false,
                           y.get(), H_, ymode, st, at_, sxd);
      moe_watch(st, nullptr, layer, M, "expert skinny");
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
      const size_t ebf = (size_t)3 * I_ * H_;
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
            rt::dequant_rows_g4(blob, (const float*)(blob + off_sgu_), 2 * I_, H_, gs_, d, st);
            rt::dequant_rows_g4(blob + off_dn_, (const float*)(blob + off_sdn_), H_, I_, gs_, d + (size_t)2 * I_ * H_, st);
            wgu = (const uint8_t*)d;
            wdn = (const uint8_t*)(d + (size_t)2 * I_ * H_);
          }
          pg.push_back({xg, wgu, qz ? (const float*)(blob + off_sgu_) : nullptr, h.as<bf16_t>() + off * I_, n, tg});
          pg.back().xrow = drows.as<int>() + (off - s0);
          pg.back().sx = sxg;
          pd.push_back({(const uint8_t*)xd + off * xdrb, wdn, qz ? (const float*)(blob + off_sdn_) : nullptr, y.get(), n, td});
          pd.back().orow = dprs.as<int>() + (off - s0);
          pd.back().sx = sxd ? sxd + off : nullptr;
          tg += rt::gemm_grouped_tiles(n, 2 * I_, at_);
          td += rt::gemm_grouped_tiles(n, H_, at_);
          off += n;
        }
        DBuf dpg = upload(pg), dpd = upload(pd);
        kern::GemmA a{};
        a.xt = at_; a.ldx = ldg; a.wt = gwt; a.ldw = H_; a.N = 2 * I_; a.K = H_;
        kern::GemmOut og;
        og.ldo = I_;
        rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tg, true, og, st);
        quant_h((int)b0, (int)(off - b0));
        kern::GemmA b{};
        b.xt = at_; b.ldx = I_; b.wt = gwt; b.ldw = I_; b.N = H_; b.K = I_;
        kern::GemmOut od;
        od.ldo = H_; od.mode = ymode;
        rt::gemm_grouped(b, dpd.as<kern::GemmProb>(), (int)pd.size(), td, false, od, st);
        moe_watch(st, nullptr, layer, M, gs_ ? "dequant + grouped GEMMs" : "grouped GEMMs");
      }
    }
  };
  // CPU compute of the RAM experts the cache left on the CPU (overlapping the GPU work queued before)
  DBuf yc, dsel;
  auto compute_cpu = [&](const std::vector<ExpertRef>& cpu) {
    if (cpu.empty()) {
      dsel = DBuf((size_t)P);
      HIP_CHECK(hipMemsetAsync(dsel.get(), 0, (size_t)P, st));
      return;
    }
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
    HIP_CHECK(hipMemcpyAsync(yc.get(), h_y_, (size_t)P * H_ * 4, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(dsel.get(), h_sel_, (size_t)P, hipMemcpyHostToDevice, st));
    stats().cpu_ms += tc.ms();
  };
  // the call's experts (increasing ids): VRAM hits first (the GPU works while the rest loads), then the misses
  // batch by batch as they land in device memory, then the ones left to the CPU; results go to y / yc per pair, so
  // the order does not change them
  std::vector<int> ids, ntok;
  std::vector<std::vector<int>*> prs;
  for (auto& [e, v] : by) {
    ids.push_back(e);
    ntok.push_back((int)v.size());
    prs.push_back(&v);
  }
  cache_->begin(layer, ids, ntok, M);
  if (pf) {  // the next layer's predicted experts: NVMe reads behind this layer's demand reads
    std::vector<int> nx(h_idx_next_, h_idx_next_ + P);
    std::sort(nx.begin(), nx.end());
    nx.erase(std::unique(nx.begin(), nx.end()), nx.end());
    cache_->prefetch(layer + 1, nx.data(), (int)nx.size());
  }
  {
    std::vector<ExpertRef> js;
    for (size_t i = 0; i < ids.size(); i++)
      if (cache_->hit((int)i)) js.push_back({cache_->ptr((int)i), prs[i]});
    if (!js.empty()) compute(js);
  }
  std::vector<std::pair<int, const uint8_t*>> ready;
  while (cache_->next_ready(ready)) {
    std::vector<ExpertRef> js;
    for (auto& [i, p] : ready) js.push_back({p, prs[i]});
    compute(js);
  }
  {
    std::vector<ExpertRef> cj;
    for (auto& [i, p] : cache_->cpu_list()) cj.push_back({p, prs[i]});
    compute_cpu(cj);
  }
  cache_->end();
  moe_watch(st, cache_->copy_stream(), layer, M, "nvme + cpu experts");
  if (yb)
    kern::moe_combine2(y.as<bf16_t>(), yc ? yc.as<float>() : nullptr, dsel.as<uint8_t>(), H_, dw.as<float>(), M, k_, H_,
                       out, ldo, st);
  else
    kern::moe_combine2(y.as<float>(), yc ? yc.as<float>() : y.as<float>(), dsel.as<uint8_t>(), H_, dw.as<float>(), M, k_,
                       H_, out, ldo, st);
  moe_watch(st_main(), nullptr, layer, M, "combine");
  stats().ms_total += tt.ms();
}

}  // namespace korat::llm
