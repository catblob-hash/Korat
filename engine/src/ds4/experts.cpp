#include "ds4/experts.h"
#include <algorithm>
#include <cstring>
#include "core/common.h"
#include "arch/kernels.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ds4_ops.h"
#include "runtime/ops.h"

namespace korat::ds4 {

using namespace kern::ds4;

namespace {
datapath::ExpertCache::Opts cache_opts(const Config& c, int layers, const RunOpts& o, size_t vram, size_t ram_cap) {
  datapath::ExpertCache::Opts co;
  co.layers = layers;
  co.first_layer = o.first_layer;
  co.experts = c.experts;
  co.topk = c.topk;
  co.slot = Experts::kBytes;
  co.store = o.store;
  co.vram = vram;
  co.ram_cap = ram_cap;
  co.ckpt_kind = datapath::ExpertCache::Kind::Raw;
  return co;
}
}  // namespace

Experts::Experts(const Ckpt& ck, const Config& c, int layers, const RunOpts& o, size_t vram_budget, size_t ram_cap)
    : ck_(ck), c_(c), o_(o), cache_([&] {
        auto co = cache_opts(c, layers, o, vram_budget, ram_cap);
        co.ckpt = [this](int layer, int e, uint8_t* dst) { read_shards(layer, e, dst); };
        return co;
      }()) {
  // (token, expert) pairs of one call: decode keeps them all side by side, the layer-major prefill (T > 8) computes
  // one expert at a time in rows [0, its tokens)
  const int maxT = std::max({o.chunk, o.max_prefill, 8});
  cap_rows_ = maxT * c.topk;
  const size_t R = (size_t)maxT;
  xg_ = DBuf(R * c.dim * 2, false);
  gu_ = DBuf(R * 2 * c.inter * 2, false);
  hq_ = DBuf(R * c.inter * 2, false);
  eo_ = DBuf(R * c.dim * 2, false);
  cnt_ = DBuf(256, false);
  cnt_.zero();
  wdev_ = DBuf((size_t)cap_rows_ * 4, false);
  rows_dev_ = DBuf((size_t)cap_rows_ * 4 * 2, false);
  deq_ = DBuf((size_t)2 * c.inter * (c.dim / 32) + (size_t)2 * c.inter * 4 + 4096, false);
  dbad_ = DBuf(256, false);
  dbad_.zero();
  pin_.reserve((size_t)cap_rows_ * 4 * 3);  // pinned now; forward() holds it
  pin_.done(nullptr);
}

Experts::~Experts() {
}

W Experts::w13(const uint8_t* b) const {
  W w;
  w.w = b;
  w.s = b + kOffS13;
  w.f = WF::FP4;
  w.N = 2 * c_.inter;
  w.K = c_.dim;
  w.ldw = c_.dim / 2;
  w.lds = c_.dim / 32;
  return w;
}
W Experts::w2(const uint8_t* b) const {
  W w;
  w.w = b + kOffC2;
  w.s = b + kOffS2;
  w.f = WF::FP4;
  w.N = c_.dim;
  w.K = c_.inter;
  w.ldw = c_.inter / 2;
  w.lds = c_.inter / 32;
  return w;
}

// one expert from the checkpoint shards into the slot layout (host memory; layers without a store)
void Experts::read_shards(int layer, int e, uint8_t* dst) {
  const std::string p = strf("layers.%d.ffn.experts.%d.", layer, e);
  struct Part { const char* n; size_t off, bytes; };
  const Part parts[6] = {{"w1.weight", 0, kC13 / 2},           {"w3.weight", kC13 / 2, kC13 / 2},
                         {"w2.weight", kOffC2, kC2},           {"w1.scale", kOffS13, kS13 / 2},
                         {"w3.scale", kOffS13 + kS13 / 2, kS13 / 2}, {"w2.scale", kOffS2, kS2}};
  for (const Part& q : parts) {
    const std::string n = p + q.n;
    const SafeTensors& f = ck_.file(n);
    const TInfo& t = f.info(n);
    if (t.nbytes != q.bytes) FAIL("%s: %zu bytes, expected %zu", n.c_str(), t.nbytes, q.bytes);
    Uploader::get().read_file(dst + q.off, f.file(), f.file_offset(t), t.nbytes);
  }
}

void Experts::forward(int layer, const bf16_t* xq, int64_t ldx, const int* idx, const float* w, int T, float* y,
                      int64_t ldy) {
  Timer tt;
  const int k = c_.topk;
  struct P { int e, t, j; float w; };
  std::vector<P> pr;
  pr.reserve((size_t)T * k);
  for (int t = 0; t < T; t++)
    for (int j = 0; j < k; j++) pr.push_back({idx[t * k + j], t, j, w[t * k + j]});
  std::sort(pr.begin(), pr.end(), [](const P& a, const P& b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
  if ((int)pr.size() > cap_rows_) FAIL("experts: %zu pairs > capacity %d", pr.size(), cap_rows_);
  PinnedStage::Use pin(pin_, (size_t)cap_rows_ * 4 * 3, st_main());  // pinned again if the governor took it while idle
  h_pin_rows_ = (int*)pin.get();
  h_pin_w_ = (float*)(pin.get() + (size_t)cap_rows_ * 4 * 2);
  // pair rows (sorted by expert) and, per token, its pairs in expert order (combine order)
  int* rows = h_pin_rows_;
  int* pidx = h_pin_rows_ + cap_rows_;
  std::vector<int> cnt(T, 0);
  for (size_t i = 0; i < pr.size(); i++) {
    rows[i] = pr[i].t;
    h_pin_w_[i] = pr[i].w;
    pidx[pr[i].t * k + cnt[pr[i].t]++] = (int)i;
  }
  const hipStream_t st = st_main();
  HIP_CHECK(hipMemcpyAsync(rows_dev_.get(), h_pin_rows_, (size_t)cap_rows_ * 4 + (size_t)T * k * 4, hipMemcpyHostToDevice, st));
  HIP_CHECK(hipMemcpyAsync(wdev_.get(), h_pin_w_, pr.size() * 4, hipMemcpyHostToDevice, st));
  // distinct experts (increasing ids) and their pair ranges; the cache finds the hits and starts the misses' reads
  struct G { int e; size_t a, b; };
  std::vector<G> gs;
  std::vector<int> ids, ntok;
  for (size_t a = 0; a < pr.size();) {
    size_t b = a;
    while (b < pr.size() && pr[b].e == pr[a].e) b++;
    gs.push_back({pr[a].e, a, b});
    ids.push_back(pr[a].e);
    ntok.push_back((int)(b - a));
    a = b;
  }
  cache_.begin(layer, ids, ntok, T);
  const int D = c_.dim, F = c_.inter;
  const bool big = T > 8;  // layer-major prefill: one expert at a time, scratch rows from 0, added in id order
  auto compute = [&](const G& g, const uint8_t* s) {
    const int n = (int)(g.b - g.a);
    const size_t base = big ? 0 : g.a;
    const int* drows = rows_dev_.as<int>() + g.a;
    const bf16_t* x = xq;
    int64_t lx = ldx;
    if (T > 1) {
      gather_rows_bf16(xq, ldx, drows, n, D, xg_.as<bf16_t>() + base * D, D, st);
      x = xg_.as<bf16_t>() + base * D;
      lx = D;
    }
    bf16_t* gu = gu_.as<bf16_t>() + base * 2 * F;
    bf16_t* hq = hq_.as<bf16_t>() + base * F;
    bf16_t* eo = eo_.as<bf16_t>() + base * D;
    // MXFP4 GEMM (exact: e2m1 * 2^(s - ref) widened to bf16, fp32 accumulation, * 2^ref per row)
    auto mxgemm = [&](const W& wd, const bf16_t* xx, int64_t lxx, bf16_t* out, int64_t ldo) {
      uint8_t* wsc = deq_.as<uint8_t>();
      float* sw = (float*)(wsc + (size_t)wd.N * (wd.K / 32));
      mxf4_pack(wd.s, wd.N, wd.K / 32, wsc, sw, dbad_.as<int>(), st);
      kern::GemmA ga{xx, lxx, kern::DT::BF16, nullptr, wd.w, wd.K, kern::DT::MXF4, sw, n, wd.N, wd.K};
      ga.wsc = wsc;
      ga.ldsc = wd.N;
      rt::gemm(ga, kern::GemmOut{out, ldo, kern::OutMode::StoreBF16}, st);
    };
    if (n <= 8) {
      GemvA ga;
      ga.x = x; ga.ldx = lx; ga.w = w13(s); ga.M = n; ga.ob = gu; ga.ldo = 2 * F;
      gemv(ga, st);
    } else {
      mxgemm(w13(s), x, lx, gu, int64_t(2) * F);
    }
    swiglu_quant(gu, gu + F, int64_t(2) * F, n, F, c_.swiglu_limit, wdev_.as<float>() + g.a, hq, F, st);
    if (n <= 8) {
      GemvA ga;
      ga.x = hq; ga.ldx = F; ga.w = w2(s); ga.M = n; ga.ob = eo; ga.ldo = D;
      gemv(ga, st);
    } else {
      mxgemm(w2(s), hq, F, eo, D);
    }
    if (big) add_bf16_f32(eo, D, drows, n, D, y, ldy, st);
  };
  // decode: up to 8 experts per launch (w1|w3 GEMVs, SwiGLU + act_quant, w2 GEMVs), same numerics as compute()
  auto compute_batch = [&](const std::vector<std::pair<const G*, const uint8_t*>>& list) {
    for (size_t i0 = 0; i0 < list.size(); i0 += 8) {
      GemvBatch b13, b2;
      RowSegs sg;
      for (size_t i = i0; i < std::min(list.size(), i0 + 8); i++) {
        const G& g = *list[i].first;
        const uint8_t* s = list[i].second;
        const int n = (int)(g.b - g.a);
        const bf16_t* x = xq;
        int64_t lx = ldx;
        if (T > 1) {
          gather_rows_bf16(xq, ldx, rows_dev_.as<int>() + g.a, n, D, xg_.as<bf16_t>() + g.a * D, D, st);
          x = xg_.as<bf16_t>() + g.a * D;
          lx = D;
        }
        GemvA& a13 = b13.a[b13.n++];
        a13.x = x; a13.ldx = lx; a13.w = w13(s); a13.M = n; a13.ob = gu_.as<bf16_t>() + g.a * 2 * F; a13.ldo = 2 * F;
        GemvA& a2 = b2.a[b2.n++];
        a2.x = hq_.as<bf16_t>() + g.a * F; a2.ldx = F; a2.w = w2(s); a2.M = n; a2.ob = eo_.as<bf16_t>() + g.a * D;
        a2.ldo = D;
        sg.a[sg.cnt] = (int)g.a;
        sg.n[sg.cnt++] = n;
      }
      gemv_batch(b13, st);
      swiglu_quant_segs(gu_.as<bf16_t>(), gu_.as<bf16_t>() + F, int64_t(2) * F, sg, F, c_.swiglu_limit, wdev_.as<float>(),
                        hq_.as<bf16_t>(), F, st);
      gemv_batch(b2, st);
    }
  };
  if (big) {
    // in id order (y accumulates expert by expert): hits in place, misses as each lands
    for (size_t i = 0; i < gs.size(); i++) compute(gs[i], cache_.hit((int)i) ? cache_.ptr((int)i) : cache_.acquire((int)i));
    cache_.end();
  } else {
    // 1. VRAM hits (the GPU works while the rest loads)
    {
      std::vector<std::pair<const G*, const uint8_t*>> hits;
      for (size_t i = 0; i < gs.size(); i++)
        if (cache_.hit((int)i)) hits.push_back({&gs[i], cache_.ptr((int)i)});
      compute_batch(hits);
    }
    // 2. then every miss as soon as the cache has it in device memory
    std::vector<std::pair<int, const uint8_t*>> ready;
    while (cache_.next_ready(ready)) {
      std::vector<std::pair<const G*, const uint8_t*>> batch;
      for (auto& [i, s] : ready) batch.push_back({&gs[i], s});
      compute_batch(batch);
    }
    cache_.issue_idle_prefetch();  // NVMe would idle now (rest of this layer + the next layer's attention)
    moe_combine(eo_.as<bf16_t>(), D, rows_dev_.as<int>() + cap_rows_, T, k, D, y, ldy, st);
    cache_.end();
  }
  if (stats().calls % 64 == 0) {  // MXF4 GEMM range check (scales never span 27 binades in this checkpoint)
    int bad = 0;
    HIP_CHECK(hipMemcpyAsync(&bad, dbad_.get(), 4, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));
    if (bad) FAIL("experts: an expert's scales exceed the MXF4 GEMM exponent window");
  }
  stats().ms_total += tt.ms();
}

// One token: the same cache calls as forward()'s decode branch; per batch of resident experts two grouped launches:
// w1|w3 GEMVs with the SwiGLU on their outputs (routing weight applied), then the w2 GEMVs with act_quant on the fly.
// Bit-identical to forward()'s gemv_batch + swiglu_quant_segs + gemv_batch.
void Experts::forward_dec(int layer, const bf16_t* xq, const int* idx, const float* w) {
  Timer tt;
  const int k = c_.topk, D = c_.dim, F = c_.inter;
  struct P { int e; float w; int o; };  // o: top-k position (the combine sums eo in top-k order, as moe_combine)
  P pr[16];
  for (int j = 0; j < k; j++) pr[j] = {idx[j], w[j], j};
  std::sort(pr, pr + k, [](const P& a, const P& b) { return a.e < b.e; });
  std::vector<int> ids(k);
  for (int j = 0; j < k; j++) ids[j] = pr[j].e;
  cache_.begin(layer, ids, {}, 1);
  const hipStream_t st = st_main();
  auto run = [&](const std::vector<std::pair<int, const uint8_t*>>& list) {  // (pair index, expert)
    for (size_t i0 = 0; i0 < list.size(); i0 += 8) {
      GGemv g13, g2;
      for (size_t i = i0; i < std::min(list.size(), i0 + 8); i++) {
        const int j = list[i].first, o = pr[j].o;
        const uint8_t* s = list[i].second;
        GSeg& a = g13.s[g13.n++];
        a.w = w13(s); a.x = xq; a.epi = GE_SWIGLU; a.wt = pr[j].w; a.lim = c_.swiglu_limit;
        a.ob = hq_.as<bf16_t>() + (size_t)o * F;
        GSeg& b = g2.s[g2.n++];
        b.w = w2(s); b.x = hq_.as<bf16_t>() + (size_t)o * F;  // act-quantised by g13's tail
        b.ob = eo_.as<bf16_t>() + (size_t)o * D;
      }
      g13.tail = GT_QUANT;
      g13.counter = cnt_.as<unsigned>();
      rt::ds4::gemv_group(g13, st);
      rt::ds4::gemv_group(g2, st);
    }
  };
  {
    std::vector<std::pair<int, const uint8_t*>> hits;
    for (int j = 0; j < k; j++)
      if (cache_.hit(j)) hits.push_back({j, cache_.ptr(j)});
    run(hits);
  }
  std::vector<std::pair<int, const uint8_t*>> ready;
  while (cache_.next_ready(ready)) run(ready);
  cache_.issue_idle_prefetch();
  cache_.end();
  stats().ms_total += tt.ms();
}

}  // namespace korat::ds4
