#include "runtime/seg.h"
#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/sched/common.h"

namespace korat {

thread_local bool g_seg_pending = false;

namespace {
struct Rec {
  bool on = false;
  std::vector<kern::SegStage> st;
  bool qpend = false;  // a queued quant not yet taken by a GEMV (always the last queued op)
  kern::QuantArgs q;
  int maxK = 0;        // longest prologue row of the queued stages
  DBuf bar;            // barrier counter + progress word (zeroed once)
  int* err_h = nullptr;
  int* err_d = nullptr;
  unsigned base = 0, seq = 0;
  int wgps = 0;
  // KORAT_SEG_TRACE=<n>: wall-clock stamps of every launch of the n-th scope -> KORAT_SEG_TRACE_OUT (seg_trace).bin/.txt
  int scope_no = 0, trace_at = -1, tr_launches = 0;
  bool tracing = false;
  DBuf tr;
  std::string tr_meta;
};
constexpr int kTrLaunch = 256 * (1 + 3 * kern::kSegMaxStages);  // stamps per launch (<= 256 workgroups)
constexpr int kTrMaxLaunches = 128;
thread_local Rec* g_rec = nullptr;

// KORAT_SEG_STATS=1: per-scope counts at exit (how the step is cut)
struct Stats { int64_t scopes, launches, stages, prologues, lone_quants, gemv_no, quant_no; };
Stats g_st{};
bool stats_on() {
  static const bool on = [] {
    const char* e = getenv("KORAT_SEG_STATS");
    if (!(e && *e && strcmp(e, "0"))) return false;
    atexit([] {
      const double n = g_st.scopes ? (double)g_st.scopes : 1.0;
      fprintf(stderr, "[seg] %" PRId64 " scopes; per scope: %.1f launches, %.1f stages (%.1f with a quant prologue), %.1f lone "
              "quants, GEMVs refused %.1f, quants refused %.1f\n", g_st.scopes, g_st.launches / n, g_st.stages / n,
              g_st.prologues / n, g_st.lone_quants / n, g_st.gemv_no / n, g_st.quant_no / n);
    });
    return true;
  }();
  return on;
}
}  // namespace

void seg_flush() {
  Rec* r = g_rec;
  g_seg_pending = false;
  if (!r) return;
  hipStream_t s = dev().stream;
  if (!r->st.empty()) {
    kern::SegPlan p;
    p.lds = r->maxK * 2;
    const sched::SegSplit sp = sched::seg_split(kern::seg_resident(p.lds, r->wgps));
    p.compute = sp.compute;
    p.stream = sp.stream;
    p.win_chunks = sp.win_chunks;
    if (r->tracing && r->tr_launches < kTrMaxLaunches) {
      p.trace = r->tr.as<unsigned long long>() + (int64_t)r->tr_launches * kTrLaunch;
      char b[160];
      snprintf(b, sizeof b, "launch %d n %d compute %d stream %d lds %d\n", r->tr_launches, (int)r->st.size(), p.compute,
               p.stream, p.lds);
      r->tr_meta += b;
      for (const kern::SegStage& S : r->st) {
        snprintf(b, sizeof b, "stage N %d K %d wt %d swiglu %d mode %d pro %d group %d pK %d\n", S.g.N, S.g.K, (int)S.g.wt,
                 (int)S.g.swiglu, (int)S.g.mode, S.pro, S.group, S.pK);
        r->tr_meta += b;
      }
      r->tr_launches++;
    }
    kern::seg_run(r->st.data(), (int)r->st.size(), p, r->bar.as<unsigned>(), r->err_d, r->base, r->seq++, s);
    if (stats_on()) {
      g_st.launches++;
      g_st.stages += (int64_t)r->st.size();
      for (const kern::SegStage& S : r->st) g_st.prologues += S.pro >= 0;
    }
    r->st.clear();
    r->maxK = 0;
  }
  if (r->qpend) {
    r->qpend = false;
    kern::quant_rows(r->q, s);
    if (stats_on()) g_st.lone_quants++;
  }
}

namespace rt {

bool seg_enabled() {
  static const bool on = [] { const char* e = getenv("KORAT_SEG"); return e && *e && strcmp(e, "0"); }();
  return on;
}

bool seg_quant(const kern::QuantArgs& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (!kern::seg_quant_ok(a)) {
    if (stats_on()) g_st.quant_no++;
    return false;
  }
  if (r->qpend) seg_flush();  // the earlier quant found no GEMV: it runs on its own, in order
  r->q = a;
  r->qpend = true;
  g_seg_pending = true;
  return true;
}

bool seg_gemv(const kern::GemvA& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (!kern::seg_gemv_ok(a)) {
    if (stats_on()) g_st.gemv_no++;
    return false;
  }
  kern::SegStage S;
  S.g = a;
  if (r->qpend && a.x == r->q.xr && r->q.K == a.K) {  // this GEMV reads the queued quant's row: its prologue
    const kern::QuantArgs& q = r->q;
    S.pro = (int)q.pro;
    S.group = q.group;
    S.px = q.x;
    S.pldx = q.ldx;
    S.pK = q.K;
    S.vec = q.vec;
    S.eps = q.eps;
    S.xr = q.xr;
    S.xo = q.xo;
    r->qpend = false;
  } else if (r->qpend) {
    seg_flush();
  }
  if ((int)r->st.size() == kern::kSegMaxStages) seg_flush();
  if (S.pro >= 0) r->maxK = std::max(r->maxK, S.pK);
  r->st.push_back(S);
  g_seg_pending = true;
  return true;
}

SegScope::SegScope(bool on) {
  if (!on || !seg_enabled()) return;
  if (!g_rec) {
    Rec* r = new Rec();
    r->bar = DBuf(4096, false);
    HIP_CHECK(hipMemsetAsync(r->bar.get(), 0, 4096, dev().stream));
    HIP_CHECK(hipHostMalloc((void**)&r->err_h, sizeof(int), hipHostMallocMapped | hipHostMallocCoherent));
    *r->err_h = 0;
    HIP_CHECK(hipHostGetDevicePointer((void**)&r->err_d, r->err_h, 0));
    r->wgps = device::gpu().wgps;  // the WGPs work runs on (under emulation not HIP's count: the grid barrier needs them all)
    g_rec = r;
  }
  Rec* r = g_rec;
  r->scope_no++;
  if (r->trace_at < 0) {
    const char* e = getenv("KORAT_SEG_TRACE");
    r->trace_at = e && *e ? atoi(e) : 0;
  }
  if (r->trace_at > 0 && r->scope_no == r->trace_at) {
    r->tr = DBuf((size_t)kTrLaunch * kTrMaxLaunches * 8, false);
    HIP_CHECK(hipMemsetAsync(r->tr.get(), 0, r->tr.size(), dev().stream));
    r->tracing = true;
    r->tr_launches = 0;
    r->tr_meta.clear();
  }
  if (*(volatile int*)g_rec->err_h) FAIL("persistent decode segment: a grid barrier wait timed out (unset KORAT_SEG)");
  g_rec->on = true;
  on_ = true;
  if (stats_on()) g_st.scopes++;
}

SegScope::~SegScope() {
  if (!on_) return;
  seg_flush();
  Rec* r = g_rec;
  r->on = false;
  if (r->tracing) {
    r->tracing = false;
    std::vector<unsigned long long> h((size_t)kTrLaunch * r->tr_launches);
    HIP_CHECK(hipMemcpyAsync(h.data(), r->tr.get(), h.size() * 8, hipMemcpyDeviceToHost, dev().stream));
    HIP_CHECK(hipStreamSynchronize(dev().stream));
    int dv = 0, khz = 0;
    HIP_CHECK(hipGetDevice(&dv));
    HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dv));
    const char* o = getenv("KORAT_SEG_TRACE_OUT");
    const std::string base = o && *o ? o : "seg_trace";
    FILE* f = fopen((base + ".bin").c_str(), "wb");
    if (f) fwrite(h.data(), 8, h.size(), f), fclose(f);
    f = fopen((base + ".txt").c_str(), "w");
    if (f) fprintf(f, "clock_khz %d stamps_per_launch %d stamps_per_wg %d\n%s", khz, kTrLaunch,
                   1 + 3 * kern::kSegMaxStages, r->tr_meta.c_str()), fclose(f);
    LOGI("segment trace of scope %d (%d launches) written to %s.bin / .txt", r->scope_no, r->tr_launches, base.c_str());
  }
}

}  // namespace rt
}  // namespace korat
