#include "runtime/seg.h"
#include <cinttypes>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "arch/blockq.h"
#include "arch/lowbit.h"
#include "arch/seg_free.h"
#include "device/path.h"
#include "runtime/datapath/copy.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn.h"
#include "runtime/sched/common.h"
#include "runtime/sched/seg_free.h"

namespace korat {

thread_local bool g_seg_pending = false;

namespace {
struct Rg { const uint8_t* a; const uint8_t* b; };  // bytes [a, b)
// M rows of row_b bytes, ld bytes apart
Rg rows_rg(const void* p, int64_t ld, int M, int64_t row_b) {
  const uint8_t* a = (const uint8_t*)p;
  return {a, a + (int64_t)(M - 1) * ld + row_b};
}
// The stage table of a launch (kern::seg_build): up to kSegInline stages travel by value with the kernel arguments (the
// launch after such a one starts 9 us sooner than after one that read its table through a pointer: 2026-12-19, 9070 XT,
// 18.5 against 27.3 us from the end of a launch to the next one's first instruction, two attention kernels between;
// KORAT_SEG_INLINE=0: never by value). A longer table lies in a ring of pinned host memory, or, once the same table
// has been launched before (the tables of a decode step repeat from step to step), in device memory: slots by content,
// filled from the ring by a copy on the stream. A table in the ring stays until the ring comes round (the stream is
// drained first). KORAT_SEG_TABDEV=0: always the ring.
constexpr int kTabSlots = 16;
constexpr size_t kTabBytes = (size_t)kern::kSegMaxStages * kern::kSegDescBytes;
constexpr size_t kRingBytes = 16 * kTabBytes;
struct TabSlot { std::vector<uint8_t> img; uint64_t used = 0; };
struct Rec {
  bool on = false;
  uint8_t* ring_h = nullptr; uint8_t* ring_d = nullptr;  // the ring: host / device-visible address
  size_t ring_at = 0;
  DBuf tabs;           // kTabSlots tables in device memory
  TabSlot slot[kTabSlots];
  std::vector<uint64_t> seen;  // hashes of the tables launched from the ring
  uint64_t clock = 0;
  std::vector<uint8_t> img;
  bool low = false;       // the scope has had a linear of one or two bits (seg_low.inc), or in a GGUF file's block format (seg_bq.inc)
  bool bq = false;        // ... in a block format
  bool lin_only = false;  // the scope queues linears only (a pass of more rows than a step stage holds)
  int lm = 0;             // a step of a Qwen model (seg_general; kern::SegStage::lm)
  bool experts = false;   // ... that has experts
  bool owe = false;       // ... whose Gated DeltaNet stages owe their states the updates
  int mode = 0;        // of the queued stages: 1 one-row, 2 M rows (they keep no rows in LDS); 0 none
  std::vector<Rg> rd, wr;  // M rows: read / written by the stages since the last barrier
  std::vector<kern::SegStage> st;
  uint64_t kinds = 0;  // the stage kinds of st (kern::seg_kinds)
  bool qpend = false;  // a queued quant not yet taken by a GEMV (always the last queued op)
  kern::QuantArgs q;
  // the rows the latest queued prologue leaves in every workgroup's LDS, by the global buffers that would hold them
  int pro = -1;        // its stage
  const void* lr = nullptr; const bf16_t* lo = nullptr;
  int lK = 0;
  bool l8 = false;     // lr: a row of 8-bit codes (its scale in LDS with it)
  bool l4 = false;
  std::vector<std::pair<const uint8_t*, const uint8_t*>> outs;  // written since the last barrier
  DBuf bar;            // barrier counter + progress word (zeroed once)
  int* err_h = nullptr;
  int* err_d = nullptr;
  unsigned base = 0, seq = 0;
  int wgps = 0;
  // KORAT_SEG_TRACE=<n>: wall-clock stamps of every launch of the n-th scope -> KORAT_SEG_TRACE_OUT (seg_trace).bin/.txt;
  // with KORAT_SEG_TRACE_N=<k> > 1 of k scopes from the n-th, kept here and written after the last (seg_trace_write)
  int scope_no = 0, trace_at = -1, trace_n = 1, tr_launches = 0;
  bool tracing = false;
  DBuf tr;
  std::string tr_meta;
  std::vector<int> tr_wgs;              // compute workgroups of each launch of the traced scope
  std::vector<int> tr_ntr;              //   its stamps a workgroup (3 stages + 3)
  std::vector<size_t> tr_off;           //   where its stamps begin in tr
  size_t tr_used = 0;
  std::string tr_all;                   // k > 1: the scopes' metadata and stamps so far
  std::vector<unsigned long long> tr_st;
  DBuf tk;             // top-k scratch of kSegMaxRows rows (zeroed once; every top-k leaves it zeroed)
};
constexpr int kTrLaunch = 256 * kern::kSegStamps;  // stamps per launch of a one-scope trace file (<= 256 workgroups)
constexpr int kTrMaxLaunches = 24;                 //   and its launches
constexpr size_t kTrStamps = 4u << 20;             // stamps of a traced scope (launches past them are not traced)
thread_local Rec* g_rec = nullptr;
// A thread's recorder goes to the next thread that needs one: a job has a thread of its own, and to make a recorder takes a third of a millisecond, 3 MB on the card and as much page-locked
std::mutex g_idle_mu;
std::vector<std::pair<int, Rec*>>& idle() {  // (by the device it was made on; never taken down, as threads end when they will)
  static auto* l = new std::vector<std::pair<int, Rec*>>;
  return *l;
}
struct Holder {
  int device = 0;
  Rec* r = nullptr;
  ~Holder() {
    if (!r) return;
    std::lock_guard<std::mutex> lk(g_idle_mu);
    idle().push_back({device, r});
  }
};
thread_local Holder g_holder;


// A plan file holds lines `<kind> N<n> K<k> wt<w> sw<s> md<m> M<rows> pd=<v> na=<v> st=<0|1> cl=<v> su=<0|1|2>` (kind g1 one
// row, gm M-row GEMV, sk skinny, sq skinny one wave a unit, bq a product by a file's blocks, one row or several: wt = bq::Fmt, md 3 = behind a gate's sums; pd / na / cl / su as SegStage's, st=0 its nostream; any may be left out;
// `lwt=<w>` after the class: only in launches of that weight type), `launch`
// and `kernel` lines (PlanMap) and `plan` lines that start the next
// plan (one before any class line names plan 0; plans may be empty): scope s (from 1) takes plan (s - 1) mod plans (a

// KORAT_SEG_PLAN=<file>; =0: none; unset: the measured device's table (sched::seg_plan_text).
struct Knobs { int pd = -1, na = -1, st = -1, cl = -1, su = -1, sk = -1; };  // st: 0 the streamers skip the stage's weights (SegStage::nostream)
// (sk: `unit=sk` / `unit=gm`, on the line of the class the kept rule of rows gives: the units a step that may round otherwise takes, unit_of)
struct PlanMap : std::unordered_map<uint64_t, Knobs> {
  // `launch [rows=<n>] [wt=<w>] stream=<workgroups> win=<MB> compute=<workgroups> tkj=<1|2|4>`: the streamer count,
  // the streamers' window and the compute count of the launches (of dense stages of n rows whose first GEMV weights
  // that are not bf16 have type w: 1 int8, 2 fp8, 3 int4, 4 / 5 / 10 int8 / fp8 / int4 on 8-bit activations, 0 none, 7 one to two bits (arch/lowbit.h), 8 a GGUF file's blocks (without a line of their own: 7's), 9 NF4; sched::seg_split's otherwise) and the top-k stages'
  // groups a unit (for n rows; 4 otherwise). The line that names the most of rows / wt and fits is taken. A launch with
  // elementwise or MoE-entry stages (hyper-connections, routed experts) of M rows takes the line rows=<kMixedRows + M> if
  // there is one, else the one-row line: its best window is not the dense launch's (Qwen4, 4 rows: 12 MB against 24)
  // `k=<n>`: only launches whose widest linear reads so many inputs (a model's MLP: the streamers' best window goes with the matrices' size)
  struct Launch { int rows = -1, wt = -1, k = -1, stream = -1, win = -1, compute = -1, tkj = -1; };
  static constexpr int kMixedRows = 32;
  std::vector<Launch> launch;
  const Launch* launch_of(int rows, int wt, int k = 0) const {
    if (wt == 8 && std::none_of(launch.begin(), launch.end(), [&](const Launch& l) { return l.wt == 8 && (l.k < 0 || l.k == k); })) wt = 7;
    const Launch* best = nullptr;
    int score = -1;
    for (const Launch& l : launch) {
      if ((l.rows >= 0 && l.rows != rows) || (l.wt >= 0 && wt >= 0 && l.wt != wt) || (l.k >= 0 && l.k != k)) continue;
      const int sc = (l.rows >= 0) * 4 + (l.wt >= 0) * 2 + (l.k >= 0);
      if (sc > score) score = sc, best = &l;
    }
    return best;
  }
  // `kernel <file.co> have=<n> gd4=<n> gd8=<n> kd2=<n> kd4=<n> md2=<n> kf1=<n> kf4=<n>`: the plan's launches run this build of the kernel (a

  std::string co;
  kern::SegFeat feat;
  bool none() const { return empty() && co.empty() && launch.empty(); }
};
const char* kKinds[] = {"", "g1", "gm", "sk", "sq", "bq"};
constexpr int kWt48 = 10;  // (int4 weights on 8-bit activations: 6 is Pack12's, 7 to 9 are launches' alone)
int cls_wt(uint64_t c) {
  if ((c & 7) == 5) return (int)(c >> 55 & 31) + ((c >> 53 & 1) ? 32 : 0);
  const int w = (int)(c >> 3 & 3);
  return c >> 54 & 1 ? 6 : c >> 53 & 1 ? (w == 3 ? kWt48 : w + 3) : w;
}

std::string cls_text(uint64_t c) {
  char b[96];
  const bool many = (c & 7) >= 3;  // (rows past 31 reach into N's lowest bits, nought in a skinny linear's)
  // wt: 0 bf16, 1 int8, 2 fp8, 3 int4; 4 / 5 / 10: int8 / fp8 / int4 on 8-bit activations; 6: bf16 in 12 bits (Layout::Pack12). bq: arch/blockq.h Fmt, and 32 more on 8-bit activations
  snprintf(b, sizeof b, "%s N%d K%d wt%d sw%d md%d M%d", kKinds[c & 7], (int)(c >> 13 & (many ? 0xffffc : 0xfffff)), (int)(c >> 33 & 0xfffff),
           cls_wt(c), (int)(c >> 5 & 1), (int)(c >> 6 & 3), (int)(c >> 8 & (many ? 127 : 31)));
  return b;
}

std::vector<PlanMap> parse_plans(const std::string& text, const char* from) {
  std::vector<PlanMap> v(1);
  bool started = false;  // (a `plan` line before any other names plan 0)
  size_t at = 0;
  int ln = 0;
  while (at < text.size()) {
    size_t e = text.find('\n', at);
    if (e == std::string::npos) e = text.size();
    std::string l = text.substr(at, e - at);
    at = e + 1;
    ln++;
    if (const size_t h = l.find('#'); h != std::string::npos) l.resize(h);
    char kind[8] = {0};
    int N, K, wt, sw, md, M, n = 0;
    if (sscanf(l.c_str(), " %7s", kind) != 1) continue;
    if (!strcmp(kind, "plan")) {
      if (started) v.emplace_back();
      started = true;
      continue;
    }
    started = true;
    if (!strcmp(kind, "launch")) {
      PlanMap::Launch m;
      auto num = [&](const char* key, int& to) {
        if (const char* x = strstr(l.c_str(), key)) to = atoi(x + strlen(key));
      };
      num("rows=", m.rows); num("wt=", m.wt); num(" k=", m.k); num("stream=", m.stream); num("win=", m.win); num("compute=", m.compute);
      num("tkj=", m.tkj);
      v.back().launch.push_back(m);
      continue;
    }
    if (!strcmp(kind, "kernel")) {
      char co[1024] = {0};
      if (sscanf(l.c_str(), " %*s %1023s", co) != 1) FAIL("seg plan %s, line %d: kernel <file.co> ...", from, ln);
      PlanMap& m = v.back();
      m.co = co;
      auto num = [&](const char* key) {
        const char* x = strstr(l.c_str(), key);
        return x ? (uint64_t)strtoull(x + strlen(key), nullptr, 0) : uint64_t(0);
      };
      m.feat.have = num("have="); m.feat.gd4 = (uint32_t)num("gd4="); m.feat.gd8 = (uint32_t)num("gd8=");
      m.feat.kd2 = (uint32_t)num("kd2="); m.feat.kd4 = (uint32_t)num("kd4="); m.feat.md2 = (uint32_t)num("md2="); m.feat.kf1 = (uint32_t)num("kf1="); m.feat.kf4 = (uint32_t)num("kf4=");
      continue;
    }
    uint64_t k = 0;
    for (uint64_t i = 1; i < 6; i++)
      if (!strcmp(kind, kKinds[i])) k = i;
    if (!k || sscanf(l.c_str(), " %*s N%d K%d wt%d sw%d md%d M%d%n", &N, &K, &wt, &sw, &md, &M, &n) != 6)
      FAIL("seg plan %s, line %d: cannot read \"%s\"", from, ln, l.c_str());
    if (k == 5) k |= (uint64_t)(wt & 31) << 55 | (uint64_t)(wt >> 5 & 1) << 53, wt = 0;
    k |= (uint64_t)((wt == kWt48 ? 3 : wt >= 6 ? 0 : wt >= 4 ? wt - 3 : wt) & 3) << 3 | (uint64_t)(sw & 1) << 5 | (uint64_t)(md & 3) << 6 | (uint64_t)(M & 127) << 8 |
         (uint64_t)(N & 0xfffff) << 13 | (uint64_t)(K & 0xfffff) << 33 | (uint64_t)(wt == 4 || wt == 5 || wt == kWt48) << 53 | (uint64_t)(wt == 6) << 54;
    const char* q = l.c_str() + n;
    // `lwt=<w>`: only in launches of that weight type (launch lines' wt; for the bf16 stages a model has under
    // every weight type of its layers). A line with it goes before the class's line without.
    if (const char* x = strstr(q, "lwt=")) k |= (uint64_t)(atoi(x + 4) + 1) << 60;
    Knobs& kn = v.back()[k];
    if (const char* x = strstr(q, "pd=")) kn.pd = atoi(x + 3);
    if (const char* x = strstr(q, "na=")) kn.na = atoi(x + 3);
    if (const char* x = strstr(q, "st=")) kn.st = atoi(x + 3);
    if (const char* x = strstr(q, "cl=")) kn.cl = atoi(x + 3);
    if (const char* x = strstr(q, "su=")) kn.su = atoi(x + 3);
    if (strstr(q, "unit=")) kn.sk = strstr(q, "unit=sk") != nullptr;
  }
  if (v.size() == 1 && v[0].none()) v.clear();
  return v;
}

const std::vector<PlanMap>& seg_plans() {
  // (free: steps that may round otherwise, with the lines that hold for them alone behind the others)
  static const auto read = [](bool free) {
    const char* e = getenv("KORAT_SEG_PLAN");
    if (e && !strcmp(e, "0")) return std::vector<PlanMap>();
    if (!e || !*e) return parse_plans(sched::seg_plan_text() + std::string(free ? sched::seg_plan_free_text() : ""), "(built in)");
    FILE* f = fopen(e, "rb");
    if (!f) FAIL("KORAT_SEG_PLAN: cannot open %s", e);
    std::string t;
    char b[4096];
    for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) t.append(b, n);
    fclose(f);
    std::vector<PlanMap> v = parse_plans(t, e);
    LOGI("seg plan %s: %d plan(s)", e, (int)v.size());
    return v;
  };
  static const std::vector<PlanMap> kept = read(false);
  if (!sched::free_rounding(sched::Free::Decode)) return kept;
  static const std::vector<PlanMap> free = read(true);
  return free;
}

int plan_of(int scope_no) {
  const int n = (int)seg_plans().size();
  return n ? (std::max(scope_no, 1) - 1) % n : -1;
}

// the build of the kernel for a launch: the plan's code object (loaded once a file), else the smallest compiled-in one
// that has what the stages need and ask for. KORAT_SEG_KERNEL=<name>: that compiled-in build where it has the stage
// kinds (`generic`: the one with all of them).
const kern::SegKernel* kernel_for(const PlanMap* m, const kern::SegFeat& need) {
  const uint64_t want = need.have & ~(uint64_t(1) << 31);  // (no stage's)
  auto covers = [&](const kern::SegFeat& f) { return (f.have & want) == want; };
  if (m && !m->co.empty()) {
    static std::unordered_map<std::string, const kern::SegKernel*> loaded;
    const kern::SegKernel*& k = loaded[m->co];
    if (!k) k = kern::seg_kernel_load(m->co.c_str(), m->feat);
    if (covers(k->feat)) return k;  // (a launch of other kinds, a prompt's or a head in 12 bits: the compiled-in builds)
    static bool said = false;
    if (!said) said = true, LOGI("seg plan: %s has not all stage kinds of every launch (have %llu, one needed %llu)", m->co.c_str(), (unsigned long long)k->feat.have, (unsigned long long)need.have);
  }
  static const kern::SegKernel* const forced = [] {
    const char* e = getenv("KORAT_SEG_KERNEL");
    const kern::SegKernel* k = e && *e ? kern::seg_kernel_named(e) : nullptr;
    if (e && *e && !k) FAIL("KORAT_SEG_KERNEL: no compiled-in build named %s", e);
    return k;
  }();
  if (forced && covers(forced->feat)) return forced;
  const kern::SegKernel* k = kern::seg_kernel_pick(need);
  if (!k) FAIL("seg: no build of the decode kernel has the stage kinds %llu", (unsigned long long)need.have);
  return k;
}

// KORAT_SEG_STATS=1: per-scope counts at exit (how the step is cut)
struct Stats { int64_t scopes, launches, stages, prologues, lone_quants, gemv_no, quant_no, gdn_no, tab_val, tab_dev, tab_up; unsigned short_n, short_wg; };
Stats g_st{};
bool stats_on() {
  static const bool on = [] {
    const char* e = getenv("KORAT_SEG_STATS");
    if (!(e && *e && strcmp(e, "0"))) return false;
    atexit([] {
      const double n = g_st.scopes ? (double)g_st.scopes : 1.0;
      fprintf(stderr, "[seg] %" PRId64 " scopes; per scope: %.1f launches, %.1f stages (%.1f with a quant prologue), %.1f lone "
              "quants, GEMVs refused %.1f, quants refused %.1f, GDN steps refused %.1f\n", g_st.scopes, g_st.launches / n, g_st.stages / n,
              g_st.prologues / n, g_st.lone_quants / n, g_st.gemv_no / n, g_st.quant_no / n,
              g_st.gdn_no / n);
      fprintf(stderr, "[seg] launches short of workgroups: %u (%u workgroups missed in all)\n", g_st.short_n, g_st.short_wg);
      fprintf(stderr, "[seg] stage tables: %" PRId64 " launches took theirs by value, %" PRId64 " read it from device memory (%" PRId64
              " copies), the others from pinned host memory\n", g_st.tab_val, g_st.tab_dev, g_st.tab_up);
    });
    return true;
  }();
  return on;
}
// KORAT_SEG_STATS=2: each shape of a linear the kernel refuses, once, with its count at exit
struct Refusal { const char* kind; int xt, wt, M, N, K, mode, swiglu, wl; bool operator<(const Refusal& o) const {
  return std::tie(kind, xt, wt, M, N, K, mode, swiglu, wl) < std::tie(o.kind, o.xt, o.wt, o.M, o.N, o.K, o.mode, o.swiglu, o.wl); } };
void refused(const char* kind, const kern::GemvA& a) {
  if (!stats_on()) return;
  g_st.gemv_no++;
  static const bool list = atoi(getenv("KORAT_SEG_STATS")) >= 2;
  if (!list) return;
  static std::map<Refusal, int64_t>* m = [] {
    auto* p = new std::map<Refusal, int64_t>;
    atexit([] {
      for (auto& [r, n] : *m)
        fprintf(stderr, "[seg] refused %s x %d w %d M %d N %d K %d mode %d swiglu %d layout %d: %" PRId64 "\n", r.kind, r.xt, r.wt,
                r.M, r.N, r.K, r.mode, r.swiglu, r.wl, n);
    });
    return p;
  }();
  (*m)[Refusal{kind, (int)a.xt, (int)a.wt, a.M, a.N, a.K, (int)a.mode, (int)a.swiglu, (int)a.wl}]++;
}
}  // namespace

namespace rt { void lone_post(const kern::QuantArgs& q, hipStream_t s); }  // (below)
static std::atomic<int64_t> g_launches{0};
int64_t rt::seg_launches() { return g_launches.load(std::memory_order_relaxed); }
void seg_flush() {
  Rec* r = g_rec;
  g_seg_pending = false;
  if (!r) return;
  hipStream_t s = dev().stream;
  if (!r->st.empty()) {
    kern::SegPlan p;
    const int lds = kern::seg_lds(r->st.data(), (int)r->st.size());
    // the rows of a launch of dense stages (hyper-connection / MoE launches keep the one-row split: not measured)
    int rows = 1, mrows = 1;  // (mrows: the rows of any stage, for a mixed launch's plan line)
    for (const kern::SegStage& S : r->st) {
      const bool ents = S.ents || S.gents;
      rows = S.ew.op >= 0 || ents ? -1 : rows < 0 ? rows : std::max(rows, S.mrows);
      mrows = std::max({mrows, ents ? 0 : S.mrows, S.ew.op >= 0 ? S.ew.M : 0});  // (MoE entries: mrows is their row tile)
    }
    const int lrows = rows < 0 ? PlanMap::kMixedRows + mrows : rows;
    const sched::SegSplit sp = sched::seg_split(kern::seg_resident(lds, r->wgps), std::max(rows, 1));
    p.compute = sp.compute;
    p.stream = sp.stream;
    p.win_chunks = sp.win_chunks;
    if (r->lm == 2 && r->owe && rows > kern::kSegMaxRows && rows <= 32 && !getenv("KORAT_SEG_PF")) {  // (such a step in one launch, below; 9070 XT, 32 rows of int4 / int8 weights: half the streamers 0.980 / 0.981 of the step, none 0.992 / 0.999)
      const int n = (p.stream + 1) / 2;
      p.compute += p.stream - n, p.stream = n;
    }
    static const int env_warm = getenv("KORAT_SEG_WARM") ? atoi(getenv("KORAT_SEG_WARM")) : -1;
    if (env_warm >= 0) p.warm = env_warm;
    // fewer workgroups for stages that round badly (2026-12-19, Qwen3.5-9B int8: every value tried was slower, 72 / 80
    // by 0.7-1.3% at 1 and 16 rows, 48 / 64 by 1.5-2.1%; the drain at a barrier costs less than the workgroups left out)
    static const int env_na = getenv("KORAT_SEG_NA") ? atoi(getenv("KORAT_SEG_NA")) : 0;
    p.na_sat = env_na;
    p.cl = sp.cl;
    p.skcl = sp.skcl;
    for (int i = 0; i < 4; i++) p.pd[i] = sp.pd[i], p.gpd[i] = sp.gpd[i], p.mpd[i] = sp.mpd[i], p.su[i] = sp.su[i];
    int lwt = 0;  // the launch's weight type: that of its first GEMV whose weights are not bf16 (4 / 5 / 10: on 8-bit activations)
    for (const kern::SegStage& S : r->st)
      if (const uint64_t c = kern::seg_class(S); c && (c >> 3 & 3)) {
        lwt = cls_wt(c);
        break;
      }
    if (r->low) lwt = 7;  // (linears of one to two bits, seg_low.inc)
    if (r->low && r->bq)
      for (const kern::SegStage& S : r->st)
        if (const uint64_t c = kern::seg_class(S); (c & 7) == 5) {
          lwt = kern::bq::nf4((kern::bq::Fmt)(cls_wt(c) & 31)) ? 9 : 8;
          break;
        }
    const PlanMap* pm = nullptr;
    if (const int pi = plan_of(r->scope_no); pi >= 0) {  // the plan's knobs where the stage leaves them open
      const PlanMap& m = seg_plans()[pi];
      pm = &m;
      for (kern::SegStage& S : r->st)
        if (const uint64_t c = kern::seg_class(S)) {
          auto it = m.find(c | (uint64_t)(lwt + 1) << 60);
          if (it == m.end() && lwt == 8) it = m.find(c | (uint64_t)(7 + 1) << 60);
          if (it == m.end()) it = m.find(c);
          if (it != m.end()) {
            if (S.pd < 0) S.pd = it->second.pd;
            if (S.na < 0) S.na = it->second.na;
            if (it->second.st == 0) S.nostream = true;
            if (S.cl < 0) S.cl = it->second.cl;
            if (S.su < 0) S.su = it->second.su;
          }
        }
      // (the grid stays within what is resident)
      const int res = p.compute + p.stream;
      int widest = 0;
      for (const kern::SegStage& S : r->st)
        if (const uint64_t c = kern::seg_class(S)) widest = std::max(widest, (int)(c >> 33 & 0xfffff));
      const PlanMap::Launch* L = m.launch_of(lrows, lwt, widest);
      if (rows < 0 && (!L || L->rows != lrows)) L = m.launch_of(1, lwt, widest);
      if (L) {
        if (L->stream >= 0) p.stream = std::min(L->stream, res - 1), p.compute = res - p.stream;
        if (L->compute > 0) p.compute = std::min(L->compute, res - p.stream);
        if (L->win > 0) p.win_chunks = L->win * 32;
      }
    }
    p.kernel = kernel_for(pm, kern::seg_need(r->st.data(), (int)r->st.size(), p));
    // a launch's stamps: its compute workgroups x (3 stages + 3), one launch behind the other
    const int ntr = 3 * (int)r->st.size() + 3;
    if (r->tracing && r->tr_used + (size_t)p.compute * ntr <= kTrStamps && (r->trace_n > 1 || r->tr_launches < kTrMaxLaunches)) {
      p.trace = r->tr.as<unsigned long long>() + r->tr_used;
      p.trace_n = ntr;
      r->tr_ntr.push_back(ntr);
      r->tr_off.push_back(r->tr_used);
      r->tr_used += (size_t)p.compute * ntr;
      char b[400];
      snprintf(b, sizeof b, "launch %d n %d compute %d stream %d lds %d kernel %s win %d rows %d wt %d ntr %d\n",
               r->tr_launches, (int)r->st.size(), p.compute, p.stream, lds, p.kernel->name, p.win_chunks / 32,
               lrows, lwt, ntr);  // (rows: the launch's plan line, PlanMap::launch_of)
      r->tr_meta += b;
      r->tr_wgs.push_back(p.compute);
      for (const kern::SegStage& S : r->st) {
        // the class, how many pd values change its code, the pd it runs with, its own workgroup count (-1: the rule)
        const uint64_t c = kern::seg_class(S);
        const int pv = c ? kern::seg_pd_values(S) : 1, wt = S.gdn ? 0 : (int)S.g.wt;
        int per = 1;
        const int un = kern::seg_units(S, &per);
        const int wi = wt == (int)kern::DT::BF16 ? 0 : wt == (int)kern::DT::I8 ? 1 : wt == (int)kern::DT::FP8 ? 2 : 3;
        const int q = S.pd >= 0 ? S.pd : (c & 7) == 1 ? p.gpd[wi] : (c & 7) == 2 ? p.mpd[wi] : p.pd[wi];
        // (skinny: su the unit's tiles as SegStage::su asks, suv the values it can take besides 0 as bits; un counts
        // two-tile units)
        const bool isk = (c & 7) == 3, blk = (c & 7) == 5;
        snprintf(b, sizeof b, "stage N %d K %d wt %d swiglu %d mode %d pro %d group %d pK %d bar %d row %d x %d ew %d gdn %d "
                 "sk %d M %d cls %s pdv %d pd %d na %d st %d cl %d clv %d un %d per %d su %d suv %d\n",
                 S.gdn ? S.d.nv * 128 : S.g.N, S.gdn ? 256 : S.g.K,  // (a GDN step: its state's bytes as bf16)
                 wt, (int)S.g.swiglu, (int)S.g.mode, S.pro, S.group, S.pK, (int)S.bar, S.row, S.x.op,
                 S.ew.op, (int)S.gdn, (int)S.sk, S.mrows, c ? cls_text(c).c_str() : "-", pv,
                 std::min(std::max(q, 0), pv - 1), S.na, (int)!S.nostream, S.cl >= 0 ? S.cl : isk ? p.skcl : p.cl,
                 (int)(c && kern::seg_can_claim(S)), un, per,
                 blk ? (S.su >= 0 ? S.su : kern::seg_bq_split(S, p.compute)) : isk ? std::max(0, S.su >= 0 ? S.su : p.su[wi]) : 0, isk || blk ? kern::seg_su_values(S) : 0);
        r->tr_meta += b;
        if (S.x.op >= kern::kSegLow) {  // (linears of one to two bits: outputs, inputs, rows, weight bytes)
          r->tr_meta.pop_back();
          snprintf(b, sizeof b, " low %u N %u K %u units %d wb %u\n", (unsigned)((uintptr_t)S.x.p[9] & 0xffffffff), (unsigned)((uintptr_t)S.x.p[7] >> 32), S.x.w29 * 128, S.x.un, S.x.wb);
          r->tr_meta += b;
        }
      }
      r->tr_launches++;
    }
    const int n = (int)r->st.size();
    const size_t bytes = (size_t)n * kern::kSegDescBytes;
    r->img.resize(bytes);
    const kern::SegTable t = kern::seg_build(r->st.data(), n, p, r->img.data());
    static const bool tabdev = !getenv("KORAT_SEG_TABDEV") || atoi(getenv("KORAT_SEG_TABDEV")) != 0;
    // a short table goes by value with the kernel arguments (KORAT_SEG_INLINE=0: never)
    static const bool inl = !getenv("KORAT_SEG_INLINE") || atoi(getenv("KORAT_SEG_INLINE")) != 0;
    const bool byval = inl && t.inl;
    if (byval && stats_on()) g_st.tab_val++;
    const void* tab = nullptr;
    for (int i = 0; i < kTabSlots && !tab && !byval; i++)
      if (r->slot[i].img.size() == bytes && !memcmp(r->slot[i].img.data(), r->img.data(), bytes)) {
        r->slot[i].used = ++r->clock;
        tab = r->tabs.as<uint8_t>() + (size_t)i * kTabBytes;
        if (stats_on()) g_st.tab_dev++;
      }
    if (!tab && !byval) {
      if (r->ring_at + bytes > kRingBytes) {  // (a launch or a copy may still read the ring's first tables)
        HIP_CHECK(hipStreamSynchronize(s));
        r->ring_at = 0;
      }
      uint8_t* const h = r->ring_h + r->ring_at;
      memcpy(h, r->img.data(), bytes);
      uint64_t key = 1469598103934665603ull;
      for (size_t i = 0; i < bytes; i++) key = (key ^ r->img[i]) * 1099511628211ull;
      if (tabdev && std::find(r->seen.begin(), r->seen.end(), key) != r->seen.end()) {  // its second launch: a slot
        int v = 0;
        for (int i = 1; i < kTabSlots; i++)
          if (r->slot[i].used < r->slot[v].used) v = i;
        r->slot[v].img = r->img;
        r->slot[v].used = ++r->clock;
        uint8_t* const d = r->tabs.as<uint8_t>() + (size_t)v * kTabBytes;
        HIP_CHECK(hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, s));  // (behind every launch that reads the slot)
        tab = d;
        if (stats_on()) g_st.tab_dev++, g_st.tab_up++;
      } else {
        if (r->seen.size() >= 64) r->seen.erase(r->seen.begin());
        r->seen.push_back(key);
        tab = r->ring_d + r->ring_at;
      }
      r->ring_at += (bytes + 255) / 256 * 256;
    }
    kern::seg_launch(tab, t, p, r->bar.as<unsigned>(), r->err_d, r->base, r->seq++, s);
    g_launches.fetch_add(1, std::memory_order_relaxed);
    if (stats_on()) {
      g_st.launches++;
      g_st.stages += (int64_t)r->st.size();
      for (const kern::SegStage& S : r->st) g_st.prologues += S.pro >= 0;
    }
    r->st.clear();
    r->kinds = 0;
    r->outs.clear();
    r->rd.clear();
    r->wr.clear();
    r->pro = -1;
    r->lr = r->lo = nullptr;
  }
  r->mode = 0;
  if (r->qpend) {
    r->qpend = false;
    if ((int)r->q.pro == kern::kSegProPost) rt::lone_post(r->q, s);
    else kern::quant_rows(r->q, s);
    if (stats_on()) g_st.lone_quants++;
  }
}

// the queue in one mode: one-row stages read rows an earlier stage left in LDS, which M-row stages overwrite
void seg_mode(Rec* r, int mode) {
  if (r->mode && r->mode != mode) seg_flush();
  r->mode = mode;
}

// room in the queue for n more stages of these kinds: what is queued goes first when the table is full, or when no build
// of the kernel has the kinds of both (a launch runs one build). keep: the queued quant stays, it is the next stage's own
void seg_room(Rec* r, uint64_t kinds, int n = 1, bool keep = false) {
  if ((int)r->st.size() + n > kern::kSegMaxStages || (r->kinds && !kern::seg_has(r->kinds | kinds))) {
    const int mode = r->mode;
    const bool qp = r->qpend;
    if (keep) r->qpend = false;
    seg_flush();
    if (keep) r->qpend = qp;
    r->mode = mode;
  }
  r->kinds |= kinds;
}

// in a step of a Qwen model a stage may ask for the builds made for those (H_LM), where one has the stage
void seg_lm(Rec* r, kern::SegStage& S) {
  S.lm = r->lm;
  if (S.lm && !kern::seg_has(kern::seg_kinds(&S, 1))) S.lm = 0;
}
// steps of 17 to 64 rows (lm 2): what goes as launches of its own, bits: 1 linears (kern::gemm_skinny), 2 experts' entries, 4 the general GEMM's stage, 8 the prologues. 9070 XT as shipped, 2026-12-25, the time
// of a step without any stage: with experts none 1.04 / 1.08 (Flash-Next, 32 / 64 rows), 0.88 / 0.98 (Qwen4), 1.06 / 1.09 (Qwen3.5), 1: 1.08 / 1.09, 0.96 / 1.00, 1.05 / 1.08, 2: 0.95 / 1.03, 0.96 / 0.98,
// 0.96 / 1.01, 4: 1.04 / 1.11, 0.93 / 0.99, 1.08 / 1.10; 3 against 2 with 48 / 64 rows: 0.985 / 0.994, 1.003 / 1.009,
// 0.995 / 0.987; dense (the 9B's widths) 1: int8 1.00 / 0.96, int4 0.96 / 0.99. KORAT_SEG_MID (A/B)
bool mid_launch(const Rec* r, int M, int bit) {
  static const int env = getenv("KORAT_SEG_MID") ? atoi(getenv("KORAT_SEG_MID")) : -1;
  // (steps that may round otherwise only read the Gated DeltaNet states (GdnDecA::owe): up to 32 rows the linears are faster in one launch with them, the 9B at 32 rows, int4 / int8: 0.968 / 0.948 of
  // the step with the linears as launches; at 64 rows as launches: one launch 1.27 / 1.07, 2026-12-27)
  const bool one = !r->experts && r->owe && M <= 32;
  return r->lm == 2 && M > kern::kSegMaxRows && ((env >= 0 ? env : one ? 0 : !r->experts ? 1 : M > 32 ? 3 : 2) & bit);
}
// more rows than a step stage holds: only in the steps of 17 to 64 rows of such a model
bool lm_rows(const Rec* r, int M) { return M <= kern::kSegMaxRows || (r->lm == 2 && M <= kern::kSegSkinnyMaxRows); }

// M rows: queue S, which reads rds and writes wrs; behind a barrier if it reads or overwrites what the stages since the
// last one wrote, or overwrites what they read
void m_push(Rec* r, kern::SegStage& S, const std::vector<Rg>& rds, const std::vector<Rg>& wrs, bool force_bar = false) {
  seg_mode(r, 2);
  seg_lm(r, S);
  seg_room(r, kern::seg_kinds(&S, 1));
  auto hit = [](const std::vector<Rg>& set, const Rg& g) {
    for (const Rg& x : set)
      if (x.a < g.b && g.a < x.b) return true;
    return false;
  };
  bool bar = force_bar;
  for (const Rg& g : rds) bar |= hit(r->wr, g);
  for (const Rg& g : wrs) bar |= hit(r->wr, g) || hit(r->rd, g);
  S.bar = bar;
  if (bar) r->rd.clear(), r->wr.clear();
  r->rd.insert(r->rd.end(), rds.begin(), rds.end());
  r->wr.insert(r->wr.end(), wrs.begin(), wrs.end());
  r->st.push_back(S);
  g_seg_pending = true;
}

// one row: queue S behind a barrier (it reads memory, not the LDS rows, which a skinny stage overwrites; that the rows
// are dropped also keeps every later stage behind a barrier, so none overwrites what S reads)
void o_push(Rec* r, kern::SegStage& S, std::initializer_list<Rg> wrs) {
  seg_mode(r, 1);
  seg_lm(r, S);
  if (r->qpend) seg_flush(), r->mode = 1;
  seg_room(r, kern::seg_kinds(&S, 1));
  S.bar = true;
  r->st.push_back(S);
  r->pro = -1;
  r->lr = r->lo = nullptr;
  r->outs.clear();
  for (const Rg& g : wrs) r->outs.push_back({g.a, g.b});
  g_seg_pending = true;
}

namespace rt {

bool seg_enabled() {
  static const bool on = [] { const char* e = getenv("KORAT_SEG"); return !e || !*e || strcmp(e, "0"); }();
  return on && !device::on_hip(device::Family::Decode);
}

bool seg_scope_open() { return g_rec && g_rec->on; }

// KORAT_SEG_A8=0: 8-bit activations (the quant's codes, the GEMV / skinny on them) stay launches of their own (A/B)
static bool seg_a8() {
  static const bool on = !getenv("KORAT_SEG_A8") || atoi(getenv("KORAT_SEG_A8")) != 0;
  return on;
}

bool seg_quant(const kern::QuantArgs& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (mid_launch(r, a.M, 8)) return false;
  if ((a.q && !seg_a8()) || !kern::seg_quant_ok(a)) {
    if (stats_on()) g_st.quant_no++;
    return false;
  }
  if (a.M > 1) {  // M rows: a prologue stage of its own
    kern::SegStage S;
    S.mrows = a.M;
    S.pro = (int)a.pro;
    S.group = a.group;
    S.q = a;
    const int eb = a.pro == kern::Pro::BF16 ? 2 : 4;
    const Rg in = rows_rg(a.x, a.ldx * eb, a.M, (int64_t)a.K * eb);
    // (8-bit activations: the rows of codes and their scales)
    const Rg xr = a.q ? rows_rg(a.q, a.ldq, a.M, a.K) : rows_rg(a.xr, a.ldxr * 2, a.M, (int64_t)a.K * 2);
    std::vector<Rg> out = {xr};
    if (a.q) out.push_back(rows_rg(a.sq, 4, a.M, 4));
    if (a.xo) out.push_back(rows_rg(a.xo, a.ldxo * 2, a.M, (int64_t)a.K * 2));
    m_push(r, S, {in}, out);
    return true;
  }
  seg_mode(r, 1);
  if (r->qpend) seg_flush();  // the earlier quant found no GEMV: it runs on its own, in order
  r->q = a;
  r->qpend = true;
  g_seg_pending = true;
  return true;
}

// may the scope's skinny linears of 17 to 64 rows take units only the free builds have (kern::SegStage::free)? Those builds have no Gated DeltaNet stage that writes its states every step
static bool free_units(const Rec* r) { return sched::free_rounding(sched::Free::Decode) && (r->lm != 2 || r->owe); }

// M rows: a GEMV / skinny stage
static void m_lin(Rec* r, const kern::GemvA& a, bool sk, bool sq = false) {
  kern::SegStage S;
  S.mrows = a.M;
  S.sk = sk;
  S.sq = sq;
  S.g = a;
  S.free = sk && !sq && free_units(r);
  if (S.free && !kern::seg_has(kern::seg_kinds(&S, 1))) S.free = false;
  const int eb = a.swiglu || a.mode == kern::OutMode::StoreBF16 ? 2 : 4;
  const bool x8 = a.xt != kern::DT::BF16;  // (8-bit activations: rows of codes, and their scales)
  const Rg x = x8 ? rows_rg(a.x, a.ldx, a.M, a.K) : rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.K * 2);
  const Rg o = rows_rg(a.out, a.ldo * eb, a.M, (int64_t)(a.swiglu ? a.N / 2 : a.N) * eb);
  std::vector<Rg> in = {x};
  if (x8) in.push_back(rows_rg(a.sx, 4, a.M, 4));
  if (!a.swiglu && a.mode == kern::OutMode::AddF32) in.push_back(o);
  m_push(r, S, in, {o});
}

// A linear of more rows than a stage holds (kSegMaxRows): row blocks, a stage each. An output row is its own sums, in the
// K order of the launch's row class, so blocks give the bits of the one launch where that class is the same for a block as
// for the whole: the general GEMM has one K order at every tile shape (any number of blocks, up to 64 rows); the skinny

// sums), so two blocks up to 32 rows - but each block streams the weights again, which is why the skinny linears take the
// kernel's units of two / four row tiles instead where a build has them (kern::seg_skinny_ok) and blocks are their second
// choice. (No block of one row: a stage takes 2 or more.)
static bool m_lin_blocks(Rec* r, const kern::GemvA& a, bool sq, bool (*ok)(const kern::GemvA&)) {
  const int R = kern::kSegMaxRows;
  if (a.M <= R || a.M > (sq ? 4 : 2) * R) return false;
  const int eb = a.swiglu || a.mode == kern::OutMode::StoreBF16 ? 2 : 4, nb = (a.M + R - 1) / R;
  kern::GemvA b[4];
  for (int i = 0, m = 0; i < nb; i++) {
    // (whole blocks; the block before a last one of one row gives it a row)
    const int left = a.M - m, n = i == nb - 1 ? left : left - R == 1 ? R - 1 : R;
    b[i] = a;
    b[i].M = n;
    b[i].x = (const uint8_t*)a.x + (int64_t)m * a.ldx * (kern::dt_bits(a.xt) / 8);
    b[i].out = (uint8_t*)a.out + (int64_t)m * a.ldo * eb;
    if (a.sx) b[i].sx = a.sx + m;
    if (!ok(b[i])) return false;
    m += n;
  }
  for (int i = 0; i < nb; i++) m_lin(r, b[i], true, sq);
  return true;
}

// M rows: the units of a linear whose rule of rows (sched::lin_skinny; more rows than a GEMV unit holds) says `sk`. The two sum in other orders, so the kept steps take what that rule says at

static bool unit_of(const Rec* r, const kern::GemvA& a, bool sk) {
  if (a.M < 2 || a.M > 8 || !sched::free_rounding(sched::Free::Decode)) return sk;
  kern::SegStage S;
  S.mrows = a.M; S.sk = sk; S.g = a;
  int want = -1;
  if (const int pi = plan_of(r->scope_no); pi >= 0) {
    const auto& m = seg_plans()[pi];
    if (const auto it = m.find(kern::seg_class(S)); it != m.end()) want = it->second.sk;
  }
  if (want < 0) want = sched::seg_unit(a.wt, kern::dt_bits(a.xt), a.M, a.N, a.K, a.swiglu, sk);
  return (bool)want == sk || (want ? kern::seg_skinny_ok(a) : kern::seg_gemv_ok(a)) ? want : sk;
}

bool seg_skinny(const kern::GemvA& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (mid_launch(r, a.M, 1)) return false;
  if (a.xt != kern::DT::BF16 && !seg_a8()) {
    refused("skinny", a);
    return false;
  }
  if (!unit_of(r, a, true)) return m_lin(r, a, false), true;
  // (int4 weights at 33 to 64 rows: where a whole step runs as one launch, KORAT_SEG_MID=0; alone k_skinny's launch is faster)
  if (!(a.M > 32 && r->lm == 2 && r->owe ? kern::seg_skinny_free_ok(a) : kern::seg_skinny_ok(a))) {
    if (m_lin_blocks(r, a, false, kern::seg_skinny_ok)) return true;
    refused("skinny", a);
    return false;
  }
  m_lin(r, a, true);
  return true;
}

bool seg_gemm16(const kern::GemvA& a) {
  static const bool on = !getenv("KORAT_SEG_GEMM16") || atoi(getenv("KORAT_SEG_GEMM16")) != 0;  // A/B: 0 = its own launch
  Rec* r = g_rec;
  if (!on || !r || !r->on || mid_launch(r, a.M, 4)) return false;
  if (m_lin_blocks(r, a, true, kern::seg_gemm16_ok)) return true;
  if (!kern::seg_gemm16_ok(a)) {
    refused("gemm16", a);
    return false;
  }
  m_lin(r, a, true, true);
  return true;
}

bool seg_gemv(const kern::GemvA& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if ((a.xt != kern::DT::BF16 && !seg_a8()) || !kern::seg_gemv_ok(a)) {
    refused("gemv", a);
    return false;
  }
  if (a.M > 1) {
    m_lin(r, a, unit_of(r, a, false));
    return true;
  }
  seg_mode(r, 1);
  // reads the queued quant's rotated row, or its normalised copy (which the prologue then keeps in LDS too): its prologue
  // (8-bit activations: the quant's codes with their scale, k_gemv's types)
  const bool x8 = a.xt != kern::DT::BF16;
  const bool q8 = r->qpend && r->q.q;
  const void* const qrow = q8 ? r->q.q : (const void*)r->q.xr;
  // (a stage's prologue and units are of one kind: a 16-bit GEMV does not take a quant of codes as its own)
  const bool mine_o = !x8 && !q8 && r->qpend && r->q.xo && a.x == r->q.xo && a.x != qrow && r->q.K == a.K && kern::seg_both(a.K);
  const bool mine = mine_o || (r->qpend && a.x == qrow && r->q.K == a.K && x8 == q8 &&
                               (!x8 || (a.sx == r->q.sq && a.xt == r->q.qt)));
  if (r->qpend && !mine) seg_flush(), r->mode = 1;
  kern::SegStage S;
  S.g = a;
  seg_room(r, kern::seg_kinds(&S, 1), 1, true);
  // what the GEMV writes; stages that overwrite each other's output, or a row kept in LDS, need the barrier / a reload
  const int on = a.swiglu ? a.N / 2 : a.N;
  const uint8_t* o0 = (const uint8_t*)a.out;
  const uint8_t* o1 = o0 + (int64_t)on * (a.swiglu || a.mode == kern::OutMode::StoreBF16 ? 2 : 4);
  auto hits = [&](const void* p, int64_t n) { return p && (const uint8_t*)p < o1 && o0 < (const uint8_t*)p + n; };
  const bool in_r = !mine && r->pro >= 0 && a.x == r->lr && a.K == r->lK && x8 == r->l8 && (!x8 || (a.wt == kern::DT::I4) == r->l4);  // (int4 weights read the codes in LDS as planes of nibbles)
  const bool in_o = !x8 && !mine && !in_r && r->pro >= 0 && a.x == r->lo && a.K == r->lK && kern::seg_both(a.K);
  if (in_r || in_o) {  // the row is in LDS already (the prologue keeps the normalised row there if a stage wants it)
    S.row = in_o;
    if (in_o) r->st[r->pro].xo_lds = true;
    S.bar = false;
    for (auto& w : r->outs) S.bar |= w.first < o1 && o0 < w.second;
  } else {
    if (mine) {
      const kern::QuantArgs& q = r->q;
      S.pro = (int)q.pro;
      S.group = q.group;
      S.px = q.x;
      S.pK = q.K;
      S.vec = q.vec;
      S.eps = q.eps;
      S.xr = q.xr;
      S.xq = q.q;
      S.xs = q.sq;
      S.xo = S.pro == kern::kSegProPost ? (bf16_t*)q.ry : q.xo;
      S.xo_lds = mine_o;
      S.row = mine_o;
      r->qpend = false;
    } else if (x8) {  // codes and their scale some earlier kernel or stage wrote
      S.pro = kern::kSegProCodes;
      S.px = a.x;
      S.xs = const_cast<float*>(a.sx);
      S.pK = a.K;
    } else {  // a bf16 row some earlier kernel or stage wrote
      S.pro = (int)kern::Pro::BF16;
      S.px = a.x;
      S.pK = a.K;
    }
    r->pro = (int)r->st.size();
    r->lr = mine ? qrow : a.x;
    r->lo = mine ? r->q.xo : nullptr;
    r->lK = a.K;
    r->l8 = x8;
    r->l4 = x8 && a.wt == kern::DT::I4;
  }
  if (S.bar) r->outs.clear();
  r->outs.push_back({o0, o1});
  if (hits(r->lr, (int64_t)r->lK * 2)) r->lr = nullptr;
  if (hits(r->lo, (int64_t)r->lK * 2)) r->lo = nullptr;
  r->st.push_back(S);
  g_seg_pending = true;
  return true;
}

bool seg_gdn(const kern::GdnDecA& a) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (a.owe && (a.M > 1 || a.owe_only)) {  // (its own builds take any number of rows)
    if (!kern::seg_gdn_ok(a)) return false;
    kern::SegStage S;
    S.mrows = a.M;
    S.gdn = true;
    S.d = a;
    const int64_t C = (2 * a.nk + a.nv) * 128, VD = (int64_t)a.nv * 128;
    if (a.owe_only) m_push(r, S, {}, {});  // (a layer's states are its own)
    else m_push(r, S, {rows_rg(a.mixed, a.ldm * 2, a.M, (C + VD) * 2), rows_rg(a.ab, a.ldab * 2, a.M, (int64_t)a.nv * 4)}, {rows_rg(a.out, a.ldo * 2, a.M, VD * 2)});
    return true;
  }
  // (one row: a workgroup a value head, or several in turn when the launch has fewer workgroups than heads)
  if (r->lm == 2 && a.M > kern::kSegMaxRows && a.M <= kern::kSegSkinnyMaxRows) {  // blocks of 16 rows: a row's sums are its own
    bool ok = a.sync && a.slot;
    kern::GdnDecA b[4];
    int nb = 0;
    for (int m = 0; m < a.M; nb++) {
      const int left = a.M - m, n = left - kern::kSegMaxRows == 1 ? kern::kSegMaxRows - 1 : std::min(left, kern::kSegMaxRows);  // (no block of one row)
      kern::GdnDecA& c = b[nb];
      c = a;
      c.M = n;
      c.mixed += (int64_t)m * a.ldm; c.z += (int64_t)m * a.ldz; c.ab += (int64_t)m * a.ldab; c.out += (int64_t)m * a.ldo; c.slot += m;
      c.sync += (int64_t)(a.M - n) * a.nv + (int64_t)m * a.nk;  // (its rows' key-head counters: seg_build takes them behind M nv numbers)
      ok = ok && kern::seg_gdn_ok(c);
      m += n;
    }
    for (int i = 0; ok && i < nb; i++) ok = seg_gdn(b[i]);
    if (ok) return true;
  }
  // (three value heads a key head, as in the 27B: the builds with H_LM, H_LB, H_BQ or H_GR have the code)
  if (!kern::seg_gdn_ok(a)) {
    if (stats_on()) g_st.gdn_no++;
    return false;
  }
  if (a.M > 1) {  // M rows: (row, value head) units in turn; the states are the layer's own (no other stage reads them)
    kern::SegStage S;
    S.mrows = a.M;
    S.gdn = true;
    S.d = a;
    S.d.bq = r->bq;
    S.d.low = r->low;
    const int64_t C = (2 * a.nk + a.nv) * 128, VD = (int64_t)a.nv * 128;
    m_push(r, S, {rows_rg(a.mixed, a.ldm * 2, a.M, (C + VD) * 2), rows_rg(a.ab, a.ldab * 2, a.M, (int64_t)a.nv * 4)},
           {rows_rg(a.out, a.ldo * 2, a.M, VD * 2)});
    return true;
  }
  seg_mode(r, 1);
  if (r->qpend) seg_flush(), r->mode = 1;
  kern::SegStage S;
  S.gdn = true;
  S.d = a;
  S.d.bq = r->bq;
  S.d.low = r->low;
  seg_lm(r, S);
  seg_room(r, kern::seg_kinds(&S, 1));
  r->st.push_back(S);
  r->pro = -1;  // the stage works in the LDS rows
  r->lr = r->lo = nullptr;
  r->outs.clear();
  r->outs.push_back({(const uint8_t*)a.out, (const uint8_t*)(a.out + a.nv * 128)});
  g_seg_pending = true;
  return true;
}

bool seg_gdn_run(const kern::GdnRunA& a) {
  Rec* r = g_rec;
  if (!r || !r->on || r->lin_only || !kern::seg_gdn_run_ok(a)) return false;
  kern::SegStage S;
  S.gdn = S.run = true;
  S.r = a;
  S.d.nv = a.nv; S.d.nk = a.nk;  // (what a trace says of the stage)
  const int64_t C = (2 * a.nk + a.nv) * 128, VD = (int64_t)a.nv * 128;
  if (a.M > 1) {
    S.mrows = std::max(2, a.M);
    std::vector<Rg> rd, wr;
    if (a.n) rd.push_back(rows_rg(a.mixed, (C + VD) * 2, a.n, (C + VD) * 2)), rd.push_back(rows_rg(a.ab, (int64_t)a.nv * 4, a.n, (int64_t)a.nv * 4)), wr.push_back(rows_rg(a.out, VD * 2, a.n, VD * 2));
    (a.np ? wr : rd).push_back(rows_rg(a.rec_state, 1, 1, VD * 512));
    (a.np ? wr : rd).push_back(rows_rg(a.conv_state, 1, 1, C * 12));
    m_push(r, S, rd, wr);
    return true;
  }
  o_push(r, S, {rows_rg(a.out, VD * 2, std::max(1, a.n), VD * 2)});
  return true;
}

// the fused hyper-connection (kern::seg_hc_ok): one row: norm prologue + down GEMV, activation prologue + up GEMV into
// the scratch, the mix; M rows: the same as five stages through the scratch rows. chain: the stream norms with
// k_hc_norm's sums, which makes the stages the bits of k_hc_norm + k_gemv + k_hc_act + k_gemv + k_hc_mix
bool seg_hc(const kern::HcFusedA& f, void* scratch, bool chain) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  if (!kern::seg_hc_ok(f) || (!r->lm && !kern::seg_pow2(f.H))) {
    if (stats_on()) g_st.gemv_no++;
    return false;
  }
  const int M = f.M, SH = f.S * f.H;
  float* u = (float*)scratch;
  kern::SegStage mix;
  mix.ew.op = 0;
  mix.ew.a = u; mix.ew.b = const_cast<float*>(f.x); mix.ew.c = f.rs; mix.ew.d = f.wn; mix.ew.o = f.mixed;
  mix.ew.M = M; mix.ew.H = f.H;
  const Rg xr = rows_rg(f.x, (int64_t)SH * 4, M, (int64_t)SH * 4), rsr = rows_rg(f.rs, 16, M, 16),
           dr = rows_rg(f.d, (int64_t)f.Nd * 4, M, (int64_t)f.Nd * 4), ur = rows_rg(u, (int64_t)SH * 4, M, (int64_t)SH * 4),
           mr = rows_rg(f.mixed, (int64_t)f.H * 4, M, (int64_t)f.H * 4);
  if (M > 1) {
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    bf16_t* xn = (bf16_t*)((uint8_t*)scratch + al((size_t)M * SH * 4));
    bf16_t* ac = (bf16_t*)((uint8_t*)xn + al((size_t)M * SH * 2));
    const Rg xnr = rows_rg(xn, (int64_t)SH * 2, M, (int64_t)SH * 2), acr = rows_rg(ac, (int64_t)f.R * 2, M, (int64_t)f.R * 2);
    kern::SegStage S1;
    S1.mrows = M;
    S1.pro = chain ? kern::kSegProHcNormB : kern::kSegProHcNorm;
    S1.q.x = f.x; S1.q.ldx = SH; S1.q.M = M; S1.q.K = SH; S1.q.vec = f.wn; S1.q.eps = f.eps;
    S1.q.xr = xn; S1.q.ldxr = SH; S1.q.xo = (bf16_t*)f.rs;
    m_push(r, S1, {xr}, {xnr, rsr});
    kern::SegStage S2;
    S2.mrows = M;
    S2.g = kern::seg_hc_gemv(f, false, xn, f.d);
    m_push(r, S2, {xnr}, {dr});
    kern::SegStage S3;
    S3.mrows = M;
    S3.pro = kern::kSegProHcAct;
    S3.q.x = f.d; S3.q.ldx = f.Nd; S3.q.M = M; S3.q.K = f.R;
    S3.q.xr = ac; S3.q.ldxr = f.R; S3.q.xo = (bf16_t*)f.inj;
    if (f.inj) m_push(r, S3, {dr}, {acr, rows_rg(f.inj, 16, M, 16)});
    else m_push(r, S3, {dr}, {acr});
    kern::SegStage S4;
    S4.mrows = M;
    S4.g = kern::seg_hc_gemv(f, true, ac, u);
    m_push(r, S4, {acr}, {ur});
    mix.mrows = M;
    m_push(r, mix, {ur, xr, rsr}, {mr});
    return true;
  }
  seg_mode(r, 1);
  kern::SegStage S1;
  S1.pro = chain ? kern::kSegProHcNormB : kern::kSegProHcNorm;
  S1.px = f.x; S1.pK = SH; S1.vec = f.wn; S1.eps = f.eps; S1.xo = (bf16_t*)f.rs;
  S1.g = kern::seg_hc_gemv(f, false, f.x, f.d);
  kern::SegStage S2;
  S2.pro = kern::kSegProHcAct;
  S2.px = f.d; S2.pK = f.R; S2.xo = (bf16_t*)f.inj;
  S2.g = kern::seg_hc_gemv(f, true, f.d, u);
  if (r->qpend) seg_flush(), r->mode = 1;
  seg_lm(r, S1), seg_lm(r, S2), seg_lm(r, mix);
  seg_room(r, kern::seg_kinds(&S1, 1) | kern::seg_kinds(&S2, 1) | kern::seg_kinds(&mix, 1), 3);
  r->st.push_back(S1);
  r->st.push_back(S2);
  r->st.push_back(mix);
  r->pro = -1;  // the LDS rows are the stages' own
  r->lr = r->lo = nullptr;
  r->outs.clear();
  r->outs.push_back({mr.a, mr.b});
  g_seg_pending = true;
  return true;
}

// The steps of the hyper-connection chain that is not fused, as stages: the stream norms (k_hc_norm's sums) and the
// activation each a prologue alone (workgroup m: row m, into memory; one row too), the mix an elementwise stage
bool seg_hc_norm(const float* x, int M, int S, int H, const float* w, float eps, bf16_t* nb, float* rs) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || (!r->lm && !kern::seg_pow2(H)) || !kern::seg_hc_norm_ok(x, M, S, H, w, eps)) return false;
  const int64_t SH = (int64_t)S * H;
  kern::SegStage P;
  P.mrows = M;
  P.pro = kern::kSegProHcNormB;
  P.q.x = x; P.q.ldx = SH; P.q.M = M; P.q.K = (int)SH; P.q.vec = w; P.q.eps = eps;
  P.q.xr = nb; P.q.ldxr = SH; P.q.xo = (bf16_t*)rs;
  const Rg xr = rows_rg(x, SH * 4, M, SH * 4), nbr = rows_rg(nb, SH * 2, M, SH * 2), rsr = rows_rg(rs, 16, M, 16);
  if (M > 1) m_push(r, P, {xr}, {nbr, rsr});
  else o_push(r, P, {nbr, rsr});
  return true;
}

bool seg_hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || !kern::seg_hc_act_ok(d, ldd, M, R, S, inj != nullptr)) return false;
  kern::SegStage P;
  P.mrows = M;
  P.pro = kern::kSegProHcAct;
  P.q.x = d; P.q.ldx = ldd; P.q.M = M; P.q.K = R;
  P.q.xr = a; P.q.ldxr = R; P.q.xo = (bf16_t*)inj;
  const Rg dr = rows_rg(d, ldd * 4, M, (int64_t)(inj ? R + S : R) * 4), ar = rows_rg(a, (int64_t)R * 2, M, (int64_t)R * 2);
  if (M > 1) {
    if (inj) m_push(r, P, {dr}, {ar, rows_rg(inj, 16, M, 16)});
    else m_push(r, P, {dr}, {ar});
  } else if (inj) {
    o_push(r, P, {ar, rows_rg(inj, 16, M, 16)});
  } else {
    o_push(r, P, {ar});
  }
  return true;
}

bool seg_hc_mix(const float* x, const float* u, const float* rs, const float* w, int M, int S, int H, float* mixed) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || (!r->lm && !kern::seg_pow2(H)) || !kern::seg_hc_mix_ok(M, S, H)) return false;
  const int64_t SH = (int64_t)S * H;
  kern::SegStage mix;
  mix.ew.op = 0;
  mix.ew.a = u; mix.ew.b = const_cast<float*>(x); mix.ew.c = rs; mix.ew.d = w; mix.ew.o = mixed;
  mix.ew.M = M; mix.ew.H = H;
  const Rg mr = rows_rg(mixed, (int64_t)H * 4, M, (int64_t)H * 4);
  if (M > 1) {
    mix.mrows = M;
    m_push(r, mix, {rows_rg(u, SH * 4, M, SH * 4), rows_rg(x, SH * 4, M, SH * 4), rows_rg(rs, 16, M, 16)}, {mr});
  } else {
    o_push(r, mix, {mr});
  }
  return true;
}

// hc_inject: x[m][s H + h] += o[m][h] inj[m][s] as an elementwise stage
bool seg_inject(float* x, const float* o, const float* inj, int M, int S, int H) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || (!r->lm && !kern::seg_pow2(H)) || !kern::seg_inject_ok(M, S, H)) return false;
  kern::SegStage E;
  E.ew.op = 1;
  E.ew.a = o; E.ew.b = x; E.ew.c = inj; E.ew.M = M; E.ew.H = H;
  const Rg xr = rows_rg(x, (int64_t)S * H * 4, M, (int64_t)S * H * 4);
  if (M > 1) {
    E.mrows = M;
    m_push(r, E, {rows_rg(o, (int64_t)H * 4, M, (int64_t)H * 4), rows_rg(inj, (int64_t)S * 4, M, (int64_t)S * 4), xr}, {xr});
    return true;
  }
  seg_mode(r, 1);
  if (r->qpend) seg_flush(), r->mode = 1;
  seg_lm(r, E);
  seg_room(r, kern::seg_kinds(&E, 1));
  r->st.push_back(E);
  r->outs.clear();
  r->outs.push_back({xr.a, xr.b});
  g_seg_pending = true;
  return true;
}

bool seg_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w) {
  Rec* r = g_rec;
  if (r && r->on && r->lm == 2 && M > kern::kSegMaxRows && M <= kern::kSegSkinnyMaxRows && kern::seg_route_ok(kern::kSegMaxRows, E, k)) {  // (a wave a row, 16 a stage)
    for (int m = 0; m < M;) {
      const int left = M - m, n = left - kern::kSegMaxRows == 1 ? kern::kSegMaxRows - 1 : std::min(left, kern::kSegMaxRows);
      if (!seg_route(logits + (int64_t)m * E, n, E, k, renorm, idx + (int64_t)m * k, w + (int64_t)m * k)) return false;
      m += n;
    }
    return true;
  }
  if (!r || !r->on || !kern::seg_route_ok(M, E, k)) return false;
  kern::SegStage S;
  S.ew.op = 4;
  S.ew.a = logits; S.ew.b = idx; S.ew.o = w; S.ew.M = M; S.ew.H = E; S.ew.k = k; S.ew.flag = renorm;
  const Rg in = rows_rg(logits, (int64_t)E * 4, M, (int64_t)E * 4), oi = rows_rg(idx, (int64_t)k * 4, M, (int64_t)k * 4),
           ow = rows_rg(w, (int64_t)k * 4, M, (int64_t)k * 4);
  if (M > 1) {
    S.mrows = M;
    m_push(r, S, {in}, {oi, ow});
  } else {
    o_push(r, S, {oi, ow});
  }
  return true;
}

bool seg_combine(const float* a, const float* b, const uint8_t* sel, const float* w, int M, int k, int H, float* out,
                 bool init) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || (!kern::seg_combine_ok(M, k, H) && !(r->lm && kern::seg_general_ok(M, k, H)))) return false;
  kern::SegStage S;
  S.ew.op = 2;
  S.ew.a = a; S.ew.b = const_cast<float*>(b ? b : a); S.ew.c = sel; S.ew.d = w; S.ew.o = out;
  S.ew.M = M; S.ew.H = H; S.ew.k = k; S.ew.flag = init;
  const int P = M * k;
  const Rg ra = rows_rg(a, (int64_t)H * 4, P, (int64_t)H * 4), rb = rows_rg(b ? b : a, (int64_t)H * 4, P, (int64_t)H * 4),
           rs = rows_rg(sel ? (const void*)sel : (const void*)w, 1, P, 1), rw = rows_rg(w, 4, P, 4),
           ro = rows_rg(out, (int64_t)H * 4, M, (int64_t)H * 4);
  if (M > 1) {
    S.mrows = M;
    if (init) m_push(r, S, {ra, rb, rs, rw}, {ro});
    else m_push(r, S, {ra, rb, rs, rw, ro}, {ro});
  } else {
    o_push(r, S, {ro});
  }
  return true;
}

bool seg_add_sig(const float* src, const float* g, int64_t ldg, int M, int H, float* out) {
  Rec* r = g_rec;
  if (!r || !r->on || !lm_rows(r, M) || (!kern::seg_combine_ok(M, 8, H) && !(r->lm && kern::seg_general_ok(M, 1, H))) || ldg < 1 || ldg > (1 << 20)) return false;
  kern::SegStage S;
  S.ew.op = 3;
  S.ew.a = src; S.ew.c = g; S.ew.o = out; S.ew.M = M; S.ew.H = H; S.ew.k = (int)ldg;
  const Rg rsrc = rows_rg(src, (int64_t)H * 4, M, (int64_t)H * 4), rg = rows_rg(g, ldg * 4, M, 4),
           ro = rows_rg(out, (int64_t)H * 4, M, (int64_t)H * 4);
  if (M > 1) {
    S.mrows = M;
    m_push(r, S, {rsrc, rg, ro}, {ro});
  } else {
    o_push(r, S, {ro});
  }
  return true;
}

bool seg_moe_sum(const kern::MoeSumA& a) {
  Rec* r = g_rec;
  if (!r || !r->on || a.y16 || a.ldo != a.H || !lm_rows(r, a.M) || (a.src && (a.ldg < 1 || a.ldg > (1 << 20)))) return false;
  bool lm = r->lm && kern::seg_general_ok(a.M, a.k, a.H);
  const bool plain = kern::seg_combine_ok(a.M, a.k, a.H);
  if (!lm && !plain) return false;

  // time at 1 and 4 sequences, Qwen4's 1.01 - 1.02 at 1 and 16; Flash-Next's, which only that build takes, 0.90 - 0.95)
  if (plain && r->lm == 1) lm = kern::seg_kinds_general(r->kinds);
  if (lm && a.src && !a.yb) {  // both in one stage, where a build has it beside what is queued already
    kern::SegStage S;
    S.ew.op = 7;
    S.ew.a = a.y; S.ew.b = const_cast<float*>(a.src); S.ew.c = a.g; S.ew.d = a.w; S.ew.o = a.out;
    S.ew.M = a.M; S.ew.H = a.H; S.ew.k = a.k; S.ew.ldg = (int)a.ldg; S.ew.flag = a.init;
    S.lm = r->lm;
    static const bool on = !getenv("KORAT_SEG_SUM") || atoi(getenv("KORAT_SEG_SUM")) != 0;  // A/B: 0 = two stages
    if (on && kern::seg_has(r->kinds | kern::seg_kinds(&S, 1))) {
      const int64_t rb = (int64_t)a.H * 4;
      const Rg ro = rows_rg(a.out, rb, a.M, rb);
      if (a.M > 1) {
        S.mrows = a.M;
        std::vector<Rg> in = {rows_rg(a.y, rb, a.M * a.k, rb), rows_rg(a.w, 4, a.M * a.k, 4), rows_rg(a.src, rb, a.M, rb), rows_rg(a.g, a.ldg * 4, a.M, 4)};
        if (!a.init) in.push_back(ro);
        m_push(r, S, in, {ro});
      } else {
        o_push(r, S, {ro});
      }
      return true;
    }
  }
  return seg_combine((const float*)a.y, a.yb, a.sel, a.w, a.M, a.k, a.H, a.out, a.init) && (!a.src || seg_add_sig(a.src, a.g, a.ldg, a.M, a.H, a.out));
}

bool seg_moe_skinny(const kern::GemvA& g, const kern::MoeSkEntry* ents, int ne, int x_rows, int out_rows, int M) {
  Rec* r = g_rec;
  if (!r || !r->on || mid_launch(r, M, 2) || !kern::seg_moe_skinny_ok(g, ne)) return false;
  kern::SegStage S;
  S.mrows = g.M;
  S.sk = true;
  S.g = g;
  S.ents = ents;
  S.ne = ne;
  const int eb = g.swiglu || g.mode == kern::OutMode::StoreBF16 ? 2 : 4;
  const int xe = g.xt == kern::DT::BF16 ? 2 : 1;  // (codes: a byte an element, and the rows' scales)
  // (the unit's row offsets are 32-bit: kern::seg_moe_skinny_ok allows for 4096 rows, a prefill's rows may be more)
  if ((int64_t)x_rows * g.ldx * xe >= (int64_t(1) << 31) || (int64_t)out_rows * g.ldo * eb >= (int64_t(1) << 31)) return false;
  const Rg x = rows_rg(g.x, g.ldx * xe, x_rows, (int64_t)g.K * xe),
           o = rows_rg(g.out, g.ldo * eb, out_rows, (int64_t)(g.swiglu ? g.N / 2 : g.N) * eb),
           e = rows_rg(ents, sizeof(kern::MoeSkEntry), ne, sizeof(kern::MoeSkEntry));
  if (M > 1) {
    if (g.sx) m_push(r, S, {x, e, rows_rg(g.sx, 4, x_rows, 4)}, {o});
    else m_push(r, S, {x, e}, {o});
  } else {
    o_push(r, S, {o});
  }
  return true;
}

bool seg_moe_gemv(const kern::GemvA& g, const kern::MoeEntry* ents, int ne, int x_rows, int out_rows, int M) {
  Rec* r = g_rec;
  if (!r || !r->on || !kern::seg_moe_gemv_ok(g, ne)) return false;
  kern::SegStage S;
  S.mrows = g.M;
  S.g = g;
  S.gents = ents;
  S.ne = ne;
  const int eb = g.swiglu || g.mode == kern::OutMode::StoreBF16 ? 2 : 4;
  const Rg x = rows_rg(g.x, g.ldx * 2, x_rows, (int64_t)g.K * 2),
           o = rows_rg(g.out, g.ldo * eb, out_rows, (int64_t)(g.swiglu ? g.N / 2 : g.N) * eb),
           e = rows_rg(ents, sizeof(kern::MoeEntry), ne, sizeof(kern::MoeEntry));
  if (M > 1) m_push(r, S, {x, e}, {o});
  else o_push(r, S, {o});
  return true;
}

void seg_kick() { seg_flush(); }

bool seg_copy_h2d(void* dst, const void* src, size_t bytes, int M) {
  Rec* r = g_rec;
  const size_t n = (bytes + 15) / 16 * 16;
  if (!r || !r->on || !n || n >= ((size_t)1 << 30) || (uintptr_t)dst % 16 || (uintptr_t)src % 16) return false;
  kern::SegStage S;
  S.ew.op = 5;
  S.ew.a = src; S.ew.o = dst; S.ew.k = (int)n; S.ew.M = 1;
  const Rg d = rows_rg(dst, (int64_t)n, 1, (int64_t)n), sr = rows_rg(src, (int64_t)n, 1, (int64_t)n);
  if (M > 1) {
    S.mrows = M;
    m_push(r, S, {sr}, {d});
  } else {
    o_push(r, S, {d});
  }
  return true;
}

bool seg_signal(unsigned* flag, unsigned v, int M) {
  Rec* r = g_rec;
  if (!r || !r->on) return false;
  kern::SegStage S;
  S.ew.op = 6;
  S.ew.o = flag; S.ew.k = (int)v; S.ew.M = 1;
  const Rg f = rows_rg(flag, 4, 1, 4);
  if (M > 1) {
    S.mrows = M;
    m_push(r, S, {}, {f}, true);  // (behind everything queued before)
  } else {
    o_push(r, S, {f});
  }
  return true;
}

namespace {
bool x_on(Rec* r) {
  static const bool on = !getenv("KORAT_SEG_X") || atoi(getenv("KORAT_SEG_X")) != 0;
  return r && r->on && on && !r->lin_only;
}
// queue the step stage S of a pass of M rows
void x_push(Rec* r, kern::SegStage& S, int M, std::initializer_list<Rg> rds, std::initializer_list<Rg> wrs) {
  if (M > 1) {
    S.mrows = M;
    m_push(r, S, rds, wrs);
  } else {
    o_push(r, S, wrs);
  }
}
}  // namespace

bool seg_rows_f32(const bf16_t* x, int M, int N, int rep, float* y) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_rows_f32(S.x, x, M, N, rep, y)) return false;
  x_push(r, S, M, {rows_rg(x, (int64_t)N * 2, M, (int64_t)N * 2)}, {rows_rg(y, (int64_t)N * 4, M * rep, (int64_t)N * 4)});
  return true;
}

bool seg_gather_rows(const void* src, int src_rows, void* dst, const int* idx, int n, int64_t rb) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || src_rows < 1 || !kern::seg_x_gather(S.x, src, dst, idx, n, rb)) return false;
  x_push(r, S, src_rows, {rows_rg(src, rb, src_rows, rb), rows_rg(idx, 4, n, 4)}, {rows_rg(dst, rb, n, rb)});
  return true;
}

bool seg_qkv_cache(const kern::QKVCacheA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_qkv(S.x, a)) return false;
  // (the K / V pools stand in the read / write sets with their first byte: every stage that touches a pool names it)
  x_push(r, S, a.M, {rows_rg(a.qkv, a.ld * 2, a.M, a.ld * 2)},
         {rows_rg(a.q_out, a.ldq * 2, a.M, (int64_t)a.heads * a.D * 2), rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)});
  return true;
}

bool seg_attn_decode(const kern::AttnDecA& a) {
  Rec* r = g_rec;
  if (!x_on(r)) return false;
  const kern::AttnDecPlan p = sched::attn_dec_plan(a);
  kern::SegStage S, Mg;
  if (!p.w || p.idx || !kern::seg_x_attn(S.x, a, p.ns, p.ppw) || !kern::seg_x_attn_merge(Mg.x, a, p.ns)) return false;
  const Rg scr = rows_rg(a.scratch, 1, 1, (int64_t)kern::attn_decode_scratch(a.items, a.heads, p.ns));
  const int64_t hb = (int64_t)a.heads * 512;  // a row's heads, bytes
  x_push(r, S, a.items, {rows_rg(a.q, a.ldq * 2, a.items, hb), rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)}, {scr});
  if (a.gate)
    x_push(r, Mg, a.items, {scr, rows_rg(a.gate, a.ldg * 2, a.items, (int64_t)a.heads * a.ghs * 2)}, {rows_rg(a.out, a.ldo * 2, a.items, hb)});
  else
    x_push(r, Mg, a.items, {scr}, {rows_rg(a.out, a.ldo * 2, a.items, hb)});
  return true;
}

bool seg_qkv_cache_d(const kern::QkvD& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Attn) || !kern::seg_x_qkv_d(S.x, a)) return false;
  const int eb = a.x ? 2 : 4;
  x_push(r, S, a.M, {rows_rg(a.x ? (const void*)a.x : a.xf, a.ld * eb, a.M, a.ld * eb)},
         {rows_rg(a.q_out, a.ldq * 2, a.M, (int64_t)a.heads * a.D * 2), rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)});
  return true;
}

bool seg_attn_decode_d(const kern::AttnDecD& a) {
  Rec* r = g_rec;
  kern::SegStage S, Mg;
  if (!x_on(r) || device::on_hip(device::Family::Attn) || !kern::seg_x_attn_d(S.x, a) || (a.ns > 1 && !kern::seg_x_attn_merge_d(Mg.x, a))) return false;
  const int64_t hb = (int64_t)a.heads * a.D * 2;  // a row's heads, bytes
  const Rg scr = rows_rg(a.scratch, 1, 1, (int64_t)kern::attn_dec_d_scratch(a.items, a.heads, a.D, a.ns)), out = rows_rg(a.out, a.ldo * 2, a.items, hb);
  x_push(r, S, a.items, {rows_rg(a.q, a.ldq * 2, a.items, hb), rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)}, {a.ns > 1 ? scr : out});
  if (a.ns > 1) x_push(r, Mg, a.items, {scr}, {out});
  return true;
}

#include "runtime/seg_frame.inc"
#include "runtime/seg_drama.inc"
// what such a prologue does, as launches of its own: the update in place, the new residual's copy, the quant
void lone_post(const kern::QuantArgs& q, hipStream_t s) {
  float* const x = (float*)const_cast<void*>(q.x);
  const float* const w = q.vec;
  const std::vector<float> tail = download<float>(w + 2 * q.K, 4);
  kern::post_norm_add(x, q.ry, q.K, w + q.K, tail[0], q.M, q.K, q.eps, s);
  HIP_CHECK(hipMemcpyAsync((void*)(q.ry + (int64_t)q.M * q.K), x, (size_t)q.M * q.K * 4, hipMemcpyDeviceToDevice, s));
  kern::QuantArgs a = q;
  a.ry = nullptr;
  a.pro = tail[2] != 0.f ? kern::Pro::RMSNormW : kern::Pro::F32;
  if (tail[2] == 0.f) a.vec = nullptr;
  kern::quant_rows(a, s);
}
bool seg_quant_post(const kern::QuantArgs& q) {
  Rec* r = g_rec;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_has(kern::seg_post_kinds(q.M)) || q.xo || !q.ry || q.ldry != q.K || q.ldx != q.K) return false;
  kern::QuantArgs t = q;
  t.pro = kern::Pro::F32;
  t.ry = nullptr;
  if ((q.q && !seg_a8()) || !kern::seg_quant_ok(t)) return false;
  if (q.M > 1) {
    kern::SegStage S;
    S.mrows = q.M;
    S.pro = kern::kSegProPost;
    S.group = q.group;
    S.q = q;
    S.q.xo = (bf16_t*)q.ry; S.q.ldxo = (int64_t)q.K * 2;  // (the descriptor's place for a copy of the row: fp32 rows)
    const int64_t rb = (int64_t)q.K * 4;
    std::vector<Rg> out = {q.q ? rows_rg(q.q, q.ldq, q.M, q.K) : rows_rg(q.xr, q.ldxr * 2, q.M, (int64_t)q.K * 2), rows_rg(q.ry + (int64_t)q.M * q.K, rb, q.M, rb)};
    if (q.q) out.push_back(rows_rg(q.sq, 4, q.M, 4));
    m_push(r, S, {rows_rg(q.x, rb, q.M, rb), rows_rg(q.ry, rb, q.M, rb)}, out);
    return true;
  }
  seg_mode(r, 1);
  if (r->qpend) seg_flush();
  r->q = q;
  r->q.pro = (kern::Pro)kern::kSegProPost;
  r->q.xo = nullptr;
  r->qpend = true;
  g_seg_pending = true;
  return true;
}
bool seg_rows_scaled(const bf16_t* x, const float* s, int M, int N, float* y) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_rows_scaled(S.x, x, s, M, N, y)) return false;
  x_push(r, S, M, {rows_rg(x, (int64_t)N * 2, M, (int64_t)N * 2), rows_rg(s, 4, M, 4)}, {rows_rg(y, (int64_t)N * 4, M, (int64_t)N * 4)});
  return true;
}
bool seg_post_norm_add(float* x, const float* o, const float* w, float s, int M, int H, float eps) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_post_norm_add(S.x, x, o, w, s, M, H, eps)) return false;
  const int64_t rb = (int64_t)H * 4;
  x_push(r, S, M, {rows_rg(o, rb, M, rb), rows_rg(x, rb, M, rb)}, {rows_rg(x, rb, M, rb)});
  return true;
}
bool seg_combine_scaled(const float* y, const float* w, const float* c, int M, int k, int H, float* out) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_combine_scaled(S.x, y, w, c, M, k, H, out)) return false;
  const int64_t rb = (int64_t)H * 4;
  x_push(r, S, M, {rows_rg(y, rb, M * k, rb), rows_rg(w, 4, M * k, 4), rows_rg(c, 4, M * k, 4)}, {rows_rg(out, rb, M, rb)});
  return true;
}
bool seg_soft_cap(float* l, int64_t ld, int M, int V, float c) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_soft_cap(S.x, l, ld, M, V, c)) return false;
  x_push(r, S, M, {rows_rg(l, ld * 4, M, (int64_t)V * 4)}, {rows_rg(l, ld * 4, M, (int64_t)V * 4)});
  return true;
}
bool seg_rms_rows(const float* x, const float* w, int M, int H, float eps, bf16_t* y) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_rms_rows(S.x, x, w, M, H, eps, y)) return false;
  x_push(r, S, M, {rows_rg(x, (int64_t)H * 4, M, (int64_t)H * 4)}, {rows_rg(y, (int64_t)H * 2, M, (int64_t)H * 2)});
  return true;
}
bool seg_norm_add_rows(const float* a, const float* wa, const float* b, const float* wb, int M, int H, float eps, float* out) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_norm_add_rows(S.x, a, wa, b, wb, M, H, eps, out)) return false;
  const int64_t rb = (int64_t)H * 4;
  x_push(r, S, M, {rows_rg(a, rb, M, rb), rows_rg(b, rb, M, rb)}, {rows_rg(out, rb, M, rb)});
  return true;
}
bool seg_ple_mix(const kern::PleMixA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_ple_mix(S.x, a)) return false;
  const int64_t rb = (int64_t)a.L * a.D;
  x_push(r, S, a.M, {rows_rg(a.p, rb * 4, a.M, rb * 4), rows_rg(a.e, rb * 2, a.M, rb * 2)}, {rows_rg(a.out, rb * 4, a.M, rb * 4)});
  return true;
}
bool seg_ple_gate(const float* g, const float* p, int64_t ldp, int M, int D, bf16_t* out) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_ple_gate(S.x, g, p, ldp, M, D, out)) return false;
  x_push(r, S, M, {rows_rg(g, (int64_t)D * 4, M, (int64_t)D * 4), rows_rg(p, ldp * 4, M, (int64_t)D * 4)}, {rows_rg(out, (int64_t)D * 2, M, (int64_t)D * 2)});
  return true;
}

bool seg_qkv_cache_w(const kern::QkvW& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Attn) || !kern::seg_x_qkv_w(S.x, a)) return false;
  const int eb = a.x ? 2 : 4;
  const Rg in = rows_rg(a.x ? (const void*)a.x : a.xf, a.ld * eb, a.M, a.ld * eb), q = rows_rg(a.q_out, a.ldq * 2, a.M, (int64_t)a.heads * a.D * 2);
  if (a.kv_heads) x_push(r, S, a.M, {in}, {q, rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)});
  else x_push(r, S, a.M, {in}, {q});
  return true;
}

bool seg_attn_decode_w(const kern::AttnDecW& a) {
  Rec* r = g_rec;
  kern::SegStage S, Mg;
  if (!x_on(r) || device::on_hip(device::Family::Attn) || !kern::seg_x_attn_w(S.x, a) || (a.ns > 1 && !kern::seg_x_attn_merge_w(Mg.x, a))) return false;
  const int64_t hb = (int64_t)a.heads * a.D * 2;  // a row's heads, bytes
  const Rg scr = rows_rg(a.scratch, 1, 1, (int64_t)kern::attn_dec_d_scratch(a.items, a.heads, a.D, a.ns)), out = rows_rg(a.out, a.ldo * 2, a.items, hb);
  x_push(r, S, a.items, {rows_rg(a.q, a.ldq * 2, a.items, hb), rows_rg(a.kv.k, 1, 1, 1), rows_rg(a.kv.v, 1, 1, 1)}, {a.ns > 1 ? scr : out});
  if (a.ns > 1) x_push(r, Mg, a.items, {scr}, {out});
  return true;
}
#include "runtime/seg_mla.inc"
#include "runtime/seg_speech.inc"
#include "runtime/seg_low.inc"
#include "runtime/seg_wide.inc"
#include "runtime/seg_bq.inc"
#include "runtime/seg_dash.inc"
#include "runtime/seg_ssm.inc"
#include "runtime/seg_chonk.inc"

bool seg_topk(const float* x, int64_t ldx, int n, int V, int K, float* val, int* idx, int M) {
  Rec* r = g_rec;
  static const bool on = !getenv("KORAT_SEG_TOPK") || atoi(getenv("KORAT_SEG_TOPK")) != 0;
  static const int J0 = getenv("KORAT_TOPK_J") ? atoi(getenv("KORAT_TOPK_J")) : 4;
  if (!on || !x_on(r)) return false;
  if (r->lm == 2 && n > kern::kSegMaxRows && n <= kern::kSegSkinnyMaxRows) {  // blocks of 16 rows, one after the other (they share the scratch)
    for (int m = 0; m < n; m += kern::kSegMaxRows)
      if (!seg_topk(x + (int64_t)m * ldx, ldx, std::min(kern::kSegMaxRows, n - m), V, K, val + (int64_t)m * K, idx + (int64_t)m * K, M)) return false;
    return true;
  }
  int J = J0;
  if (const int pi = plan_of(r->scope_no); pi >= 0)
    if (const PlanMap::Launch* L = seg_plans()[pi].launch_of(std::max(M, 1), -1); L && L->tkj > 0) J = L->tkj;
  if (!r->tk) {  // (on the stream ahead of the queued launch, which is the first to use it)
    r->tk = DBuf(kern::seg_topk_scratch(kern::kSegMaxRows), false);
    HIP_CHECK(hipMemsetAsync(r->tk.get(), 0, r->tk.size(), dev().stream));
  }
  kern::SegStage S[3];
  kern::SegX xs[3];
  if (!kern::seg_x_topk(xs, x, ldx, n, V, K, val, idx, r->tk.get(), J)) return false;
  for (int i = 0; i < 3; i++) S[i].x = xs[i];
  const Rg xr = rows_rg(x, ldx * 4, n, (int64_t)V * 4), sr = rows_rg(r->tk.get(), 1, 1, (int64_t)r->tk.size());
  const Rg vr = rows_rg(val, (int64_t)K * 4, n, (int64_t)K * 4), ir = rows_rg(idx, (int64_t)K * 4, n, (int64_t)K * 4);
  x_push(r, S[0], M, {xr}, {sr});
  x_push(r, S[1], M, {xr, sr}, {sr});
  x_push(r, S[2], M, {xr, sr}, {sr, vr, ir});
  return true;
}

void seg_general(int M, bool experts, bool owe) {
  static const bool on = !getenv("KORAT_SEG_LM") || atoi(getenv("KORAT_SEG_LM")) != 0;  // A/B: 0 = as other models' steps
  if (on && seg_scope_open() && !g_rec->lin_only && kern::seg_general_ok(1, 8, 2048)) g_rec->lm = M > kern::kSegMaxRows ? 2 : 1, g_rec->experts = experts, g_rec->owe = owe;
}
bool seg_general_rows() {
  static const bool on = !getenv("KORAT_SEG_LM") || atoi(getenv("KORAT_SEG_LM")) != 0;
  return on && seg_enabled() && kern::seg_general_ok(kern::kSegSkinnyMaxRows, 8, 2048);
}

SegScope::SegScope(bool on, bool step, bool lin_only) {
  if (!on || !seg_enabled()) return;
  if (!g_rec) {
    std::lock_guard<std::mutex> lk(g_idle_mu);
    auto& l = idle();
    for (size_t i = 0; i < l.size() && !g_rec; i++)
      if (l[i].first == dev().id) g_rec = l[i].second, l.erase(l.begin() + i);
    if (g_rec) g_holder.device = dev().id, g_holder.r = g_rec;
  }
  if (!g_rec) {
    Rec* r = new Rec();
    r->bar = DBuf(kern::kSegBarBytes, false);
    HIP_CHECK(hipMemsetAsync(r->bar.get(), 0, kern::kSegBarBytes, dev().stream));
    HIP_CHECK(hip_host_malloc((void**)&r->err_h, sizeof(int), hipHostMallocMapped | hipHostMallocCoherent));
    *r->err_h = 0;
    HIP_CHECK(hipHostGetDevicePointer((void**)&r->err_d, r->err_h, 0));
    HIP_CHECK(hip_host_malloc((void**)&r->ring_h, kRingBytes, hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostGetDevicePointer((void**)&r->ring_d, r->ring_h, 0));
    r->tabs = DBuf(kTabSlots * kTabBytes, false);
    r->wgps = device::gpu().wgps;  // the WGPs work runs on (under emulation not HIP's count: the grid barrier needs them all)
    g_rec = r;
    g_holder.device = dev().id;
    g_holder.r = r;
  }
  Rec* r = g_rec;
  if (step) r->scope_no++;
  if (r->trace_at < 0) {
    const char* e = getenv("KORAT_SEG_TRACE");
    r->trace_at = e && *e ? atoi(e) : 0;
    const char* n = getenv("KORAT_SEG_TRACE_N");
    r->trace_n = std::max(1, n && *n ? atoi(n) : 1);
  }
  if (step && r->trace_at > 0 && r->scope_no >= r->trace_at && r->scope_no < r->trace_at + r->trace_n) {
    if (!r->tr.get()) r->tr = DBuf(kTrStamps * 8, false);
    HIP_CHECK(hipMemsetAsync(r->tr.get(), 0, r->tr.size(), dev().stream));
    r->tracing = true;
    r->tr_launches = 0;
    r->tr_meta.clear();
    r->tr_wgs.clear();
    r->tr_ntr.clear();
    r->tr_off.clear();
    r->tr_used = 0;
  }
  if (*(volatile int*)g_rec->err_h) FAIL("persistent decode segment: a grid barrier wait timed out (unset KORAT_SEG)");
  g_rec->on = true;
  g_rec->lin_only = lin_only;
  g_rec->low = g_rec->bq = false;
  g_rec->lm = 0;
  on_ = true;
  if (stats_on() && step) g_st.scopes++;
}

SegScope::~SegScope() {
  if (!on_) return;
  seg_flush();
  Rec* r = g_rec;
  r->on = false;
  if (stats_on()) {  // (a sync per scope: statistics runs only)
    unsigned sh[2] = {0, 0};
    HIP_CHECK(hipMemcpyAsync(sh, r->bar.as<uint8_t>() + kern::kSegBarShort, sizeof sh, hipMemcpyDeviceToHost, dev().stream));
    HIP_CHECK(hipStreamSynchronize(dev().stream));
    g_st.short_n = sh[0]; g_st.short_wg = sh[1];
  }
  if (r->tracing) {
    r->tracing = false;
    int dv = 0, khz = 0;
    HIP_CHECK(hipGetDevice(&dv));
    HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dv));
    const char* o = getenv("KORAT_SEG_TRACE_OUT");
    const std::string base = o && *o ? o : "seg_trace";
    if (r->trace_n > 1) {
      // several scopes: base.txt = "clock_khz K stamps_per_wg 0 scopes N", then per scope "scope s plan p" and its launch
      // / stage lines; base.bin = per scope, per launch, its compute workgroups x ntr stamps (the launch line's)
      char b[96];
      snprintf(b, sizeof b, "scope %d plan %d\n", r->scope_no, plan_of(r->scope_no));
      r->tr_all += b;
      r->tr_all += r->tr_meta;
      const size_t at = r->tr_st.size();
      r->tr_st.resize(at + r->tr_used);
      if (r->tr_used)
        HIP_CHECK(hipMemcpyAsync(r->tr_st.data() + at, r->tr.get(), r->tr_used * 8, hipMemcpyDeviceToHost, dev().stream));
      HIP_CHECK(hipStreamSynchronize(dev().stream));
      if (r->scope_no == r->trace_at + r->trace_n - 1) {
        FILE* f = fopen((base + ".bin").c_str(), "wb");
        if (f) fwrite(r->tr_st.data(), 8, r->tr_st.size(), f), fclose(f);
        f = fopen((base + ".txt").c_str(), "w");
        if (f) fprintf(f, "clock_khz %d stamps_per_wg 0 scopes %d\n%s", khz, r->trace_n, r->tr_all.c_str()), fclose(f);
        LOGI("segment trace of scopes %d-%d written to %s.bin / .txt", r->trace_at, r->scope_no, base.c_str());
        r->tr_all.clear();
        r->tr_st.clear();
      }
      return;
    }
    // (the one-scope file keeps its fixed layout: launch l, workgroup w at l kTrLaunch + w kSegStamps; its first
    //  kTrMaxLaunches launches)
    std::vector<unsigned long long> c(r->tr_used);
    if (r->tr_used) HIP_CHECK(hipMemcpyAsync(c.data(), r->tr.get(), c.size() * 8, hipMemcpyDeviceToHost, dev().stream));
    HIP_CHECK(hipStreamSynchronize(dev().stream));
    r->tr_launches = std::min(r->tr_launches, kTrMaxLaunches);
    std::vector<unsigned long long> h((size_t)kTrLaunch * r->tr_launches, 0ull);
    for (int l = 0; l < r->tr_launches; l++)
      for (int w = 0; w < std::min(r->tr_wgs[l], 256); w++) {
        const int ntr = r->tr_ntr[l];
        const unsigned long long* src = c.data() + r->tr_off[l] + (size_t)w * ntr;
        unsigned long long* dst = h.data() + (size_t)l * kTrLaunch + (size_t)w * kern::kSegStamps;
        std::copy(src, src + ntr - 2, dst);                          // the stages' stamps
        std::copy(src + ntr - 2, src + ntr, dst + kern::kSegStamps - 2);  // entry, mustered
      }
    FILE* f = fopen((base + ".bin").c_str(), "wb");
    if (f) fwrite(h.data(), 8, h.size(), f), fclose(f);
    f = fopen((base + ".txt").c_str(), "w");
    if (f) fprintf(f, "clock_khz %d stamps_per_launch %d stamps_per_wg %d\n%s", khz, kTrLaunch,
                   kern::kSegStamps, r->tr_meta.c_str()), fclose(f);
    LOGI("segment trace of scope %d (%d launches) written to %s.bin / .txt", r->scope_no, r->tr_launches, base.c_str());
  }
}

}  // namespace rt
}  // namespace korat
