#include "runtime/datapath/codec/coded.h"
#include "runtime/datapath/codec/coded_kernel.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "core/common.h"
#include "core/parallel.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/sched/unpack_ggz.h"

namespace korat::datapath {
namespace {

constexpr int kBsz = kWayUnit;                             // bytes of a unit (ggz::unit_bytes)
constexpr size_t kChunk = Coded::kChunk, kPiece = Coded::kPiece;
constexpr size_t kUnits = kChunk / kBsz;                   // units a chunk
constexpr size_t kRun = Coded::kPieceWeights;              // bytes of weights under one set of tables, at most
constexpr size_t kSlack = 8192;                            // the decoder loads its words ahead
constexpr size_t kLeast = 16384;                           // shorter ones stay as they are
constexpr int8_t kAsIs = 127;                              // Way: not worth coding

const bool g_check = [] { const char* e = getenv("KORAT_CODED_CHECK"); return e && atoi(e) != 0; }();  // tests: every image decoded again and compared

}  // namespace

// The ways a matrix may be coded, whatever its format: by bytes, alone or knowing three bits of the byte before (the exponent's of fp8, the sign and top bits of int8, a
// scale's), or as 16-bit values, the low byte alone or knowing the high one's last bits. The first image of a kind tells which is shortest.
// Matrices in fragments keep runs of 16 bytes of a row, so what a neighbour tells is still there
const std::vector<ggz::Spec>& coding_ways() {
  static const std::vector<ggz::Spec> v = {ggz::spec_elem(1), ggz::spec_elem(2), ggz::spec_elem(2, 0, 3), ggz::spec_elem(2, 0, 7), ggz::spec_bytes_prev(4, 7),
                                           ggz::spec_bytes_prev(5, 7), ggz::spec_bytes_prev(0, 7), ggz::spec_bytes_prev(3, 7)};
  return v;
}
int way_tables() {
  static const int n = [] {
    int all = 0;
    for (const ggz::Spec& s : coding_ways()) {
      int t = 0;
      (void)ggz::positions(s, &t);
      all += t;
    }
    return all;
  }();
  return n;
}
int best_way(const uint32_t* counts, size_t n) {
  const std::vector<ggz::Spec>& W = coding_ways();
  double best = (1 - ggz::kMinGain) * 8.0 * (double)n * kBsz;
  int models = 0, way = -1;
  for (size_t w = 0; w < W.size(); w++) {
    int t = 0;
    (void)ggz::positions(W[w], &t);
    ggz::Models m;
    ggz::Plan p;
    try {
      p = ggz::choose_plan(W[w], ggz::stats(W[w], counts), n, 0, &m, 0);
    } catch (const std::exception&) {
      p.ncoded = 0;  // (more tables than the decoder holds)
    }
    counts += (size_t)t * 256;
    const double b = ggz::plan_bits(p);
    // (more tables have to pay for the decoder's room)
    if (p.ncoded && (way >= 0 && m.n > models ? b < best - 0.002 * 8.0 * (double)n * kBsz : b < best)) best = b, models = m.n, way = (int)w;
  }
  return way;
}

// ---------------------------------------------------------------------------------------------- marks
CodedMark::~CodedMark() {
  if (ev_) (void)hipEventDestroy(ev_);
}
void CodedMark::queued() const {
  CodedLink& l = CodedLink::get();
  std::unique_lock<std::mutex> lk(l.mu_);
  l.cv_.wait(lk, [&] { return state_ != 1 || !l.failed_.empty(); });
  if (!l.failed_.empty()) FAIL("%s", l.failed_.c_str());
}
void CodedMark::before(hipStream_t st) const {
  queued();
  if (state_) HIP_CHECK(hipStreamWaitEvent(st, ev_, 0));
}
hipEvent_t CodedMark::event(bool link) const {
  if (!link) queued();
  return ev_;
}
bool CodedMark::done() const {
  {
    std::lock_guard<std::mutex> lk(CodedLink::get().mu_);
    if (state_ != 2) return state_ == 0;
  }
  return hipEventQuery(ev_) == hipSuccess;
}
void CodedMark::sync() const {
  queued();
  if (state_) HIP_CHECK(hipEventSynchronize(ev_));
}

// ---------------------------------------------------------------------------------------------- the link
// Memory of code(), as much on the host (page-locked) as on the card
struct CodedLink::Desk {
  hipStream_t st = nullptr;
  uint8_t *h = nullptr, *d = nullptr;
  size_t cap = 0, used = 0;
  CodedMark last;  // the link still reads it
  void reset(size_t need) {
    used = 0;
    if (need <= cap) return;
    if (h) pinned_free(h);
    if (d) (void)hipFree(d);
    h = d = nullptr;
    cap = 0;
    need = align_up(need * 5 / 4, (size_t)1 << 20);
    h = (uint8_t*)pinned_alloc(need);
    HIP_CHECK(hip_malloc((void**)&d, need));
    cap = need;
  }
  size_t take(size_t n) {
    const size_t at = used;
    used = align_up(used + n, 64);
    if (used > cap) FAIL("coding weights: %zu bytes of tables planned, more needed", cap);
    return at;
  }
  size_t put(const void* p, size_t n) {
    const size_t at = take(n);
    memcpy(h + at, p, n);
    return at;
  }
};

CodedLink& CodedLink::get() {
  static auto* l = new CodedLink();  // (never destroyed: streams of models that outlive main() use it)
  return *l;
}

static constexpr size_t kRoom = kPiece + kSlack;
CodedLink::CodedLink() : kernel_(std::make_unique<Decoder>()) {}
size_t CodedLink::vram() {
  CodedLink& l = get();
  return l.there_ ? 0 : kRooms * kRoom + ((size_t)4 << 20);  // (and code()'s tables)
}

void CodedLink::start() {
  std::call_once(once_, [this] {
    uint8_t* m = nullptr;
    HIP_CHECK(hip_malloc((void**)&m, kRooms * kRoom));
    err_host_ = (uint32_t*)pinned_alloc(4096);
    *err_host_ = 0;
    side_pair(copies_, launches_);
    for (int i = 0; i < kRooms; i++) {
      room_[i].at = m + i * kRoom;
      HIP_CHECK(hipEventCreateWithFlags(&room_[i].there, hipEventDisableTiming));
      HIP_CHECK(hipEventCreateWithFlags(&room_[i].free, hipEventDisableTiming));
      HIP_CHECK(hipEventRecord(room_[i].free, launches_));
    }
    kernel_->start(launches_);
    std::thread([this] { run(); }).detach();
    there_ = true;
  });
}

void CodedLink::add(Task t) {
  start();
  if (t.mark && !t.mark->ev_) HIP_CHECK(hipEventCreateWithFlags(&t.mark->ev_, hipEventDisableTiming));
  std::lock_guard<std::mutex> lk(mu_);
  if (!failed_.empty()) FAIL("%s", failed_.c_str());
  if (t.mark) t.mark->state_ = 1;
  tasks_.push_back(std::make_shared<Task>(std::move(t)));
  cv_.notify_all();
}

// The thread. Copies are queued as far ahead as there are rooms, also of the next task's pieces; the oldest one's launch follows when it has come
void CodedLink::run() {
  try {
    HIP_CHECK(hipSetDevice(dev().id));
    size_t at = 0;  // pieces of the first task that are on their way
    for (;;) {
      std::shared_ptr<Task> t;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !tasks_.empty() || !under_.empty(); });
        if (!tasks_.empty()) t = tasks_.front();
      }
      bool done = false;
      if (t && t->c && t->c->plain_) {
        bring(*t);
        done = true;
      } else if (t && t->c && under_.size() < kRooms) {
        copy(t, at++);
        done = at == t->c->pieces_.size();
      } else if (!under_.empty()) {
        launch(under_.front());
        under_.pop_front();
      } else {
        t->work();
        done = true;
      }
      if (done) {
        at = 0;
        std::lock_guard<std::mutex> lk(mu_);
        tasks_.pop_front();
      }
    }
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> lk(mu_);
    failed_ = std::string("bringing weights in: ") + e.what();
    cv_.notify_all();
  }
}

// a room nothing reads any more
CodedLink::Room& CodedLink::next() {
  Room& r = room_[turn_++ % kRooms];
  HIP_CHECK(hipEventSynchronize(r.free));
  return r;
}

void CodedLink::check() {
  if (!there_ || !err_mark_.done()) return;
  if (err_asked_ && *err_host_) FAIL("weights kept in RAM or in the spill file are damaged: they do not decode");
  err_asked_ = true;
  Task t;
  t.mark = &err_mark_;
  t.work = [this] {
    HIP_CHECK(hipMemcpyAsync(err_host_, kernel_->damage(), 4, hipMemcpyDeviceToHost, launches_));
    mark(err_mark_);
  };
  add(std::move(t));
}

bool CodedLink::look() {
  if (!there_) return false;
  CodedMark m;
  bool other = false;
  Task t;
  t.mark = &m;
  t.work = [this, &m, &other] {
    HIP_CHECK(hipStreamSynchronize(copies_));  // (a stream that is changed for another leaves nothing behind)
    HIP_CHECK(hipStreamSynchronize(launches_));
    other = side_pair(copies_, launches_);
    mark(m);
  };
  add(std::move(t));
  m.sync();
  return other;
}

// what is queued on the stream so far is the last of `m`'s
void CodedLink::mark(CodedMark& m, hipStream_t st) {
  if (!m.ev_) HIP_CHECK(hipEventCreateWithFlags(&m.ev_, hipEventDisableTiming));
  HIP_CHECK(hipEventRecord(m.ev_, st ? st : launches_));
  std::lock_guard<std::mutex> lk(mu_);
  m.state_ = 2;
  cv_.notify_all();
}

// ---------------------------------------------------------------------------------------------- to the card
void CodedLink::copy(const std::shared_ptr<Task>& t, size_t n) {
  const Coded::Piece& p = t->c->pieces_[n];
  Room& r = next();
  HIP_CHECK(hipMemcpyAsync(r.at, t->from + p.at, p.bytes, hipMemcpyHostToDevice, copies_));
  if (t->tables) {
    const uint8_t* own = t->tables;
    for (size_t i = 0; i < n; i++) own += align_up(t->c->pieces_[i].tables_end, 64);
    HIP_CHECK(hipMemcpyAsync(r.at, own, p.tables_end, hipMemcpyHostToDevice, copies_));
  }
  HIP_CHECK(hipEventRecord(r.there, copies_));
  under_.push_back({t, n, &r});
}

// weights as they are: straight to their place
void CodedLink::bring(const Task& t) {
  // (the host waits, not the stream: HIP has four hardware queues, and a stream that waits holds up whoever shares its queue. What the drive had read ahead for one slot lay 15 ms behind the wait for the other's:
  // MiniMax H3 with 5 of 21 blocks from the drive)
  if (t.after) HIP_CHECK(hipEventSynchronize(t.after));
#ifndef _WIN32  // (there a copy is not between the time stamps of events around it, rates.cpp)
  if (timed_.bytes && hipEventQuery(timed_.to) == hipSuccess) {
    float ms = 0;
    if (hipEventElapsedTime(&ms, timed_.from, timed_.to) == hipSuccess && ms > 0) rate::h2d_saw(timed_.bytes, ms * 1e-3);
    timed_.bytes = 0;
  }
  const bool time = !timed_.bytes && t.own.empty() && t.c->bytes_ >= ((size_t)32 << 20);
  if (time) {
    if (!timed_.from)
      for (hipEvent_t* e : {&timed_.from, &timed_.to}) HIP_CHECK(hipEventCreate(e));
    HIP_CHECK(hipEventRecord(timed_.from, copies_));
  }
#endif
  if (t.own.empty()) HIP_CHECK(hipMemcpyAsync(t.to, t.from, t.c->bytes_, hipMemcpyHostToDevice, copies_));
  for (const Span& s : t.own) HIP_CHECK(hipMemcpyAsync(s.dev, t.from + s.off, s.bytes, hipMemcpyHostToDevice, copies_));
#ifndef _WIN32
  if (time) {
    HIP_CHECK(hipEventRecord(timed_.to, copies_));
    timed_.bytes = t.c->bytes_;
  }
#endif
  mark(*t.mark, copies_);
}

void CodedLink::launch(const Under& u) {
  if (!u.n && u.t->after) HIP_CHECK(hipEventSynchronize(u.t->after));
  HIP_CHECK(hipEventSynchronize(u.r->there));
  kernel_->launch(*u.t->c, u.n, u.r->at, u.t->to, launches_);
  HIP_CHECK(hipEventRecord(u.r->free, launches_));
  if (u.n + 1 == u.t->c->pieces_.size()) mark(*u.t->mark);
}

void CodedLink::fetch(std::shared_ptr<const Coded> c, const uint8_t* from, uint8_t* to, hipEvent_t after, CodedMark& mark) {
  Task t;
  if (c->pieces_.empty() && !c->plain_) t.work = [this, &mark] { this->mark(mark); };
  else t.c = std::move(c), t.from = from, t.to = to, t.after = after;
  t.mark = &mark;
  add(std::move(t));
}

void CodedLink::fetch(std::shared_ptr<const Coded> c, const uint8_t* from, const std::vector<Span>& to, hipEvent_t after, CodedMark& mark) {
  if (c->plain_) {
    Task t;
    t.c = std::move(c), t.from = from, t.own = to, t.after = after, t.mark = &mark;
    return add(std::move(t));
  }
  std::lock_guard<std::mutex> lk(own_mu_);
  size_t need = 0;
  for (const Coded::Piece& p : c->pieces_) need += align_up(p.tables_end, 64);
  patch_mark_.sync();
  if (need > patch_n_) {
    if (patch_) pinned_free(patch_);
    patch_ = nullptr;
    patch_n_ = 0;
    patch_ = (uint8_t*)pinned_alloc(need);
    patch_n_ = need;
  }
  auto place = [&](uint64_t off) {  // of the image -> address
    auto it = std::upper_bound(to.begin(), to.end(), off, [](uint64_t o, const Span& s) { return o < s.off; });
    if (it == to.begin()) FAIL("coded weights: no part at byte %zu", (size_t)off);
    return (uint64_t)(it - 1)->dev + (off - (it - 1)->off);
  };
  uint8_t* t = patch_;
  for (const Coded::Piece& p : c->pieces_) {
    memcpy(t, from + p.at, p.tables_end);
    for (const Coded::Go& g : p.go) {
      ggz::GJob* j = (ggz::GJob*)(t + g.jobs);
      for (uint32_t i = 0; i < g.n; i++)
        if (j[i].nblk) j[i].dst = place(j[i].dst);
    }
    ggz::Put* q = (ggz::Put*)(t + p.puts);
    for (uint32_t i = 0; i < p.nputs; i++) q[i].b = place(q[i].b);
    t += align_up(p.tables_end, 64);
  }
  Task k;
  if (c->pieces_.empty()) k.work = [this, &mark] { this->mark(mark); };
  else k.c = std::move(c), k.from = from, k.tables = patch_, k.after = after;
  k.mark = &mark;
  add(std::move(k));
  Task m;
  m.mark = &patch_mark_;
  m.work = [this] { this->mark(patch_mark_); };
  add(std::move(m));
}

// ---------------------------------------------------------------------------------------------- from the card
const CodedKernel& CodedLink::kernel() const { return *kernel_; }

std::vector<std::pair<double, double>> CodedLink::time_again(const Coded& c, const uint8_t* from) {
  std::vector<std::pair<double, double>> seen;
  if (c.plain_) return seen;
  CodedMark m;
  Task t;
  t.mark = &m;
  t.work = [&] {
    Room &a = next(), &b = next();
    seen = kernel_->time(c, from, a.at, b.at, launches_);
    this->mark(m);
  };
  add(std::move(t));
  m.sync();
  return seen;
}

void CodedLink::move(std::vector<Move> v, hipEvent_t after, CodedMark& mark) {
  Task t;
  t.mark = &mark;
  t.work = [this, v = std::move(v), after, &mark] {
    if (after) HIP_CHECK(hipEventSynchronize(after));  // (as bring)
    for (const Move& m : v) HIP_CHECK(m.up ? hipMemcpyAsync(m.dev, m.host, m.bytes, hipMemcpyHostToDevice, copies_) : hipMemcpyAsync(m.host, m.dev, m.bytes, hipMemcpyDeviceToHost, copies_));
    this->mark(mark, copies_);
  };
  add(std::move(t));
}

std::shared_ptr<const Coded> CodedLink::keep(const std::vector<Span>& src, size_t bytes, hipEvent_t after, const std::function<uint8_t*(size_t)>& room, uint8_t** at, CodedMark& mark) {
  auto out = std::make_shared<Coded>();
  out->plain_ = true;
  out->bytes_ = bytes;
  for (const Span& s : src) out->raw_ += s.bytes;
  if (!(*at = room(bytes))) return nullptr;
  Task t;
  t.mark = &mark;
  t.work = [this, &src, &mark, after, h = *at] {
    if (after) HIP_CHECK(hipEventSynchronize(after));
    for (const Span& s : src)
      if (s.bytes) HIP_CHECK(hipMemcpyAsync(h + s.off, s.dev, s.bytes, hipMemcpyDeviceToHost, launches_));
    this->mark(mark);
  };
  add(std::move(t));
  mark.queued();
  return out;
}

std::shared_ptr<const Coded> CodedLink::code(const std::vector<Span>& src, std::vector<int8_t>& ways, hipEvent_t after,
                                             const std::function<uint8_t*(size_t)>& room, uint8_t** at, CodedMark& mark) {
  std::lock_guard<std::mutex> one(code_mu_);
  start();
  if (!desk_) {
    desk_ = std::make_unique<Desk>();
    desk_->st = copy_stream();
  }
  Desk& R = *desk_;
  R.last.sync();
  if (after) HIP_CHECK(hipStreamWaitEvent(R.st, after, 0));
  const std::vector<ggz::Spec>& W = coding_ways();
  if (ways.size() != src.size()) ways.assign(src.size(), -1);

  struct Run {
    size_t span, off, bytes;  // of the span
    bool code = false;
    size_t nunits = 0, nchunks = 0;
    ggz::Plan plan;
    ggz::Models models;
    size_t job = 0;                // the first of its jobs, among those of its precision
    std::vector<uint32_t> chunk;   // where its chunks begin, in 16 bytes
    size_t tab() const { return (size_t)models.n * ((size_t)4 << models.pbits); }
    size_t coded() const { return (size_t)chunk.back() * 16; }
  };
  auto wait = [&](size_t from, size_t to) {  // the card's part of the tables, here
    HIP_CHECK(hipMemcpyAsync(R.h + from, R.d + from, to - from, hipMemcpyDeviceToHost, R.st));
    HIP_CHECK(hipStreamSynchronize(R.st));
  };
  // The counts of one way for some bytes: queued, their place
  size_t lists[16] = {};
  int npos[16] = {}, tabs[16] = {};
  size_t lists_n = 0;
  for (size_t w = 0; w < W.size(); w++) lists_n += align_up(ggz::positions(W[w], &tabs[w]).size() * sizeof(ggz::HPos), 64);
  auto put_lists = [&] {
    for (size_t w = 0; w < W.size(); w++) {
      const std::vector<ggz::HPos> v = ggz::positions(W[w], &tabs[w]);
      npos[w] = (int)v.size();
      lists[w] = R.put(v.data(), v.size() * sizeof v[0]);
    }
  };

  // ---- how each span is coded best, by its first run
  std::vector<size_t> unknown;
  size_t per = 0;
  for (size_t w = 0; w < W.size(); w++) per += (size_t)tabs[w] * 1024;
  for (size_t k = 0; k < src.size(); k++)
    if (ways[k] < 0) src[k].bytes < kLeast ? void(ways[k] = kAsIs) : unknown.push_back(k);
  if (!unknown.empty()) {
    R.reset(lists_n + unknown.size() * per + 4096);
    put_lists();
    const size_t h0 = R.used, h1 = R.take(unknown.size() * per);
    HIP_CHECK(hipMemcpyAsync(R.d, R.h, h0, hipMemcpyHostToDevice, R.st));
    HIP_CHECK(hipMemsetAsync(R.d + h1, 0, unknown.size() * per, R.st));
    size_t o = h1;
    for (size_t k : unknown)
      for (size_t w = 0; w < W.size(); w++) {
        HIP_CHECK(ggz::gather(src[k].dev, std::min(src[k].bytes, kRun) / kBsz, kBsz, (const ggz::HPos*)(R.d + lists[w]), npos[w], tabs[w], (uint32_t*)(R.d + o), R.st));
        o += (size_t)tabs[w] * 1024;
      }
    wait(h1, o);
    parallel_for((int64_t)unknown.size(), 4, [&](int64_t i) {
      const size_t k = unknown[(size_t)i];
      const int w = best_way((const uint32_t*)(R.h + h1 + (size_t)i * per), std::min(src[k].bytes, kRun) / kBsz);
      ways[k] = w < 0 ? kAsIs : (int8_t)w;
    });
  }

  // ---- the runs, their counts and plans
  std::vector<Run> runs;
  for (size_t k = 0; k < src.size(); k++) {
    const size_t whole = ways[k] == kAsIs ? 0 : src[k].bytes / kBsz * kBsz;
    for (size_t o = 0; o < whole; o += kRun) {
      Run r{k, o, std::min(kRun, whole - o)};
      r.code = r.bytes >= kLeast;
      r.nunits = r.bytes / kBsz;
      r.nchunks = (r.nunits + kUnits - 1) / kUnits;
      runs.push_back(std::move(r));
    }
    for (size_t o = whole; o < src[k].bytes; o += kRun) runs.push_back(Run{k, o, std::min(kRun, src[k].bytes - o)});
  }
  size_t need = lists_n + 4096, njobs = 0;
  for (const Run& r : runs)
    if (r.code) {
      need += (size_t)tabs[ways[r.span]] * 1024 + 9 * 1024 + sizeof(ggz::GTensor) + 128;
      njobs += r.nchunks + 8;
    }
  need += 2 * (njobs * sizeof(ggz::GJob) + 64) + 2 * (njobs * 4 + 64) + 1024;
  R.reset(need);
  put_lists();
  const size_t c0 = R.used;
  size_t cn = 0;
  for (const Run& r : runs) cn += r.code ? (size_t)tabs[ways[r.span]] * 1024 : 0;
  R.take(cn);
  if (cn) {
    HIP_CHECK(hipMemcpyAsync(R.d, R.h, c0, hipMemcpyHostToDevice, R.st));
    HIP_CHECK(hipMemsetAsync(R.d + c0, 0, cn, R.st));
    std::vector<size_t> where(runs.size());
    size_t o = c0;
    for (size_t i = 0; i < runs.size(); i++) {
      Run& r = runs[i];
      if (!r.code) continue;
      const int w = ways[r.span];
      where[i] = o;
      HIP_CHECK(ggz::gather(src[r.span].dev + r.off, r.nunits, kBsz, (const ggz::HPos*)(R.d + lists[w]), npos[w], tabs[w], (uint32_t*)(R.d + o), R.st));
      o += (size_t)tabs[w] * 1024;
    }
    wait(c0, o);
    parallel_for((int64_t)runs.size(), 4, [&](int64_t i) {
      Run& r = runs[(size_t)i];
      if (!r.code) return;
      const ggz::Spec& sp = W[(size_t)ways[r.span]];
      try {
        r.plan = ggz::choose_plan(sp, ggz::stats(sp, (const uint32_t*)(R.h + where[(size_t)i])), r.nunits, 0, &r.models, 0);
      } catch (const std::exception&) {
        r.code = false;
      }
      r.code = r.code && r.plan.ncoded && ggz::plan_bits(r.plan) / 8 < (1 - ggz::kMinGain) * (double)r.bytes;
    });
  }

  // ---- the chunks' sizes
  struct Set {  // of one precision of the tables
    std::vector<ggz::GJob> jobs;
    std::vector<ggz::GTensor> tens;
    ggz::Launch l;
    size_t at_tens = 0, at_jobs = 0, words = 0, again = 0;
  } set[2];
  const size_t s0 = R.used;
  for (int hi = 0; hi < 2; hi++) {
    Set& S = set[hi];
    const int pb = hi ? ggz::kProbBitsHi : ggz::kProbBits;
    int nm = 0;
    for (const Run& r : runs)
      if (r.code && r.models.pbits == pb) nm = std::max(nm, r.models.n);
    if (!nm) continue;
    S.l = ggz::encode_launch(nm, kBsz, pb);
    for (Run& r : runs) {
      if (!r.code || r.models.pbits != pb) continue;
      const std::vector<uint32_t> e = ggz::enc_tables(r.models);
      const uint32_t id = (uint32_t)S.tens.size();
      S.tens.push_back(ggz::make_gtensor(r.plan, (uint64_t)(R.d + R.put(e.data(), e.size() * 4))));
      r.job = S.jobs.size();
      for (size_t c = 0; c < r.nchunks; c++) S.jobs.push_back({(uint64_t)(src[r.span].dev + r.off + c * kChunk), 0, (uint32_t)std::min(kUnits, r.nunits - c * kUnits), id});
      while (S.jobs.size() % (size_t)S.l.waves) S.jobs.push_back({0, 0, 0, id});
    }
    S.at_tens = R.put(S.tens.data(), S.tens.size() * sizeof S.tens[0]);
    S.at_jobs = R.put(S.jobs.data(), S.jobs.size() * sizeof S.jobs[0]);
    S.words = R.take(S.jobs.size() * 4);
    S.again = R.take(S.jobs.size() * sizeof S.jobs[0]);
  }
  if (R.used > s0) {
    HIP_CHECK(hipMemcpyAsync(R.d + s0, R.h + s0, R.used - s0, hipMemcpyHostToDevice, R.st));
    for (Set& S : set)
      if (!S.jobs.empty()) {
        HIP_CHECK(ggz::encode((const ggz::GJob*)(R.d + S.at_jobs), (int)S.jobs.size(), (const ggz::GTensor*)(R.d + S.at_tens), S.l, (uint32_t*)(R.d + S.words), false, R.st));
        HIP_CHECK(hipMemcpyAsync(R.h + S.words, R.d + S.words, S.jobs.size() * 4, hipMemcpyDeviceToHost, R.st));
      }
    HIP_CHECK(hipStreamSynchronize(R.st));
  }
  for (Run& r : runs) {
    if (!r.code) continue;
    const Set& S = set[r.models.pbits == ggz::kProbBitsHi];
    const uint32_t* words = (const uint32_t*)(R.h + S.words) + r.job;
    r.chunk.assign(1, 0);
    for (size_t c = 0; c < r.nchunks; c++) r.chunk.push_back(r.chunk.back() + (uint32_t)(ggz::chunk_bytes(r.plan, (int)S.jobs[r.job + c].nblk, words[c]) / 16));
    if (r.coded() + r.tab() + sizeof(ggz::GTensor) + r.nchunks * sizeof(ggz::GJob) > (1 - ggz::kMinGain) * (double)r.bytes) r.code = false;
  }

  // ---- the pieces
  auto out = std::make_shared<Coded>();
  struct Plan {
    std::vector<Run*> coded, plain;
    std::vector<size_t> place;    // in the piece, of `coded`, then of `plain`
    std::vector<uint8_t> tables;
    size_t mid = 0;               // the end of the coded bytes
  };
  std::vector<Plan> pieces;
  {
    size_t left = 0;
    auto cost = [](const Run& r) {
      return r.code ? r.coded() + r.tab() + sizeof(ggz::GTensor) + (r.nchunks + 8) * sizeof(ggz::GJob) + 256
                    : r.bytes + (r.bytes / ggz::kPutMost + 1) * sizeof(ggz::Put) + 64;
    };
    for (Run& r : runs) {
      const size_t n = cost(r);
      if (n > kPiece - 4096) FAIL("coding weights: a run of %zu bytes does not fit a piece", n);
      if (pieces.empty() || n > left) pieces.emplace_back(), left = kPiece - 4096;
      left -= n;
      (r.code ? pieces.back().coded : pieces.back().plain).push_back(&r);
    }
  }
  for (Plan& p : pieces) {
    Coded::Piece q;
    std::vector<uint8_t>& t = p.tables;
    auto add = [&](const void* v, size_t n) {
      const size_t a = align_up(t.size(), 64);
      t.resize(a + n);
      memcpy(t.data() + a, v, n);
      return (uint32_t)a;
    };
    std::vector<ggz::GTensor> tens(p.coded.size());
    if (!tens.empty()) q.tensors = add(tens.data(), tens.size() * sizeof tens[0]);
    for (size_t i = 0; i < p.coded.size(); i++) {
      const std::vector<uint32_t> lut = ggz::gpu_lut(p.coded[i]->models);
      tens[i] = ggz::make_gtensor(p.coded[i]->plan, add(lut.data(), lut.size() * 4));
    }
    std::vector<ggz::GJob> jobs[2];
    std::vector<ggz::Put> puts;
    for (int hi = 0; hi < 2; hi++) {
      const int pb = hi ? ggz::kProbBitsHi : ggz::kProbBits;
      int nm = 0;
      for (const Run* r : p.coded)
        if (r->models.pbits == pb) nm = std::max(nm, r->models.n);
      if (!nm) continue;
      q.go[hi].l = ggz::launch_for(nm, kBsz, pb);
      for (size_t i = 0; i < p.coded.size(); i++) {
        const Run& r = *p.coded[i];
        if (r.models.pbits != pb) continue;
        for (size_t c = 0; c < r.nchunks; c++) jobs[hi].push_back({i, src[r.span].off + r.off + c * kChunk, (uint32_t)std::min(kUnits, r.nunits - c * kUnits), (uint32_t)i});
        while (jobs[hi].size() % (size_t)q.go[hi].l.waves) jobs[hi].push_back({i, 0, 0, (uint32_t)i});
      }
      q.go[hi].n = (uint32_t)jobs[hi].size();
      q.go[hi].unpack = sched::unpack_launch(q.go[hi].l, q.go[hi].n);
      q.go[hi].jobs = add(jobs[hi].data(), jobs[hi].size() * sizeof jobs[hi][0]);
    }
    for (const Run* r : p.plain)
      for (size_t o = 0; o < r->bytes; o += ggz::kPutMost) puts.push_back({o, src[r->span].off + r->off + o, std::min<size_t>(ggz::kPutMost, r->bytes - o)});
    q.nputs = (uint32_t)puts.size();
    if (q.nputs) q.puts = add(puts.data(), puts.size() * sizeof puts[0]);
    t.resize(align_up(t.size(), 64));
    q.tables_end = (uint32_t)t.size();
    // the bytes behind the tables, and their places written into them
    size_t u = t.size();
    for (const Run* r : p.coded) p.place.push_back(u), u += r->coded();
    p.mid = u;
    u = align_up(u, 64);
    for (const Run* r : p.plain) p.place.push_back(u), u = align_up(u + r->bytes, 64);
    q.bytes = u;
    if (u > kPiece) FAIL("coding weights: a piece of %zu bytes", u);
    for (auto& js : jobs) {
      size_t c = 0, was = SIZE_MAX;
      for (ggz::GJob& j : js) {
        const size_t i = (size_t)j.src;
        c = i == was ? c + 1 : 0;
        was = i;
        j.src = j.nblk ? p.place[i] + (size_t)p.coded[i]->chunk[c] * 16 : 0;
      }
    }
    size_t k = 0;
    for (size_t i = 0; i < p.plain.size(); i++)
      for (size_t o = 0; o < p.plain[i]->bytes; o += ggz::kPutMost) puts[k++].a += p.place[p.coded.size() + i];
    if (!tens.empty()) memcpy(t.data() + q.tensors, tens.data(), tens.size() * sizeof tens[0]);
    for (int hi = 0; hi < 2; hi++)
      if (q.go[hi].n) memcpy(t.data() + q.go[hi].jobs, jobs[hi].data(), jobs[hi].size() * sizeof jobs[hi][0]);
    if (q.nputs) memcpy(t.data() + q.puts, puts.data(), puts.size() * sizeof puts[0]);
    q.at = align_up(out->bytes_, 256);
    out->bytes_ = q.at + q.bytes;
    out->pieces_.push_back(q);
  }
  for (const Span& s : src) out->raw_ += s.bytes;
  uint8_t* const host = room(out->bytes_);
  *at = host;
  if (!host) return nullptr;

  // ---- the bytes: coded in the link's rooms, a piece at a time, and down
  Task bytes;
  bytes.mark = &mark;
  bytes.work = [&] {
    for (size_t n = 0; n < pieces.size(); n++) {
      const Plan& p = pieces[n];
      const Coded::Piece& q = out->pieces_[n];
      memcpy(host + q.at, p.tables.data(), p.tables.size());
      Room& l = next();
      for (Set& S : set) {
        size_t j0 = SIZE_MAX, j1 = 0;
        for (size_t i = 0; i < p.coded.size(); i++) {
          const Run& r = *p.coded[i];
          if (&S != &set[r.models.pbits == ggz::kProbBitsHi]) continue;
          const size_t e = align_up(r.job + r.nchunks, (size_t)S.l.waves);
          for (size_t c = 0; c < r.nchunks; c++) S.jobs[r.job + c].dst = (uint64_t)(l.at + p.place[i] + (size_t)r.chunk[c] * 16);
          j0 = std::min(j0, r.job), j1 = std::max(j1, e);
        }
        if (j0 >= j1) continue;
        // (runs between them that turned out not worth it: nothing to write)
        for (const Run& r : runs)
          if (!r.code && !r.chunk.empty() && r.job >= j0 && r.job < j1 && &S == &set[r.models.pbits == ggz::kProbBitsHi])
            for (size_t c = 0; c < r.nchunks; c++) S.jobs[r.job + c].nblk = 0;
        const size_t a = S.again + j0 * sizeof(ggz::GJob), b = (j1 - j0) * sizeof(ggz::GJob);
        memcpy(R.h + a, S.jobs.data() + j0, b);
        HIP_CHECK(hipMemcpyAsync(R.d + a, R.h + a, b, hipMemcpyHostToDevice, launches_));
        HIP_CHECK(ggz::encode((const ggz::GJob*)(R.d + a), (int)(j1 - j0), (const ggz::GTensor*)(R.d + S.at_tens), S.l, (uint32_t*)(R.d + S.words) + j0, true, launches_));
      }
      if (p.mid > p.tables.size()) HIP_CHECK(hipMemcpyAsync(host + q.at + p.tables.size(), l.at + p.tables.size(), p.mid - p.tables.size(), hipMemcpyDeviceToHost, launches_));
      for (size_t i = 0; i < p.plain.size(); i++) {
        const Run& r = *p.plain[i];
        HIP_CHECK(hipMemcpyAsync(host + q.at + p.place[p.coded.size() + i], src[r.span].dev + r.off, r.bytes, hipMemcpyDeviceToHost, launches_));
      }
      HIP_CHECK(hipEventRecord(l.free, launches_));
    }
    this->mark(R.last);
    this->mark(mark);
  };
  add(std::move(bytes));
  mark.queued();  // (what it is made of lies here)
  if (out->bytes_ > kRun / 2 && kernel_->first()) {
    mark.sync();
    time_again(*out, host);
  }
  if (g_check) {  // back again, and byte by byte
    mark.sync();
    size_t end = 0;
    std::vector<ggz::Pair> pairs;
    for (const Span& s : src) end = std::max(end, s.off + s.bytes);
    uint8_t* back = nullptr;
    uint32_t* bad = nullptr;
    HIP_CHECK(hip_malloc((void**)&back, end));
    for (const Span& s : src) pairs.push_back({(uint64_t)s.dev, (uint64_t)(back + s.off), s.bytes});
    std::vector<uint32_t> n(pairs.size(), 0);
    const size_t np = pairs.size() * sizeof pairs[0], all = np + n.size() * 4;
    HIP_CHECK(hip_malloc((void**)&bad, all));
    CodedMark m;
    fetch(out, host, back, nullptr, m);
    m.sync();
    HIP_CHECK(hipMemsetAsync(bad, 0, all, R.st));
    HIP_CHECK(hipMemcpyAsync((uint8_t*)bad, pairs.data(), np, hipMemcpyHostToDevice, R.st));
    HIP_CHECK(ggz::compare((const ggz::Pair*)bad, (int)pairs.size(), (uint32_t*)((uint8_t*)bad + np), R.st));
    HIP_CHECK(hipMemcpyAsync(n.data(), (uint8_t*)bad + np, n.size() * 4, hipMemcpyDeviceToHost, R.st));
    HIP_CHECK(hipStreamSynchronize(R.st));
    (void)hipFree(back);
    (void)hipFree(bad);
    for (size_t i = 0; i < n.size(); i++)
      if (n[i]) FAIL("coded weights: part %zu of %zu (%zu bytes) does not come back as it was: %u pages differ", i, n.size(), src[i].bytes, n[i]);
    LOGI("coded weights: %.1f MB in %.1f, the same again", out->raw_ / 1e6, out->bytes_ / 1e6);
  }
  return out;
}

}  // namespace korat::datapath
