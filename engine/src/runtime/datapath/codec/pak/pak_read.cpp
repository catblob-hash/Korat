// Reading a compressed model file as the original (pak.h): the coded chunks a range lies in come from the drive into page-locked
// memory, go to the GPU with the tables they need, and are decoded there by one launch.
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include "core/common.h"
#include "core/os.h"
#include "core/parallel.h"
#include "device/gpu.h"
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/shape.h"
#include "runtime/runtime.h"
#include "runtime/sched/unpack.h"

namespace korat::pak {
namespace {

constexpr size_t kLead = (size_t)256 << 10;   // a request begins inside a chunk: room for what is decoded in front of it, and behind
constexpr size_t kRoom = (size_t)10 << 20;    // coded bytes, tables and jobs of one launch
constexpr size_t kSlack = 8192;               // the decoder loads its words ahead
// Requests in flight: the drive wants 32 MiB and more under way; the GPU's part is short, so fewer need its memory at a time
constexpr int kReads = 8, kLanes = 3;

struct In {
  uint8_t* buf = nullptr;
};
struct Lane {
  hipStream_t st = nullptr;
  uint8_t *coded = nullptr, *raw = nullptr, *out = nullptr;
  uint32_t *err = nullptr, *err_host = nullptr;
};

template <class T, int N>
struct Pool {
  std::mutex mu;
  std::condition_variable cv;
  T all[N];
  bool busy[N] = {}, made[N] = {};
  template <class F>
  int take(F&& make) {
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      int k = -1;
      for (int i = 0; i < N && k < 0; i++)  // (one that is there before a new one)
        if (!busy[i] && made[i]) k = i;
      for (int i = 0; i < N && k < 0; i++)
        if (!busy[i]) k = i;
      if (k >= 0) {
        busy[k] = true;
        if (!made[k]) {
          try {
            make(all[k]);
          } catch (...) {
            busy[k] = false;
            cv.notify_one();
            throw;
          }
          made[k] = true;
        }
        return k;
      }
      cv.wait(lk);
    }
  }
  void give(int k) {
    { std::lock_guard<std::mutex> lk(mu); busy[k] = false; }
    cv.notify_one();
  }
};
Pool<In, kReads>& ins() { static auto* p = new Pool<In, kReads>(); return *p; }  // (never destroyed: the readers outlive main())
Pool<Lane, kLanes>& lanes() { static auto* p = new Pool<Lane, kLanes>(); return *p; }

struct TakeIn {
  int k;
  TakeIn() : k(ins().take([](In& i) {
    if (!(i.buf = (uint8_t*)pinned_huge_alloc(kRoom + kSlack))) i.buf = (uint8_t*)pinned_alloc(kRoom + kSlack);
  })) {}
  ~TakeIn() { ins().give(k); }
  uint8_t* buf() const { return ins().all[k].buf; }
};
struct TakeLane {
  int k;
  TakeLane()
      : k(lanes().take([](Lane& l) {
          l.st = copy_stream();
          uint8_t* m = nullptr;
          HIP_CHECK(hip_malloc((void**)&m, kRoom + kSlack + kReadMost + 2 * kLead + 4096));
          l.coded = m, l.raw = m + kRoom + kSlack, l.err = (uint32_t*)(l.raw + kReadMost + 2 * kLead);
          l.out = (uint8_t*)pinned_alloc(kReadMost + 4096);
          l.err_host = (uint32_t*)(l.out + kReadMost);
        })) {}
  ~TakeLane() { lanes().give(k); }
  Lane* operator->() const { return &lanes().all[k]; }
};

// The file's [off, off + n) at `to`, which lies in its page as `off` in the file's; up to a page more on either side is written
void fetch(const File& f, size_t off, size_t n, uint8_t* to, bool populate) {
  auto fail = [&] { FAIL("%s: read failed at %zu: %s", f.path.c_str(), off, os::error().c_str()); };
  size_t got = 0;
  while (got < n) {
    const int64_t r = os::pread_cached(f.fd, to + got, n - got, off + got);
    if (r > 0) got += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else break;
  }
  if (got < n && !populate && f.fd_direct >= 0) {
    const size_t a0 = (off + got) & ~(kAlign - 1), a1 = align_up(off + n, kAlign), need = off + n - a0;
    uint8_t* const q = pinned_direct_io(to) ? to - (off - a0) : datapath::thread_buffer(a1 - a0);
    size_t done = 0;
    while (done < need) {
      const datapath::rate::DriveRead timed(f.fd_direct, a1 - a0 - done);
      const int64_t r = os::pread(f.fd_direct, q + done, a1 - a0 - done, a0 + done);
      if (r > 0) done += (size_t)r;
      else if (r < 0 && os::interrupted()) continue;
      else if (r == 0 || os::refused()) break;
      else fail();
    }
    if (done >= need) {
      if (q != to - (off - a0)) datapath::stream_copy(to + got, q + (off + got - a0), n - got);
      return;
    }
  }
  while (got < n) {
    const int64_t r = os::pread(f.fd, to + got, n - got, off + got);
    if (r > 0) got += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else fail();
  }
}

// What one launch takes: coded runs and bytes as they are, in `in`, and where they go in the lane's `raw`
struct Turn {
  struct Seg { const Part* p; uint32_t c0, c1; size_t in; int64_t raw; };  // in: of the first chunk; raw: of its first byte
  struct Copy { size_t in, n; int64_t raw; };
  std::vector<Seg> segs;
  std::vector<Copy> copies;
  size_t used = 0;
};

// The rest of the request from `at` on, as much as fits one launch; reads it. Returns where it stopped
size_t gather_turn(const File& f, size_t off, size_t at, size_t end, uint8_t* in, bool populate, Turn& t) {
  auto raw_at = [&](size_t v) { return (int64_t)kLead + (int64_t)v - (int64_t)off; };
  // tables and jobs stand behind the bytes: they are counted as they come
  size_t extra = 4096;
  auto room = [&](size_t bytes, size_t more) { return t.used + bytes + 2 * kAlign + extra + more <= kRoom; };
  size_t i = (size_t)(std::upper_bound(f.raw.begin(), f.raw.end(), at, [](size_t v, const Extent& e) { return v < e.src; }) - f.raw.begin());
  size_t k = (size_t)(std::upper_bound(f.parts.begin(), f.parts.end(), at, [](size_t v, const Part& p) { return v < p.src; }) - f.parts.begin());
  while (at < end) {
    if (i && at < f.raw[i - 1].src + f.raw[i - 1].bytes) {
      const Extent& e = f.raw[i - 1];
      const size_t fo = (size_t)e.at + (at - (size_t)e.src), lead = fo % kAlign;
      size_t n = std::min(end, (size_t)(e.src + e.bytes)) - at;
      if (!room(n, 0)) {
        if (t.used) return at;
        n = std::min(n, kRoom / 2);
      }
      fetch(f, fo, n, in + t.used + lead, populate);
      t.copies.push_back({t.used + lead, n, raw_at(at)});
      t.used = align_up(t.used + lead + n, kAlign);
      at += n;
    } else if (k && at < f.parts[k - 1].src + f.parts[k - 1].bytes) {
      const Part& p = f.parts[k - 1];
      const size_t cb = 32 * (size_t)p.L * p.bsz, body = p.nunits * p.bsz, a = at - p.src, b = std::min(end, (size_t)(p.src + p.bytes)) - p.src;
      if (a < body) {
        const uint32_t* c = f.chunks(p);
        const uint32_t c0 = (uint32_t)(a / cb), c1 = (uint32_t)((std::min(b, body) + cb - 1) / cb);
        const size_t o = (size_t)c[c0] * 16, n = (size_t)c[c1] * 16 - o, fo = (size_t)p.at + o, lead = fo % kAlign;
        const size_t more = sizeof(ggz::GTensor) + 64 + (size_t)p.nmodels * ((size_t)4 << p.pbits) + (c1 - c0 + 8) * sizeof(ggz::GJob);
        if (!room(n, more)) {
          if (t.used) return at;
          FAIL("%s: a part that does not fit one launch", f.path.c_str());
        }
        fetch(f, fo, n, in + t.used + lead, populate);
        t.segs.push_back({&p, c0, c1, t.used + lead, raw_at((size_t)p.src + c0 * cb)});
        t.used = align_up(t.used + lead + n, kAlign);
        extra += more;
      }
      if (b > body) {
        const size_t from = std::max(a, body), n = b - from;
        memcpy(in + t.used, f.tail(p) + (from - body), n);
        t.copies.push_back({t.used, n, raw_at((size_t)p.src + from)});
        t.used = align_up(t.used + n, 64);
        t.used = align_up(t.used, kAlign);
      }
      at = (size_t)p.src + b;
    } else {
      // the next piece, whichever it is
      if (i < f.raw.size() && f.raw[i].src == at) i++;
      else if (k < f.parts.size() && f.parts[k].src == at) k++;
      else FAIL("%s: no byte %zu in it", f.path.c_str(), at);
    }
  }
  return at;
}

// A part's plan and tables out of its head
void read_plan(const File& f, const Part& p, ggz::Plan& plan, ggz::Models& m) {
  plan.type = p.type, plan.bsz = (int)p.bsz, plan.nmodels = (int)p.nmodels;
  const uint8_t* e = f.steps(p);
  for (uint32_t i = 0; i < p.bsz; i++, e += 6) {
    ggz::Step st;
    st.pos = e[0], st.coded = e[1], st.model = e[2], st.csrc = e[3], st.cshift = e[4], st.cmask = e[5];
    plan.steps.push_back(st);
    (st.coded ? plan.ncoded : plan.nraw)++;
  }
  m.n = (int)p.nmodels, m.pbits = (int)p.pbits;
  m.freq.assign(f.freq(p), f.freq(p) + 256 * (size_t)p.nmodels);
}

// Queues a turn on the lane: its bytes there, and decoded
void launch_turn(const File& f, Turn& t, uint8_t* in, Lane& l) {
  size_t u = align_up(t.used, 64);
  auto put = [&](const void* p, size_t n) { const size_t at = u; memcpy(in + u, p, n); u = align_up(u + n, 64); return at; };
  // the launches: one for each precision of the tables; workgroups hold chunks of one part
  struct Go { std::vector<ggz::GJob> jobs; int models = 0, bsz = 0; ggz::Launch l; size_t at = 0; };
  Go go[2];
  std::vector<ggz::GTensor> ts;
  for (int hi = 0; hi < 2; hi++) {
    Go& g = go[hi];
    const uint32_t pb = hi ? ggz::kProbBitsHi : ggz::kProbBits;
    for (auto& s : t.segs)
      if (s.p->pbits == pb) g.models = std::max(g.models, (int)s.p->nmodels), g.bsz = std::max(g.bsz, (int)s.p->bsz);
    if (!g.bsz) continue;
    g.l = ggz::launch_for(g.models, g.bsz, (int)pb);
    for (auto& s : t.segs) {
      const Part& p = *s.p;
      if (p.pbits != pb) continue;
      ggz::Plan plan;
      ggz::Models m;
      read_plan(f, p, plan, m);
      const std::vector<uint32_t> lut = ggz::gpu_lut(m);
      const size_t at = put(lut.data(), lut.size() * 4);
      const uint32_t id = (uint32_t)ts.size();
      ts.push_back(ggz::make_gtensor(plan, (uint64_t)(l.coded + at)));
      const uint32_t* c = f.chunks(p);
      const size_t cb = 32 * (size_t)p.L;
      for (uint32_t j = s.c0; j < s.c1; j++)
        g.jobs.push_back({(uint64_t)(l.coded + s.in + ((size_t)c[j] - c[s.c0]) * 16), (uint64_t)(l.raw + s.raw + (int64_t)((j - s.c0) * cb * p.bsz)),
                          (uint32_t)std::min<size_t>(cb, (size_t)p.nunits - j * cb), id});
      while (g.jobs.size() % (size_t)g.l.waves) g.jobs.push_back({0, 0, 0, id});
    }
  }
  const size_t tens = ts.empty() ? 0 : put(ts.data(), ts.size() * sizeof ts[0]);
  for (Go& g : go)
    if (!g.jobs.empty()) g.at = put(g.jobs.data(), g.jobs.size() * sizeof g.jobs[0]);
  if (u > kRoom) FAIL("%s: a launch's tables do not fit", f.path.c_str());
  HIP_CHECK(hipMemcpyAsync(l.coded, in, u, hipMemcpyHostToDevice, l.st));
  for (Go& g : go)
    if (!g.jobs.empty()) HIP_CHECK(ggz::decode((const ggz::GJob*)(l.coded + g.at), (int)g.jobs.size(), (const ggz::GTensor*)(l.coded + tens), g.l, l.err, l.st));
  // (behind the launches: a chunk that a request begins in writes in front of it)
  for (auto& c : t.copies) HIP_CHECK(hipMemcpyAsync(l.raw + c.raw, l.coded + c.in, c.n, hipMemcpyDeviceToDevice, l.st));
}

void ask_ok(const File& f, size_t off, size_t n) {
  if (n > kReadMost || off + n > f.h.src_bytes) FAIL("%s: bytes [%zu, %zu) of %zu", f.path.c_str(), off, off + n, (size_t)f.h.src_bytes);
}

// The GPU's half of a request whose first turn lies in `in`, up to `at`
void finish(const File& f, size_t off, size_t n, bool populate, uint8_t* in, Turn t, size_t at, const std::function<void(Lane&)>& end) {
  (void)hipSetDevice(dev().id);
  TakeLane l;
  HIP_CHECK(hipMemsetAsync(l->err, 0, 4, l->st));
  launch_turn(f, t, in, *l.operator->());
  while (at < off + n) {  // (many small parts, whose tables take the room)
    HIP_CHECK(hipStreamSynchronize(l->st));
    t = Turn();
    at = gather_turn(f, off, at, off + n, in, populate, t);
    launch_turn(f, t, in, *l.operator->());
  }
  end(*l.operator->());
  HIP_CHECK(hipMemcpyAsync(l->err_host, l->err, 4, hipMemcpyDeviceToHost, l->st));
  HIP_CHECK(hipStreamSynchronize(l->st));
  if (*l->err_host) FAIL("%s: damaged: what lies at bytes [%zu, %zu) of the model does not decode", f.path.c_str(), off, off + n);
}

void run(const File& f, size_t off, size_t n, bool populate, const std::function<void(Lane&)>& end) {
  if (!n) return;
  ask_ok(f, off, n);
  TakeIn in;
  Turn t;
  const size_t at = gather_turn(f, off, off, off + n, in.buf(), populate, t);
  finish(f, off, n, populate, in.buf(), std::move(t), at, end);
}

}  // namespace

static_assert(kFetchRoom == kRoom + kSlack, "pak.h's figure");
struct Fetched {
  Turn t;
  size_t at = 0;
};
std::shared_ptr<const Fetched> fetch_ahead(const File& f, size_t off, size_t n, bool populate, uint8_t* buf) {
  ask_ok(f, off, n);
  auto r = std::make_shared<Fetched>();
  r->at = n ? gather_turn(f, off, off, off + n, buf, populate, r->t) : off;
  return r;
}
void read_device(const File& f, size_t off, size_t n, bool populate, uint8_t* buf, const Fetched& there, const std::function<void(const uint8_t* at, hipStream_t st)>& place) {
  if (n) finish(f, off, n, populate, buf, there.t, there.at, [&](Lane& l) { place(l.raw + kLead, l.st); });
}

void read(const File& f, size_t off, size_t n, uint8_t* to, bool populate) {
  // (nothing coded in it: no work for the GPU)
  const auto i = std::upper_bound(f.raw.begin(), f.raw.end(), off, [](size_t v, const Extent& e) { return v < e.src; });
  if (n && i != f.raw.begin() && off + n <= (i - 1)->src + (i - 1)->bytes) {
    const Extent& e = *(i - 1);
    size_t fo = (size_t)e.at + (off - (size_t)e.src);
    while (n) {
      const size_t lead = fo % kAlign, k = std::min(n, kReadMost);
      uint8_t* const b = datapath::thread_buffer(k + 2 * kAlign);
      fetch(f, fo, k, b + lead, true);
      memcpy(to, b + lead, k);
      to += k, fo += k, n -= k;
    }
    return;
  }
  uint8_t* out = nullptr;
  run(f, off, n, populate, [&](Lane& l) {
    HIP_CHECK(hipMemcpyAsync(l.out, l.raw + kLead, n, hipMemcpyDeviceToHost, l.st));
    out = l.out;
    // (copied on while the lane is still this call's)
    HIP_CHECK(hipStreamSynchronize(l.st));
    datapath::stream_copy(to, out, n);
  });
}

void read_all(const File& f, size_t off, size_t n, uint8_t* to) {
  const size_t first = off / kReadMost, last = (off + n + kReadMost - 1) / kReadMost;
  parallel_for((int64_t)(last - first), kReads, [&](int64_t i) {
    const size_t a = std::max(off, (first + (size_t)i) * kReadMost), b = std::min(off + n, (first + (size_t)i + 1) * kReadMost);
    if (a < b) read(f, a, b - a, to + (a - off));
  });
}

void read_device(const File& f, size_t off, size_t n, bool populate, const std::function<void(const uint8_t* at, hipStream_t st)>& place) {
  run(f, off, n, populate, [&](Lane& l) { place(l.raw + kLead, l.st); });
}

Cost decode_cost() {
  const device::Gpu& g = device::gpu();
  const auto c = device::nvidia() ? sched::unpack_blackwell(g.wgps, g.mhz, true, 131072.) : sched::unpack_rdna4(g.wgps, g.mhz, {2, 131072.});  // (a chunk of 32 lanes: pak_make.cpp kL)
  constexpr double kMany = (double)((size_t)256 << 20);  // (measure()'s, so that the two compare)
  return {c.seconds(1), kMany / c.seconds(kMany), sched::unpack_latency().measured};
}

Cost measure(const std::string& packed) {
  const auto f = open(packed);
  // parts of one precision of the tables, up to 256 MiB of weights, from the middle of the file on
  std::vector<const Part*> ps;
  size_t coded = 0, raw = 0;
  int nm = 0, bsz = 0;
  for (size_t i = f->parts.size() / 2; i < f->parts.size() && raw < ((size_t)256 << 20); i++) {
    const Part& p = f->parts[i];
    if (!ps.empty() && p.pbits != ps[0]->pbits) continue;
    ps.push_back(&p);
    coded = align_up(coded, 4096) + p.coded, raw += p.nunits * p.bsz;
    nm = std::max(nm, (int)p.nmodels), bsz = std::max(bsz, (int)p.bsz);
  }
  if (ps.empty()) FAIL("%s: nothing coded in it", packed.c_str());
  std::vector<uint8_t> host(align_up(coded, 4096) + ps.size() * 4096);
  DBuf src(host.size() + 8192, false), dst(raw + 65536, false), err(4, false);
  err.zero();
  const ggz::Launch l = ggz::launch_for(nm, bsz, (int)ps[0]->pbits);
  std::vector<uint32_t> luts;
  std::vector<ggz::GTensor> ts;
  std::vector<ggz::GJob> jobs;
  size_t a = 0, o = 0;
  for (const Part* p : ps) {
    ggz::Plan plan;
    ggz::Models m;
    read_plan(*f, *p, plan, m);
    const uint32_t id = (uint32_t)ts.size();
    ts.push_back(ggz::make_gtensor(plan, luts.size() * 4));
    const std::vector<uint32_t> lut = ggz::gpu_lut(m);
    luts.insert(luts.end(), lut.begin(), lut.end());
    if (!datapath::read_full(f->fd, host.data() + a, p->coded, p->at)) FAIL("%s: read failed", packed.c_str());
    const uint32_t* c = f->chunks(*p);
    const size_t cb = 32 * (size_t)p->L;
    for (uint32_t j = 0; j < p->nchunks; j++)
      jobs.push_back({(uint64_t)(src.as<uint8_t>() + a + (size_t)c[j] * 16), (uint64_t)(dst.as<uint8_t>() + o + j * cb * p->bsz), (uint32_t)std::min<size_t>(cb, p->nunits - j * cb), id});
    while (jobs.size() % (size_t)l.waves) jobs.push_back({0, 0, 0, id});
    a = align_up(a + p->coded, 4096), o += p->nunits * p->bsz;
  }
  DBuf dl(luts.size() * 4, false), dt(ts.size() * sizeof ts[0], false), dj(jobs.size() * sizeof jobs[0], false);
  for (auto& t : ts) t.luts += (uint64_t)dl.get();
  HIP_CHECK(hipMemcpy(src.get(), host.data(), host.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dl.get(), luts.data(), luts.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dt.get(), ts.data(), ts.size() * sizeof ts[0], hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dj.get(), jobs.data(), jobs.size() * sizeof jobs[0], hipMemcpyHostToDevice));
  hipEvent_t e0, e1;
  HIP_CHECK(hipEventCreate(&e0));
  HIP_CHECK(hipEventCreate(&e1));
  auto timed = [&](int n, int times) {  // s a launch of the first n jobs, by the card's clock
    HIP_CHECK(hipEventRecord(e0, st_main()));
    for (int i = 0; i < times; i++) HIP_CHECK(ggz::decode(dj.as<ggz::GJob>(), n, dt.as<ggz::GTensor>(), l, err.as<uint32_t>(), st_main()));
    HIP_CHECK(hipEventRecord(e1, st_main()));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    return ms * 1e-3 / times;
  };
  for (Timer t; t.ms() < 300;) timed((int)jobs.size(), 4);  // (the clock comes up)
  std::vector<double> all, one;
  for (int i = 0; i < 9; i++) all.push_back(timed((int)jobs.size(), 8)), one.push_back(timed(l.waves, 20));
  std::sort(all.begin(), all.end());
  std::sort(one.begin(), one.end());
  uint32_t bad = 0;
  HIP_CHECK(hipMemcpy(&bad, err.get(), 4, hipMemcpyDeviceToHost));
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  if (bad) FAIL("%s: damaged", packed.c_str());
  return {one[4], (double)raw / all[4], true};
}

}  // namespace korat::pak
