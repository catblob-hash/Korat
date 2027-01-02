#include "runtime/datapath/rates.h"
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "core/common.h"
#include "core/os.h"
#include "runtime/datapath/codec/coded.h"
#include "runtime/datapath/links.h"
#include "runtime/datapath/pinned.h"
#include "runtime/sched/unpack.h"
#include "runtime/runtime.h"

namespace korat::datapath::rate {

namespace {

double env_gbs(const char* name) {
  const char* e = getenv(name);
  return e ? atof(e) * 1e9 : 0;
}

double measure_h2d() {
  const size_t n = (size_t)64 << 20;
  void* h = pinned_alloc(n);
  memset(h, 1, n);
  DBuf d(n, false);
  hipStream_t s;
  HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  double best = 0;
  for (int i = 0; i < 4; i++) {  // the first copy warms the path up
#ifdef _WIN32
    // Windows: the copy engine's work is not between the timestamps of events recorded around it (64 MB: 0.1 ms
    // reported for a 1.2 ms copy; the events do wait for it), so the host clock times it
    HIP_CHECK(hipStreamSynchronize(s));
    Timer t;
    HIP_CHECK(hipMemcpyAsync(d.get(), h, n, hipMemcpyHostToDevice, s));
    HIP_CHECK(hipStreamSynchronize(s));
    const double ms = t.ms();
#else
    HIP_CHECK(hipEventRecord(a, s));
    HIP_CHECK(hipMemcpyAsync(d.get(), h, n, hipMemcpyHostToDevice, s));
    HIP_CHECK(hipEventRecord(b, s));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
#endif
    if (i && ms > 0) best = std::max(best, n / (ms * 1e-3));
  }
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  (void)hipStreamDestroy(s);
  pinned_free(h);
  return best > 0 ? best : 25e9;
}

double measure_ram() {
  const size_t n = (size_t)128 << 20;  // (several times the caches of a desktop's CPU; 0.05 s with its pages)
  const int th = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<uint64_t> buf(n / 8);
  for (size_t i = 0; i < buf.size(); i += 512) buf[i] = i;  // fault the pages in
  std::atomic<uint64_t> sink{0};
  double best = 0;
  for (int rep = 0; rep < 3; rep++) {
    Timer t;
    std::vector<std::thread> ts;
    for (int k = 0; k < th; k++)
      ts.emplace_back([&, k] {
        const size_t per = buf.size() / th, a = k * per, b = a + per;
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (size_t i = a; i + 3 < b; i += 4) {
          s0 += buf[i];
          s1 += buf[i + 1];
          s2 += buf[i + 2];
          s3 += buf[i + 3];
        }
        sink += s0 + s1 + s2 + s3;
      });
    for (auto& x : ts) x.join();
    best = std::max(best, n / (t.ms() * 1e-3));
  }
  return best;
}

// by the device a file lies on; the one read last speaks for `nvme`
std::mutex g_mu;
std::map<uint64_t, std::unique_ptr<Learnt>> g_drives;
Learnt* g_drive = nullptr;
Learnt& drive(int fd) {
  const uint64_t d = os::file_dev(fd);
  std::lock_guard<std::mutex> g(g_mu);
  std::unique_ptr<Learnt>& l = g_drives[d];
  if (!l) {
    l = std::make_unique<Learnt>(Learnt::Link, drive_of(d), 5e9);
    if (l->carrier().most > 0) LOGI("drive %s: carries %.1f GB/s at most%s", l->carrier().id.c_str(), l->carrier().most / 1e9, l->known() ? strf(", gave %.1f lately", l->get() / 1e9).c_str() : "");
  }
  g_drive = l.get();
  return *l;
}
// (never destroyed: threads use them until the end)
Learnt& the_link() {
  static Learnt* const l = [] {
    auto* x = new Learnt(Learnt::Link, gpu_link(), 25e9);
    x->once(measure_h2d());  // (in every run, some ms: what the last one learnt beside others is not this one's)
    LOGI("link %s: carries %.1f GB/s at most, gave %.1f", x->carrier().id.c_str(), x->carrier().most / 1e9, x->get() / 1e9);
    return x;
  }();
  return *l;
}
Learnt& the_ram() {
  static Learnt* const l = [] {
    auto* x = new Learnt(Learnt::Link, ram_of(), 40e9);
    x->once(measure_ram());
    return x;
  }();
  return *l;
}
// The decoder: how much faster its launches were than sched::unpack_latency says, by their size, a class for each power of two. Other work on the card makes them longer, never shorter: the best counts, as with a link
constexpr int kLeast = 16, kClasses = 12;  // 64 KB .. 128 MB of weights
int size_class(double bytes) { return std::clamp((int)std::lround(std::log2(std::max(1.0, bytes))) - kLeast, 0, kClasses - 1); }
int fit_class(int fit) { return std::clamp(fit, 1, 4) - 1; }  // (they are told apart as the predictions are)
Learnt& the_decoder(int f, int k) {
  static Learnt* const* const l = [] {
    auto** x = new Learnt*[4 * kClasses];
    // (kept as a ratio to what is said there, so under that figure as well: another figure in a later version, and it is learnt anew)
    for (int f = 0; f < 4; f++)
      for (int i = 0; i < kClasses; i++)
        x[f * kClasses + i] = new Learnt(Learnt::Link, gpu_itself(strf("decode-latency:%d:%dKB:%.0fus", f + 1, 1 << (i + kLeast - 10), sched::unpack_latency(f + 1).seconds(std::ldexp(1, i + kLeast)) * 1e6).c_str()), 1);
    return x;
  }();
  return *l[f * kClasses + k];
}
// ... of a size nobody has seen: as the nearest one that was, first of its own kind: a clock that is not what the prediction took it for shows in all of them alike
double faster(double bytes, int fit) {
  const int k = size_class(bytes), own = fit_class(fit);
  for (int f : {own, 1, 2, 0, 3}) {
    if (sched::unpack_latency(f + 1).at.empty()) continue;  // absolute times cannot correct a different curve
    for (int d = 0; d < kClasses; d++)
      for (int i : {k + d, k - d})
        if (i >= 0 && i < kClasses && the_decoder(f, i).known()) return the_decoder(f, i).get();
  }
  return 1;
}
}  // namespace

double h2d() {
  static const double v = env_gbs("KORAT_H2D_GBS");
  return v > 0 ? v : the_link().get();
}
void h2d_saw(size_t bytes, double seconds) {
  if (bytes >= ((size_t)32 << 20) && seconds > 0) the_link().saw((double)bytes / seconds);
}

double ram() {
  static const double v = env_gbs("KORAT_RAM_GBS");
  return v > 0 ? v : the_ram().get();
}

double nvme() {
  static const double v = env_gbs("KORAT_NVME_GBS");
  if (v > 0) return v;
  Learnt* d;
  {
    std::lock_guard<std::mutex> g(g_mu);
    d = g_drive;
  }
  return d ? d->get() : 5e9;
}

void nvme_observe(int fd, size_t bytes, double seconds) {
  if (bytes < ((size_t)16 << 20) || seconds <= 0) return;  // small reads measure latency, not bandwidth
  drive(fd).saw((double)bytes / seconds);
}

double decode(double bytes, int fit) {
  if (bytes <= 0) return 0;
  const double kPiece = (double)(Coded::piece_chunks(fit) * Coded::kChunk);
  const double whole = std::floor(bytes / kPiece);
  return (whole > 0 ? whole * decode_launch({kPiece, fit}) : 0) + decode_launch({bytes - whole * kPiece, fit});
}
double decode_launch(sched::UnpackLaunch x) {
  if (x.work <= 0) return 0;
  const double prior = sched::unpack_latency(x.fit).seconds(x.work);
  if (prior > 0) return prior / faster(x.work, x.fit);
  // A module with no curve can still learn launches a second for this size alone.
  Learnt& l = the_decoder(fit_class(x.fit), size_class(x.work));
  return l.known() ? 1 / l.get() : 0;
}
void decode_saw(sched::UnpackLaunch x, double seconds) {
  if (!(x.work > 0 && seconds > 0)) return;
  const double prior = sched::unpack_latency(x.fit).seconds(x.work);
  the_decoder(fit_class(x.fit), size_class(x.work)).once((prior > 0 ? prior : 1) / seconds);
}

static std::atomic<int> g_reads{0};
static int64_t clock_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
DriveRead::DriveRead(int fd, size_t bytes) : fd_(fd), bytes_(bytes), beside_(++g_reads), t0_(clock_ns()) {}
DriveRead::~DriveRead() {
  const double at_once = (beside_ + g_reads--) / 2.0, s = (double)(clock_ns() - t0_) / 1e9;
  if (at_once < 4 || bytes_ < ((size_t)1 << 20) || s <= 0) return;
  drive(fd_).saw((double)bytes_ * at_once / s);
}

}  // namespace korat::datapath::rate

namespace korat::datapath {

void EventRate::add(double amount, int64_t now_ns) {
  if (!first_) first_ = last_ = now_ns;
  r_ = r_ * std::exp(-(now_ns - last_) / 1e9 / tau_) + amount / tau_;
  last_ = now_ns;
}

// the average starts empty: divided by the share of the window seen so far (at least a second of it)
double EventRate::get(int64_t now_ns) const {
  if (!first_) return 0;
  const double age = std::max((now_ns - first_) / 1e9, 1.0);
  return r_ * std::exp(-(now_ns - last_) / 1e9 / tau_) / (1 - std::exp(-age / tau_));
}

}  // namespace korat::datapath
