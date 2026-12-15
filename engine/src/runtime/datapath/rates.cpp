#include "runtime/datapath/rates.h"
#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include "core/common.h"
#include "runtime/datapath/pinned.h"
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
  const size_t n = (size_t)512 << 20;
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

std::mutex g_mu;
double g_nvme = 0;

}  // namespace

double h2d() {
  static const double v = env_gbs("KORAT_H2D_GBS") > 0 ? env_gbs("KORAT_H2D_GBS") : measure_h2d();
  return v;
}

double ram() {
  static const double v = env_gbs("KORAT_RAM_GBS") > 0 ? env_gbs("KORAT_RAM_GBS") : measure_ram();
  return v;
}

double nvme() {
  std::lock_guard<std::mutex> g(g_mu);
  return g_nvme > 0 ? g_nvme : 5e9;
}

void nvme_observe(size_t bytes, double seconds) {
  if (bytes < ((size_t)16 << 20) || seconds <= 0) return;  // small reads measure latency, not bandwidth
  const double r = bytes / seconds;
  std::lock_guard<std::mutex> g(g_mu);
  g_nvme = g_nvme > 0 ? 0.8 * g_nvme + 0.2 * r : r;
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
