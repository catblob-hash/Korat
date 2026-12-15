// Page-locked host memory on this machine: pin_test [step_GB=1] [max_GB=all]
// Pins step_GB blocks (pinned_alloc's way: OS pages + hipHostRegister) until the OS refuses or max_GB is reached, with
// the time per block and what the OS reports after it (available memory; on Windows the process's GPU-reachable system
// memory budget, which page-locked memory counts against). Then H2D / D2H rates from pinned and from pageable memory,
// and the time to release everything. KORAT_PIN=malloc (Windows): hipHostMalloc instead of VirtualAlloc + register.
#include <cinttypes>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/pinned.h"

using namespace korat;

namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void report(const char* what) {
  const os::Mem m = os::mem();
  const os::GpuBudget b = os::gpu_budget();
  printf("  %-28s available %.2f GB", what, m.avail / 1e9);
  if (b.known)
    printf("; GPU-reachable system memory %.2f / %.2f GB; VRAM %.2f / %.2f GB", b.shared_used / 1e9,
           b.shared_budget / 1e9, b.local_used / 1e9, b.local_budget / 1e9);
  printf("\n");
}

// GB/s of n-byte copies, best of reps (host clock around copy + stream sync: on Windows events recorded around a
// copy from pageable or registered memory do not bracket it)
double rate(void* dst, const void* src, size_t n, hipMemcpyKind k, int reps = 5) {
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    HIP_CHECK(hipStreamSynchronize(st_main()));
    const double t = now_ms();
    HIP_CHECK(hipMemcpyAsync(dst, src, n, k, st_main()));
    HIP_CHECK(hipStreamSynchronize(st_main()));
    best = std::min(best, now_ms() - t);
  }
  return n / (best * 1e-3) / 1e9;
}

// Do events bracket a copy (src null: a device fill)? Event recorded after it: how long the host waits on it, how long the stream
// still has to go after that (> 0: the event fired before the copy finished), and the elapsed time the events report.
void event_check(void* dst, const void* src, size_t n, hipMemcpyKind k, const char* what) {
  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  for (int r = 0; r < 2; r++) {
    HIP_CHECK(hipStreamSynchronize(st_main()));
    const double t0 = now_ms();
    HIP_CHECK(hipEventRecord(a, st_main()));
    if (src) HIP_CHECK(hipMemcpyAsync(dst, src, n, k, st_main()));
    else HIP_CHECK(hipMemsetAsync(dst, r, n, st_main()));  // a fill kernel on the device
    HIP_CHECK(hipEventRecord(b, st_main()));
    HIP_CHECK(hipEventSynchronize(b));
    const double t1 = now_ms();
    HIP_CHECK(hipStreamSynchronize(st_main()));
    const double t2 = now_ms();
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    if (r) printf("  events around a %s copy: host waits %.2f ms on the end event, stream done %.2f ms later, events say %.2f ms\n",
                  what, t1 - t0, t2 - t1, ms);
  }
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
}

}  // namespace

int main(int argc, char** argv) {
  korat::os::init();
  const double step_gb = argc > 1 ? atof(argv[1]) : 1.0;
  const double max_gb = argc > 2 ? atof(argv[2]) : 1e9;
  device_init();
  const size_t step = (size_t)(step_gb * 1e9);
  const os::Mem m0 = os::mem();
  printf("%s, host memory %.1f GB; pinning %.2f GB blocks\n", os::name(), m0.total / 1e9, step / 1e9);
  report("before");
  std::vector<void*> blocks;
  double total_ms = 0;
  while (blocks.size() * step_gb < max_gb) {
    const double t = now_ms();
    void* p = pinned_try_alloc(step);
    const double dt = now_ms() - t;
    if (!p) {
      printf("  block %zu refused after %.0f ms\n", blocks.size() + 1, dt);
      break;
    }
    total_ms += dt;
    blocks.push_back(p);
    char what[64];
    snprintf(what, sizeof what, "%.2f GB pinned (%.0f ms):", blocks.size() * step / 1e9, dt);
    report(what);
  }
  const double pinned = blocks.size() * step / 1e9;
  printf("pinned %.2f GB in %.0f ms (%.0f ms/GB)\n", pinned, total_ms, pinned > 0 ? total_ms / pinned : 0);
  if (!blocks.empty()) {
    const size_t n = std::min(step, (size_t)1 << 30);
    void* d = nullptr;
    HIP_CHECK(hipMalloc(&d, n));
    printf("copies of %.2f GB: pinned H2D %.1f GB/s, D2H %.1f GB/s\n", n / 1e9,
           rate(d, blocks[0], n, hipMemcpyHostToDevice), rate(blocks[0], d, n, hipMemcpyDeviceToHost));
    event_check(d, blocks[0], n, hipMemcpyHostToDevice, "pinned H2D");
    event_check(blocks[0], d, n, hipMemcpyDeviceToHost, "pinned D2H");
    event_check(d, nullptr, n, hipMemcpyDefault, "device fill");
    std::vector<uint8_t> pageable(n, 1);
    printf("  pageable H2D %.1f GB/s, D2H %.1f GB/s\n", rate(d, pageable.data(), n, hipMemcpyHostToDevice, 3),
           rate(pageable.data(), d, n, hipMemcpyDeviceToHost, 3));
    (void)hipFree(d);
  }
  const double t = now_ms();
  for (void* p : blocks) pinned_free(p);
  printf("released in %.0f ms\n", now_ms() - t);
  report("after");
  return 0;
}
