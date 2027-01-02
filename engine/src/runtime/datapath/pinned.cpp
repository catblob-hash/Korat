#include "runtime/datapath/pinned.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <map>
#include <thread>
#include "core/os.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/io.h"
#include "runtime/runtime.h"

namespace korat {

// ---- pinned host memory ----
namespace {
std::mutex g_pin_mu;
struct PinInfo {
  size_t bytes;
  bool mapped;          // mmap + hipHostRegister (else hipHostMalloc)
  bool driver = false;  // the driver's own pages
};
std::map<void*, PinInfo> g_pins;
std::atomic<int> g_ndriver{0};  // blocks of the driver's pages in g_pins

#ifdef _WIN32
// Windows: committed private pages registered with HIP (the driver locks them and maps them for the GPU; there are no
// transparent huge pages to steer). The pages count against the commit limit and, once registered, against the
// process's budget of GPU-reachable system memory (HostMem keeps both). KORAT_PIN=malloc: hipHostMalloc instead.
const bool g_pin_malloc = [] { const char* e = getenv("KORAT_PIN"); return e && strcmp(e, "malloc") == 0; }();
constexpr size_t kPinAlign = (size_t)64 << 10;  // the allocation granularity
void* map_pages(size_t n) {
  if (g_pin_malloc) return nullptr;
  return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
void unmap_pages(void* p, size_t) { VirtualFree(p, 0, MEM_RELEASE); }
void advise_huge(void*, size_t) {}
#else
constexpr size_t kPinAlign = (size_t)2 << 20;  // whole 2 MiB transparent huge pages
void* map_pages(size_t n) {
  void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? nullptr : p;
}
void unmap_pages(void* p, size_t n) { munmap(p, n); }

size_t huge_free() {  // free memory in blocks of 2 MB and up (/proc/buddyinfo orders 9, 10): huge pages without compaction
  FILE* f = fopen("/proc/buddyinfo", "r");
  if (!f) return 0;
  char line[512];
  size_t b = 0;
  while (fgets(line, sizeof line, f)) {
    const char* p = strstr(line, "zone");
    if (!p) continue;
    p += 4;
    while (*p == ' ') p++;
    while (*p && *p != ' ') p++;  // the zone's name
    char* e;
    for (int order = 0; order <= 10; order++, p = e) {
      const uint64_t n = strtoull(p, &e, 10);
      if (e == p) break;
      if (order >= 9) b += (size_t)n << (12 + order);
    }
  }
  fclose(f);
  return b;
}

// huge pages only while free 2 MB blocks cover it: registering faults the pages in, and huge pages the free lists do
// not have are made by compacting memory, synchronously (box, 0.87 GB with the page cache full: 0.7-1.2 s against
// 0.16 s with 4 KB pages and 0.075 s with free huge pages; copies run at the same rate from either)
void advise_huge(void* p, size_t n) {
  if (huge_free() >= n + ((size_t)1 << 30)) madvise(p, n, MADV_HUGEPAGE);
}

// n bytes (whole huge pages) that lie in huge pages from end to end, or nothing
void* map_huge(size_t n) {
  constexpr size_t H = (size_t)2 << 20;
  uint8_t* const m = (uint8_t*)map_pages(n + H);
  if (!m) return nullptr;
  uint8_t* const p = (uint8_t*)(((uintptr_t)m + H - 1) & ~(uintptr_t)(H - 1));
  if (p > m) unmap_pages(m, (size_t)(p - m));
  if (const size_t rest = (size_t)(m + H - p)) unmap_pages(p + n, rest);
  // (a child would share them with us: and the flag keeps the kernel from joining the mapping with others, so that smaps tells of it alone)
  bool ok = madvise(p, n, MADV_DONTFORK) == 0 && madvise(p, n, MADV_HUGEPAGE) == 0;
  if (ok) {
    for (size_t i = 0; i < n; i += 4096) ((volatile uint8_t*)p)[i] = 0;
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
    // (whatever came in small pages, for want of free blocks: gathered now; an older kernel does not know how)
    if (os::huge_bytes(p) < n) (void)madvise(p, n, MADV_COLLAPSE);
    ok = os::huge_bytes(p) >= n;
  }
  if (ok) return p;
  unmap_pages(p, n);
  return nullptr;
}
#endif

// ---- the driver's own pages (Linux) ----
// hipHostMalloc hands them out under HSA_USERPTR_FOR_PAGED_MEM=0 (device_init sets it unless the user has set it).
// The driver gives about half the RAM to all programs together, and VRAM it evicts goes to the same pool: that much is
// left to them. Big blocks (weight images) leave another 256 MB, so that the small buffers every copy goes through never
// end up as registered pages. KORAT_PIN_DRIVER_GB: at most so much of them (tests; 0: none).
constexpr size_t kBigBlock = (size_t)192 << 20;
std::mutex g_drv_mu;
std::condition_variable g_drv_cv;  // bytes came back
size_t g_drv_bytes = 0;            // held, being made and on their way back
size_t g_drv_coming = 0;           // being made: not in the driver's count yet
size_t g_drv_going = 0;            // on their way back

void driver_free(void* p, size_t n, bool counted) {
  hip_host_free(p, counted);
  std::lock_guard<std::mutex> lk(g_drv_mu);
  g_drv_bytes -= n;
  if (counted) g_drv_going -= n;
  g_drv_cv.notify_all();
}
// hipHostFree waits for all the GPU has been given (a step of a model is several 100 ms): on threads of its own unless
// the GPU stands idle, for the callers are the main thread and the governor of the host memory, which is in a hurry
void driver_free(void* p, size_t n) {
  if (hipStreamQuery(st_main()) == hipSuccess && hipStreamQuery(dev().copy) == hipSuccess) return driver_free(p, n, false);
  static datapath::IoPool* const pool = new datapath::IoPool(8);  // (never destroyed; what is still queued at the end:)
  static struct Rest {
    ~Rest() {
      std::unique_lock<std::mutex> lk(g_drv_mu);
      g_drv_cv.wait(lk, [] { return !g_drv_going; });
    }
  } rest;
  {
    std::lock_guard<std::mutex> lk(g_drv_mu);
    g_drv_going += n;
  }
  pool->submit([p, n] {
    (void)hipSetDevice(dev().id);
    driver_free(p, n, true);
  });
}

bool driver_on() {
  static const bool on = [] { const char* e = getenv("HSA_USERPTR_FOR_PAGED_MEM"); return !strcmp(os::name(), "linux") && e && !strcmp(e, "0"); }();
  return on;
}

// room for n bytes more (lock held); waits when what is on its way back will make it
bool driver_room(size_t n, std::unique_lock<std::mutex>& lk) {
  static const size_t cap = [] { const char* e = getenv("KORAT_PIN_DRIVER_GB"); return e ? (size_t)(atof(e) * 1e9) : (size_t)1 << 60; }();
  static bool said = false;
  for (;;) {
    size_t limit = 0, used = 0;
    if (!os::gpu_driver_pages(limit, used)) return false;
    const size_t need = n + std::max((size_t)1 << 30, limit / 16) + (n >= kBigBlock ? (size_t)256 << 20 : 0);
    auto fits = [&](size_t back) { return used + g_drv_coming + need <= limit + back && g_drv_bytes + n <= cap + back; };
    if (fits(0)) return true;
    if (!fits(g_drv_going)) {
      if (!said)
        LOGI("host memory: no more of the driver's pages for %.2f GB (%.1f of its %.1f GB are taken, %.1f by this process)", n / 1e9,
             used / 1e9, limit / 1e9, g_drv_bytes / 1e9);
      said = true;
      return false;
    }
    g_drv_cv.wait(lk);
  }
}

void* driver_alloc(size_t n) {
  if (!driver_on()) return nullptr;
  {
    std::unique_lock<std::mutex> lk(g_drv_mu);
    if (!driver_room(n, lk)) return nullptr;
    g_drv_bytes += n;
    g_drv_coming += n;
  }
  void* p = nullptr;
  const bool ok = hip_host_malloc(&p, n) == hipSuccess && p;
  if (!ok) (void)hipGetLastError();
  std::lock_guard<std::mutex> lk(g_drv_mu);
  g_drv_coming -= n;
  if (ok) return p;
  g_drv_bytes -= n;
  return nullptr;
}
}  // namespace

bool pinned_unmoved(size_t bytes) {
  if (!driver_on()) return true;
  std::unique_lock<std::mutex> lk(g_drv_mu);
  return driver_room(align_up(bytes, kPinAlign), lk);
}

size_t pinned_unmoved_left() {
  size_t limit = 0, used = 0;
  if (!driver_on()) return SIZE_MAX / 4;
  if (!os::gpu_driver_pages(limit, used)) return 0;
  std::lock_guard<std::mutex> lk(g_drv_mu);
  const size_t taken = used + g_drv_coming + std::max((size_t)1 << 30, limit / 16) + ((size_t)256 << 20) - std::min(used, g_drv_going);
  return limit > taken ? limit - taken : 0;
}

size_t pinned_going() {
  std::lock_guard<std::mutex> lk(g_drv_mu);
  return g_drv_going;
}

bool pinned_direct_io(const void* p) {
  if (!g_ndriver.load(std::memory_order_acquire)) return true;
  std::lock_guard<std::mutex> lk(g_pin_mu);
  auto it = g_pins.upper_bound(const_cast<void*>(p));
  if (it == g_pins.begin()) return true;
  --it;
  return !it->second.driver || (const uint8_t*)p >= (const uint8_t*)it->first + it->second.bytes;
}

void* pinned_try_alloc(size_t bytes) {
  if (!bytes) return nullptr;
  const size_t n = align_up(bytes, kPinAlign);
  if (void* p = driver_alloc(n)) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    g_pins[p] = {n, false, true};
    g_ndriver++;
    return p;
  }
  if (void* p = map_pages(n)) {
    advise_huge(p, n);
    if (hipHostRegister(p, n, hipHostRegisterDefault) == hipSuccess) {
      std::lock_guard<std::mutex> lk(g_pin_mu);
      g_pins[p] = {n, true};
      return p;
    }
    (void)hipGetLastError();
    unmap_pages(p, n);
  }
  void* h = nullptr;
  if (hip_host_malloc(&h, bytes) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  if (driver_on()) {  // the driver's pages after all, out of its reserve
    std::lock_guard<std::mutex> lk(g_drv_mu);
    g_drv_bytes += bytes;
  }
  std::lock_guard<std::mutex> lk(g_pin_mu);
  g_pins[h] = {bytes, false, driver_on()};
  g_ndriver += driver_on();
  return h;
}

void* pinned_huge_alloc(size_t bytes) {
#ifdef _WIN32
  return pinned_try_alloc(bytes);  // (registered pages, which stay)
#else
  static const bool off = [] { const char* e = getenv("KORAT_HUGE_STAGING"); return e && !strcmp(e, "0"); }();  // tests: as if there were none
  if (!bytes || off) return nullptr;
  const size_t n = align_up(bytes, kPinAlign);
  void* const p = map_huge(n);
  if (!p) return nullptr;
  if (hipHostRegister(p, n, hipHostRegisterDefault) != hipSuccess) {
    (void)hipGetLastError();
    unmap_pages(p, n);
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_pin_mu);
  g_pins[p] = {n, true};
  return p;
#endif
}

void* pinned_alloc(size_t bytes) {
  if (!bytes) return nullptr;
  void* p = pinned_try_alloc(bytes);
  if (!p) FAIL("cannot page-lock %.2f GB more host memory", bytes / 1e9);
  return p;
}

void pinned_free(void* p) {
  if (!p) return;
  PinInfo pi;
  {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    auto it = g_pins.find(p);
    if (it == g_pins.end()) {
      LOGW("pinned_free: unknown pointer %p", p);
      return;
    }
    pi = it->second;
    g_pins.erase(it);
    if (pi.driver) g_ndriver--;
  }
  if (pi.driver) {
    driver_free(p, pi.bytes);
  } else if (pi.mapped) {
    (void)hipHostUnregister(p);
    unmap_pages(p, pi.bytes);
  } else {
    hip_host_free(p);
  }
}

// ---- staging buffers ----
namespace {
int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr double kStageIdleS = 30;
}  // namespace

PinnedStage::~PinnedStage() {
  if (reg_) datapath::HostMem::get().remove(this);
  if (pend_) (void)hipEventSynchronize(ev_);
  if (ev_) (void)hipEventDestroy(ev_);
}

uint8_t* PinnedStage::reserve(size_t bytes) {
  if (!reg_) {
    reg_ = true;
    datapath::HostMem::get().add(this);
  }
  std::lock_guard<std::mutex> g(mu_);
  busy_ = true;
  last_ns_ = mono_ns();
  if (bytes > b_.size()) {
    if (pend_) HIP_CHECK(hipEventSynchronize(ev_));  // copies may still use the old buffer
    pend_ = false;
    b_ = PinnedBuf(std::max(align_up(bytes * 5 / 4, 1 << 20), (size_t)8 << 20));
  }
  return get();
}

void PinnedStage::done(hipStream_t st) {
  std::lock_guard<std::mutex> g(mu_);
  busy_ = false;
  last_ns_ = mono_ns();
  pend_ = st != nullptr;
  if (!st) return;
  if (!ev_) HIP_CHECK(hipEventCreateWithFlags(&ev_, hipEventDisableTiming));
  HIP_CHECK(hipEventRecord(ev_, st));
}

bool PinnedStage::idle() const {
  return b_ && !busy_ && (mono_ns() - last_ns_) / 1e9 >= kStageIdleS;
}

size_t PinnedStage::host_bytes() const {
  std::lock_guard<std::mutex> g(mu_);
  return b_.size();
}

// an idle staging buffer saves nothing until its next use pins it again; one in use is not to be taken
double PinnedStage::host_victim_value() {
  std::lock_guard<std::mutex> g(mu_);
  return idle() ? 0 : 1e300;
}

size_t PinnedStage::host_shrink(size_t) {
  std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
  if (!g || !idle()) return 0;
  if (pend_ && hipEventQuery(ev_) != hipSuccess) return 0;
  pend_ = false;
  const size_t n = b_.size();
  b_ = PinnedBuf();
  return n;
}

}  // namespace korat
