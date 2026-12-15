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
#include <map>
#include <thread>
#include "runtime/datapath/hostmem.h"
#include "runtime/runtime.h"

namespace korat {

// ---- pinned host memory ----
namespace {
std::mutex g_pin_mu;
struct PinInfo {
  size_t bytes;
  bool mapped;  // mmap + hipHostRegister (else hipHostMalloc)
};
std::map<void*, PinInfo> g_pins;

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
#endif
}  // namespace

void* pinned_try_alloc(size_t bytes) {
  if (!bytes) return nullptr;
  const size_t n = align_up(bytes, kPinAlign);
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
  if (hipHostMalloc(&h, bytes, hipHostMallocDefault) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_pin_mu);
  g_pins[h] = {bytes, false};
  return h;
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
  }
  if (pi.mapped) {
    (void)hipHostUnregister(p);
    unmap_pages(p, pi.bytes);
  } else {
    (void)hipHostFree(p);
  }
}

PinnedPrealloc::~PinnedPrealloc() {
  if (th_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    th_.join();
  }
  for (void* p : bufs_) pinned_free(p);
}

void PinnedPrealloc::start(size_t bytes, int count) {
  if (th_.joinable() || count <= 0) FAIL("PinnedPrealloc: bad start");
  bufs_.assign(count, nullptr);
  th_ = std::thread([this, bytes, count] {
    (void)hipSetDevice(dev().id);
    for (int i = 0; i < count; i++) {
      void* p = nullptr;
      std::string err;
      // pinned memory cannot be reclaimed: only what is above the host-memory governor's high watermark (the rest of
      // the blocks are read from the model file; the governor brings them into RAM when it frees up)
      datapath::HostMem& hm = datapath::HostMem::get();
      static const bool none = getenv("KORAT_TEST_NO_PIN") && atoi(getenv("KORAT_TEST_NO_PIN"));  // tests: all from the file
      if (none || hm.mem_available() < bytes + hm.high()) {
        err = strf("RAM for %d of %d streamed blocks (%.2f GB each, %.1f GB available)", i, count, bytes / 1e9,
                   hm.mem_available() / 1e9);
      } else {
        try {
          p = pinned_alloc(bytes);
        } catch (std::exception& e) {
          err = e.what();
        }
      }
      std::lock_guard<std::mutex> lk(mu_);
      bufs_[i] = p;
      err_ = err;
      ready_ = i + 1;
      cv_.notify_all();
      if (stop_ || !err.empty()) return;
    }
  });
}

void* PinnedPrealloc::try_take(int i) {
  std::unique_lock<std::mutex> lk(mu_);
  if (i < 0 || i >= (int)bufs_.size()) FAIL("PinnedPrealloc: bad index %d", i);
  cv_.wait(lk, [&] { return ready_ > i || !err_.empty(); });
  void* p = bufs_[i];
  bufs_[i] = nullptr;
  if (!p && !said_) {
    said_ = true;
    LOGW("%s: the rest is read from the model file", err_.c_str());
  }
  return p;
}

void* PinnedPrealloc::take(int i) {
  std::unique_lock<std::mutex> lk(mu_);
  if (i < 0 || i >= (int)bufs_.size()) FAIL("PinnedPrealloc: bad index %d", i);
  cv_.wait(lk, [&] { return ready_ > i || !err_.empty(); });
  if (!bufs_[i]) FAIL("pinned host allocation failed: %s", err_.c_str());
  void* p = bufs_[i];
  bufs_[i] = nullptr;
  return p;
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
