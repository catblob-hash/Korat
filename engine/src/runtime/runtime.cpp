#include "runtime/runtime.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>
#include "arch/kernels.h"
#include "core/os.h"
#include "device/gpu.h"
#include "runtime/datapath/pinned.h"

namespace korat {

static Device g_dev;
Device& dev() { return g_dev; }

namespace {
void* g_ballast = nullptr;  // VRAM held back under emulation


void emu_start(const device::Emu& e) {
  const char* mask = getenv("HSA_CU_MASK");
  const int got = kern::active_wgps(g_dev.stream);
  if (got != e.wgps)
    FAIL("KORAT_EMU_GPU: work runs on %d WGPs, not %d (HSA_CU_MASK=%s; it must be set before anything starts HIP)", got,
         e.wgps, mask ? mask : "");
  if (e.vram && e.vram < g_dev.total_mem) {
    const size_t hold = g_dev.total_mem - e.vram;
    if (hipMalloc(&g_ballast, hold) != hipSuccess)
      FAIL("KORAT_EMU_GPU: cannot hold back %.2f GiB of VRAM (other processes use it)", hold / 1073741824.0);
    g_dev.total_mem = e.vram;
  }
  LOGI("emulating %d WGPs on %d shader engines (HSA_CU_MASK=%s): %s, L2 %.0f MiB, MALL %.0f MiB, %.1f GiB VRAM; the L2 / "
       "MALL the kernels see, DRAM bandwidth and the power budget stay this card's",
       e.wgps, e.ses, mask ? mask : "", device::gpu().gfx.c_str(), device::gpu().l2 / 1048576.0, device::mall() / 1048576.0,
       g_dev.total_mem / 1073741824.0);
}
}  // namespace

void device_init(const std::string& want_arch) {
  // emulating a smaller RDNA4 part: the runtime reads its CU mask when HIP starts, so it goes in before the first call
  const device::Emu* emu = device::emu();
  if (emu && !getenv("HSA_CU_MASK")) os::set_env("HSA_CU_MASK", device::emu_cu_mask(*emu).c_str());
  // Linux: no pages of ours registered with the driver behind our back, for Linux moves those about and the queues stop
  // meanwhile (datapath/pinned.h). HIP's host memory (hipHostMalloc; the runtime's own queues, signals and kernel
  // arguments) comes from the driver's pages, and copies from and to ordinary memory go through HIP's own buffers
  // whatever their size (MB; else it registers the memory from 1 MB on). Read when HIP starts, too
  if (!strcmp(os::name(), "linux")) {
    if (!getenv("HSA_USERPTR_FOR_PAGED_MEM")) os::set_env("HSA_USERPTR_FOR_PAGED_MEM", "0");
    if (!getenv("GPU_PINNED_MIN_XFER_SIZE")) os::set_env("GPU_PINNED_MIN_XFER_SIZE", "65536");
  }
  int n = 0;
  HIP_CHECK(hipGetDeviceCount(&n));
  // KORAT_DEVICE: the how-manieth GPU this module has code for (the backend sets it on Windows, where HIP_VISIBLE_DEVICES
  // counts every AMD GPU, the CPU's integrated one too, while the runtime lists only the ones it supports, and for NVIDIA)
  const char* pick = getenv("KORAT_DEVICE");
  int skip = pick && *pick ? atoi(pick) : 0;
  for (int d = 0; d < n; d++) {
    hipDeviceProp_t p;
    HIP_CHECK(hipGetDeviceProperties(&p, d));
    std::string arch = p.gcnArchName;
    if ((want_arch.empty() ? device::built_for(arch) : arch.rfind(want_arch, 0) == 0) && skip-- == 0) {
      g_dev.id = d;
      g_dev.name = p.name;
      g_dev.arch = arch;
      g_dev.total_mem = p.totalGlobalMem;
      os::gpu_bind(p.luid);  // Windows: the adapter whose memory budgets the OS hands out
      os::gpu_bind_pci(strf("%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID).c_str());
      break;
    }
  }
  if (g_dev.id < 0) FAIL("no %s GPU found", want_arch.empty() ? device::built_archs() : want_arch.c_str());
  HIP_CHECK(hipSetDevice(g_dev.id));
  HIP_CHECK(hipStreamCreateWithFlags(&g_dev.stream, hipStreamNonBlocking));
  device::select(g_dev.id);
  g_dev.copy = copy_stream();
  if (emu) emu_start(*emu);
  LOGI("device %d: %s (%s), %.1f GiB, %d WGPs, kernel library %s, launch choices %s", g_dev.id, g_dev.name.c_str(),
       g_dev.arch.c_str(), g_dev.total_mem / 1073741824.0, device::gpu().wgps, device::built_archs(),
       device::tuned_here() ? "measured on this configuration" : "derived (not measured on this GPU)");
  const os::GpuBudget b = os::gpu_budget();
  if (b.known)
    LOGI("%s gives this process %.1f GiB of VRAM (%.1f in use) and %.1f GiB of GPU-reachable system memory (%.1f in use)",
         os::name(), b.local_budget / 1073741824.0, b.local_used / 1073741824.0, b.shared_budget / 1073741824.0,
         b.shared_used / 1073741824.0);
}

// ---- streams for copies ----
namespace {
std::mutex g_cs_mu;
std::vector<hipStream_t> g_cs_free;

// us for a few small launches of the main stream, while `c`'s queue waits for a copy (c = null: alone)
double launches_beside(hipStream_t c, void* to, const void* from, void* small, hipEvent_t ev) {
  if (c) {
    HIP_CHECK(hipMemcpyAsync(to, from, kCopyProbe, hipMemcpyHostToDevice, c));
    HIP_CHECK(hipEventRecord(ev, c));
  }
  const auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < 12; i++) HIP_CHECK(hipMemsetAsync(small, 0, 4096, g_dev.stream));
  HIP_CHECK(hipStreamSynchronize(g_dev.stream));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
  if (c) HIP_CHECK(hipStreamSynchronize(c));
  return us;
}

}  // namespace

static std::shared_mutex g_hip_mem_mu;
static bool several_devices() {
  static const bool yes = [] { int n = 0; return hipGetDeviceCount(&n) == hipSuccess && n > 1; }();
  return yes;
}
hipError_t hip_malloc(void** p, size_t bytes) {
  std::shared_lock<std::shared_mutex> lk(g_hip_mem_mu, std::defer_lock);
  if (several_devices()) lk.lock();
  return hipMalloc(p, bytes);
}
hipError_t hip_host_malloc(void** p, size_t bytes, unsigned flags) {
  std::shared_lock<std::shared_mutex> lk(g_hip_mem_mu, std::defer_lock);
  if (several_devices()) lk.lock();
  return hipHostMalloc(p, bytes, flags);
}
void hip_host_free(void* p, bool wait) {
  std::unique_lock<std::shared_mutex> lk(g_hip_mem_mu, std::defer_lock);
  if (several_devices()) {
    if (wait) (void)hipDeviceSynchronize();
    lk.lock();
  }
  (void)hipHostFree(p);
}

namespace {
void* small_buf() {  // 4 KB for the small launches, and as much for those beside them
  static void* const p = [] { void* q = nullptr; return hip_malloc(&q, 8192) == hipSuccess ? q : nullptr; }();
  return p;
}
double g_alone = 1e30;  // us for those launches with nothing beside them
double held_up_us() { return 2 * g_alone + 30; }  // 62 alone; 95-140 beside a copy on another pipe; 380 and more on the same one

// the first of `first`, the streams given back and new ones that does not hold the main stream up
hipStream_t pick_copy_stream(hipStream_t first, void* to, const void* from) {
  void* const small = small_buf();
  static hipEvent_t ev = nullptr;
  std::vector<hipStream_t> cand;
  if (first) cand.push_back(first);
  cand.insert(cand.end(), g_cs_free.rbegin(), g_cs_free.rend());
  g_cs_free.clear();
  auto have = [&](size_t i) {
    if (i == cand.size()) HIP_CHECK(hipStreamCreateWithFlags(&cand.emplace_back(), hipStreamNonBlocking));
    return cand[i];
  };
  void *own_to = nullptr, *own_from = nullptr;
  if (!to && (hip_malloc(&own_to, kCopyProbe) != hipSuccess || !(own_from = pinned_try_alloc(kCopyProbe)))) (void)hipGetLastError();
  if (!to) to = own_to, from = own_from;
  size_t take = 0;
  if (small && to && from) {
    if (!ev) HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    HIP_CHECK(hipStreamSynchronize(g_dev.stream));
    if (first) HIP_CHECK(hipStreamSynchronize(first));
    for (int i = g_alone < 1e30 ? 3 : 0; i < 4; i++) g_alone = std::min(g_alone, launches_beside(nullptr, to, from, small, ev));
    const double fine = held_up_us();
    double best = 1e30;
    std::string seen;
    for (size_t i = 0; i < 8 && best > fine; i++) {
      double t = launches_beside(have(i), to, from, small, ev);
      for (int k = 0; k < 2 && t > fine; k++) t = std::min(t, launches_beside(cand[i], to, from, small, ev));
      seen += strf(" %.0f", t);
      if (t < best) take = i, best = t;
    }
    static const bool say = [] { const char* e = getenv("KORAT_WS_STATS"); return e && atoi(e) != 0; }();
    if (say) LOGI("copy stream%s: 12 launches take %.0f us alone, beside a copy%s us", first ? " looked at again" : "", g_alone, seen.c_str());
  }
  have(0);  // no room to time one: any
  if (own_from) pinned_free(own_from);
  if (own_to) (void)hipFree(own_to);
  for (size_t i = cand.size(); i-- > 0;)
    if (i != take) g_cs_free.push_back(cand[i]);
  return cand[take];
}
}  // namespace

hipStream_t copy_stream() {
  std::lock_guard<std::mutex> lk(g_cs_mu);
  return pick_copy_stream(nullptr, nullptr, nullptr);
}

hipStream_t copy_stream_check(hipStream_t s, void* to, const void* from, size_t bytes) {
  std::lock_guard<std::mutex> lk(g_cs_mu);
  return bytes < kCopyProbe ? pick_copy_stream(s, nullptr, nullptr) : pick_copy_stream(s, to, from);
}

bool copy_stream_pair(hipStream_t& copies, hipStream_t& launches) {
  std::lock_guard<std::mutex> lk(g_cs_mu);
  const hipStream_t c0 = copies, l0 = launches;
  if (launches) HIP_CHECK(hipStreamSynchronize(launches));
  copies = pick_copy_stream(copies, nullptr, nullptr);
  std::vector<hipStream_t> cand;
  if (launches) cand.push_back(launches);
  cand.insert(cand.end(), g_cs_free.rbegin(), g_cs_free.rend());
  g_cs_free.clear();
  void* const small = small_buf();
  void *to = nullptr, *from = nullptr;
  static hipEvent_t there = nullptr;
  if (hip_malloc(&to, kCopyProbe) != hipSuccess || !(from = pinned_try_alloc(kCopyProbe))) (void)hipGetLastError();
  size_t take = 0;
  auto have = [&](size_t i) {
    if (i == cand.size()) HIP_CHECK(hipStreamCreateWithFlags(&cand.emplace_back(), hipStreamNonBlocking));
    return cand[i];
  };
  if (small && to && from && g_alone < 1e30) {
    if (!there) HIP_CHECK(hipEventCreateWithFlags(&there, hipEventDisableTiming));
    uint8_t* const two = (uint8_t*)small + 4096;
    // us for a few small launches of `s` while `n` copies run and, if that is not `s`, the candidate `c` waits for them
    auto beside = [&](hipStream_t c, hipStream_t s, int n) {
      for (int i = 0; i < n; i++) HIP_CHECK(hipMemcpyAsync(to, from, kCopyProbe, hipMemcpyHostToDevice, copies));
      HIP_CHECK(hipEventRecord(there, copies));
      if (s != c) {
        HIP_CHECK(hipStreamWaitEvent(c, there, 0));
        HIP_CHECK(hipMemsetAsync(two, 0, 4096, c));
      }
      const auto t = std::chrono::steady_clock::now();
      for (int i = 0; i < 12; i++) HIP_CHECK(hipMemsetAsync(small, 0, 4096, s));
      HIP_CHECK(hipStreamSynchronize(s));
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
      HIP_CHECK(hipStreamSynchronize(copies));
      HIP_CHECK(hipStreamSynchronize(c));
      return us;
    };
    const double fine = held_up_us();
    constexpr int kLong = 10;  // copies of 3 ms in all: a queue that waits for them is told from one that only shares a pipe with it (1.0 - 1.7 ms)
    constexpr double kStands = 2200;
    double best = 1e30;
    std::string seen;
    for (size_t i = 0; i < 8 && best > 0; i++) {
      const hipStream_t c = have(i);
      double own = beside(c, c, 1);
      for (int k = 0; k < 2 && own > fine; k++) own = std::min(own, beside(c, c, 1));
      const double main = beside(c, g_dev.stream, kLong);
      seen += strf(" %.0f/%.0f", own, main);
      const double t = (own <= fine ? 0 : 2 * own) + (main < kStands ? 0 : main);  // (beside the copies' queue is worse than beside the main stream's)
      if (t < best) take = i, best = t;
    }
    static const bool say = [] { const char* e = getenv("KORAT_WS_STATS"); return e && atoi(e) != 0; }();
    if (say) LOGI("stream of launches beside the copies: its own / the main stream's 12 take%s us (%.0f alone): %zu", seen.c_str(), g_alone, take);
  }
  launches = have(take);
  for (size_t i = cand.size(); i-- > 0;)
    if (i != take) g_cs_free.push_back(cand[i]);
  if (from) pinned_free(from);
  if (to) (void)hipFree(to);
  return copies != c0 || launches != l0;
}

HoldWatch::~HoldWatch() {
  for (hipEvent_t e : ev_)
    if (e) (void)hipEventDestroy(e);
}

void HoldWatch::mark() {
  void* const small = small_buf();
  if (on_ || !small || g_alone >= 1e30) return;
  const hipStream_t s = st_main();
  for (hipEvent_t& e : ev_)
    if (!e) HIP_CHECK(hipEventCreate(&e));
  HIP_CHECK(hipEventRecord(ev_[0], s));
  for (int i = 0; i < 12; i++) HIP_CHECK(hipMemsetAsync(small, 0, 4096, s));
  HIP_CHECK(hipEventRecord(ev_[1], s));
  on_ = true;
}

bool HoldWatch::held_up() {
  if (!on_ || hipEventQuery(ev_[1]) != hipSuccess) return false;
  on_ = false;
  float ms = 0;
  if (hipEventElapsedTime(&ms, ev_[0], ev_[1]) != hipSuccess) return false;
  static const bool say = [] { const char* e = getenv("KORAT_WS_STATS"); return e && atoi(e) != 0; }();
  if (say) LOGI("copy stream watched: %.0f us", ms * 1e3);
  return ms * 1e3 > 5 * g_alone;  // (beside decoders and copies 80 - 215 us; on the copies' queue 380 and more)
}

static std::mutex g_side_mu;
static hipStream_t g_side = nullptr;
bool side_pair(hipStream_t& copies, hipStream_t& launches) {
  std::lock_guard<std::mutex> lk(g_side_mu);
  const bool other = copy_stream_pair(copies, g_side);
  launches = g_side;
  return other;
}
void copy_stream_give(hipStream_t s) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(g_cs_mu);
  g_cs_free.push_back(s);
}

// ---- VRAM given back ----
// The driver wipes what hipFree gives back (about 80 GB/s: 5 ms for 386 MiB) and counts each buffer free only once it is
// wiped. A plan made right after an unload counts what is on its way back; an allocation waits for as much of it as it
// needs (before that the driver would move other buffers to system memory, or fail).
namespace {
using Clock = std::chrono::steady_clock;
std::mutex g_back_mu;
size_t g_back = 0;          // the free count once all that was freed is back; 0: nothing is on its way
Clock::time_point g_back_by;  // by then it is (else another program took some)
std::atomic<int> g_room{0};  // RoomScopes
constexpr size_t kFloor = 64ull << 20;  // left to the driver (page tables, firmware)

// free now, every program counted
size_t hip_free_mem() {
  size_t f = 0, t = 0, all = 0;
  if (hipMemGetInfo(&f, &t) != hipSuccess) return 0;
  return os::gpu_vram_free(all) ? std::min(f, all) : f;
}

struct FreeMem {
  size_t now, soon;
};
FreeMem free_mem() {
  const size_t f = hip_free_mem();
  std::lock_guard<std::mutex> lk(g_back_mu);
  if (g_back && (f + (4ull << 20) >= g_back || Clock::now() >= g_back_by)) g_back = 0;
  return {f, std::max(f, g_back)};
}

void vram_free(void* p, size_t bytes) {
  {
    std::lock_guard<std::mutex> lk(g_back_mu);
    if (const auto now = Clock::now(); !g_back || now >= g_back_by) {
      g_back = hip_free_mem();
      g_back_by = now + std::chrono::milliseconds(10);
    }
    g_back += bytes;
    g_back_by += std::chrono::microseconds(bytes / 40000);  // 40 GB/s
  }
  (void)hipFree(p);
}

hipError_t vram_alloc(void** p, size_t bytes) {
  const hipError_t e = hip_malloc(p, bytes);
  if (e != hipSuccess) {
    (void)hipGetLastError();
    return e;
  }
  std::lock_guard<std::mutex> lk(g_back_mu);
  g_back -= std::min(g_back, bytes);
  return e;
}

// waits until `bytes` are free, as long as what is on its way back can make up for them
bool fits(size_t bytes) {
  if (size_t f = 0; bytes < (4ull << 20) || !os::gpu_vram_free(f)) return true;
  for (;;) {
    const FreeMem m = free_mem();
    if (m.now >= bytes + kFloor) return true;
    if (m.soon < bytes + kFloor) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// waits for all that is on its way back
void settle() {
  for (FreeMem m = free_mem(); m.soon > m.now; m = free_mem()) std::this_thread::sleep_for(std::chrono::microseconds(200));
}
}  // namespace

// ---- caching allocator for scratch buffers ----
// Everything runs on one compute stream, so a block freed on the host can be handed to a later
// allocation immediately: the GPU executes the previous user's kernels before the new user's.
// (hipMallocAsync pools proved unreliable on this ROCm/gfx1201 combination.)
namespace {
std::mutex g_alloc_mu;
std::map<size_t, std::vector<void*>> g_free;  // size class -> blocks
size_t g_cached = 0;
size_t g_inuse = 0, g_peak = 0;  // scratch bytes handed out (high-water mark since the last reset)
std::chrono::steady_clock::time_point g_over_until;  // giving the pool back did not help: keep it until then

size_t size_class(size_t n) {
  if (n <= 4096) return 4096;
  // 4 classes per power of two (<= 25% waste); 16 from 1 GiB on (blocks of an arena)
  int lg = 63 - __builtin_clzll(n - 1);
  size_t base = 1ull << lg, step = base / (lg >= 30 ? 16 : 4);
  return (n + step - 1) / step * step;
}

void release_cached_locked() {
  if (!g_cached) return;
  (void)hipStreamSynchronize(st_main());
  for (auto& kv : g_free)
    for (void* p : kv.second) vram_free(p, kv.first);
  g_free.clear();
  g_cached = 0;
}
}  // namespace

// Free VRAM for planning. Windows hands every process a budget of the GPU's memory that moves with what other programs
// use (the desktop, a browser, a game): past it the OS does not fail allocations but quietly moves them to system
// memory, where the kernels read them over PCIe. So there the room is what is left of the budget, never more than the
// runtime's own count. Linux: the same past what graphics programs leave (os::gpu_vram_free).
size_t device_free_mem() { return free_mem().soon + g_cached; }

void device_trim() {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  release_cached_locked();
}

void sync() { HIP_CHECK(hipStreamSynchronize(st_main())); }

RoomScope::RoomScope() { g_room++; }
RoomScope::~RoomScope() { g_room--; }

bool is_oom(const std::exception& e) { return strstr(e.what(), "out of GPU memory") != nullptr; }

size_t scratch_cached() {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  return g_cached;
}

size_t scratch_peak_reset() {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  const size_t p = g_peak;
  g_peak = g_inuse;
  return p;
}
size_t scratch_size_class(size_t bytes) { return size_class(bytes); }
size_t scratch_in_use() {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  return g_inuse;
}

// KORAT_POISON=1 (debugging): every scratch allocation starts as NaN (0xFF bytes), so reads of memory nothing wrote
// show up in the results instead of depending on what the block held before
// (KORAT_POISON=2: 0x3F bytes, finite values ~0.75 that max() / amax reductions do not ignore)
static const int g_poison = [] { const char* e = getenv("KORAT_POISON"); return e && *e ? (*e == '2' ? 0x3F : 0xFF) : -1; }();

static thread_local ScratchDry* t_dry = nullptr;
ScratchDry::ScratchDry() : up_(t_dry) { t_dry = this; }
ScratchDry::~ScratchDry() { t_dry = up_; }
bool scratch_dry() { return t_dry != nullptr; }

size_t SpanHeap::take(size_t bytes) {
  const size_t n = round(bytes);
  for (auto it = holes_.begin(); it != holes_.end(); ++it)
    if (it->second >= n) {
      const size_t off = it->first, rest = it->second - n;
      holes_.erase(it);
      if (rest) holes_[off + n] = rest;
      return off;
    }
  size_t off = end_;
  if (!holes_.empty())  // a hole at the end grows
    if (auto last = std::prev(holes_.end()); last->first + last->second == end_) { off = last->first; holes_.erase(last); }
  end_ = off + n;
  top_ = std::max(top_, end_);
  return off;
}
void SpanHeap::give(size_t off, size_t bytes) {
  size_t n = round(bytes);
  auto next = holes_.lower_bound(off);
  if (next != holes_.end() && off + n == next->first) { n += next->second; next = holes_.erase(next); }
  if (next != holes_.begin())
    if (auto prev = std::prev(next); prev->first + prev->second == off) { off = prev->first; n += prev->second; holes_.erase(prev); }
  holes_[off] = n;
}

struct ScratchArena::Block {
  DBuf mem;
  size_t bytes;
  SpanHeap heap;
  std::mutex mu;
};
static thread_local ScratchArena* t_arena = nullptr;
ScratchArena::ScratchArena(size_t bytes) : up_(t_arena) {
  block_ = std::make_shared<Block>();
  t_arena = nullptr;  // (the block itself comes from the pool)
  try {
    block_->mem = DBuf(bytes);
  } catch (...) {
    t_arena = up_;
    throw;
  }
  block_->bytes = block_->mem ? scratch_size_class(bytes) : 0;
  t_arena = this;
}
ScratchArena::~ScratchArena() { t_arena = up_; }

DBuf::DBuf(size_t bytes, bool scratch) : n_(bytes), scratch_(scratch) {
  if (bytes == 0) return;
  if (scratch && t_dry) {
    dry_ = true;
    p_ = (void*)(uintptr_t)(t_dry->heap_.take(bytes) + 4096);
    return;
  }
  if (scratch && t_arena) {
    ScratchArena::Block& b = *t_arena->block_;
    std::lock_guard<std::mutex> lk(b.mu);
    const size_t off = b.heap.take(bytes);
    if (off + SpanHeap::round(bytes) <= b.bytes) {
      p_ = b.mem.as<uint8_t>() + off;
      in_ = t_arena->block_;
      if (g_poison >= 0) HIP_CHECK(hipMemsetAsync(p_, g_poison, bytes, st_main()));
      return;
    }
    b.heap.give(off, bytes);
  }
  if (scratch) {
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    const size_t cls = size_class(bytes);
    auto it = g_free.find(cls);
    if (it != g_free.end() && !it->second.empty()) {
      p_ = it->second.back();
      it->second.pop_back();
      g_cached -= cls;
      g_inuse += cls;
      g_peak = std::max(g_peak, g_inuse);
      if (g_poison >= 0) HIP_CHECK(hipMemsetAsync(p_, g_poison, cls, st_main()));
      return;
    }
    // the card is fuller than the plan (another program): the pool is given back first; when even that is not enough the
    // driver has to evict, and the pool is kept for a second instead of being emptied at every allocation
    const bool over = g_room == 0 && std::chrono::steady_clock::now() < g_over_until;
    hipError_t e = over || fits(cls) ? vram_alloc(&p_, cls) : hipErrorOutOfMemory;
    if (e != hipSuccess) {
      release_cached_locked();
      settle();
      const bool fit = fits(cls);
      if (!fit) g_over_until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      if (fit || g_room == 0) e = vram_alloc(&p_, cls);
    }
    if (e != hipSuccess) {
      p_ = nullptr;
      FAIL("out of GPU memory allocating %.1f MiB (free %.1f MiB)", bytes / 1048576.0, device_free_mem() / 1048576.0);
    }
    g_inuse += cls;
    g_peak = std::max(g_peak, g_inuse);
    if (g_poison >= 0) HIP_CHECK(hipMemsetAsync(p_, g_poison, cls, st_main()));
    return;
  }
  hipError_t e = fits(bytes) ? vram_alloc(&p_, bytes) : hipErrorOutOfMemory;
  if (e != hipSuccess) {
    device_trim();
    settle();
    e = vram_alloc(&p_, bytes);
    if (e != hipSuccess) {
      p_ = nullptr;
      FAIL("out of GPU memory allocating %.1f MiB (free %.1f MiB)", bytes / 1048576.0, device_free_mem() / 1048576.0);
    }
  }
}

DBuf::~DBuf() { reset(); }

DBuf& DBuf::operator=(DBuf&& o) noexcept {
  if (this != &o) {
    reset();
    p_ = o.p_; n_ = o.n_; scratch_ = o.scratch_; dry_ = o.dry_; in_ = std::move(o.in_);
    o.p_ = nullptr; o.n_ = 0;
  }
  return *this;
}

void DBuf::reset() {
  if (p_) {
    if (dry_) {
      if (t_dry) t_dry->heap_.give((uintptr_t)p_ - 4096, n_);
    } else if (in_) {
      std::lock_guard<std::mutex> lk(in_->mu);
      in_->heap.give((uint8_t*)p_ - in_->mem.as<uint8_t>(), n_);
    } else if (scratch_) {
      std::lock_guard<std::mutex> lk(g_alloc_mu);
      const size_t cls = size_class(n_);
      g_free[cls].push_back(p_);
      g_cached += cls;
      g_inuse -= cls;
    } else {
      (void)hipStreamSynchronize(st_main());
      vram_free(p_, n_);
    }
  }
  p_ = nullptr;
  n_ = 0;
  dry_ = false;
  in_.reset();
}

void DBuf::zero() {
  if (p_ && !dry_) HIP_CHECK(hipMemsetAsync(p_, 0, n_, st_main()));
}

}  // namespace korat
