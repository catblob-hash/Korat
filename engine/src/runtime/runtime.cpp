#include "runtime/runtime.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>
#include "arch/kernels.h"
#include "core/os.h"
#include "device/gpu.h"

namespace korat {

static Device g_dev;
Device& dev() { return g_dev; }

namespace {
void* g_ballast = nullptr;  // VRAM held back under emulation

// KORAT_EMU_GPU (device/gpu.h): check that the CU mask took effect, hold back the VRAM the emulated part lacks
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
  int n = 0;
  HIP_CHECK(hipGetDeviceCount(&n));
  // KORAT_DEVICE: the how-manieth GPU this module has code for (the backend sets it on Windows, where HIP_VISIBLE_DEVICES
  // counts every AMD GPU, the CPU's integrated one too, while the runtime lists only the ones it supports)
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
      break;
    }
  }
  if (g_dev.id < 0) FAIL("no %s GPU found", want_arch.empty() ? device::built_archs() : want_arch.c_str());
  HIP_CHECK(hipSetDevice(g_dev.id));
  HIP_CHECK(hipStreamCreateWithFlags(&g_dev.stream, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&g_dev.copy, hipStreamNonBlocking));
  device::select(g_dev.id);
  if (emu) emu_start(*emu);
  LOGI("device %d: %s (%s), %.1f GiB, %d WGPs, GPU module %s, launch choices %s", g_dev.id, g_dev.name.c_str(),
       g_dev.arch.c_str(), g_dev.total_mem / 1073741824.0, device::gpu().wgps, device::built_archs(),
       device::tuned_here() ? "measured on this configuration" : "derived (not measured on this GPU)");
  const os::GpuBudget b = os::gpu_budget();
  if (b.known)
    LOGI("%s gives this process %.1f GiB of VRAM (%.1f in use) and %.1f GiB of GPU-reachable system memory (%.1f in use)",
         os::name(), b.local_budget / 1073741824.0, b.local_used / 1073741824.0, b.shared_budget / 1073741824.0,
         b.shared_used / 1073741824.0);
}

// ---- caching allocator for scratch buffers ----
// Everything runs on one compute stream, so a block freed on the host can be handed to a later
// allocation immediately: the GPU executes the previous user's kernels before the new user's.
// (hipMallocAsync pools proved unreliable on this ROCm/gfx1201 combination.)
namespace {
std::mutex g_alloc_mu;
std::map<size_t, std::vector<void*>> g_free;  // size class -> blocks
size_t g_cached = 0;
size_t g_inuse = 0, g_peak = 0;  // scratch bytes handed out (high-water mark since the last reset)

size_t size_class(size_t n) {
  if (n <= 4096) return 4096;
  // 4 classes per power of two (<= 25% waste)
  int lg = 63 - __builtin_clzll(n - 1);
  size_t base = 1ull << lg, step = base / 4;
  return (n + step - 1) / step * step;
}

void release_cached_locked() {
  if (!g_cached) return;
  (void)hipStreamSynchronize(st_main());
  for (auto& kv : g_free)
    for (void* p : kv.second) (void)hipFree(p);
  g_free.clear();
  g_cached = 0;
}
}  // namespace

// Free VRAM for planning. Windows hands every process a budget of the GPU's memory that moves with what other programs
// use (the desktop, a browser, a game): past it the OS does not fail allocations but quietly moves them to system
// memory, where the kernels read them over PCIe. So there the room is what is left of the budget, never more than the
// runtime's own count.
size_t device_free_mem() {
  size_t f = 0, t = 0;
  HIP_CHECK(hipMemGetInfo(&f, &t));
  const os::GpuBudget b = os::gpu_budget();
  if (b.known) f = std::min(f, b.local_budget > b.local_used ? b.local_budget - b.local_used : (size_t)0);
  return f + g_cached;
}

void device_trim() {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  release_cached_locked();
}

void sync() { HIP_CHECK(hipStreamSynchronize(st_main())); }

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

DBuf::DBuf(size_t bytes, bool scratch) : n_(bytes), scratch_(scratch) {
  if (bytes == 0) return;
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
    hipError_t e = hipMalloc(&p_, cls);
    if (e != hipSuccess) {
      (void)hipGetLastError();
      release_cached_locked();
      e = hipMalloc(&p_, cls);
    }
    if (e != hipSuccess) {
      (void)hipGetLastError();
      p_ = nullptr;
      FAIL("out of GPU memory allocating %.1f MiB (free %.1f MiB)", bytes / 1048576.0, device_free_mem() / 1048576.0);
    }
    g_inuse += cls;
    g_peak = std::max(g_peak, g_inuse);
    if (g_poison >= 0) HIP_CHECK(hipMemsetAsync(p_, g_poison, cls, st_main()));
    return;
  }
  hipError_t e = hipMalloc(&p_, bytes);
  if (e != hipSuccess) {
    (void)hipGetLastError();
    device_trim();
    e = hipMalloc(&p_, bytes);
    if (e != hipSuccess) {
      (void)hipGetLastError();
      p_ = nullptr;
      FAIL("out of GPU memory allocating %.1f MiB (free %.1f MiB)", bytes / 1048576.0, device_free_mem() / 1048576.0);
    }
  }
}

DBuf::~DBuf() { reset(); }

DBuf& DBuf::operator=(DBuf&& o) noexcept {
  if (this != &o) {
    reset();
    p_ = o.p_; n_ = o.n_; scratch_ = o.scratch_;
    o.p_ = nullptr; o.n_ = 0;
  }
  return *this;
}

void DBuf::reset() {
  if (p_) {
    if (scratch_) {
      std::lock_guard<std::mutex> lk(g_alloc_mu);
      const size_t cls = size_class(n_);
      g_free[cls].push_back(p_);
      g_cached += cls;
      g_inuse -= cls;
    } else {
      (void)hipStreamSynchronize(st_main());
      (void)hipFree(p_);
    }
  }
  p_ = nullptr;
  n_ = 0;
}

void DBuf::zero() {
  if (p_) HIP_CHECK(hipMemsetAsync(p_, 0, n_, st_main()));
}

}  // namespace korat
