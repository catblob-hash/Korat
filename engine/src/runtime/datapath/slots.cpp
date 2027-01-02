#include "runtime/datapath/slots.h"
#include <algorithm>
#include <chrono>
#include "runtime/datapath/pinned.h"

namespace korat::datapath {

namespace {
constexpr int kFloor = 2;
constexpr double kFresh = 30;  // seconds
double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

bool SlotPool::init(size_t slot_bytes, int max, size_t start_cap) {
  clear();
  sb_ = slot_bytes;
  max_ = max;
  const size_t start = HostMem::get().room(std::min(start_cap, (size_t)max_ * sb_));
  const int n = (int)std::min<size_t>(std::max<size_t>(start / sb_, 2), (size_t)max_);
  for (int i = 0; i < n && (i < kFloor || pinned_unmoved(sb_)); i++) {
    const int b = alloc();
    if (b < 0) break;
    free_.push_back(b);
  }
  if (free_.size() < 2) {
    clear();
    return false;
  }
  std::reverse(free_.begin(), free_.end());  // take() hands out the first ones first
  got_ = secs();
  HostMem::get().add(this);
  on_ = true;
  return true;
}

int SlotPool::alloc() {
  uint8_t* p = (uint8_t*)pinned_alloc(sb_);
  if (!p) return -1;
  hipEvent_t ev;
  HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
  for (int b = 0; b < (int)buf_.size(); b++)
    if (!buf_[b]) {
      buf_[b] = p;
      ev_[b] = ev;
      return b;
    }
  buf_.push_back(p);
  ev_.push_back(ev);
  return (int)buf_.size() - 1;
}

void SlotPool::clear() {
  if (on_) {
    HostMem::get().remove(this);
    on_ = false;
  }
  std::lock_guard<std::recursive_mutex> g(mu_);
  if (!buf_.empty()) (void)hipStreamSynchronize(st_main());
  for (size_t b = 0; b < buf_.size(); b++)
    if (buf_[b]) {
      pinned_free(buf_[b]);
      (void)hipEventDestroy(ev_[b]);
    }
  buf_.clear();
  ev_.clear();
  free_.clear();
}

int SlotPool::take() {
  if (free_.empty()) return -1;
  const int b = free_.back();
  free_.pop_back();
  return b;
}

int SlotPool::count() const {
  int n = 0;
  for (uint8_t* b : buf_) n += b != nullptr;
  return n;
}

size_t SlotPool::host_bytes() const {
  std::lock_guard<std::recursive_mutex> g(mu_);
  return (size_t)count() * sb_;
}

double SlotPool::host_victim_value() {
  std::lock_guard<std::recursive_mutex> g(mu_);
  if (count() <= kFloor) return 1e300;
  if (!free_.empty() && secs() - got_ > kFresh) return 0;
  std::vector<Owner::Held> h;
  owner_.held(h, true);
  double v = 1e300;
  for (const auto& x : h)
    if (!x.keep) v = std::min(v, x.value);
  return v;
}

double SlotPool::host_grow_value() {
  if (!host_want()) return 0;
  std::lock_guard<std::recursive_mutex> g(mu_);
  std::vector<Owner::Held> h;
  owner_.held(h, true);
  double v = 1e30;  // what it now throws out
  for (const auto& x : h) v = std::min(v, x.value);
  return std::max(1e-30, v);
}

size_t SlotPool::host_want() {
  std::lock_guard<std::recursive_mutex> g(mu_);
  if (!want_) return 0;
  return (size_t)std::max(0, std::min(16, max_ - count())) * sb_;
}

// free slots first, then the least recently used entries' slots (the owner drops those entries)
size_t SlotPool::host_shrink(size_t bytes) {
  std::unique_lock<std::recursive_mutex> g(mu_, std::try_to_lock);
  if (!g) return 0;
  size_t freed = 0;
  int n = count();
  auto give = [&](int b) {
    if (hipEventQuery(ev_[b]) != hipSuccess) return false;  // a copy still reads / writes it
    pinned_free(buf_[b]);
    (void)hipEventDestroy(ev_[b]);
    buf_[b] = nullptr;
    ev_[b] = nullptr;
    freed += sb_;
    n--;
    return true;
  };
  for (size_t i = 0; i < free_.size() && freed < bytes && n > kFloor;)
    if (give(free_[i])) free_.erase(free_.begin() + i);
    else i++;
  std::vector<Owner::Held> h;
  owner_.held(h, false);
  std::vector<char> busy(h.size(), 0);
  while (freed < bytes && n > kFloor) {
    int lru = -1;
    for (int i = 0; i < (int)h.size(); i++)
      if (!h[i].keep && !busy[i] && (lru < 0 || h[i].used < h[lru].used)) lru = i;
    if (lru < 0) break;
    busy[lru] = 1;
    if (!give(h[lru].slot)) continue;
    owner_.dropped(h[lru].entry);
  }
  if (freed) LOGI("%s: %.0f MB of pinned slots given back to the system", name_.c_str(), freed / 1e6);
  return freed;
}

size_t SlotPool::host_grow(size_t bytes) {
  std::unique_lock<std::recursive_mutex> g(mu_, std::try_to_lock);
  if (!g) return 0;
  size_t got = 0;
  int n = count();
  while (got + sb_ <= bytes && n < max_ && pinned_unmoved(sb_)) {
    const int b = alloc();
    if (b < 0) break;
    free_.push_back(b);
    got += sb_;
    n++;
  }
  want_ = false;
  if (got) got_ = secs();
  return got;
}

}  // namespace korat::datapath
