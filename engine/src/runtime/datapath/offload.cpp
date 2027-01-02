#include "runtime/datapath/offload.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include "runtime/datapath/rates.h"
#include "runtime/runtime.h"

namespace korat::datapath {

namespace {

int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

OffBuf::~OffBuf() {
  if (tier_) tier_->drop(this);
}

Offload::~Offload() {
  if (reg_) HostMem::get().remove(this);
  std::lock_guard<std::recursive_mutex> g(mu_);
  if (ev_set_) (void)hipEventSynchronize(ev_);
  for (OffBuf* b : bufs_) b->tier_ = nullptr;  // their owners free them; the spill file goes with the tier
  bufs_.clear();
  pend_.clear();
  if (ev_) (void)hipEventDestroy(ev_);
}

void Offload::drop(OffBuf* b) {
  std::lock_guard<std::recursive_mutex> g(mu_);
  bufs_.erase(std::remove(bufs_.begin(), bufs_.end(), b), bufs_.end());
  if (b->host_) {
    if (ev_set_) HIP_CHECK(hipEventSynchronize(ev_));  // a gather may still copy from it
    host_b_ -= b->host_.size();
    b->host_ = PinnedBuf();
  }
  if (b->spill_ >= 0) {
    spill_.release(b->spill_, b->bytes_);
    spill_b_ -= align_up(b->bytes_, 4096);
    b->spill_ = -1;
  }
}

size_t Offload::offload(const std::vector<std::vector<HostBacked>>& groups, size_t need, bool all) {
  if (!reg_) {
    reg_ = true;
    HostMem::get().add(this);
  }
  std::lock_guard<std::recursive_mutex> g(mu_);
  HostMem& hm = HostMem::get();
  size_t moved = 0, to_disk = 0;
  for (const auto& grp : groups) {
    if (!all && device_free_mem() >= need) break;
    size_t gb = 0;
    for (const HostBacked& b : grp)
      if (*b.dev) gb += align_up(b.dev->size(), 4096);
    if (!gb) continue;
    const bool ram = hm.room(gb) >= gb;
    for (const HostBacked& b : grp) {
      if (!*b.dev) continue;
      const size_t n = b.dev->size();
      OffRef o(new OffBuf(this, n));
      if (!ram) {  // RAM short: through the staging buffer into the spill file
        const int64_t off = spill_.alloc(n);
        if (off >= 0) {
          uint8_t* s = stage_.reserve(align_up(n, 4096));
          HIP_CHECK(hipMemcpyAsync(s, b.dev->get(), n, hipMemcpyDeviceToHost, st_main()));
          sync();
          spill_.write((uint64_t)off, s, n);
          stage_.done(nullptr);
          o->spill_ = off;
          spill_b_ += align_up(n, 4096);
          to_disk += n;
        }
      }
      if (o->spill_ < 0) {
        o->host_ = PinnedBuf(align_up(n, 4096));
        if (!o->host_) FAIL("%s: cannot pin %.1f MB of host memory", name_.c_str(), n / 1e6);
        host_b_ += o->host_.size();
        HIP_CHECK(hipMemcpyAsync(o->host_.get(), b.dev->get(), n, hipMemcpyDeviceToHost, st_main()));
      }
      bufs_.push_back(o.get());
      *b.out = std::move(o);
    }
    sync();
    for (const HostBacked& b : grp)
      if (*b.dev) {
        moved += b.dev->size();
        b.dev->reset();
      }
  }
  if (to_disk) LOGI("%s: %.2f GB of it straight to the spill file (host memory low)", name_.c_str(), to_disk / 1e9);
  return moved;
}

void Offload::free_pend() {
  if (!pend_.empty() && ev_set_ && hipEventQuery(ev_) == hipSuccess) pend_.clear();
}

Offload::Read::Read(Offload& t) : t_(&t) {
  t.mu_.lock();
  t.free_pend();
}

const void* Offload::Read::ptr(OffBuf& b) {
  b.last_ = ++t_->clock_;
  bytes_ += b.bytes_;
  if (b.host_) return b.host_.get();
  if (b.spill_ < 0) FAIL("%s: a moved-out buffer with no bytes", t_->name_.c_str());
  tmp_.emplace_back(align_up(b.bytes_, 4096));
  if (!tmp_.back()) FAIL("%s: cannot pin %.1f MB of host memory", t_->name_.c_str(), b.bytes_ / 1e6);
  t_->spill_.read((uint64_t)b.spill_, tmp_.back().get(), b.bytes_);
  return tmp_.back().get();
}

void Offload::Read::end() {
  if (!open_) return;
  open_ = false;
  if (bytes_) {
    if (!t_->ev_) HIP_CHECK(hipEventCreateWithFlags(&t_->ev_, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(t_->ev_, st_main()));
    t_->ev_set_ = true;
    for (PinnedBuf& p : tmp_) t_->pend_.push_back(std::move(p));
    std::lock_guard<std::mutex> g(t_->vmu_);
    t_->reads_.add((double)bytes_, mono_ns());
  }
  t_->mu_.unlock();
}

// each byte is read (bytes read per second / bytes held) times a second; from the spill file each read costs NVMe time
double Offload::value() const {
  const size_t held = host_b_ + spill_b_;
  if (!held) return 0;
  std::lock_guard<std::mutex> g(vmu_);
  return reads_.get(mono_ns()) / held / rate::nvme();
}

double Offload::host_victim_value() { return host_b_ ? value() : 1e300; }

double Offload::host_grow_value() { return spill_b_ ? std::max(1e-30, value()) : 0; }

size_t Offload::host_shrink(size_t bytes) {
  std::unique_lock<std::recursive_mutex> g(mu_, std::try_to_lock);
  if (!g) return 0;  // a Read is open: next round
  if (ev_set_) HIP_CHECK(hipEventSynchronize(ev_));  // no copy from a host buffer still running
  pend_.clear();
  std::vector<OffBuf*> c;
  for (OffBuf* b : bufs_)
    if (b->host_) c.push_back(b);
  std::sort(c.begin(), c.end(), [](const OffBuf* a, const OffBuf* b) { return a->last_ > b->last_; });
  size_t freed = 0;
  for (OffBuf* b : c) {
    if (freed >= bytes) break;
    const int64_t off = spill_.alloc(b->bytes_);
    if (off < 0) break;
    spill_.write((uint64_t)off, b->host_.get(), b->bytes_);
    b->spill_ = off;
    spill_b_ += align_up(b->bytes_, 4096);
    freed += b->host_.size();
    host_b_ -= b->host_.size();
    b->host_ = PinnedBuf();
  }
  if (freed) LOGI("%s: %.2f GB moved to the spill file (host memory low)", name_.c_str(), freed / 1e9);
  return freed;
}

size_t Offload::host_grow(size_t bytes) {
  std::unique_lock<std::recursive_mutex> g(mu_, std::try_to_lock);
  if (!g) return 0;
  std::vector<OffBuf*> c;
  for (OffBuf* b : bufs_)
    if (b->spill_ >= 0) c.push_back(b);
  std::sort(c.begin(), c.end(), [](const OffBuf* a, const OffBuf* b) { return a->last_ < b->last_; });
  size_t taken = 0;
  for (OffBuf* b : c) {
    if (taken >= bytes) break;
    PinnedBuf h(align_up(b->bytes_, 4096));
    if (!h) break;
    spill_.read((uint64_t)b->spill_, h.get(), b->bytes_);
    spill_.release(b->spill_, b->bytes_);
    spill_b_ -= align_up(b->bytes_, 4096);
    b->spill_ = -1;
    taken += h.size();
    host_b_ += h.size();
    b->host_ = std::move(h);
  }
  return taken;
}

}  // namespace korat::datapath
