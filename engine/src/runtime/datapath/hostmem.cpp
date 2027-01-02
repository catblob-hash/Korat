#include "runtime/datapath/hostmem.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "core/common.h"
#include "core/os.h"
#include "runtime/datapath/pinned.h"

namespace korat::datapath {

namespace {

constexpr size_t kGiB = (size_t)1 << 30;
constexpr size_t kStep = (size_t)512 << 20;  // per shrink / grow call: the governor re-reads MemAvailable in between

double secs() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

size_t env_gb(const char* name, size_t dflt) {
  const char* e = getenv(name);
  return e ? (size_t)(atof(e) * kGiB) : dflt;
}

}  // namespace

HostMem& HostMem::get() {
  static HostMem h;
  return h;
}

HostMem::HostMem() {
  total_ = os::mem().total;
  low_ = std::max(3 * kGiB, total_ / 16);
  high_ = low_ + std::max(kGiB, total_ / 32);
  if (getenv("KORAT_RAM_RESERVE_GB")) {
    high_ = env_gb("KORAT_RAM_RESERVE_GB", high_);
    low_ = std::max(high_ / 2, high_ > kGiB ? high_ - kGiB : 0);
  }
  low_ = env_gb("KORAT_RAM_LOW_GB", low_);
  high_ = std::max(low_, env_gb("KORAT_RAM_HIGH_GB", high_));
  trace_ = getenv("KORAT_RAM_TRACE") != nullptr;
}

HostMem::~HostMem() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  if (th_.joinable()) th_.join();
}

// What the OS can hand out (os::mem: Linux MemAvailable; Windows available physical memory within the commit
// headroom). Windows also budgets the system memory the GPU reaches (pinned memory: every HostClient's bytes, the
// staging buffers), by default about half the RAM: past it, page-locking fails or the OS starts moving GPU memory
// around. That headroom counts as memory above `low`, so the same watermarks keep the pinned bytes inside the budget
// too: below it the clients give back, they grow only while more than high - low of it is left.
size_t HostMem::mem_available() const {
  size_t a = os::mem().avail + pinned_going();
  const os::GpuBudget b = os::gpu_budget();
  if (b.known) {
    // past the budget it counts as below low by as much: the clients give the excess back
    const size_t lim = b.shared_budget >= b.shared_used ? low_ + (b.shared_budget - b.shared_used)
                       : b.shared_used - b.shared_budget < low_ ? low_ - (b.shared_used - b.shared_budget) : 0;
    a = std::min(a, lim);
  }
  return a;
}

size_t HostMem::room(size_t want) {
  const size_t a = mem_available();
  return a > high_ ? std::min(want, a - high_) : 0;
}

std::string HostMem::desc() const {
  std::string s = strf("host memory %.1f GB, keeps %.1f-%.1f GB available (%.1f GB now)", total_ / 1e9, low_ / 1e9,
                       high_ / 1e9, mem_available() / 1e9);
  const os::GpuBudget b = os::gpu_budget();
  if (b.known) s += strf("; GPU-reachable system memory: budget %.1f GB, %.1f GB in use", b.shared_budget / 1e9, b.shared_used / 1e9);
  return s;
}

void HostMem::add(HostClient* c) {
  std::lock_guard<std::mutex> g(mu_);
  clients_.push_back(c);
  if (!th_.joinable()) {
    LOGI("%s", desc().c_str());
    // the OS's memory pressure signal wakes the governor early
    pressure_ = std::make_unique<os::Pressure>();
    th_ = std::thread([this] { run(); });
  }
}

void HostMem::remove(HostClient* c) {
  std::lock_guard<std::mutex> g(mu_);
  clients_.erase(std::remove(clients_.begin(), clients_.end(), c), clients_.end());
}

void HostMem::run() {
  double last_rebalance = 0;
  for (;;) {
    pressure_->wait(50);
    std::lock_guard<std::mutex> g(mu_);
    if (stop_) return;
    if (clients_.empty()) continue;
    const size_t avail = mem_available();
    if (avail < low_) {
      shrink_to(high_);
    } else if (avail > high_ + kStep / 2) {
      grow_into(avail);
    } else if (secs() - last_rebalance > 1.0) {
      rebalance();
      last_rebalance = secs();
    }
  }
}

// cheapest bytes first until MemAvailable reaches `target`
void HostMem::ask(size_t bytes) {
  std::lock_guard<std::mutex> l(mu_);
  shrink_to(low_ + bytes);
}
void HostMem::shrink_to(size_t target) {
  std::vector<HostClient*> done;
  size_t freed = 0, avail = mem_available();
  const size_t start = avail;
  while (avail < target) {
    HostClient* best = nullptr;
    double bv = 0;
    for (HostClient* c : clients_) {
      if (std::find(done.begin(), done.end(), c) != done.end() || c->host_bytes() == 0) continue;
      const double v = c->host_victim_value();
      if (!best || v < bv) {
        best = c;
        bv = v;
      }
    }
    if (!best) break;
    const size_t r = best->host_shrink(std::min(target - avail, kStep));
    if (r == 0) {
      done.push_back(best);
      continue;
    }
    freed += r;
    if (trace_) LOGI("host memory: %s gave back %.2f GB (value %.3g)", best->host_name(), r / 1e9, bv);
    avail = mem_available();
  }
  const double now = secs();
  if (freed && (trace_ || now - last_log_ > 5)) {
    LOGI("host memory low (%.1f GB available, keeps %.1f-%.1f): gave back %.2f GB", start / 1e9, low_ / 1e9, high_ / 1e9,
         freed / 1e9);
    last_log_ = now;
  } else if (!freed && avail < low_ && now - last_log_ > 30) {
    LOGW("host memory low (%.1f GB available): nothing left to give back", avail / 1e9);
    last_log_ = now;
  }
}

// the room above `high` to the clients whose next bytes are worth the most, one step per tick
void HostMem::grow_into(size_t avail) {
  size_t room = avail - high_;
  std::vector<std::pair<double, HostClient*>> v;
  for (HostClient* c : clients_) {
    if (c->host_want() == 0) continue;
    const double gv = c->host_grow_value();
    if (gv > 0) v.push_back({gv, c});
  }
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  for (auto& [gv, c] : v) {
    if (room < kStep / 4) break;
    const size_t g = c->host_grow(std::min({c->host_want(), room, 2 * kStep}));
    if (g && trace_) LOGI("host memory: %s took %.2f GB (value %.3g)", c->host_name(), g / 1e9, gv);
    room = g < room ? room - g : 0;
    if (g) break;  // re-read MemAvailable before the next step
  }
}

// a client whose next bytes are worth clearly more than another's cheapest bytes takes them over
void HostMem::rebalance() {
  HostClient *a = nullptr, *b = nullptr;
  double av = 0, bv = 0;
  for (HostClient* c : clients_) {
    if (c->host_want() > 0) {
      const double gv = c->host_grow_value();
      if (gv > 0 && (!a || gv > av)) {
        a = c;
        av = gv;
      }
    }
  }
  if (!a) return;
  for (HostClient* c : clients_) {
    if (c == a || c->host_bytes() == 0) continue;
    const double vv = c->host_victim_value();
    if (!b || vv < bv) {
      b = c;
      bv = vv;
    }
  }
  if (!b || !(av > 2 * bv)) return;
  const size_t r = b->host_shrink(kStep / 2);
  if (!r) return;
  const size_t g = a->host_grow(r);
  if (trace_) LOGI("host memory: %.2f GB from %s (value %.3g) to %s (%.3g; took %.2f GB)", r / 1e9, b->host_name(), bv,
                   a->host_name(), av, g / 1e9);
}

}  // namespace korat::datapath
