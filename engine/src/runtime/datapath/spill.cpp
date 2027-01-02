#include "runtime/datapath/spill.h"
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include "core/common.h"
#include "core/os.h"
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"

namespace korat::datapath {

std::string spill_dir() {
  static const std::string dir = [] {
    std::string d;
    if (const char* e = getenv("KORAT_SPILL_DIR")) d = e;
    else if (const std::string c = os::cache_dir(); !c.empty()) d = c + "/korat/spill";
    if (d.empty() || d == "0") return std::string();
    std::error_code ec;
    if (std::filesystem::create_directories(d, ec)) std::filesystem::permissions(d, std::filesystem::perms::owner_all, ec);
    if (!std::filesystem::is_directory(d, ec)) {
      LOGW("no spill directory (%s): what RAM gives back must come from the model file", d.c_str());
      return std::string();
    }
    if (os::in_ram(d)) {
      LOGW("%s is in RAM: nothing is spilled", d.c_str());
      return std::string();
    }
    return d;
  }();
  return dir;
}

namespace {

constexpr size_t kPart = (size_t)4 << 20;

IoPool& read_pool() {
  static IoPool p(8);
  return p;
}
IoPool& write_pool() {  // writes that copy first (below): two copy while two write
  static IoPool p(4);
  return p;
}

// f(offset, length) for every kPart of n bytes on `pool`; false when one failed
bool in_parts(IoPool& pool, size_t n, const std::function<bool(size_t, size_t)>& f) {
  int left = (int)((n + kPart - 1) / kPart);
  bool ok = true;
  std::mutex m;
  std::condition_variable cv;
  for (size_t o = 0; o < n; o += kPart)
    pool.submit([&, o] {
      const bool good = f(o, std::min(kPart, n - o));
      std::lock_guard<std::mutex> g(m);
      ok &= good;
      if (--left == 0) cv.notify_all();
    });
  std::unique_lock<std::mutex> lk(m);
  cv.wait(lk, [&] { return left == 0; });
  return ok;
}

}  // namespace

bool SpillFile::open() {
  std::lock_guard<std::mutex> g(mu_);
  if (fd_ >= 0) return true;
  const std::string d = spill_dir();
  if (d.empty()) return false;
  const int fd = os::open_anon(d, strf("%d-%p.spill", os::pid(), (void*)this), true);  // gone with the process
  if (fd < 0) return false;
  fd_ = fd;
  return true;
}

void SpillFile::reset() {
  std::lock_guard<std::mutex> g(mu_);
  if (fd_ >= 0) os::close(fd_);
  fd_ = -1;
  end_ = 0;
  free_.clear();
}

int64_t SpillFile::alloc(size_t bytes) {
  if (!open()) return -1;
  const uint64_t n = align_up(bytes, 4096);
  std::lock_guard<std::mutex> g(mu_);
  for (auto it = free_.begin(); it != free_.end(); ++it)
    if (it->second >= n) {
      const uint64_t off = it->first, rest = it->second - n;
      free_.erase(it);
      if (rest) free_[off + n] = rest;
      return (int64_t)off;
    }
  std::error_code ec;
  const auto sp = std::filesystem::space(spill_dir(), ec);
  if (ec || (double)sp.available < (double)n + 4e9) return -1;
  const uint64_t off = end_;
  end_ += n;
  return (int64_t)off;
}

void SpillFile::release(int64_t off, size_t bytes) {
  std::lock_guard<std::mutex> g(mu_);
  if (off < 0 || fd_ < 0) return;
  uint64_t o = (uint64_t)off, n = align_up(bytes, 4096);
  auto next = free_.lower_bound(o);  // merged with its free neighbours
  if (next != free_.end() && o + n == next->first) {
    n += next->second;
    next = free_.erase(next);
  }
  if (next != free_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == o) {
      o = prev->first;
      n += prev->second;
      free_.erase(prev);
    }
  }
  if (o + n == end_) end_ = o;
  else free_[o] = n;
}

void SpillFile::write(uint64_t off, const void* src, size_t bytes) {
  const size_t n = align_up(bytes, 4096);
  auto put = [&](size_t o, size_t end, size_t most) {
    while (o < end) {
      const int64_t r = write_at(fd_, (const uint8_t*)src + o, std::min(end - o, most), off + o);
      if (r < 0 && os::interrupted()) continue;
      if (r <= 0) return false;
      o += (size_t)r;
    }
    return true;
  };
  // the driver's pages reach the drive through ordinary memory: in parts, so that the copying hides behind the writing
  std::string err;
  std::mutex m;
  const bool ok = pinned_direct_io(src) ? put(0, n, (size_t)32 << 20) : in_parts(write_pool(), n, [&](size_t o, size_t len) {
    if (put(o, o + len, len)) return true;
    std::lock_guard<std::mutex> g(m);
    err = os::error();
    return false;
  });
  if (!ok) FAIL("%s: spill write failed (%s)", name_.c_str(), (err.empty() ? os::error() : err).c_str());
}

void SpillFile::read(uint64_t off, void* dst, size_t bytes) {
  const size_t n = align_up(bytes, 4096);
  Timer t;
  if (!in_parts(read_pool(), n, [&](size_t o, size_t len) { return read_full(fd_, (uint8_t*)dst + o, len, off + o); }))
    FAIL("%s: spill read failed", name_.c_str());
  rate::nvme_observe(fd_, n, t.ms() / 1e3);
}

}  // namespace korat::datapath
