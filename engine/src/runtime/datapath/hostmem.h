// Data path: host memory as one shared, dynamic tier (the RAM half of the scheduler, see README).
//
// Pinned host memory cannot be reclaimed or swapped by the OS, so nothing in the engine takes a fixed share of RAM at
// load. Every user of reclaimable pinned memory (the MoE expert cache's RAM tier, streamed weights' host images, the
// LLM prefix cache's state snapshots) is a HostClient, and one governor thread per process keeps the system's
// MemAvailable between two watermarks:
//   * below `low`: clients give memory back, cheapest bytes first, until MemAvailable is back at `high`;
//   * above `high`: clients that could use more grow into the room, most valuable first;
//   * in between: memory moves from the cheapest holder to a client whose next bytes are clearly worth more.
// Other processes (another deployment, the desktop, the page cache) take part through MemAvailable: when they grow,
// the engine shrinks. Values are comparable across clients: seconds of transfer saved per second, per byte (how often
// the bytes are used x what refetching them from the next tier down would cost / their size).
//
// On Windows the system memory the GPU reaches (the WDDM budget of pinned memory) is kept the same way (hostmem.cpp
// mem_available).
// Watermarks: low = max(3 GiB, MemTotal / 16), high = low + max(1 GiB, MemTotal / 32) (KORAT_RAM_LOW_GB /
// KORAT_RAM_HIGH_GB override; KORAT_RAM_RESERVE_GB = high, the old name). KORAT_RAM_TRACE=1 logs every move.
#pragma once
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace korat::os {
class Pressure;
}

namespace korat::datapath {

class HostClient {
 public:
  virtual ~HostClient() = default;
  virtual const char* host_name() const = 0;
  virtual size_t host_bytes() const = 0;   // reclaimable pinned bytes held now
  // value per byte of the cheapest bytes it could give back now (a huge value when nothing can go)
  virtual double host_victim_value() = 0;
  // value per byte of more memory and how much more it could use (0 bytes: wants none)
  virtual double host_grow_value() = 0;
  virtual size_t host_want() = 0;
  // Both run on the governor thread, never while the governor holds a client's own lock: release about `bytes`,
  // cheapest first (returns what was released); take up to `bytes` more (returns what was taken).
  virtual size_t host_shrink(size_t bytes) = 0;
  virtual size_t host_grow(size_t bytes) = 0;
};

class HostMem {
 public:
  static HostMem& get();
  // register / unregister (remove blocks until the governor is out of the client)
  void add(HostClient* c);
  void remove(HostClient* c);
  // bytes a client may pin right now (load time, synchronous): what is above the high watermark, at most `want`
  size_t room(size_t want);
  // the caller is about to pin `bytes`: caches give back until so much lies above the low watermark (or nothing is left to give)
  void ask(size_t bytes);
  size_t mem_total() const { return total_; }
  size_t mem_available() const;  // fresh MemAvailable, and what pinned_free is giving back at the moment
  size_t low() const { return low_; }
  size_t high() const { return high_; }
  std::string desc() const;

 private:
  HostMem();
  ~HostMem();
  void run();
  void shrink_to(size_t target_avail);
  void grow_into(size_t avail);
  void rebalance();

  size_t total_ = 0, low_ = 0, high_ = 0;
  bool trace_ = false;
  std::mutex mu_;   // clients_ and every call into a client
  std::vector<HostClient*> clients_;
  std::thread th_;
  bool stop_ = false;
  std::unique_ptr<os::Pressure> pressure_;
  double last_log_ = 0;
};

}  // namespace korat::datapath
