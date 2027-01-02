// Data path: a RAM tier of equal-size pinned slots (an LLM's prefix-state snapshots) that follows the OS through the
// HostMem governor. The cache that fills the slots (the owner) values its entries; under RAM pressure the pool gives
// back free slots first, then the slots of the least recently used entries (the owner drops those entries), and it
// grows again (up to `max` slots, 16 at a time) after the owner had to evict for want of a slot. Two slots always stay
// (an entry nobody took back yet could otherwise never prove its worth), and slots it just got are the owner's to fill
// for a while before they count as idle.
#pragma once
#include <mutex>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include "runtime/datapath/hostmem.h"

namespace korat::datapath {

class SlotPool : public HostClient {
 public:
  class Owner {
   public:
    virtual ~Owner() = default;
    struct Held {
      int entry;
      int slot;
      uint64_t used;  // LRU clock
      bool keep;      // not to be taken now (a lookup's entry awaiting its restore)
      double value;   // per byte (only when asked for)
    };
    // the entries holding a slot
    virtual void held(std::vector<Held>& out, bool values) = 0;
    // the governor took entry's slot back: the owner drops the entry (its other resources on its own thread)
    virtual void dropped(int entry) = 0;
  };
  // `mu`: the owner's lock over its entries and the pool (the governor takes it with try_lock)
  SlotPool(std::string name, std::recursive_mutex& mu, Owner& owner) : name_(std::move(name)), mu_(mu), owner_(owner) {}
  ~SlotPool() override { clear(); }
  // what RAM allows now (at most `start_cap` bytes), at least 2 slots; false when fewer than 2 could be pinned
  bool init(size_t slot_bytes, int max, size_t start_cap);
  void clear();  // every slot back (waits for the copies on st_main)
  int take();    // a free slot, -1 when none (the owner evicts, then calls want())
  void put(int s) { free_.push_back(s); }
  void want() { want_ = true; }
  uint8_t* data(int s) const { return buf_[s]; }
  hipEvent_t event(int s) const { return ev_[s]; }  // record it after each copy from / to the slot
  size_t free_slots() const { return free_.size(); }
  int max() const { return max_; }

  const char* host_name() const override { return name_.c_str(); }
  size_t host_bytes() const override;
  double host_victim_value() override;
  double host_grow_value() override;
  size_t host_want() override;
  size_t host_shrink(size_t bytes) override;
  size_t host_grow(size_t bytes) override;

 private:
  int alloc();  // a new pinned slot (-1: allocation failed)
  int count() const;
  std::string name_;
  std::recursive_mutex& mu_;
  Owner& owner_;
  size_t sb_ = 0;
  int max_ = 0;
  bool want_ = false;
  double got_ = 0;  // when it last got slots (s)
  bool on_ = false;
  std::vector<uint8_t*> buf_;  // nullptr: given back
  std::vector<hipEvent_t> ev_;
  std::vector<int> free_;
};

}  // namespace korat::datapath
