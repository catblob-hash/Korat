// Data path: the VRAM tier across the models of one engine process. The engine registers what holds VRAM, in
// eviction order: models (with their unit stacks) and caches (conditionings, K/V caches, prefixes). The governor
// decides what gives VRAM back when a load or a job needs it: unused caches first, then resident units to RAM (the
// models keep running, streamed), then a model run once a job (the text encoder) parks or goes, and only then, with
// no other job in flight, models are unloaded. A loaded model's placement follows each job's working memory (fit).
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "runtime/datapath/stream.h"

namespace korat::datapath {

class VramGov {
 public:
  struct Model {
    std::string key;   // make_room's `keep`
    std::string name;  // logs; empty: unloaded quietly
    std::function<bool()> loaded;
    std::function<size_t()> bytes;          // its VRAM (logs, parked check)
    std::function<WeightStream*()> ws;      // its unit stack (units demoted to RAM before it is unloaded), or null
    // run once a job (an encoder): its units are the first demoted for another model's job, it parks / goes before
    // any other model, and its streamed units come back only while no per-step stack streams
    bool once = false;
    std::function<void()> park;    // VRAM back, weights kept in RAM (once models)
    std::function<void()> unload;  // with what depends on it (its caches, keys)
  };
  struct Cache {
    std::string owner;                  // the model whose jobs use it: what fit() counts as freeable for its jobs
    std::function<bool()> any;          // holds entries
    std::function<void()> drop;         // every entry (jobs holding one keep it alive); null: kept until its model goes
    std::function<void()> drop_unused;  // entries no job holds; null: its model keeps them by key
    std::function<size_t()> unused_bytes;
  };
  static constexpr size_t kMargin = 1536ull << 20;  // kept free on top of what is asked for

  void add(Model m) { m_.push_back(std::move(m)); }  // in eviction order
  void add(Cache c) { c_.push_back(std::move(c)); }
  void set_busy(std::function<bool()> f) { busy_ = std::move(f); }  // other jobs in flight

  // `bytes` (+ kMargin) free: caches dropped, other models' units to RAM, the once models parked / unloaded, then
  // (no other job in flight: the models serve them) the other models unloaded in order; `keep` is never touched
  void make_room(size_t bytes, const std::string& keep);
  // a loaded model's placement for a job needing `reserve` bytes of working memory (the unused caches of `owner`
  // count as free): short -> the once models' units, then its own, to RAM; VRAM to spare -> its streamed units back
  void fit(WeightStream& ws, size_t reserve, const std::string& owner, const char* what);
  size_t unused_cache_bytes(const std::string& owner) const;
  void drop_unused();     // cache entries no job holds
  void unload_once();     // the once models go (a job that waits for nobody needs their VRAM)
  void release_once();    // a fully streamed once model gives its slots back (its units stay in RAM)
  // a once model's streamed units back to VRAM while more than `keep` is free, unless a per-step stack streams (it
  // reads its units every step; the once model runs once a job)
  void promote_once(const std::string& key, size_t keep);
  bool per_step_streams() const;  // a stack other than the once models' has streamed units

 private:
  bool busy() const { return busy_ && busy_(); }
  bool demote_others(size_t bytes, const std::string& keep);
  std::vector<Model> m_;
  std::vector<Cache> c_;
  std::function<bool()> busy_;
};

}  // namespace korat::datapath
