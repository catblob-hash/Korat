// Data path: the VRAM tier across the models of one engine process. The engine registers what holds VRAM, in
// eviction order (among unit stacks the least used goes first, whatever the order: by_worth): models (with their unit stacks) and caches (conditionings, K/V caches, prefixes). The governor
// decides what gives VRAM back when a load or a job needs it: unused caches first, then resident units to RAM (the
// models keep running, streamed), then a model run once a job (the text encoder) parks or goes, and only then, with
// no other job in flight, models are unloaded. A loaded model's placement follows each job's working memory (fit).
// Working memory is per phase: the phases of a job (text encoder, sampling, VAE) run one at a time over different
// weights, so each reserves only its own. The next phase's room is made ahead, while the phase before runs, from the
// weights read once a job (fit's `ahead`): VRAM freed here comes back from the driver slowly (~25-40 ms a GB), and
// those weights would be read again anyway. A phase still short when it starts takes the rest from the weights of the
// phases not running (phase_room: units to RAM, nothing unloaded).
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

  void add(Model m) { m_.push_back(std::move(m)); }  // in eviction order (by_worth: but for the stacks among each other)
  void add(Cache c) { c_.push_back(std::move(c)); }
  void set_busy(std::function<bool()> f) { busy_ = std::move(f); }  // other jobs in flight

  // `bytes` (+ kMargin) free: caches dropped, other models' units to RAM, the once models parked / unloaded, then
  // (no other job in flight: the models serve them) the other models unloaded in order; `keep` is never touched
  void make_room(size_t bytes, const std::string& keep);
  // a loaded model's placement for a job needing `reserve` bytes of working memory (the unused caches of `owner`
  // count as free): short -> the once models' units, then its own, to RAM; VRAM to spare -> its streamed units back.
  // `ahead`: the room the phase after this one needs (a VAE decode), made now from the once models' units only (read
  // once a job, so lending them costs nothing they would not cost anyway, and the driver's slow return of the freed
  // VRAM overlaps this phase); never from this stack's units, and left free by their promotions: moving VRAM from
  // phase to phase costs ~25-40 ms a GB here, more than the stream it would save (hidden behind the passes)
  void fit(WeightStream& ws, size_t reserve, const std::string& owner, const char* what, size_t ahead = 0);
  // Out of memory in the middle of a job (another program took VRAM, or an estimate was short): `bytes` back while
  // everything loaded stays usable: caches no job holds, the once models' units to RAM, then those of `running` (the
  // stack the failed work ran on, or null) -> bytes freed. The failed work runs again afterwards.
  size_t relieve(size_t bytes, WeightStream* running);
  // A phase starts that needs `bytes` (+ 256 MiB) of working memory (a VAE decode), counted against the free VRAM
  // less the scratch pool's blocks (sized for the phase before). What is short comes from the phases not running:
  // the once models' units, then the pool's blocks and caches no job holds, then the per-step stacks' units (to RAM:
  // they stream until a fit takes them back) - never by unloading. `keep` (the phase's own model) is not touched.
  // -> whether it fits now.
  bool phase_room(size_t bytes, const std::string& keep, const char* what);
  // VRAM the loaded models' units could lend to a phase (WeightStream::lendable over every loaded model)
  size_t lendable() const;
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
  // m_ in the order in which they give VRAM back: as registered, but the loaded models with unit stacks change places among each other so that the one whose bytes save the least waiting goes
  // first (WeightStream::use_rate; worth.h has the same number for a language model's process): an encoder read once a job before a DiT read every step, a DiT of an hour ago before both
  std::vector<const Model*> by_worth() const;
  std::vector<Model> m_;
  std::vector<Cache> c_;
  std::function<bool()> busy_;
};

}  // namespace korat::datapath
