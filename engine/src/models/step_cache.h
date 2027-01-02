// Training-free step cache shared by the DiT families. It needs no calibration data and no new weight format: it
// works on every checkpoint and fine-tune of a model as it is, in every precision.
//
// Block-residual cache (ParaAttention "FBCache", cache-dit "DBCache" with Fn front / Bn back blocks), generalised to
// any number of cached segments. A segment is a run of blocks [a, b) with a threshold. Every evaluation runs the
// blocks before it; at a the residual x(a) - x(0) on the image rows is compared with the one of the segment's last
// fully computed evaluation (relative L1, accumulated drift since then). When that change is below the segment's
// threshold for every pass of the job in this evaluation (cond / uncond decide together, so the guidance difference
// stays consistent), the segment's blocks are skipped and their residual x(b) - x(a) from that evaluation is added
// instead. Blocks outside the segments always run. The decision depends only on the job's own rows, so a request gets
// the same result alone or batched with others.
//
// The grouped form (threshold, front F, back B) is the one segment [F, L - B). The finest form gives a threshold per
// block (the last one holds for the blocks after it): 0 = the block always runs, consecutive blocks with the same
// non-zero threshold form one segment (block 0 always runs: the change is measured after at least one block). The
// sampler sets each step's policy: compute (no reuse), auto (reuse below the threshold, and below the step's own when it
// has one, at most `max_run` times in a row per segment) or reuse (whenever the segment has a reference).
#pragma once
#include <functional>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "runtime/datapath/pinned.h"

namespace korat {

struct StepCache {
  // settings (from the job)
  float thresh = 0.f;  // grouped form; 0 = off
  int front = 1, back = 0;
  std::vector<float> blocks;  // finest form: per-block thresholds (replaces thresh / front / back when not empty)
  bool host = false;          // the residuals of all rows wait in RAM: for passes whose own memory leaves no room for them (they go and come once a step)
  int max_run = 0;            // consecutive reuses of a segment at most (0 = no limit), in auto steps
  // set by the sampler before each evaluation
  enum Mode { Compute, Auto, Reuse };
  Mode mode = Compute;
  float most = 1e30f;  // auto: the step's own threshold, beside the segments'

  struct Seg {
    int a = 0, b = 0;
    float thr = 0.f;
  };
  // the cached segments of a model with L blocks (empty: nothing to cache)
  std::vector<Seg> segments(int L) const;
  // segments of the finest form without knowing L (an upper bound, for memory estimates)
  static int count_segments(const std::vector<float>& blocks);

  struct Slot {  // one segment of one pass
    DBuf fres;  // x(a) - x(0) of the decision rows at the last computed evaluation [T, D] bf16
    DBuf mres;  // x(b) - x(a) of all rows at that evaluation [n, D] fp32
    PinnedBuf hres;  // ... in RAM instead (host)
    DBuf yres;       // the same of the rows that go with them (CacheRows::y) [ny, Dy] fp32
    PinnedBuf hy;
    int T = 0, n = 0, D = 0, ny = 0;
    bool valid = false;
  };
  struct Pass {
    std::vector<Slot> seg;
  };
  std::vector<Pass> pass;  // by pass slot (0 cond, 1 uncond, ...)
  struct SegStat {
    int a = 0, b = 0;
    float thr = 0.f;
    bool hit = false;   // the last evaluation
    double diff = -1;   // its relative L1 change (-1: nothing to compare with)
    int evals = 0, hits = 0, run = 0;  // run: consecutive reuses up to now
  };
  std::vector<SegStat> stat;  // by segment
  int evals = 0;              // evaluations with a decision
  bool enabled() const {
    if (thresh > 0.f) return true;
    for (float t : blocks)
      if (t > 0.f) return true;
    return false;
  }
  int hits() const {
    int h = 0;
    for (auto& s : stat) h += s.hits;
    return h;
  }
  size_t bytes() const {
    size_t n = 0;
    for (auto& p : pass)
      for (auto& s : p.seg) n += s.fres.size() + s.mres.size() + s.yres.size();
    return n;
  }
  void release() { pass.clear(); }
  void invalidate() {  // a pass was aborted half way: the next one computes every segment
    for (auto& p : pass)
      for (auto& s : p.seg) s.valid = false;
  }
  // persistent memory of one segment of one pass with T decision rows and n rows of width D, and the transient memory
  // of a pass (the block-0 snapshot of its decision rows, plus a copy per decision when there are several segments)
  static size_t pass_bytes(int T, int n, int D) { return (size_t)T * D * 2 + (size_t)n * D * 4; }
  static size_t transient_bytes(int T, int D) { return (size_t)T * D * 4; }
};

// rows of one item of a stacked pass
struct CacheRows {
  StepCache* c = nullptr;  // null: not cached
  int pass = 0;            // pass slot in c
  int r0 = 0;              // first row of the item in the full layout
  int n = 0;               // rows the item owns
  int t0 = 0, T = 0;       // decision rows [r0 + t0, r0 + t0 + T) (the image / video rows)
  float* x = nullptr;      // the item's rows where they are not in the pass's one buffer (r0 = 0 then)
  float* y = nullptr;      // rows [ny, Dy] of another stream that the same blocks run on: skipped and reused with these, never measured
  int ny = 0, Dy = 0;
};

// Runs blocks [0, L) of a stacked pass on x [M, D] fp32 with step caches. `run(l0, l1, sub)` runs blocks [l0, l1)
// on the full layout (sub == nullptr) or on the items `sub` only (indices into `rows`, ascending): the callee lays
// those items out alone, copies their rows of x in and back. Without an enabled cache this is run(0, L, nullptr).
using BlockRunner = std::function<void(int l0, int l1, const std::vector<int>* sub)>;
void run_cached(DBuf& x, int D, int L, const std::vector<CacheRows>& rows, const BlockRunner& run);

}  // namespace korat
