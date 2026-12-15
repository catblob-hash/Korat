// Prefix cache of the LLM engine (model.h): saved prefixes = token sequence + K / V pages (reference-counted) +
// DeltaNet state snapshot in pinned RAM.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "runtime/datapath/pinned.h"
#include "llm/model.h"

namespace korat::llm {

void Model::prefix_init() {
  bool other_state = c_.qwen4() || qsa_kc_.size() > 0;
  for (auto& L : layers_) other_state |= (bool)L.ple;
  const int64_t C = c_.conv_dim();
  const size_t cb = (size_t)3 * C * 4, rb = (size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv * 4;
  state_b_ = (size_t)c_.n_linear() * (cb + rb);
  if (getenv("KORAT_PREFIX_RAM_GB")) o_.prefix_ram = (int64_t)(atof(getenv("KORAT_PREFIX_RAM_GB")) * (int64_t(1) << 30));
  if (other_state || o_.prefix_ram == 0 || npages_ == 0) {
    if (other_state && o_.prefix_ram != 0) LOGI("prefix cache: off (per-sequence state besides K / V and DeltaNet)");
    return;
  }
  if (state_b_) {
    // --prefix-ram-gb caps the pool; it starts at what RAM allows now (at most 1 GB) and follows the system's RAM
    pmax_ = o_.prefix_ram > 0 ? (int)std::min<size_t>((size_t)o_.prefix_ram / state_b_, 1024) : 1024;
    if (pmax_ < 2) {
      LOGI("prefix cache: off (%.0f MB of RAM for state snapshots of %.0f MB)", o_.prefix_ram / 1e6, state_b_ / 1e6);
      return;
    }
    if (!pslots_.init(state_b_, pmax_, (size_t)1 << 30)) {
      LOGW("prefix cache: off (pinned allocation of %.0f MB failed)", 2 * state_b_ / 1e6);
      return;
    }
  } else {
    pmax_ = 1024;  // attention only: entries are bounded by the pages they hold
  }
  pst_.capacity = pmax_;
  prefix_on_ = true;
  LOGI("prefix cache: up to %d saved prefixes (state %.1f MB each, %.0f MB pinned now, grows with free RAM)", pmax_,
       state_b_ / 1e6, pslots_.free_slots() * state_b_ / 1e6);
}

void Model::prefix_free_all() { pslots_.clear(); }

void Model::prefix_reap() {
  for (Prefix& p : prefix_)
    if (p.live && p.dropped) {
      for (int pg : p.pages) page_unref(pg);
      p = Prefix();
      pst_.evictions++;
    }
}

void Model::state_copy(int s, uint8_t* host, bool save) {
  const int64_t C = c_.conv_dim();
  const size_t cb = (size_t)3 * C * 4, rb = (size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv * 4;
  const int nl = c_.n_linear(), ns = (int)slots_.size();
  if (!nl) return;
  uint8_t* conv = conv_.as<uint8_t>() + (size_t)s * cb;
  uint8_t* rec = rec_.as<uint8_t>() + (size_t)s * rb;
  uint8_t* hc = host;
  uint8_t* hr = host + (size_t)nl * cb;
  if (save) {
    HIP_CHECK(hipMemcpy2DAsync(hc, cb, conv, (size_t)ns * cb, cb, nl, hipMemcpyDeviceToHost, st_main()));
    HIP_CHECK(hipMemcpy2DAsync(hr, rb, rec, (size_t)ns * rb, rb, nl, hipMemcpyDeviceToHost, st_main()));
  } else {
    HIP_CHECK(hipMemcpy2DAsync(conv, (size_t)ns * cb, hc, cb, cb, nl, hipMemcpyHostToDevice, st_main()));
    HIP_CHECK(hipMemcpy2DAsync(rec, (size_t)ns * rb, hr, rb, rb, nl, hipMemcpyHostToDevice, st_main()));
  }
}

Model::PrefixHit Model::prefix_lookup(const std::vector<int>& tokens) const {
  PrefixHit h;
  if (!prefix_on_) return h;
  std::lock_guard<std::recursive_mutex> g(pmu_);
  for (int e = 0; e < (int)prefix_.size(); e++) {
    const Prefix& p = prefix_[e];
    const int n = (int)p.tokens.size();
    if (!p.live || p.dropped || n <= h.n || n >= (int)tokens.size()) continue;
    if (memcmp(p.tokens.data(), tokens.data(), (size_t)n * sizeof(int)) == 0) {
      h.entry = e;
      h.n = n;
    }
  }
  ppin_ = h.entry;  // its snapshot stays until the restore
  return h;
}

void Model::prefix_restore(int s, int e) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  Prefix& p = prefix_[e];
  Slot& sl = slots_[s];
  if (!p.live || p.dropped || sl.len || !sl.pages.empty()) FAIL("prefix_restore: bad slot / entry");
  const int P = kern::KV_PAGE, n = (int)p.tokens.size(), full = n / P;
  for (int i = 0; i < full; i++) {
    const int pg = p.pages[i];
    page_ref_[pg]++;
    dirty_idx_.push_back(s * maxp_ + i);
    dirty_val_.push_back(pg);
    sl.pages.push_back(pg);
  }
  if (n % P) {
    // the last page is partial: this sequence writes its own positions into a copy
    if (free_pages_.empty()) FAIL("prefix_restore: no free page");
    const int q = free_pages_.back();
    free_pages_.pop_back();
    page_ref_[q] = 1;
    const size_t pb = (size_t)c_.kv_heads * P * c_.head_dim * 2, lb = (size_t)npages_ * pb;
    const int na = c_.n_attn();
    for (DBuf* pool : {&kpool_, &vpool_})
      HIP_CHECK(hipMemcpy2DAsync(pool->as<uint8_t>() + (size_t)q * pb, lb, pool->as<uint8_t>() + (size_t)p.pages[full] * pb,
                                 lb, pb, na, hipMemcpyDeviceToDevice, st_main()));
    dirty_idx_.push_back(s * maxp_ + full);
    dirty_val_.push_back(q);
    sl.pages.push_back(q);
  }
  if (p.buf >= 0) {
    state_copy(s, pslots_.data(p.buf), false);
    HIP_CHECK(hipEventRecord(pslots_.event(p.buf), st_main()));
  }
  sl.len = n;
  p.used = ++prefix_clock_;
  pst_.hits++;
  pst_.hit_tokens += n;
  ppin_ = -1;
  const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  if (phit_t_ && t > phit_t_) phit_rate_ = 0.8 * phit_rate_ + 0.2 * (1e9 / (double)(t - phit_t_));
  phit_t_ = t;
}

uint64_t Model::prefix_save(int s, const std::vector<int>& tokens) {
  if (!prefix_on_) return 0;
  std::lock_guard<std::recursive_mutex> g(pmu_);
  prefix_reap();
  const Slot& sl = slots_[s];
  const int n = (int)tokens.size();
  if (n <= 0 || sl.len != n) return 0;
  for (auto& p : prefix_)
    if (p.live && !p.dropped && (int)p.tokens.size() == n && p.tokens == tokens) {
      p.used = ++prefix_clock_;
      return p.id;
    }
  int buf = -1;
  if (state_b_) {
    while ((buf = pslots_.take()) < 0) {
      int lru = -1;
      for (int e = 0; e < (int)prefix_.size(); e++)
        if (prefix_[e].live && prefix_[e].buf >= 0 && e != ppin_ && (lru < 0 || prefix_[e].used < prefix_[lru].used)) lru = e;
      if (lru < 0) return 0;
      prefix_drop(lru);
      pslots_.want();  // more slots would have kept it
    }
    state_copy(s, pslots_.data(buf), true);
    HIP_CHECK(hipEventRecord(pslots_.event(buf), st_main()));
  } else {
    int live = 0;
    for (auto& p : prefix_) live += p.live;
    if (live >= pst_.capacity) return 0;
  }
  int e = 0;
  while (e < (int)prefix_.size() && prefix_[e].live) e++;
  if (e == (int)prefix_.size()) prefix_.emplace_back();
  Prefix& p = prefix_[e];
  p.live = true;
  p.tokens = tokens;
  p.pages.assign(sl.pages.begin(), sl.pages.begin() + (n + kern::KV_PAGE - 1) / kern::KV_PAGE);
  for (int pg : p.pages) page_ref_[pg]++;
  p.buf = buf;
  p.used = ++prefix_clock_;
  p.id = p.used;
  pst_.saves++;
  return p.id;
}

void Model::prefix_forget(uint64_t id) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  for (int e = 0; e < (int)prefix_.size(); e++)
    if (prefix_[e].live && prefix_[e].id == id) {
      prefix_drop(e);
      pst_.evictions--;  // (not an eviction)
      return;
    }
}

void Model::prefix_drop(int e) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  Prefix& p = prefix_[e];
  if (!p.live) return;
  for (int pg : p.pages) page_unref(pg);
  if (p.buf >= 0) pslots_.put(p.buf);
  p = Prefix();
  pst_.evictions++;
}

void Model::prefix_evict(int64_t want_free, int keep) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  prefix_reap();
  while ((int64_t)free_pages_.size() < want_free) {
    int lru = -1;
    for (int e = 0; e < (int)prefix_.size(); e++)
      if (prefix_[e].live && e != keep && (lru < 0 || prefix_[e].used < prefix_[lru].used)) lru = e;
    if (lru < 0) return;
    prefix_drop(lru);
  }
}

Model::PrefixStats Model::prefix_stats() const {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  PrefixStats s = pst_;
  std::vector<char> held(npages_, 0);
  for (auto& p : prefix_)
    if (p.live) {
      s.entries += !p.dropped;
      for (int pg : p.pages) held[pg] = 1;
    }
  for (char h : held) s.pages += h;
  return s;
}

// ---------------------------------------------------------------------------------------------- RAM governor
// an entry's worth: restores per second spread over the entries x the prefill its snapshot saves (its tokens at
// KORAT_PREFILL_TPS, 3000 tokens/s by default), fading while no restore comes; per byte of the snapshot
double Model::prefix_value(const Prefix& p) const {
  static const double tps = getenv("KORAT_PREFILL_TPS") ? atof(getenv("KORAT_PREFILL_TPS")) : 3000.0;
  int live = 0;
  for (const Prefix& q : prefix_) live += q.live && !q.dropped;
  const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const double idle = phit_t_ ? (t - phit_t_) / 1e9 : 1e9;
  const double rate = phit_rate_ * std::exp(-idle / 60.0) / std::max(1, live);
  return rate * ((double)p.tokens.size() / tps) / (double)state_b_;
}

void Model::PrefixOwner::held(std::vector<Held>& out, bool values) {
  for (int e = 0; e < (int)m->prefix_.size(); e++) {
    const Prefix& p = m->prefix_[e];
    if (p.live && !p.dropped && p.buf >= 0) out.push_back({e, p.buf, p.used, e == m->ppin_, values ? m->prefix_value(p) : 0.0});
  }
}

// its snapshot went back to the system: its pages wait for prefix_reap() on the serve thread
void Model::PrefixOwner::dropped(int e) {
  m->prefix_[e].buf = -1;
  m->prefix_[e].dropped = true;
}

}  // namespace korat::llm
