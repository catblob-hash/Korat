// Prefix cache of the LLM engine (model.h): saved prefixes = token sequence + K / V pages (reference-counted) + a
// snapshot of the sequence's other state in pinned RAM: the DeltaNet state, and Qwen4's QSA index keys and n-gram
// convolution state.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "runtime/datapath/pinned.h"
#include "llm/model.h"

namespace korat::llm {

namespace {
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// a chat's next turn, an agent's next step: what is expected of an entry nobody has come back to yet. One restore a
// minute, less likely the longer it waits (seconds), for the last few entries only (more are many users' first turns)
constexpr double kNextTurn = 1.0 / 60.0, kNextTurnFades = 120.0;
constexpr int kNextTurns = 4;
}  // namespace

void Model::prefix_init() {
  const size_t cb = c_.conv_bytes(), rb = c_.rec_bytes();
  state_b_ = c_.chonk.on ? chonk_snapshot_bytes() : (size_t)c_.n_linear() * (cb + rb);
  if (qsa_kc_.size()) state_b_ += (size_t)c_.n_attn() * (cap_ / c_.idx_ratio * c_.idx_dim + kern::QSA_TAIL * (c_.idx_dim + c_.rot_dim)) * 4;
  if (mtp_) state_b_ += (size_t)c_.width() * 4;
  if (draft_) state_b_ += (size_t)2 * draft_->c.layers * draft_->ring * draft_->page_bytes();
  for (auto& L : layers_)
    if (L.ple) state_b_ += (size_t)3 * c_.ngram * c_.width() * 4;
  if (getenv("KORAT_PREFIX_RAM_GB")) o_.prefix_ram = (int64_t)(atof(getenv("KORAT_PREFIX_RAM_GB")) * (int64_t(1) << 30));
  if (o_.prefix_ram == 0 || npages_ == 0) return;
  if (state_b_) {
    // --prefix-ram-gb caps the pool; it starts at what RAM allows now (at most 1 GB) and follows the system's RAM
    pmax_ = o_.prefix_ram > 0 ? (int)std::min<size_t>((size_t)o_.prefix_ram / state_b_, 1024) : 1024;
    if (pmax_ < 2) {
      LOGI("prefix cache: off (%.0f MB of RAM for state snapshots of %.0f MB)", o_.prefix_ram / 1e6, state_b_ / 1e6);
      return;
    }
    // (experts that do not fit VRAM want the same RAM: a few snapshots to start with)
    const size_t first = moe_ ? std::min((size_t)1 << 30, 4 * state_b_) : (size_t)1 << 30;
    if (!pslots_.init(state_b_, pmax_, first)) {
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
      for (int pg : p.wpages) win_unref(pg);
      p = Prefix();
      pst_.evictions++;
    }
}

void Model::state_copy(int s, int n, uint8_t* host, bool save) {
  // (rows of `w` bytes: `h` of them, `dp` apart on the device; `hp` in the buffer)
  auto copy = [&](uint8_t* dev, size_t dp, size_t hp, size_t w, size_t h) {
    if (w && h) {
      if (save) HIP_CHECK(hipMemcpy2DAsync(host, hp, dev, dp, w, h, hipMemcpyDeviceToHost, st_main()));
      else HIP_CHECK(hipMemcpy2DAsync(dev, dp, host, hp, w, h, hipMemcpyHostToDevice, st_main()));
    }
    host += hp * h;
  };
  if (c_.chonk.on) return chonk_snapshot(s, host, save);
  const size_t cb = c_.conv_bytes(), rb = c_.rec_bytes();
  const size_t nl = c_.n_linear(), na = c_.n_attn(), ns = slots_.size();
  copy(conv_.as<uint8_t>() + s * cb, ns * cb, cb, cb, nl);
  copy(rec_.as<uint8_t>() + s * rb, ns * rb, rb, rb, nl);
  if (qsa_kc_.size()) {
    // the keys of the groups complete at n, and the rows of the one that is not
    const size_t row = (size_t)c_.idx_dim * 4, kb = cap_ / c_.idx_ratio * row, tb = (size_t)kern::QSA_TAIL * (c_.idx_dim + c_.rot_dim) * 4;
    copy(qsa_kc_.as<uint8_t>() + s * kb, ns * kb, kb, n / c_.idx_ratio * row, na);
    copy(qsa_tail_.as<uint8_t>() + s * tb, ns * tb, tb, tb, na);
  }
  for (auto& L : layers_)
    if (L.ple) {
      const size_t pb = (size_t)3 * c_.ngram * c_.width() * 4;
      copy(L.ple->state.as<uint8_t>() + s * pb, pb, pb, pb, 1);
    }
  if (draft_) {
    const size_t pb = draft_->page_bytes(), sb = draft_->ring * pb;
    for (DBuf* d : {&draft_->k, &draft_->v}) copy(d->as<uint8_t>() + s * sb, ns * sb, sb, std::min(draft_->ring, (n + kern::KV_PAGE - 1) / kern::KV_PAGE) * pb, draft_->c.layers);
  }
  if (mtp_) {  // the last row waits for the token behind it, whatever that is here (its keys in a page others hold too are made once more: the same, or a little wrong for the guesses of those)
    const size_t rb = (size_t)c_.width() * 4;
    Slot& sl = slots_[s];
    if (!save) {
      sl.last = {std::make_shared<DBuf>(rb), 0, kNoToken};
      sl.wait.assign(1, sl.last);
    }
    copy(sl.last.x->as<uint8_t>() + sl.last.row * rb, rb, rb, rb, 1);
  }
}

int Model::fork(int from) {
  if (win_.window || c_.ssm.on) return -1;
  const int P = kern::KV_PAGE, n = slots_.at(from).len, full = n / P;
  if (n % P && free_pages_.empty()) prefix_evict(1);
  if (n % P && free_pages_.empty()) return -1;
  settle(from);
  if (draft_) as_steps(false), draft_flush({from});
  const int s = alloc_slot();
  if (s < 0) return -1;
  Slot &a = slots_[from], &b = slots_[s];
  for (int i = 0; i < full; i++) share_page(s, a.pages[i]);
  if (n % P) copy_page(s, a.pages[full]);
  const size_t cb = c_.conv_bytes(), rb = c_.rec_bytes(), ns = slots_.size();
  auto copy = [&](const DBuf& d, size_t b, size_t pitch, size_t w, size_t h) {  // (h rows of w bytes, pitch apart; a slot's first b apart)
    if (w && h) HIP_CHECK(hipMemcpy2DAsync((uint8_t*)d.get() + s * b, pitch, (uint8_t*)d.get() + from * b, pitch, w, h, hipMemcpyDeviceToDevice, st_main()));
  };
  copy(conv_, cb, ns * cb, cb, c_.n_linear());
  copy(rec_, rb, ns * rb, rb, c_.n_linear());
  if (qsa_kc_.size()) {
    const size_t row = (size_t)c_.idx_dim * 4, kb = cap_ / c_.idx_ratio * row, tb = (size_t)kern::QSA_TAIL * (c_.idx_dim + c_.rot_dim) * 4;
    copy(qsa_kc_, kb, ns * kb, n / c_.idx_ratio * row, c_.n_attn());
    copy(qsa_tail_, tb, ns * tb, tb, c_.n_attn());
  }
  for (auto& L : layers_)
    if (L.ple) {
      const size_t pb = (size_t)3 * c_.ngram * c_.width() * 4;
      copy(L.ple->state, pb, pb, pb, 1);
      L.ple->ctx[s] = L.ple->ctx[from];
    }
  b.len = n;
  b.turn = a.turn;
  b.prompt = a.prompt;
  b.lora = a.lora;
  if (draft_) {
    const size_t sb = draft_->ring * draft_->page_bytes();
    for (const DBuf* d : {&draft_->k, &draft_->v}) copy(*d, sb, ns * sb, std::min(draft_->ring, (n + P - 1) / P) * draft_->page_bytes(), draft_->c.layers);
  }
  b.wait = a.wait;
  b.last = a.last;
  return s;
}

// slot s's next page: one somebody else holds too, or a copy of it
void Model::share_page(int s, int pg) {
  page_ref_[pg]++;
  dirty_idx_.push_back(s * maxp_ + (int)slots_[s].pages.size());
  dirty_val_.push_back(pg);
  slots_[s].pages.push_back(pg);
}
void Model::copy_page(int s, int pg) {
  if (free_pages_.empty()) FAIL("no free page");
  const int q = free_pages_.back();
  free_pages_.pop_back();
  page_ref_[q] = 1;
  const size_t pb = full_page_bytes(), lb = (size_t)npages_ * pb;
  if (n_full_ && kram_.p) {  // (in RAM: the passes that write it have to be over)
    sync();
    for (uint8_t* p : {kram_.p, vram_.p})
      for (int l = 0; l < n_full_; l++) memcpy(p + l * lb + (size_t)q * pb, p + l * lb + (size_t)pg * pb, pb);
  }
  if (c_.chonk.on) chonk_page_copy(pg, q);
  else if (n_full_) for (DBuf* pool : {&kpool_, &vpool_})
    if (pool->size())  // (latent rows: no V pool)
      HIP_CHECK(hipMemcpy2DAsync(pool->as<uint8_t>() + (size_t)q * pb, lb, pool->as<uint8_t>() + (size_t)pg * pb, lb, pb, n_full_, hipMemcpyDeviceToDevice, st_main()));
  dirty_idx_.push_back(s * maxp_ + (int)slots_[s].pages.size());
  dirty_val_.push_back(q);
  slots_[s].pages.push_back(q);
}


// behind them
void Model::stretch(int s, int n) {
  const int P = kern::KV_PAGE, by = (n - slots_.at(s).len) / P;
  if (by <= 0) return;
  if (slots_[s].len % P || (n_full_ && slots_[s].pages.empty()) || c_.n_linear()) FAIL("stretch: a sequence of whole pages, no recurrent states");
  if (n_full_ && by > free_pages()) FAIL("stretch: %d pages, %d are free", by, (int)free_pages());
  const std::vector<int> have = slots_[s].pages;
  for (int i = 0; n_full_ && i < by; i++) copy_page(s, have[i % have.size()]);
  slots_[s].wfirst += by;
  for (size_t i = 0; i < slots_[s].wpages.size(); i++) win_.dirty_idx.push_back(s * maxp_ + slots_[s].wfirst + (int)i), win_.dirty_val.push_back(slots_[s].wpages[i]);
  slots_[s].len += by * P;
}

void Model::set_lora(int s, const std::vector<float>& v) {
  if (!v.empty() && (!lora_ || (int)v.size() != lora_->slots())) FAIL("%zu strengths for %d adapters", v.size(), lora_ ? lora_->slots() : 0);
  slots_.at(s).lora = std::all_of(v.begin(), v.end(), [](float x) { return x == 0.f; }) ? std::vector<float>() : v;
}

Model::PrefixHit Model::prefix_lookup(const std::vector<int>& tokens, const std::vector<uint64_t>& key) const {
  std::vector<float> v = lora_ ? lora_->usual() : std::vector<float>();
  if (std::all_of(v.begin(), v.end(), [](float x) { return x == 0.f; })) v.clear();  // (as set_lora has it)
  return prefix_lookup(tokens, v, key);
}
Model::PrefixHit Model::prefix_lookup(const std::vector<int>& tokens, const std::vector<float>& lora, const std::vector<uint64_t>& key) const {
  PrefixHit h;
  if (!prefix_on_) return h;
  std::lock_guard<std::recursive_mutex> g(pmu_);
  for (int e = 0; e < (int)prefix_.size(); e++) {
    const Prefix& p = prefix_[e];
    const int n = (int)p.tokens.size();
    if (!p.live || p.dropped || n <= h.n || n >= (int)tokens.size() || p.lora != lora) continue;
    if (memcmp(p.tokens.data(), tokens.data(), (size_t)n * sizeof(int)) == 0 && p.key == (key.empty() ? 0 : key[n - 1])) {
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
  for (int i = 0; i < full; i++) share_page(s, p.pages[i]);
  if (n % P) copy_page(s, p.pages[full]);  // (this sequence writes its own positions into it)
  if (win_.window) win_restore(s, n, p.wpages, p.wfirst);
  if (p.buf >= 0) {
    state_copy(s, n, pslots_.data(p.buf), false);
    HIP_CHECK(hipEventRecord(pslots_.event(p.buf), st_main()));
  }
  size_t k = 0;
  for (auto& L : layers_)
    if (L.ple) L.ple->ctx[s] = p.ngram[k++];
  sl.len = n;
  p.used = ++prefix_clock_;
  p.t = now_ns();
  pst_.hits++;
  pst_.hit_tokens += n;
  ppin_ = -1;
  const int64_t t = p.t;
  if (phit_t_ && t > phit_t_) phit_rate_ = 0.8 * phit_rate_ + 0.2 * (1e9 / (double)(t - phit_t_));
  phit_t_ = t;
}

uint64_t Model::prefix_save(int s, const std::vector<int>& tokens, uint64_t key) {
  if (!prefix_on_) return 0;
  std::lock_guard<std::recursive_mutex> g(pmu_);
  prefix_reap();
  const Slot& sl = slots_[s];
  const int n = (int)tokens.size();
  if (n <= 0 || sl.len != n) return 0;
  settle(s);
  if (draft_) as_steps(false), draft_flush({s});
  for (auto& p : prefix_)
    if (p.live && !p.dropped && (int)p.tokens.size() == n && p.tokens == tokens && p.lora == sl.lora && p.key == key) {
      p.used = ++prefix_clock_;
      p.t = now_ns();
      return p.id;
    }
  int buf = -1;
  if (state_b_) {
    while ((buf = pslots_.take()) < 0) {
      int lru = -1;
      for (int e = 0; e < (int)prefix_.size(); e++)
        if (prefix_[e].live && prefix_[e].buf >= 0 && e != ppin_ && (lru < 0 || prefix_[e].used < prefix_[lru].used)) lru = e;
      pslots_.want();  // more slots would have kept it
      if (lru < 0) return 0;
      prefix_drop(lru);
    }
    state_copy(s, n, pslots_.data(buf), true);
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
  p.key = key;
  p.pages.assign(sl.pages.begin(), sl.pages.begin() + (n + kern::KV_PAGE - 1) / kern::KV_PAGE);
  for (int pg : p.pages) page_ref_[pg]++;
  p.wpages = sl.wpages;
  p.wfirst = sl.wfirst;
  for (int pg : p.wpages) win_.ref[pg]++;
  p.buf = buf;
  p.lora = sl.lora;
  for (auto& L : layers_)
    if (L.ple) p.ngram.push_back(L.ple->ctx[s]);
  p.used = ++prefix_clock_;
  p.t = now_ns();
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
  for (int pg : p.wpages) win_unref(pg);
  if (p.buf >= 0) pslots_.put(p.buf);
  p = Prefix();
  pst_.evictions++;
}

void Model::prefix_evict(int64_t want_free, int keep) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  prefix_reap();
  while ((int64_t)free_pages_.size() < want_free)
    if (!evict_lru(keep)) return;
}

bool Model::evict_lru(int keep) {
  int lru = -1;
  for (int e = 0; e < (int)prefix_.size(); e++)
    if (prefix_[e].live && e != keep && (lru < 0 || prefix_[e].used < prefix_[lru].used)) lru = e;
  if (lru < 0) return false;
  prefix_drop(lru);
  return true;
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
// an entry's worth: restores per second spread over the entries, fading while no restore comes (or, of the latest ones,
// what a next turn is expected to be) x the prefill its snapshot saves (its tokens at the speed measured here,
// KORAT_PREFILL_TPS overrides); per byte of the snapshot
double Model::prefix_value(const Prefix& p) const {
  static const double fixed = getenv("KORAT_PREFILL_TPS") ? atof(getenv("KORAT_PREFILL_TPS")) : 0;
  const double tps = fixed > 0 ? fixed : pfill_tps_ > 0 ? pfill_tps_ : 3000.0;
  int live = 0, newer = 0;
  for (const Prefix& q : prefix_)
    if (q.live && !q.dropped) {
      live++;
      newer += q.used > p.used;
    }
  const int64_t t = now_ns();
  const double idle = phit_t_ ? (t - phit_t_) / 1e9 : 1e9;
  double rate = phit_rate_ * std::exp(-idle / 60.0) / std::max(1, live);
  if (newer < kNextTurns) rate = std::max(rate, kNextTurn * std::exp(-(t - p.t) / 1e9 / kNextTurnFades));
  return rate * ((double)p.tokens.size() / tps) / (double)state_b_;
}

void Model::prefix_speed(int tokens, double ms) {
  std::lock_guard<std::recursive_mutex> g(pmu_);
  const double tps = tokens * 1000.0 / std::max(ms, 0.01);
  pfill_tps_ = pfill_tps_ > 0 ? 0.8 * pfill_tps_ + 0.2 * tps : tps;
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
