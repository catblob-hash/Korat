// Layers with a sliding window: a query at position t sees the keys max(0, t - W + 1) .. t. Their K / V pages are a pool of their own, held at
// their absolute places in a page table of its own; what the next token of a sequence cannot see goes back to the pool after each pass. A saved prefix
// of n tokens holds the pages a token at n sees, so sequences go on from it as from any other. The attention: arch/llm_win.h.
#include <algorithm>
#include "arch/llm_win.h"
#include "llm/model.h"
#include "llm/rows.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn_win.h"
#include "runtime/seg.h"

namespace korat::llm {

namespace {
constexpr int P = kern::KV_PAGE;
constexpr int kChunkPages = 512 / P;  // pages beside the windows with which a prefill goes on at a reasonable pace
}  // namespace

void Model::win_kind() {
  win_ = WinKind();
  if (!c_.n_windowed()) return;
  win_.window = c_.window;
  win_.kv_heads = c_.kv_heads;
  win_.D = c_.head_dim;
  for (int l = 0; l < c_.layers; l++) win_.layers += c_.is_windowed(l);
  if (o_.encoder) win_.layers = 1;  // (nobody comes back to a layer's K / V)
}

int Model::own_full() const {
  int n = 0;
  for (int l : c_.visits()) n += c_.has_attn(l) && !c_.is_windowed(l);
  return o_.encoder ? std::min(n, 1) : n + tower_layers();
}

// the attention layers' places in the two pools; the count in the first
int Model::place_kv() {
  int n[2] = {0, 0};
  for (int l = 0; l < c_.layers; l++) {
    if (!c_.has_attn(l)) continue;
    const bool w = c_.is_windowed(l);
    layers_[l].win = w;
    if (o_.encoder) layers_[l].attn_idx = 0, n[w] = 1;
    else layers_[l].attn_idx = n[w]++;
  }
  return n[0];
}

int Model::win_hold() const { return std::min(maxp_ ? maxp_ : INT32_MAX, (win_.window + P - 1) / P + 1); }
size_t Model::win_page_bytes() const { return (size_t)win_.layers * 2 * win_.kv_heads * win_.D * P * 2; }
size_t Model::win_min_bytes() const {
  return win_.window ? (size_t)(std::min<int64_t>((win_.window + P - 1) / P + 1, (o_.max_ctx + P - 1) / P) + kChunkPages) * win_page_bytes() : 0;
}

// room: bytes for both pools; page_b: of a page of the layers without a window, np: how many that alone would be. Both get what lets one sequence
// run, then the same share of what they would like: this one a window for every slot, a chunk of 2048 and 8 saved prefixes
int64_t Model::win_alloc(size_t room, size_t page_b, int64_t np) {
  const size_t wb = win_page_bytes();
  const int64_t slots = (int64_t)slots_.size(), hold = win_hold();
  const int64_t w0 = std::min<int64_t>(hold + kChunkPages, maxp_ + 1), w1 = std::max(w0, std::min<int64_t>((slots + 8) * hold + 2048 / P + slots, (int64_t)maxp_ * (slots + 8)));
  np = std::min(np, (int64_t)maxp_ * slots);
  int64_t nw = w1;
  if (o_.kv_tokens <= 0 && (double)w1 * wb + (double)np * page_b > (double)room) {
    const int64_t p0 = std::min<int64_t>(np, maxp_), p1 = (int64_t)maxp_ * slots;
    const double least = (double)w0 * wb + (double)p0 * page_b, all = (double)w1 * wb + (double)p1 * page_b;
    const double f = std::min(1.0, std::max(0.0, ((double)room - least) / std::max(1.0, all - least)));
    nw = w0 + (int64_t)((w1 - w0) * f);
    np = p0 + (int64_t)((p1 - p0) * f);
    if ((double)nw * wb + (double)np * page_b > (double)room) {  // (not even the least of both: the pages of the other pool give way)
      nw = w0;
      np = page_b ? (int64_t)(((double)room - (double)nw * wb) / page_b) : np;
    }
  } else if (o_.kv_tokens > 0) {
    nw = std::max(w0, std::min<int64_t>(w1, (int64_t)(std::max(0.0, (double)room - (double)np * page_b) / std::max<size_t>(1, wb))));  // (what the other pool, taken next, leaves)
  }
  if ((double)nw * wb > (double)room && o_.kv_tokens <= 0) FAIL("no VRAM left for the K / V of the windowed layers (%.0f MB)", (double)nw * wb / 1e6);
  win_.np = nw;
  const size_t lb = (size_t)nw * win_.kv_heads * win_.D * P * 2;
  win_.k = DBuf((size_t)win_.layers * lb, false);
  win_.v = DBuf((size_t)win_.layers * lb, false);
  win_.k.zero();
  win_.v.zero();
  win_.ptab = DBuf((size_t)slots * maxp_ * 4, false);
  win_.ptab.zero();
  win_.free.clear();
  for (int64_t p = nw - 1; p >= 0; p--) win_.free.push_back((int)p);
  win_.ref.assign(nw, 0);
  return np;
}

void Model::win_log() const {
  if (win_.window)
    LOGI("windows of %d keys on %d layers: %.0f MB of K / V (%d pages a sequence of %lld)", win_.window, win_.layers, (win_.k.size() + win_.v.size()) / 1e6,
         win_hold(), (long long)win_.np);
}

int Model::win_needed(const Slot& s, int n) const {
  return std::max(0, (s.len + n + P - 1) / P - s.wfirst - (int)s.wpages.size());
}

bool Model::fits(int s, int n) const {
  return pages_needed(s, n) <= free_pages() && (!win_.window || win_needed(slots_[s], n) <= (int)win_.free.size());
}
void Model::make_room(int s, int n) {
  if (pages_needed(s, n) > free_pages()) prefix_evict(pages_needed(s, n));
  std::lock_guard<std::recursive_mutex> g(pmu_);
  while (win_.window && win_needed(slots_[s], n) > (int)win_.free.size())
    if (!evict_lru(-1)) return;
}
bool Model::window_fits(int running) const {
  return !win_.window || !running || (int64_t)(running + 1) * win_hold() + kChunkPages <= win_.np;
}

void Model::win_take(int s, int n) {
  Slot& sl = slots_[s];
  const int need = win_needed(sl, n);
  if (need > (int)win_.free.size()) make_room(s, n);
  if (need > (int)win_.free.size()) FAIL("K / V pool of the windowed layers exhausted (%d pages needed, %zu free)", need, win_.free.size());
  for (int i = 0; i < need; i++) {
    const int p = win_.free.back();
    win_.free.pop_back();
    win_.ref[p] = 1;
    win_.dirty_idx.push_back(s * maxp_ + sl.wfirst + (int)sl.wpages.size());
    win_.dirty_val.push_back(p);
    sl.wpages.push_back(p);
  }
}

void Model::win_send(Rows& R) {
  if (win_.dirty_idx.empty()) return;
  R.put(R.wt_idx, win_.dirty_idx);
  R.put(R.wt_val, win_.dirty_val);
  R.wt_n = (int)win_.dirty_idx.size();
  win_.dirty_idx.clear();
  win_.dirty_val.clear();
}

void Model::win_unref(int p) {
  if (--win_.ref[p] == 0) win_.free.push_back(p);
}

// after a pass: the next token, at position len, sees the keys from len - W + 1 on (behind a run: the least length `accept` can leave, or what it takes back would miss its first keys)
void Model::win_slide(Slot& s, int len) {
  const int first = std::max(0, len - win_.window + 1) / P, k = std::min((int)s.wpages.size(), first - s.wfirst);
  if (k <= 0) return;
  for (int i = 0; i < k; i++) win_unref(s.wpages[i]);
  s.wpages.erase(s.wpages.begin(), s.wpages.begin() + k);
  s.wfirst += k;
}

void Model::win_free(Slot& s) {
  for (auto it = s.wpages.rbegin(); it != s.wpages.rend(); ++it) win_unref(*it);
  s.wpages.clear();
  s.wfirst = 0;
}

// slot s goes on from a saved prefix of n tokens: its whole pages are shared, of the last, partial one it gets a copy (as prefix_restore)
void Model::win_restore(int s, int n, const std::vector<int>& pages, int first) {
  Slot& sl = slots_[s];
  sl.wfirst = first;
  auto put = [&](int pg) {
    win_.dirty_idx.push_back(s * maxp_ + sl.wfirst + (int)sl.wpages.size());
    win_.dirty_val.push_back(pg);
    sl.wpages.push_back(pg);
  };
  for (int i = 0; i < (int)pages.size(); i++) {
    if ((first + i + 1) * P <= n) {
      win_.ref[pages[i]]++;
      put(pages[i]);
      continue;
    }
    if (win_.free.empty()) {
      int self = -1;
      for (int e = 0; e < (int)prefix_.size(); e++)
        if (prefix_[e].live && &prefix_[e].wpages == &pages) self = e;
      while (win_.free.empty())
        if (!evict_lru(self)) FAIL("prefix_restore: no free page in the windowed layers' pool");
    }
    const int q = win_.free.back();
    win_.free.pop_back();
    win_.ref[q] = 1;
    const size_t pb = (size_t)win_.kv_heads * P * win_.D * 2, lb = (size_t)win_.np * pb;
    for (DBuf* pool : {&win_.k, &win_.v})
      HIP_CHECK(hipMemcpy2DAsync(pool->as<uint8_t>() + (size_t)q * pb, lb, pool->as<uint8_t>() + (size_t)pages[i] * pb, lb, pb, win_.layers,
                                 hipMemcpyDeviceToDevice, st_main()));
    put(q);
  }
}

kern::KvPages Model::kv_of(const Layer& L) const {
  if (!L.win) return kv_layer(L.attn_idx);
  kern::KvPages k;
  const size_t le = (size_t)win_.np * win_.kv_heads * P * win_.D;
  k.k = const_cast<bf16_t*>(win_.k.as<bf16_t>()) + (size_t)L.attn_idx * le;
  k.v = const_cast<bf16_t*>(win_.v.as<bf16_t>()) + (size_t)L.attn_idx * le;
  k.ptab = win_.ptab.as<int>();
  k.maxp = maxp_;
  k.kv_heads = win_.kv_heads;
  return k;
}

void Model::attn_rows(const AttnW& w, const bf16_t* q, bf16_t* out, const Rows& R, bool steps) {
  const int64_t nq = (int64_t)w.heads * w.D;
  auto plan = [&](int r0, int n, int max_len, int seqs, bool one = false) {
    kern::AttnDecW a;
    a.one = one;
    a.q = q + (int64_t)r0 * nq; a.ldq = nq; a.kv = w.kv;
    a.slot = R.d_slot.as<int>() + r0; a.len = R.d_len.as<int>() + r0;
    a.items = n; a.heads = w.heads; a.D = w.D; a.max_len = max_len; a.scale = w.scale; a.window = w.window; a.seqs = seqs;
    a.out = out + (int64_t)r0 * nq; a.ldo = nq;
    sched::attn_dec_w_plan(a);
    return a;
  };
  auto step = [&](kern::AttnDecW a) {
    DBuf scr(kern::attn_dec_d_scratch(a.items, a.heads, a.D, a.ns));
    a.scratch = scr.as<float>();
    if (!rt::seg_attn_decode_w(a)) kern::attn_decode_w(a, st_main());
  };
  const int seqs = R.runs.empty() ? 0 : R.n1 + (int)R.runs.size();
  if (R.n1) step(plan(0, R.n1, R.max_dec_len, seqs));
  for (auto& sg : R.runs)  // each row with the splits of a step of its own: those that have the same go together (behind a full window, all)
    for (int i = 0; i < sg.n;) {
      kern::AttnDecW a = plan(sg.r0 + i, 1, sg.start + i + 1, seqs, true);
      while (i + a.items < sg.n) {
        const kern::AttnDecW b = plan(sg.r0 + i, a.items + 1, sg.start + i + a.items + 1, seqs, true);
        if (b.ns != a.ns || b.ppw != a.ppw) break;
        a = b;
      }
      step(a);
      i += a.items;
    }
  for (size_t i = 0; i < R.pre.size() && !steps; i++) {
    const Rows::Seg& sg = R.pre[i];
    kern::AttnPreW a;
    a.q = q + (int64_t)sg.r0 * nq; a.ldq = nq;
    a.kv = w.kv; a.slot = sg.slot; a.start = sg.start; a.n = sg.n; a.heads = w.heads; a.D = w.D; a.scale = w.scale; a.window = w.window;
    a.out = out + (int64_t)sg.r0 * nq; a.ldo = nq;
    sched::attn_pre_w_plan(a);
    kern::attn_prefill_w(a, st_main());
  }
}

}  // namespace korat::llm
