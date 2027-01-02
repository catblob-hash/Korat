#include "runtime/datapath/stack.h"
#include <algorithm>
#include <numeric>
#include <set>
#include "runtime/datapath/uploader.h"
#include "runtime/datapath/worth.h"

namespace korat::datapath {

static std::vector<int> spread(int n, int L) {
  std::vector<int> s;
  for (int i = 0; i < n; i++) s.push_back(std::min(L - 1, (int)((i + 0.5) * L / n)));
  return s;
}

std::vector<int> UnitStack::plan(const std::vector<size_t>& unit_bytes, const Fit& f) {
  return plan_group({unit_bytes}, {1.0}, f)[0];
}

std::vector<std::vector<int>> UnitStack::plan_group(const std::vector<std::vector<size_t>>& per,
                                                    const std::vector<double>& uses, const Fit& f) {
  const int S = (int)per.size();
  std::vector<std::vector<int>> out(S);
  std::vector<int> order(S);
  std::iota(order.begin(), order.end(), 0);
  // (of two that run equally often the larger one: its streamed units lie further apart in the pass)
  std::vector<size_t> sum(S);
  for (int s = 0; s < S; s++) sum[s] = std::accumulate(per[s].begin(), per[s].end(), (size_t)0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return uses[a] != uses[b] ? uses[a] < uses[b] : sum[a] > sum[b]; });
  if (f.force >= 0) {  // tests / debug: that many units of the stack used least, spread
    const int s = order[0];
    out[s] = spread(std::min(f.force, (int)per[s].size()), (int)per[s].size());
    return out;
  }
  size_t total = 0;
  for (auto& v : per)
    for (size_t n : v) total += n;
  if (f.free >= f.reserve + total) return out;  // the margin is kept only when streaming
  const size_t lanes = CodedLink::vram();  // ... and what brings the streamed units in
  if (f.least && S == 1) {
    const int L = (int)per[0].size();
    for (int n = 1; n <= std::min(L, 2) && !f.exact; n++) {  // (as below)
      size_t o = 0, mx = 0;
      for (int i : spread(n, L)) o += per[0][i], mx = std::max(mx, per[0][i]);
      if (f.reserve + f.margin + (total - o) + lanes + 2 * mx <= f.free) {
        LOGW("%s: %d unit(s) over the VRAM budget; keeping all resident", f.what, n);
        return out;
      }
    }
    size_t least = SIZE_MAX;
    for (size_t cap : std::set<size_t>(per[0].begin(), per[0].end()))
      for (int n = 1; n <= L; n++) {
        const std::vector<int> sp = spread_units(per[0], cap, n);
        size_t o = 0, mx = 0;
        for (int i : sp) o += per[0][i], mx = std::max(mx, per[0][i]);
        const bool fits = f.reserve + f.margin + (total - o) + lanes + 2 * mx <= f.free;
        if (fits && o < least) least = o, out[0] = sp;
        if (fits || (int)sp.size() < n) break;
      }
    if (least != SIZE_MAX) return out;
  }
  size_t gone = 0, slots = lanes;  // whole stacks streamed so far: their bytes, their two slots
  for (int oi = 0; oi < S; oi++) {
    const int s = order[oi];
    const int L = (int)per[s].size();
    for (int n = 1; n <= L; n++) {
      const std::vector<int> sp = spread(n, L);
      size_t o = 0, mx = 0;
      for (int i : sp) {
        o += per[s][i];
        mx = std::max(mx, per[s][i]);
      }
      if (f.reserve + f.margin + (total - gone - o) + slots + 2 * mx <= f.free) {
        if (oi == 0 && n <= 2 && !f.exact) {
          LOGW("%s: %d unit(s) over the VRAM budget; keeping all resident", f.what, n);
          return std::vector<std::vector<int>>(S);
        }
        out[s] = sp;
        return out;
      }
    }
    out[s] = spread(L, L);  // all of it and still short: the next stack too
    if (oi + 1 == S) {
      size_t mx = 0;
      for (size_t n : per[s]) mx = std::max(mx, n);
      const size_t need = f.reserve + f.margin + slots + 2 * mx;
      if (need > f.free)
        LOGW("%s: %.2f GiB short of VRAM even with every unit streamed", f.what, (need - f.free) / 1073741824.0);
      return out;
    }
    size_t mx = 0;
    for (size_t n : per[s]) {
      gone += n;
      mx = std::max(mx, n);
    }
    slots += 2 * mx;
  }
  return out;  // every unit streamed
}

void UnitStack::begin(std::shared_ptr<UnitSource> src, const std::vector<int>& streamed, bool keep_ram) {
  src_ = std::move(src);
  keep_ram_ = keep_ram;
  next_ = 0;
  plan_.assign(src_->units(), -1);
  for (size_t i = 0; i < streamed.size(); i++) plan_[streamed[i]] = (int)i;
  moving_.clear();
  std::vector<size_t> sizes(streamed.size());
  if (keep_ram && src_->can_reload())
    for (size_t i = 0; i < streamed.size(); i++) sizes[i] = src_->image_bytes(streamed[i]);
  ws_.expect(sizes, src_->busy(), src_->can_reload() ? src_->stored() : rate::kCoded);  // (the spill file's are coded)
}

// the oldest of the streamed units in VRAM: coded, and out
void UnitStack::move_out() {
  auto [u, b] = std::move(moving_.front());
  moving_.pop_front();
  b->wait();
  if (!src_->can_reload())
    if (UploadBatch* all = UploadBatch::current()) all->wait();  // (a source whose units load in one go: with a resident one)
  if (!ws_.demote_unit(u)) LOGW("%s: no room outside VRAM for unit %d, it stays", ws_.host_name(), u);
}

void UnitStack::load(int u) {
  if (u != next_ || u >= (int)plan_.size()) FAIL("%s: unit %d loaded out of order", ws_.host_name(), u);
  next_++;
  std::vector<WeightStream::Part> parts;
  auto back_to_back = [&](const std::vector<size_t>& sizes) {  // the parts' buffers one after another, 256-aligned
    size_t o = 0;
    for (size_t k = 0; k < parts.size(); k++) {
      parts[k].off = o;
      parts[k].bytes = sizes[k];
      o = align_up(o + sizes[k], 256);
    }
    return o;
  };
  auto own_sizes = [&] {
    std::vector<size_t> s;
    for (auto& p : parts) s.push_back(p.own->size());
    return s;
  };
  const int s = plan_[u];
  const bool early = src_->can_reload() && src_->early(u);
  if (s < 0) {  // resident
    std::shared_ptr<UploadBatch> batch;
    if (early) {
      batch = std::make_shared<UploadBatch>();
      batch->rank = u;
      UploadBatch::Use use(*batch);
      src_->load(u);
    } else {
      src_->load(u);
    }
    parts = src_->parts(u);
    const size_t b = back_to_back(own_sizes());
    ws_.add(std::move(parts), b);
    if (batch) ws_.coming(u, std::move(batch));
    return;
  }
  const size_t want = src_->can_reload() ? src_->image_bytes(u) : 0;
  if (src_->can_reload() && (early || !keep_ram_ || (want && HostMem::get().room(want) < want))) {  // read from the model file on use
    const std::vector<size_t> sizes = src_->load_meta(u);
    parts = src_->parts(u);
    if (sizes.empty()) {
      ws_.add_file(std::move(parts));
    } else {
      const size_t b = back_to_back(sizes);
      ws_.add_file(std::move(parts), b);
    }
    return;
  }
  if (moving_.size() == 2) move_out();
  auto batch = std::make_unique<UploadBatch>();
  {
    UploadBatch::Use use(*batch);
    src_->load(u);
  }
  parts = src_->parts(u);
  const size_t b = back_to_back(own_sizes());
  ws_.add(std::move(parts), b);
  moving_.emplace_back(u, std::move(batch));
}

void UnitStack::finish() {
  if (next_ != (int)plan_.size()) FAIL("%s: %d of %zu units loaded", ws_.host_name(), next_, plan_.size());
  while (!moving_.empty()) move_out();
  if (!src_->can_reload()) {
    src_.reset();  // its job is done (it may point into the load's file)
  } else {
    std::shared_ptr<UnitSource> src = src_;
    ws_.set_reload([src](int u, std::vector<DBuf>& out) { src->reload(u, out); },
                   [src](int u, uint8_t* dst, const std::vector<size_t>& off) { src->read_rows(u, dst, off); },
                   keep_ram_);
    for (int u = 0; u < (int)plan_.size(); u++)
      if (src_->direct(u)) ws_.set_direct(u);
  }
  ws_.start();
}

void UnitStack::clear() {
  moving_.clear();
  ws_.clear();
  src_.reset();
  plan_.clear();
  next_ = 0;
}

}  // namespace korat::datapath
