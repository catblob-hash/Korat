#include "runtime/datapath/stack.h"
#include <algorithm>
#include <numeric>
#include "runtime/datapath/uploader.h"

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
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return uses[a] < uses[b]; });
  if (f.force >= 0) {  // tests / debug: that many units of the stack used least, spread
    const int s = order[0];
    out[s] = spread(std::min(f.force, (int)per[s].size()), (int)per[s].size());
    return out;
  }
  size_t total = 0;
  for (auto& v : per)
    for (size_t n : v) total += n;
  if (f.free >= f.reserve + total) return out;  // the margin is kept only when streaming
  size_t gone = 0, slots = 0;  // whole stacks streamed so far: their bytes, their two slots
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
        if (oi == 0 && n <= 2) {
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
  off_.clear();
  bytes_ = 0;
  if (!streamed.empty() && keep_ram) {
    off_ = src_->layout(streamed, bytes_);
    if (!off_.empty()) {  // the RAM images, pinned on a background thread while the load reads (what the host spares)
      pin_ = std::make_unique<PinnedPrealloc>();
      pin_->start(bytes_, (int)streamed.size());
    }
  }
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
  if (s < 0) {  // resident
    src_->load(u, nullptr, {});
    parts = src_->parts(u);
    const size_t b = back_to_back(own_sizes());
    ws_.add(std::move(parts), b, nullptr);
    return;
  }
  if (!off_.empty()) {  // known layout: straight into its RAM image while the host spares one
    if (uint8_t* h = (uint8_t*)pin_->try_take(s)) {
      src_->load(u, h, off_);
      parts = src_->parts(u);
      for (size_t k = 0; k < parts.size(); k++) {
        parts[k].off = off_[k];
        parts[k].bytes = (k + 1 < parts.size() ? off_[k + 1] : bytes_) - off_[k];
      }
      ws_.add(std::move(parts), bytes_, h);
      return;
    }
  }
  if (src_->can_reload() && (!keep_ram_ || !off_.empty())) {  // read from the model file on use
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
  // into VRAM, then out (a RAM image, or the spill file)
  src_->load(u, nullptr, {});
  if (UploadBatch* b = UploadBatch::current()) b->wait();  // its copies landed before they are copied out
  parts = src_->parts(u);
  const size_t b = back_to_back(own_sizes());
  ws_.add(std::move(parts), b, nullptr);
  ws_.demote_unit(u);
}

void UnitStack::finish() {
  if (next_ != (int)plan_.size()) FAIL("%s: %d of %zu units loaded", ws_.host_name(), next_, plan_.size());
  pin_.reset();  // buffers not taken go back
  if (!src_->can_reload()) {
    src_.reset();  // its job is done (it may point into the load's file)
  } else {
    std::shared_ptr<UnitSource> src = src_;
    ws_.set_reload([src](int u, std::vector<DBuf>& out) { src->reload(u, out); },
                   [src](int u, uint8_t* dst, bool device, const std::vector<size_t>& off) { src->read_rows(u, dst, device, off); },
                   keep_ram_);
    for (int u = 0; u < (int)plan_.size(); u++)
      if (src_->direct(u)) ws_.set_direct(u);
  }
  ws_.start();
}

void UnitStack::clear() {
  ws_.clear();
  pin_.reset();
  src_.reset();
  plan_.clear();
  off_.clear();
  bytes_ = 0;
  next_ = 0;
}

}  // namespace korat::datapath
