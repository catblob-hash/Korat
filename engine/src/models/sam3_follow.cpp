#include "models/sam3_follow.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include "runtime/ops.h"

namespace korat {
namespace sam3 {

namespace {
struct Bits {  // a map's pixels above 0
  std::vector<uint64_t> w;
  int area = 0;
  Bits(const float* m, size_t n) : w((n + 63) / 64) {
    for (size_t i = 0; i < n; i++)
      if (m[i] > 0.f) { w[i / 64] |= uint64_t(1) << (i % 64); area++; }
  }
};
float overlap(const Bits& a, const Bits& b) {
  int c = 0;
  for (size_t i = 0; i < a.w.size(); i++) c += __builtin_popcountll(a.w[i] & b.w[i]);
  return (float)c / std::max(a.area + b.area - c, 1);
}
float inside(const Bits& a, const Bits& b) {  // over the smaller one
  int c = 0;
  for (size_t i = 0; i < a.w.size(); i++) c += __builtin_popcountll(a.w[i] & b.w[i]);
  return (float)c / std::max(std::min(a.area, b.area), 1);
}
std::vector<Bits> bits(const std::vector<float>& maps, int side) {
  const size_t n = (size_t)side * side;
  std::vector<Bits> r;
  for (size_t i = 0; i < maps.size() / n; i++) r.emplace_back(&maps[i * n], n);
  return r;
}
}  // namespace

void clean(float* map, int S, int most) {
  if (most <= 0) return;
  sam3::small_regions(map, S, S, false, most, 0.1f);
  int area = 0;
  for (int i = 0; i < S * S; i++) area += map[i] > 0.f;
  sam3::small_regions(map, S, S, true, std::min(area / 2, most), -0.1f);
}

Follower::Options Follower::options_for(bool multiplex) {
  Options o;
  if (!multiplex) return o;
  o.many = true;
  o.detect = 0.4f; o.fresh = o.first = 0.65f; o.close = 0.5f;
  o.border = 0.025f; o.confirm = 3; o.speck = 0;
  return o;
}
void Follower::start(const Options& o) {
  *this = Follower();
  o_ = o;
  o_.most = std::min(o.most, kern::kAreaMaps);
}

std::vector<int> Follower::keep(const std::vector<float>& score, const std::vector<float>& maps, int side) const {
  const std::vector<Bits> b = bits(maps, side);
  std::vector<int> order(score.size()), kept;
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return score[i] > score[j]; });
  for (int i : order)
    if (o_.twice <= 0.f || std::none_of(kept.begin(), kept.end(), [&](int k) { return (o_.many ? inside(b[k], b[i]) : overlap(b[k], b[i])) > o_.twice; })) kept.push_back(i);
  std::sort(kept.begin(), kept.end());
  return kept;
}

struct Follower::Frame {
  const Options& o;
  const std::vector<float>& score;
  const std::vector<uint8_t>& edge;
  const std::vector<Bits> seen;           // the detections' masks
  std::vector<Bits> held;                 // the objects'
  std::vector<float> like;                // [detections, objects]: how alike the two masks are

  Frame(const Options& o, const std::vector<float>& score, const std::vector<uint8_t>& edge, std::vector<Bits> s, std::vector<Bits> h)
      : o(o), score(score), edge(edge), seen(std::move(s)), held(std::move(h)), like(seen.size() * held.size(), 0.f) {
    for (size_t d = 0; d < seen.size(); d++)
      for (size_t k = 0; k < held.size() && !marked(d); k++) at(d, k) = o.many ? inside(seen[d], held[k]) : overlap(seen[d], held[k]);
  }
  float& at(size_t d, size_t k) { return like[d * held.size() + k]; }
  float at(size_t d, size_t k) const { return like[d * held.size() + k]; }
  bool marked(size_t d) const { return d < edge.size() && edge[d]; }
  bool belongs(size_t d, size_t k) const { return at(d, k) >= o.match; }
  // the object a detection is most alike to, the first of equals
  size_t nearest(size_t d) const { const auto row = like.begin() + d * held.size(); return std::max_element(row, row + held.size()) - row; }
  // does any detection come so near to the object?
  bool met(size_t k, float least) const {
    for (size_t d = 0; d < seen.size(); d++)
      if (at(d, k) >= least) return true;
    return false;
  }

  // detections that are none of the objects
  std::vector<int> strangers() const {
    std::vector<int> r;
    for (size_t d = 0; d < seen.size(); d++)
      if (held.empty() ? score[d] >= o.first : !marked(d) && score[d] >= o.fresh && !belongs(d, nearest(d))) r.push_back((int)d);
    return r;
  }

  // a detection close to several objects, or an object close to several detections, proves nothing: such a one is like nothing from here on
  void drop_doubtful() {
    std::vector<int> by_detection(seen.size()), by_object(held.size());
    for (size_t d = 0; d < seen.size(); d++)
      for (size_t k = 0; k < held.size(); k++)
        if (at(d, k) >= o.close) by_detection[d]++, by_object[k]++;
    for (size_t d = 0; d < seen.size(); d++)
      for (size_t k = 0; k < held.size(); k++)
        if (by_detection[d] > 1 || by_object[k] > 1) at(d, k) = 0.f;
  }

  // by object: the detection its memory is renewed from, or -1
  std::vector<int> renewers(const std::vector<Track>& tracks, const std::vector<int>& fresh) const {
    std::vector<int> r(held.size(), -1);
    if (held.empty()) return r;
    for (size_t d = 0; d < seen.size(); d++) {
      if (marked(d) || score[d] < o.sure || std::binary_search(fresh.begin(), fresh.end(), (int)d)) continue;
      const size_t k = nearest(d);
      const float object = tracks[k].object, certain = o.many ? 1.f / (1.f + std::exp(-object)) : object;
      if (at(d, k) >= o.close && certain > 0.8f) r[k] = (int)d;
    }
    return r;
  }
};

// ids for the new ones, as many as there is room for: the best then
void Follower::admit(int at, const std::vector<float>& score, size_t objects, Plan& p) {
  const size_t room = (size_t)std::max(o_.most - (int)objects, 0);
  if (p.fresh.size() > room) {
    std::stable_sort(p.fresh.begin(), p.fresh.end(), [&](int a, int b) { return score[a] > score[b]; });
    p.fresh.resize(room);
  }
  for (int d : p.fresh) {
    p.ids.push_back((int)objects_.size());
    objects_.emplace_back(at, score[d]);
  }
}

// objects with the same detection may be one thing found twice: it counts against the younger of the two
void Follower::count_shared(const Frame& f, const std::vector<Track>& tracks) {
  const auto older = [&](int a, int b) { return objects_[a].first < objects_[b].first; };
  for (size_t d = 0; d < f.seen.size(); d++) {
    std::vector<int> owners;
    for (size_t k = 0; k < tracks.size(); k++)
      if (f.belongs(d, k)) owners.push_back(tracks[k].id);
    if (owners.size() < 2) continue;
    if (o_.many) {
      for (int a : owners)
        for (int b : owners)
          if (older(a, b)) objects_[b].shared[a]++;
    } else {
      const int oldest = *std::min_element(owners.begin(), owners.end(), older);
      for (int b : owners)
        if (b != oldest) objects_[b].shared[oldest]++;
    }
  }
}

// young objects that turned out to be a mistake
std::vector<int> Follower::dismiss(int at) {
  std::vector<int> going;
  for (int id = 0; id < (int)objects_.size(); id++) {
    const Object& x = objects_[id];
    const bool young = x.first > at - o_.delay;
    const bool twin = std::any_of(x.shared.begin(), x.shared.end(), [&](const auto& s) { return s.second >= o_.same; });
    if (young && (twin || x.unseen >= o_.unmatched) && gone_.insert(id).second) going.push_back(id);
  }
  return going;
}

// of two that cover each other the one hidden later, if both were hidden before
std::vector<bool> Follower::covered_ones(const Frame& f, const std::vector<Track>& tracks, const std::vector<int>& going) const {
  std::vector<int> last;
  for (const Track& t : tracks) {
    const Object& x = objects_[t.id];
    const bool goes = std::binary_search(going.begin(), going.end(), t.id);
    last.push_back(goes && (o_.many || !x.judged) ? std::numeric_limits<int>::max() : x.hidden);  // one that goes gives way to those that stay
  }
  std::vector<bool> r(tracks.size());
  for (size_t a = 0; a < tracks.size(); a++)
    for (size_t b = 0; b < tracks.size(); b++)
      if (last[b] != never && last[a] > last[b] && overlap(f.held[a], f.held[b]) >= o_.covered) r[a] = true;
  return r;
}

void Follower::hide(int at, const Frame& f, const std::vector<Track>& tracks, const std::vector<int>& going, std::vector<float>& maps, size_t n) {
  const std::vector<bool> covered = covered_ones(f, tracks, going);
  for (size_t k = 0; k < tracks.size(); k++) {
    if (covered[k]) std::fill_n(maps.begin() + k * n, n, -10.f);
    Object& x = objects_[tracks[k].id];
    if (covered[k] || f.held[k].area == 0) x.hidden = at;
    x.judged = true;
  }
  for (int id : going) objects_[id].hidden = never, objects_[id].judged = false;
}

// objects not found often enough in a row yet
std::vector<int> Follower::unconfirmed(int at, const Frame& f, const std::vector<Track>& tracks) {
  std::vector<bool> found(objects_.size());
  for (size_t k = 0; k < tracks.size(); k++) found[tracks[k].id] = f.met(k, o_.match);
  std::vector<int> r;
  for (int id = 0; id < (int)objects_.size(); id++) {
    if (gone_.count(id)) continue;
    Object& x = objects_[id];
    x.streak = found[id] || x.first == at ? x.streak + 1 : 0;
    x.sure = x.sure || x.streak >= o_.confirm;
    if (!x.sure) r.push_back(id);
  }
  return r;
}

Follower::Plan Follower::plan(int at, const std::vector<float>& score, const std::vector<float>& found, const std::vector<Track>& tracks, std::vector<float>& maps, int side,
                              const std::vector<uint8_t>& edge) {
  const size_t n = (size_t)side * side;
  Frame f(o_, score, edge, bits(found, side), bits(maps, side));
  Plan p;
  p.fresh = f.strangers();
  for (size_t k = 0; k < tracks.size(); k++)
    if (f.held[k].area > 0 && !f.met(k, o_.lost)) objects_[tracks[k].id].unseen++;
  f.drop_doubtful();

  if (o_.again > 0 && at % o_.again == 0) {
    const std::vector<int> from = f.renewers(tracks, p.fresh);
    for (size_t k = 0; k < tracks.size(); k++) {
      if (from[k] < 0) continue;
      p.renew.push_back({tracks[k].id, from[k]});
      if (!o_.many) continue;
      const float* d = &found[from[k] * n];
      float* m = &maps[k * n];
      for (size_t i = 0; i < n; i++)
        if ((d[i] > 0.f) != (m[i] > 0.f)) m[i] = d[i];
      f.held[k] = f.seen[from[k]];        // the same pixels are above 0 now
    }
  }

  admit(at, score, tracks.size(), p);
  count_shared(f, tracks);
  p.gone = dismiss(at);
  if (!tracks.empty() && o_.covered > 0.f) hide(at, f, tracks, p.gone, maps, n);
  if (o_.confirm > 0) p.unsure = unconfirmed(at, f, tracks);
  return p;
}

}  // namespace sam3

using namespace sam3;

void Sam3Follow::start(const Sam3::Prompt& words, const Options& o, int frames) {
  if (!m_ || !v_ || !v_->loaded()) FAIL("SAM 3: following objects needs the detector and the video tracker");
  words_ = words;
  book_.start(o);
  plan_ = {};
  held_.clear();
  unsure_.clear();
  Sam3Tracker::Options v;
  v.frames = frames;
  v_->start(v);
}

std::vector<Sam3Follow::Frame> Sam3Follow::next(Sam3::Picture p) {
  const Follower::Options& o = book_.options();
  // ---- what the detector sees ----
  const Sam3::Found f = m_->detect(p, words_);
  const int S = v_->side(), n = S * S;
  if (f.pixels.H != S || f.pixels.W != S) FAIL("SAM 3: the detector's maps of %dx%d beside the tracker's of %d", f.pixels.W, f.pixels.H, S);
  std::vector<int> q;
  for (int i = 0; i < f.Q; i++) if (f.score(i) > o.detect) q.push_back(i);
  std::vector<float> score, found;
  std::vector<uint8_t> edge;
  if (!q.empty()) {
    int ld;
    const DBuf m = m_->mask_logits(f, q, ld);
    const std::vector<float> x = download<float>(m.get(), (size_t)n * ld);
    std::vector<float> all(q.size() * n), s;
    for (int k = 0; k < n; k++)
      for (size_t i = 0; i < q.size(); i++) all[i * n + k] = x[(size_t)k * ld + i];
    for (int i : q) s.push_back(f.score(i));
    for (int i : book_.keep(s, all, S)) {
      score.push_back(s[i]);
      if (o.border > 0.f) {
        const float x = f.box[(size_t)q[i] * 4], y = f.box[(size_t)q[i] * 4 + 1];
        edge.push_back(!(x > o.border && x < 1.f - o.border && y > o.border && y < 1.f - o.border));
      }
      found.insert(found.end(), all.begin() + (size_t)i * n, all.begin() + (size_t)(i + 1) * n);
    }
  }
  // ---- what the tracker carries on ----
  Held h;
  h.W = p.W; h.H = p.H;
  std::vector<Follower::Track> tracks;
  for (auto& c : v_->track(std::move(p))) {
    tracks.push_back({c.id, c.object});
    h.id.push_back(c.id);
    h.seen.push_back(1.f / (1.f + std::exp(-c.object)));
  }
  h.at = v_->frame();
  h.maps = v_->maps();
  for (size_t i = 0; i < tracks.size(); i++) clean(&h.maps[i * n], S, o.speck);
  // ---- the two together ----
  plan_ = book_.plan(h.at, score, found, tracks, h.maps, S, edge);
  if (o.confirm > 0) unsure_[h.at] = plan_.unsure;
  const int N = 4 * S;
  auto mask = [&](int id, int d) {  // (the detector's logits at the size the tracker takes painted masks)
    Sam3Tracker::Painted r{id, N, N, {}};
    r.mask = Sam3::mask_of(upload(std::vector<float>(found.begin() + (size_t)d * n, found.begin() + (size_t)(d + 1) * n)), 1, 0, S, S, N, N);
    return r;
  };
  if (!plan_.renew.empty()) {
    std::vector<Sam3Tracker::Painted> a;
    for (auto& [id, d] : plan_.renew) a.push_back(mask(id, d));
    v_->correct(a);
  }
  v_->settle(h.maps);
  if (!plan_.fresh.empty()) {
    std::vector<Sam3Tracker::Painted> a;
    for (size_t i = 0; i < plan_.fresh.size(); i++) {
      const int d = plan_.fresh[i];
      a.push_back(mask(plan_.ids[i], d));
      h.id.push_back(plan_.ids[i]);
      h.seen.push_back(score[d]);
      h.maps.insert(h.maps.end(), found.begin() + (size_t)d * n, found.begin() + (size_t)(d + 1) * n);
      clean(&h.maps[h.maps.size() - n], S, o.speck);
    }
    v_->paint(a);
  }
  for (int id : plan_.gone) v_->drop(id);
  // ---- frames that may go out ----
  held_.push_back(std::move(h));
  std::vector<Frame> r;
  while (!held_.empty() && (int)held_.size() >= std::max({o.delay, o.confirm, 1})) { r.push_back(out(held_.front())); unsure_.erase(held_.front().at); held_.pop_front(); }
  return r;
}

std::vector<Sam3Follow::Frame> Sam3Follow::finish() {
  std::vector<Frame> r;
  for (auto& h : held_) r.push_back(out(h));
  held_.clear();
  return r;
}

Sam3Follow::Frame Sam3Follow::out(const Held& h) const {
  Frame r;
  r.at = h.at;
  const int S = v_->side(), n = S * S;
  // whether an object is confirmed is asked as many frames later as that takes (at the clip's end: of its last; a clip that is shorter than that confirms nothing: all are given out)
  static const std::vector<int> none;
  const int last = unsure_.empty() ? 0 : unsure_.rbegin()->first, wait = book_.options().confirm;
  const auto asked = unsure_.find(std::min(h.at + wait - 1, last));
  const std::vector<int>& unsure = asked != unsure_.end() && last + 1 >= wait ? asked->second : none;
  std::vector<size_t> order(h.id.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return h.id[a] < h.id[b]; });
  for (size_t i : order) {
    if (book_.gone().count(h.id[i]) || std::count(unsure.begin(), unsure.end(), h.id[i])) continue;
    Object o;
    o.id = h.id[i]; o.seen = h.seen[i]; o.score = book_.score(o.id);
    o.mask = Sam3::mask_of(upload(std::vector<float>(h.maps.begin() + i * n, h.maps.begin() + (i + 1) * n)), 1, 0, S, S, h.H, h.W);
    int x0 = h.W, y0 = h.H, x1 = -1, y1 = -1;
    for (int y = 0; y < h.H; y++)
      for (int x = 0; x < h.W; x++)
        if (o.mask[(size_t)y * h.W + x]) { x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = y; }
    if (x1 < 0) continue;
    o.box[0] = x0; o.box[1] = y0; o.box[2] = x1; o.box[3] = y1;
    r.objects.push_back(std::move(o));
  }
  // a place that several have goes to the one the tracker is surest of
  for (size_t k = 0; k < (size_t)h.W * h.H; k++) {
    Object* best = nullptr;
    for (auto& o : r.objects)
      if (o.mask[k]) {
        if (best && o.seen <= best->seen) { o.mask[k] = 0; continue; }
        if (best) best->mask[k] = 0;
        best = &o;
      }
  }
  return r;
}

}  // namespace korat
