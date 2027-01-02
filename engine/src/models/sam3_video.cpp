#include "models/sam3_video.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "runtime/ops.h"

namespace korat {
using namespace sam3;

// ---------------- weights ----------------
void Sam3Video::load(Sam3& m) {
  if (!m.has_clicks_) FAIL("SAM 3 video: the model is loaded without its clicks");
  if (m.multiplex()) FAIL("SAM 3 video: SAM 3.1's tracker is another one (Sam3Many)");
  m_ = &m;
  g_ = m.gh_;
  const SafeTensors& st = *m.st_;
  const std::string& T = m.f_.trk;
  const std::string A = T + "memory_attention.", E = T + "memory_encoder.";
  if (!st.has(A + "layer_norm.weight")) FAIL("%s: no video tracker", st.path().c_str());
  layers_.clear();
  std::vector<std::string> ks, vs;
  for (int i = 0; st.has(A + "layers." + std::to_string(i) + ".linear1.weight"); i++) {
    const std::string p = A + "layers." + std::to_string(i) + ".", s = p + "self_attn.", c = p + "cross_attn_image.";
    Layer l;
    l.n1.load(st, p + "layer_norm1"); l.n2.load(st, p + "layer_norm2"); l.n3.load(st, p + "layer_norm3");
    l.qkv = stack(st, {s + "q_proj", s + "k_proj", s + "v_proj"}); l.o1 = stack(st, {s + "o_proj"});
    l.q = stack(st, {c + "q_proj"}); l.o2 = stack(st, {c + "o_proj"});
    l.up = stack(st, {p + "linear1"}); l.down = stack(st, {p + "linear2"});
    ks.push_back(c + "k_proj"); vs.push_back(c + "v_proj");
    layers_.push_back(std::move(l));
  }
  mem_k_ = stack(st, ks); mem_v_ = stack(st, vs);
  if (mem_k_.K != kMem) FAIL("%s: memories of %d values", st.path().c_str(), mem_k_.K);
  norm_.load(st, A + "layer_norm");
  {
    std::vector<float> cs((size_t)g_ * (D / 4) * 2);
    for (int p = 0; p < g_; p++)
      for (int i = 0; i < D / 4; i++) {
        const float a = p * (1.f / std::pow(10000.f, (float)(2 * i) / (D / 2)));
        cs[((size_t)p * (D / 4) + i) * 2] = std::cos(a);
        cs[((size_t)p * (D / 4) + i) * 2 + 1] = std::sin(a);
      }
    cs_ = upload(cs, false);
    std::vector<float> p;
    for (uint16_t v : sine_grid(g_, g_)) p.push_back(0.1f * bf2f(v));
    pos01_ = upload(p, false);
    mem_pos_ = upload(sine_grid(g_, g_, kMem / 2), false);
  }
  {
    const std::vector<float> w = st.to_f32(T + "memory_temporal_positional_encoding");
    if (w.size() != (size_t)(kNear + 1) * kMem) FAIL("%s: %zu values for the memories' distances", st.path().c_str(), w.size());
    for (int i = 0; i <= kNear; i++) when_[i] = upload(std::vector<float>(w.begin() + (i + kNear) % (kNear + 1) * kMem, w.begin() + ((i + kNear) % (kNear + 1) + 1) * kMem), false);
  }
  pointer_.load(st, {T + "object_pointer_proj.proj_in", T + "object_pointer_proj.layers.0", T + "object_pointer_proj.proj_out"});
  when_proj_.load(st, T + "temporal_positional_encoding_projection_layer");
  mask_down_.load(st, T + "mask_downsample");
  no_object_ = st.to_f32(T + "no_object_pointer");
  no_object_mem_ = load_vec_f32(st, T + "occlusion_spatial_embedding_parameter");
  // ---- the memory encoder ----
  for (int i = 0; i < 4; i++) {
    const std::string p = E + "mask_downsampler.layers." + std::to_string(i) + ".";
    if (i >= 2) {
      conv_[i - 2] = load_conv(st, p + "conv");
      conv_norm_[i - 2].load(st, p + "layer_norm", 1e-6f);
      continue;
    }
    const std::vector<float> w = st.to_f32(p + "conv.weight");  // [Co, C, 3, 3]
    const int C = i ? 4 : 1, Co = 4 * C;
    if (w.size() != (size_t)Co * C * 9) FAIL("%s: unexpected mask convolution", p.c_str());
    std::vector<uint16_t> r(w.size());
    for (int o = 0; o < Co; o++)
      for (int c = 0; c < C; c++)
        for (int t = 0; t < 9; t++) r[((size_t)o * 9 + t) * C + c] = f2bf(w[((size_t)o * C + c) * 9 + t]);
    cw_[i] = upload(r, false);
    cb_[i] = load_vec_f32(st, p + "conv.bias");
    cn_[i][0] = load_vec_f32(st, p + "layer_norm.weight");
    cn_[i][1] = load_vec_f32(st, p + "layer_norm.bias");
  }
  mask_out_ = stack(st, {E + "mask_downsampler.final_conv"});
  feat_ = stack(st, {E + "feature_projection"});
  out_ = stack(st, {E + "projection"});
  fuser_.load(st, E + "memory_fuser.layers.");
  start();
  LOGI("SAM 3 video tracker: %d layers, %.1f MiB on GPU", (int)layers_.size(), bytes() / 1048576.0);
}

size_t Sam3Video::bytes() const {
  size_t n = mem_k_.bytes() + mem_v_.bytes() + mask_out_.bytes() + feat_.bytes() + out_.bytes() + pos01_.size() + mem_pos_.size() + conv_bytes(conv_[0]) + conv_bytes(conv_[1]);
  for (auto& l : layers_)
    for (const Linear* a : {&l.qkv, &l.o1, &l.q, &l.o2, &l.up, &l.down}) n += a->bytes();
  return n + fuser_.bytes();
}
size_t Sam3Video::kept() const {
  size_t n = 0;
  for (auto& o : objects_)
    for (auto* v : {&o.prompted, &o.seen})
      for (auto& m : *v) n += m.rows.size();
  return n;
}

// ---------------- the stream ----------------
void Sam3Video::start(const Options& o) {
  opt_ = o;
  at_ = -1;
  groups_ = 0;
  objects_.clear();
  now_ = Sam3::Picture();
  now_proj_ = DBuf();
}
std::vector<int> Sam3Video::ids() const {
  std::vector<int> r;
  for (auto& o : objects_) r.push_back(o.id);
  return r;
}
std::vector<float> Sam3Video::pointer(int id) const {
  for (auto& o : objects_)
    if (o.id == id) return o.pointer;
  FAIL("SAM 3 video: no object %d", id);
}
void Sam3Video::drop(int id) {
  objects_.erase(std::remove_if(objects_.begin(), objects_.end(), [&](const Object& o) { return o.id == id; }), objects_.end());
}
Sam3Video::Object& Sam3Video::find(int id) {
  if (at_ < 0) FAIL("SAM 3 video: a prompt before the first frame");
  for (auto& o : objects_)
    if (o.id == id) return o;
  objects_.emplace_back();
  objects_.back().id = id;
  objects_.back().group = groups_++;
  return objects_.back();
}

std::vector<Sam3Video::Carried> Sam3Video::track(Sam3::Picture p) {
  if (!p.clicks[2].x) FAIL("SAM 3 video: a frame without the clicks' pyramid");
  commit();
  now_ = std::move(p);
  now_proj_ = DBuf();
  at_++;
  std::vector<Carried> r;
  // the objects whose memories are as many go through the attention together: more rows a launch, spread more evenly
  constexpr size_t kTogether = 8;
  const size_t n = objects_.size();
  std::vector<Chosen> c;
  for (auto& o : objects_) c.push_back(choose(o));
  std::vector<DBuf> rows;
  std::vector<const float*> at(n, nullptr);
  for (size_t i = 0; i < n; i++) {
    if (at[i]) continue;
    std::vector<const Chosen*> g;
    std::vector<size_t> who;
    for (size_t k = i; k < n && g.size() < kTogether; k++) {
      if (!at[k] && c[k].maps.size() == c[i].maps.size() && c[k].pointers.size() == c[i].pointers.size()) { g.push_back(&c[k]); who.push_back(k); }
      else if (dump) break;                  // (a dump shows them in their order)
    }
    rows.push_back(condition(g));
    for (size_t k = 0; k < who.size(); k++) at[who[k]] = rows.back().as<float>() + k * g_ * g_ * D;
  }
  for (size_t i = 0; i < n; i++) {
    Object& o = objects_[i];
    take(o, m_->click_.run(at[i], now_.clicks[0], now_.clicks[1], {{0.f, 0.f, -1}}, nullptr), true);
    o.sure = o.object > 0.f ? (2.f / (1.f + std::exp(-o.object)) - 1.f) * o.overlap : 0.f;
    r.push_back({o.id, o.object, o.overlap});
  }
  for (size_t i = 0, e; i < objects_.size(); i = e) {  // (a group's objects are neighbours)
    float s = 0;
    for (e = i; e < objects_.size() && objects_[e].group == objects_[i].group; e++) s += objects_[e].sure;
    for (size_t k = i; k < e; k++) objects_[k].sure = s / (e - i);
  }
  return r;
}
std::vector<Sam3Video::Result> Sam3Video::next(Sam3::Picture p) {
  track(std::move(p));
  std::vector<Result> r;
  for (auto& o : objects_) {
    Memory m;
    m.at = at_; m.pointer = o.pointer; m.sure = o.sure;
    m.rows = remember(o.logits.as<float>(), 1, 0, m_->size(), false, 1e30f, o.object > 0.f);
    o.seen.push_back(std::move(m));
    r.push_back(result(o));
  }
  return r;
}
std::vector<float> Sam3Video::maps() const {
  const size_t n = (size_t)side() * side();
  std::vector<float> r;
  r.reserve(n * objects_.size());
  for (auto& o : objects_) {
    const std::vector<float> m = download<float>(o.logits.get(), n);
    r.insert(r.end(), m.begin(), m.end());
  }
  return r;
}
void Sam3Video::correct(const std::vector<Painted>& ps) {
  for (auto& p : ps) {
    Object& o = find(p.id);
    point(o, p.mask.data(), p.W, p.H);
    for (auto& q : objects_) if (q.group == o.group) q.again = true;
  }
}
void Sam3Video::settle(const std::vector<float>& maps) {
  const int n = (int)objects_.size(), S = side(), N = 4 * S;
  if (maps.size() != (size_t)n * S * S) FAIL("SAM 3 video: %zu values for the maps of %d objects", maps.size(), n);
  if (!n) return;
  const DBuf x = upload(maps);
  DBuf area((size_t)n * 8);
  area.zero();
  kern::MaskAreasArgs a;
  a.x = x.as<float>(); a.n = n; a.S = S; a.N = N; a.area = area.as<uint32_t>();
  kern::mask_areas(a, st_main());
  const std::vector<uint32_t> c = download<uint32_t>(area.get(), (size_t)n * 2);
  for (int i = 0; i < n; i++) {
    Object& o = objects_[i];
    const uint32_t all = c[2 * i], own = c[2 * i + 1];
    const bool hidden = (float)own / std::max(all, 1u) < 0.3f;  // (an empty map too)
    Memory m;
    m.at = at_; m.pointer = o.pointer; m.sure = o.sure;
    m.rows = remember(x.as<float>() + (size_t)i * S * S, 1, 0, N, false, hidden ? -10.f : 1e30f, all && !hidden);
    (o.again ? o.prompted : o.seen).push_back(std::move(m));
    o.again = false;
  }
}

// the decoder's answer becomes the object's state; several: the best of masks 1 .. 3, else the one mask
void Sam3Video::take(Object& o, const ClickHead::Out& h, bool several) {
  int c = 1;
  if (several) {
    for (int i = 2; i < ClickHead::kMasks; i++) if (h.iou[i] > h.iou[c]) c = i;
  } else {
    c = m_->click_.single(h);
  }
  const int S = 4 * g_;
  o.on = at_;
  o.object = h.object;
  o.overlap = h.iou[c];
  o.logits = DBuf((size_t)S * S * 4);
  if (h.object > 0.f) {
    kern::MaskArgs a;
    a.x = h.masks.as<float>(); a.ldx = h.ld; a.H = a.W = a.Ho = a.Wo = S; a.c = c; a.yf = o.logits.as<float>();
    kern::mask_resize(a, st_main());
  } else {
    const float none = -1024.f;
    int bits;
    memcpy(&bits, &none, 4);
    HIP_CHECK(hipMemsetD32Async(o.logits.get(), bits, (size_t)S * S, st_main()));
  }
  o.pointer = h.object > 0.f ? pointer_.run(h.token[several ? c : 0]) : no_object_;  // (the one mask's token whichever mask it is)
  show("low", o.logits, S * S, 1, 1, false);
}

Sam3Video::Result Sam3Video::result(const Object& o) const {
  Result r;
  r.id = o.id; r.object = o.object; r.overlap = o.overlap;
  const int S = 4 * g_;
  r.mask = Sam3::mask_of(o.logits, 1, 0, S, S, now_.H, now_.W);
  return r;
}

Sam3Video::Result Sam3Video::click(int id, const Sam3::Clicks& c) {
  if (c.points.empty() && !c.has_box) FAIL("SAM 3 video: no points and no box");
  Object& o = find(id);
  std::vector<ClickHead::Point> p;
  const float S = (float)m_->size();
  if (c.has_box) { p.push_back({c.box[0] * S, c.box[1] * S, 2}); p.push_back({c.box[2] * S, c.box[3] * S, 3}); }
  for (auto& q : c.points) p.push_back({q.x * S, q.y * S, q.positive ? 1 : 0});
  if (p.size() > 16) p.erase(p.begin() + 8, p.end() - 8);  // (the official code's bound: the first and the last eight)
  std::vector<float> before;
  if (o.on == at_ && o.logits) {
    before = download<float>(o.logits.get(), (size_t)16 * g_ * g_);
    for (float& v : before) v = std::clamp(v, -32.f, 32.f);
  }
  take(o, m_->click_.run(now_.clicks[2].x.as<bf16_t>(), m_->no_memory_.data(), now_.clicks[0], now_.clicks[1], p, before.empty() ? nullptr : before.data()), p.size() < 2);
  o.fresh = true;
  return result(o);
}

// the pointer comes from the decoder, with the mask as its prompt; whether the object is there from the mask alone
void Sam3Video::point(Object& o, const uint8_t* mask, int W, int H) {
  const int L = side(), N = 4 * L;
  std::vector<float> big((size_t)W * H), small((size_t)L * L);
  bool any = false;
  for (size_t i = 0; i < big.size(); i++) { big[i] = mask[i] ? 1.f : 0.f; any |= mask[i] != 0; }
  if (W != N || H != N) big = resize_antialias(big.data(), W, H, N, N);
  for (int y = 0; y < L; y++)
    for (int x = 0; x < L; x++) {
      float v = mask_down_.b[0];
      for (int t = 0; t < 16; t++) v += mask_down_.w[t] * big[(size_t)(4 * y + t / 4) * N + 4 * x + t % 4];
      small[(size_t)y * L + x] = v;
    }
  const ClickHead::Out h = m_->click_.run(now_.clicks[2].x.as<bf16_t>(), nullptr, now_.clicks[0], now_.clicks[1], {{0.f, 0.f, -1}}, small.data());
  o.pointer = any && h.object > 0.f ? pointer_.run(h.token[0]) : no_object_;
  o.object = any ? 10.f : -10.f;
  o.overlap = 1.f;
}

void Sam3Video::paint(const std::vector<Painted>& p) {
  const int L = side(), group = groups_++;
  std::vector<std::vector<uint8_t>> at(p.size());  // at the frame's size
  for (size_t i = 0; i < p.size(); i++) {
    if (p[i].mask.size() != (size_t)p[i].W * p[i].H) FAIL("SAM 3 video: a mask of %zu values for %dx%d", p[i].mask.size(), p[i].W, p[i].H);
    if (p[i].W == now_.W && p[i].H == now_.H) {
      at[i] = p[i].mask;
      for (auto& v : at[i]) v = v != 0;
    } else {
      std::vector<float> f(p[i].mask.size());
      for (size_t k = 0; k < f.size(); k++) f[k] = p[i].mask[k] ? 1.f : 0.f;
      f = resize_antialias(f.data(), p[i].W, p[i].H, now_.W, now_.H);
      at[i].resize(f.size());
      for (size_t k = 0; k < f.size(); k++) at[i][k] = f[k] > 0.5f;
    }
    for (size_t e = 0; e < i; e++)
      for (size_t k = 0; k < at[i].size(); k++) at[e][k] &= !at[i][k];
  }
  for (size_t i = 0; i < p.size(); i++) {
    Object& o = find(p[i].id);
    if (p.size() > 1) {
      if (!o.prompted.empty() || o.fresh) FAIL("SAM 3 video: object %d is not new", p[i].id);
      o.group = group;
    }
    point(o, p[i].mask.data(), p[i].W, p[i].H);
    std::vector<float> f(at[i].size());
    for (size_t k = 0; k < f.size(); k++) f[k] = at[i][k] ? 1024.f : -1024.f;
    o.logits = upload(resize_antialias(f.data(), now_.W, now_.H, L, L));
    show("low", o.logits, L * L, 1, 1, false);
    o.on = -1;  // (a click after it starts without an earlier mask)
    o.fresh = true;
  }
}
Sam3Video::Result Sam3Video::shown(int id) const {
  for (auto& o : objects_) if (o.id == id) return result(o);
  FAIL("SAM 3 video: no object %d", id);
}
Sam3Tracker::Result Sam3Tracker::paint(int id, const uint8_t* mask, int W, int H) {
  paint({{id, W, H, std::vector<uint8_t>(mask, mask + (size_t)W * H)}});
  Result r = shown(id);
  if (W != now_.W || H != now_.H) return r;
  r.overlap = 1.f;
  for (size_t i = 0; i < r.mask.size(); i++) r.mask[i] = mask[i] != 0;
  return r;
}

void Sam3Video::commit() {
  const int S = side();
  for (size_t i = 0, e; i < objects_.size(); i = e) {
    bool fresh = false;
    for (e = i; e < objects_.size() && objects_[e].group == objects_[i].group; e++) fresh |= objects_[e].fresh;
    if (!fresh) continue;
    const int n = (int)(e - i);
    DBuf all;
    if (n > 1) {  // (each place to one of them)
      all = DBuf((size_t)n * S * S * 4);
      for (int k = 0; k < n; k++) HIP_CHECK(hipMemcpyDtoDAsync(all.as<float>() + (size_t)k * S * S, objects_[i + k].logits.get(), (size_t)S * S * 4, st_main()));
    }
    for (int k = 0; k < n; k++) {
      Object& o = objects_[i + k];
      o.fresh = false;
      Memory m;
      m.at = at_; m.pointer = o.pointer;
      m.rows = remember(n > 1 ? all.as<float>() : o.logits.as<float>(), n, k, m_->size(), true, 1e30f, o.object > 0.f);
      // (the official predictor means to drop the memories around a prompt as well, but clears a copy that tracking does not read)
      if (!o.seen.empty() && o.seen.back().at == at_) o.seen.pop_back();
      if (!o.prompted.empty() && o.prompted.back().at == at_) o.prompted.pop_back();
      o.prompted.push_back(std::move(m));
    }
  }
  for (auto& o : objects_) {
    // what no later frame reads
    const int next = at_ + 1;
    while ((int)o.prompted.size() > kPrompted && o.prompted.front().at < next - (kPointers - 1)) o.prompted.erase(o.prompted.begin());
    if (opt_.select) {
      std::vector<Memory> k;
      int sure = 0;
      for (size_t i = o.seen.size(); i-- > 0;) {
        Memory& s = o.seen[i];
        const bool ok = s.sure > 0.01f && s.at > 0;
        if ((!ok && s.at != at_) || sure == kPointers - 1) continue;
        sure += ok;
        if (sure > kNear) s.rows = DBuf();
        k.push_back(std::move(s));
      }
      std::reverse(k.begin(), k.end());
      o.seen = std::move(k);
    } else {
      o.seen.erase(std::remove_if(o.seen.begin(), o.seen.end(), [&](const Memory& s) { return s.at < next - (kPointers - 1); }), o.seen.end());
      for (auto& s : o.seen) if (s.at < next - kNear) s.rows = DBuf();
    }
  }
}

// ---------------- a frame's rows, with what is remembered ----------------
Sam3Video::Chosen Sam3Video::choose(const Object& o) const {
  const int n = opt_.frames > 0 ? std::min(opt_.frames, kPointers) : kPointers;
  Chosen c;
  const size_t P = o.prompted.size(), first = P > (size_t)kPrompted ? P - kPrompted : 0;
  for (size_t i = first; i < P; i++) {
    const Memory& m = o.prompted[first ? P - 1 - (i - first) : i];  // (where some are left out the official selection has the newest first)
    c.maps.push_back({&m, 0}); c.pointers.push_back({&m, at_ - m.at});
  }
  auto on = [&](int f) -> const Memory* {
    for (auto& s : o.seen) if (s.at == f) return &s;
    for (size_t i = 0; i < first; i++) if (o.prompted[i].at == f) return &o.prompted[i];
    return nullptr;
  };
  std::vector<int> frames;  // that may be read, oldest first
  if (opt_.select) {
    for (size_t i = o.seen.size(); i-- > 0 && (int)frames.size() < n - 1;)
      if (o.seen[i].sure > 0.01f && o.seen[i].at > 0) frames.insert(frames.begin(), o.seen[i].at);
    if (frames.empty() || frames.back() != at_ - 1) frames.push_back(at_ - 1);
  } else {
    for (int f = std::max(at_ - kPointers + 1, 0); f < at_; f++) frames.push_back(f);
  }
  const int F = (int)frames.size();
  for (int d = std::min(kNear, F); d >= 1; d--)
    if (const Memory* m = on(frames[F - d]); m && m->rows) c.maps.push_back({m, d});
  for (int d = 1; d < n && (opt_.select ? d < F : d <= F); d++)  // (the official selection leaves its oldest frame's pointer out)
    if (const Memory* m = on(frames[F - d])) c.pointers.push_back({m, d});
  return c;
}

DBuf Sam3Video::condition(const std::vector<const Chosen*>& os) const {
  const int n = (int)os.size(), M = g_ * g_, N = n * M, L = (int)layers_.size(), maps = (int)os[0]->maps.size(), far = opt_.frames > 0 ? std::min(opt_.frames, kPointers) : kPointers;
  const int Ms = maps * M, Mk = Ms + (int)os[0]->pointers.size() * (D / kMem);
  // ---- what keys (`in`) and values (`raw`) are projected of ----
  DBuf in((size_t)n * Mk * kMem * 2), raw((size_t)n * Mk * kMem * 2);
  for (int i = 0; i < n; i++) {
    const Chosen& c = *os[i];
    bf16_t *a = in.as<bf16_t>() + (size_t)i * Mk * kMem, *b = raw.as<bf16_t>() + (size_t)i * Mk * kMem;
    for (int f = 0; f < maps; f += kern::kMemoryMaps) {
      kern::MemoryRowsArgs r;
      r.in = a + (size_t)f * M * kMem; r.raw = b + (size_t)f * M * kMem; r.pos = mem_pos_.as<bf16_t>(); r.M = M; r.n = std::min(maps - f, kern::kMemoryMaps);
      for (int k = 0; k < r.n; k++) r.map[k] = {c.maps[f + k].m->rows.as<bf16_t>(), when_[c.maps[f + k].far].as<float>()};
      kern::memory_rows(r, st_main());
    }
    if (c.pointers.empty()) continue;
    std::vector<uint16_t> pv, pk;
    for (auto& p : c.pointers) {
      std::vector<float> s(D);
      const float t = (float)p.far / (far - 1);
      for (int j = 0; j < D / 2; j++) {
        const float x = t / std::pow(10000.f, (float)(j & ~1) / (D / 2));
        s[j] = std::sin(x); s[D / 2 + j] = std::cos(x);
      }
      s = when_proj_.run(s);
      for (int j = 0; j < D; j++) { pv.push_back(f2bf(p.m->pointer[j])); pk.push_back(f2bf(p.m->pointer[j] + s[j % kMem])); }
    }
    const DBuf u = upload(pv), w = upload(pk);
    HIP_CHECK(hipMemcpyDtoDAsync(a + (size_t)Ms * kMem, w.get(), w.size(), st_main()));
    HIP_CHECK(hipMemcpyDtoDAsync(b + (size_t)Ms * kMem, u.get(), u.size(), st_main()));
  }
  for (int i = 0; dump && i < n; i++) dump("memory_keys", in.as<bf16_t>() + (size_t)i * Mk * kMem, Mk, kMem, kMem, true);

  // ---- attention of one head: the asm path's queries, keys and values come from one launch, as the ring reads them (kern::kv_map) ----
  auto args = [&](const bf16_t* q, int64_t ldq, int K, bf16_t* o) {
    kern::AttnArgs t{};
    t.q = q; t.q_ts = ldq; t.q_hs = M * ldq; t.lenA = K;
    t.o = o; t.o_ts = D; t.o_hs = (int64_t)M * D;
    t.Mq = M; t.heads = t.kv_heads = n; t.heads_per_kv = 1; t.d = D; t.scale = 1.f / std::sqrt((float)D);
    return t;
  };
  // ... else object by object (the ring's copy of keys and values wants the heads of a key side by side)
  auto alone = [&](const bf16_t* q, int64_t ldq, int K, const bf16_t* k, const bf16_t* v, int64_t ld, bf16_t* o) {
    for (int i = 0; i < n; i++) {
      kern::AttnArgs t = args(q + i * M * ldq, ldq, K, o + (size_t)i * M * D);
      t.heads = t.kv_heads = 1; t.q_hs = t.o_hs = t.a_hs = D;
      t.ka = k + (size_t)i * K * ld; t.va = v + (size_t)i * K * ld; t.a_ts = ld;
      rt::attention(t, st_main());
    }
  };
  auto turn = [&](bf16_t* x, int64_t ld, int64_t rows, int copies) {
    kern::RopeMapArgs a;
    a.x = x; a.ldx = ld; a.M = rows; a.D = D; a.copies = copies; a.cs = cs_.as<float>(); a.H = a.W = g_;
    kern::rope_map(a, st_main());
  };
  using KV = kern::KvMapArgs;
  auto map_args = [&](int64_t ldx, int rows, int turned, int K) {
    KV a;
    a.cs = cs_.as<float>(); a.H = a.W = g_; a.objects = n; a.x_obj = a.q_obj = rows; a.ldx = ldx; a.ldo = D; a.M = rows; a.turned = turned; a.K = K;
    return a;
  };
  auto part = [&](KV& a, const bf16_t* x, const Linear& l, int c, void* out, KV::Kind kind) {  // columns c .. c + 255 of a linear
    a.part[a.parts++] = {x, l.w.as<bf16_t>() + (size_t)c * l.K, l.bias.as<float>() + c, out, kind};
  };
  kern::AttnArgs probe = args(nullptr, D, Mk, nullptr);
  const int ring = rt::attention_ring_ktiled(probe);
  const Layer& l0 = layers_[0];
  const bool fused = ring >= 0 && mem_k_.wl == kern::Layout::Frag && l0.qkv.wl == kern::Layout::Frag && l0.q.wl == kern::Layout::Frag && kern::kv_map_ok([&] {
    KV a = map_args(kMem, Mk, Ms, kMem);
    part(a, raw.as<bf16_t>(), mem_k_, 0, nullptr, KV::Keys);
    return a;
  }());
  DBuf k, v;
  if (!fused) {
    v = gemm(mem_v_, raw.as<bf16_t>(), kMem, n * Mk);
    k = gemm(mem_k_, in.as<bf16_t>(), kMem, n * Mk);
    for (int i = 0; i < n; i++) turn(k.as<bf16_t>() + (size_t)i * Mk * mem_k_.N, mem_k_.N, Ms, L);
  }

  // ---- the layers ----
  DBuf x((size_t)N * D * 4), y((size_t)N * D * 2), o((size_t)N * D * 2);
  for (int i = 0; i < n; i++) {
    kern::NormRowsArgs r;
    r.x16 = now_.clicks[2].x.as<bf16_t>(); r.ldx = r.lda = r.ldz = D; r.M = M; r.D = D; r.add32 = pos01_.as<float>(); r.z = x.as<float>() + (size_t)i * M * D;
    kern::norm_rows(r, st_main());
  }
  auto show_all = [&](const std::string& name) { for (int i = 0; dump && i < n; i++) dump(name, x.as<float>() + (size_t)i * M * D, M, D, D, false); };
  for (int i = 0; i < L; i++) {
    const Layer& l = layers_[i];
    l.n1.run(x.as<float>(), N, D, false, y.as<bf16_t>());
    if (fused) {
      DBuf q((size_t)N * D * 2), tiles(kern::attention_ring_scratch(args(nullptr, D, M, nullptr)));
      KV a = map_args(D, M, M, D);
      part(a, y.as<bf16_t>(), l.qkv, 0, q.get(), KV::Queries); part(a, y.as<bf16_t>(), l.qkv, D, tiles.get(), KV::Keys); part(a, y.as<bf16_t>(), l.qkv, 2 * D, tiles.get(), KV::Values);
      kern::kv_map(a, st_main());
      rt::attention_tiled(args(q.as<bf16_t>(), D, M, o.as<bf16_t>()), tiles.get(), ring, st_main());
    } else {
      const DBuf s = gemm(l.qkv, y.as<bf16_t>(), D, N);
      turn(s.as<bf16_t>(), l.qkv.N, N, 2);
      alone(s.as<bf16_t>(), l.qkv.N, M, s.as<bf16_t>() + D, s.as<bf16_t>() + 2 * D, l.qkv.N, o.as<bf16_t>());
    }
    gemm(l.o1, o.as<bf16_t>(), D, N, x.get(), D, kern::OutMode::AddF32);
    l.n2.run(x.as<float>(), N, D, false, y.as<bf16_t>());
    if (fused) {
      DBuf q((size_t)N * D * 2), tiles(kern::attention_ring_scratch(probe));
      KV a = map_args(D, M, M, D);
      part(a, y.as<bf16_t>(), l.q, 0, q.get(), KV::Queries);
      kern::kv_map(a, st_main());
      KV b = map_args(kMem, Mk, Ms, kMem);
      part(b, in.as<bf16_t>(), mem_k_, i * D, tiles.get(), KV::Keys); part(b, raw.as<bf16_t>(), mem_v_, i * D, tiles.get(), KV::Values);
      kern::kv_map(b, st_main());
      rt::attention_tiled(args(q.as<bf16_t>(), D, Mk, o.as<bf16_t>()), tiles.get(), ring, st_main());
    } else {
      const DBuf q = gemm(l.q, y.as<bf16_t>(), D, N);
      turn(q.as<bf16_t>(), D, N, 1);
      alone(q.as<bf16_t>(), D, Mk, k.as<bf16_t>() + i * D, v.as<bf16_t>() + i * D, mem_k_.N, o.as<bf16_t>());
    }
    gemm(l.o2, o.as<bf16_t>(), D, N, x.get(), D, kern::OutMode::AddF32);
    l.n3.run(x.as<float>(), N, D, false, y.as<bf16_t>());
    {
      const DBuf h = gemm(l.up, y.as<bf16_t>(), D, N, kern::Act::Relu);
      gemm(l.down, h.as<bf16_t>(), l.up.N, N, x.get(), D, kern::OutMode::AddF32);
    }
    show_all("mem" + std::to_string(i));
  }
  norm_.run(x.as<float>(), N, D, true);
  show_all("conditioned");
  return x;
}

// ---------------- what a frame leaves of an object ----------------
DBuf Sam3Video::remember(const float* maps, int n, int c, int T, bool hard, float cap, bool there) {
  const int M = g_ * g_, S = 4 * g_, N = 4 * S;
  if (!now_proj_) now_proj_ = gemm(feat_, now_.clicks[2].x.as<bf16_t>(), D, M);
  DBuf m((size_t)N * N * 2);
  {
    kern::MemoryMaskArgs a;
    a.x = maps; a.n = n; a.c = c; a.S = S; a.T = T; a.N = N; a.hard = hard; a.cap = cap; a.y = m.as<bf16_t>();
    kern::memory_mask(a, st_main());
  }
  show("mask", m, N * N, 1, 1, true);
  int side = N;
  for (int i = 0; i < 2; i++) {
    kern::SmallConvArgs a;
    a.x = m.as<bf16_t>(); a.H = a.W = side; a.C = i ? 4 : 1; a.Co = 4 * a.C; a.Cp = i ? 32 : 4;
    a.w = cw_[i].as<bf16_t>(); a.b = cb_[i].as<float>(); a.lw = cn_[i][0].as<float>(); a.lb = cn_[i][1].as<float>();
    side /= 2;
    DBuf y((size_t)side * side * a.Cp * 2);
    a.y = y.as<bf16_t>();
    kern::small_conv(a, st_main());
    m = std::move(y);
    show("down" + std::to_string(i), m, side * side, a.Co, a.Cp, true);
  }
  Map d;
  d.x = std::move(m); d.H = d.W = side; d.C = 16;
  for (int i = 0; i < 2; i++) {
    d = conv_map(conv_[i], d, 2);
    kern::NormRowsArgs a;
    a.x16 = a.y = d.x.as<bf16_t>(); a.ldx = a.ldy = d.Cp(); a.M = d.H * d.W; a.D = d.C; a.gelu = true;
    a.w = conv_norm_[i].w.as<float>(); a.b = conv_norm_[i].b.as<float>(); a.eps = conv_norm_[i].eps;
    kern::norm_rows(a, st_main());
    show("down" + std::to_string(i + 2), d.x, d.H * d.W, d.C, d.Cp(), true);
  }
  DBuf y((size_t)M * D * 2), x((size_t)M * D * 4);
  gemm(mask_out_, d.x.as<bf16_t>(), D, M, y.get(), D);
  {
    kern::NormRowsArgs a;
    a.x16 = a.y = y.as<bf16_t>(); a.ldx = a.ldy = a.ldz = a.lda = D; a.M = M; a.D = D; a.add = now_proj_.as<bf16_t>(); a.z = x.as<float>();
    kern::norm_rows(a, st_main());
  }
  show("fused", y, M, D, D, true);
  fuser_.run(x.as<float>(), y.as<bf16_t>(), g_, [&](int i) { show("block" + std::to_string(i), x, M, D, D, false); });
  rows_bf16(x.as<float>(), M, D, y.as<bf16_t>());
  DBuf r = gemm(out_, y.as<bf16_t>(), D, M);
  if (!there) {
    kern::NormRowsArgs a;
    a.x16 = a.y = r.as<bf16_t>(); a.ldx = a.ldy = a.D = kMem; a.M = M; a.b = no_object_mem_.as<float>();
    kern::norm_rows(a, st_main());
  }
  show("memory", r, M, kMem, kMem, true);
  return r;
}

}  // namespace korat
