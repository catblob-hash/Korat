#include "models/sam3_many.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "arch/multiplex.h"
#include "runtime/ops.h"

namespace korat {
using namespace sam3;

std::unique_ptr<Sam3Tracker> sam3_tracker(Sam3& m) {
  std::unique_ptr<Sam3Tracker> t;
  if (m.multiplex()) t = std::make_unique<Sam3Many>(); else t = std::make_unique<Sam3Video>();
  t->load(m);
  return t;
}

namespace sam3 {

// ---------------- weights ----------------
void HostRows::load(const SafeTensors& st, const std::vector<std::string>& names) {
  l.clear();
  for (auto& n : names) {
    HostLinear a;
    a.load(st, n);
    L t;
    t.N = a.N; t.K = a.K; t.b = a.b;
    t.w.resize(a.w.size());
    for (int i = 0; i < a.N; i++)
      for (int k = 0; k < a.K; k++) t.w[(size_t)k * a.N + i] = a.w[(size_t)i * a.K + k];
    l.push_back(std::move(t));
  }
}
std::vector<float> HostRows::run(const float* x, int n) const {
  std::vector<float> in, out;
  for (size_t j = 0; j < l.size(); j++) {
    const L& a = l[j];
    out.resize((size_t)n * a.N);
    for (int m = 0; m < n; m++) {
      float* y = &out[(size_t)m * a.N];
      std::copy(a.b.begin(), a.b.end(), y);
      for (int k = 0; k < a.K; k++) {
        const float v = x[(size_t)m * a.K + k], *w = &a.w[(size_t)k * a.N];
        if (v != 0.f) for (int i = 0; i < a.N; i++) y[i] += v * w[i];
      }
      if (j + 1 < l.size()) for (int i = 0; i < a.N; i++) y[i] = std::max(y[i], 0.f);
    }
    in.swap(out);
    x = in.data();
  }
  return in;
}

void ManyNet::load(const SafeTensors& st, const Format& f, int g, int s) {
  Timer t;
  grid = g; size = s;
  const std::string T = f.trk, R = T + "many.", M = T + "many_decoder.", E = T + "memory_encoder.", A = R + "transformer.encoder.";
  if (!st.has(A + "norm.weight")) FAIL("%s: no video tracker", st.path().c_str());
  neck_.load(st, f.necks[2], true);
  // ---- the memory attention ----
  for (int i = 0; st.has(A + "layers." + std::to_string(i) + ".linear1.weight"); i++) {
    const std::string p = A + "layers." + std::to_string(i) + ".";
    Layer l;
    l.n1.load(st, p + "norm1"); l.n2.load(st, p + "norm2"); l.n3.load(st, p + "norm3");
    l.qkv = stack(st, {p + "self_attn_q_proj", p + "self_attn_k_proj", p + "self_attn_v_proj"}); l.o1 = stack(st, {p + "self_attn_out_proj"});
    l.cross = stack(st, {p + "cross_attn_q_proj", p + "image_cross_attn_q_proj", p + "cross_attn_k_proj", p + "image_cross_attn_k_proj", p + "cross_attn_v_proj"});
    l.o2 = stack(st, {p + "cross_attn_out_proj"});
    l.up = stack(st, {p + "linear1"}); l.down = stack(st, {p + "linear2"});
    if (l.qkv.K != D || l.qkv.N != 3 * D || l.cross.N != 5 * D) FAIL("%s: a memory attention of another width", st.path().c_str());
    auto both = [&](const char* a, const char* b) {
      std::vector<float> x = st.to_f32(p + a + ".bias");
      const std::vector<float> y = st.to_f32(p + b + ".bias");
      for (size_t k = 0; k < x.size(); k++) x[k] += y[k];
      return upload(x, false);
    };
    l.bq = both("cross_attn_q_proj", "image_cross_attn_q_proj");
    l.bk = both("cross_attn_k_proj", "image_cross_attn_k_proj");
    layers_.push_back(std::move(l));
  }
  norm_.load(st, A + "norm");
  {
    std::vector<float> cs((size_t)g * 8 * 2);
    for (int p = 0; p < g; p++)
      for (int i = 0; i < 8; i++) {
        const float a = p * (1.f / std::pow(10000.f, (float)(4 * i) / 32));
        cs[((size_t)p * 8 + i) * 2] = std::cos(a);
        cs[((size_t)p * 8 + i) * 2 + 1] = std::sin(a);
      }
    cs_ = upload(cs, false);
    const std::vector<uint16_t> v = sine_grid(g, g);
    pos_ = upload(v, false);
    std::vector<float> p;
    for (uint16_t x : v) p.push_back(0.1f * bf2f(x));
    pos01_ = upload(p, false);
    const std::vector<float> w = st.to_f32(R + "maskmem_tpos_enc");
    if (w.size() != (size_t)(kNear + 1) * D) FAIL("%s: %zu values for the memories' distances", st.path().c_str(), w.size());
    when_ = upload(w, false);
  }
  when_proj_.load(st, R + "obj_ptr_tpos_proj");
  gone_.load(st, R + "no_obj_ptr_linear");
  mask_down.load(st, R + "interactive_mask_downsample");
  auto three = [](const std::string& n) { return std::vector<std::string>{n + ".layers.0", n + ".layers.1", n + ".layers.2"}; };
  auto head = [](const std::string& n) { return std::vector<std::string>{n + ".proj_in", n + ".layers.0", n + ".proj_out"}; };
  pointer_.load(st, three(R + "obj_ptr_proj"));
  clicked_.load(st, three(R + "interactive_obj_ptr_proj"));
  // ---- the decoder ----
  for (const char* n : {"obj_score_token", "iou_token", "mask_tokens"}) {
    const auto v = st.to_f32(M + n + ".weight");
    tok_.insert(tok_.end(), v.begin(), v.end());
  }
  valid_ = st.to_f32(R + "output_valid_embed"); invalid_ = st.to_f32(R + "output_invalid_embed");
  no_object_ = st.to_f32(R + "no_obj_embed_spatial");
  if (tok_.size() != (size_t)(2 + kMasks) * kSlots * D || valid_.size() != (size_t)kSlots * D || no_object_.size() != (size_t)kSlots * D) FAIL("%s: a tracker for another number of objects at once", st.path().c_str());
  places_ = place_grid(st.to_f32(R + "image_pe_layer.positional_encoding_gaussian_matrix"), g);
  two_.load(st, M + "transformer.");
  px_.load(st, M);
  for (int i = 0; i < kMasks; i++) hyper_[i].load(st, head(M + "output_hypernetworks_mlps." + std::to_string(i)));
  iou_.load(st, head(M + "iou_prediction_head"));
  object_.load(st, head(M + "pred_obj_score_head"));
  // ---- the memory encoder ----
  for (int i = 0; i < 4; i++) {
    const std::string p = E + "mask_downsampler.layers." + std::to_string(i) + ".";
    conv_[i] = load_conv(st, p + "conv");
    conv_norm_[i].load(st, p + "layer_norm", 1e-6f);
  }
  if (conv_[0].cin != 2 * kSlots) FAIL("%s: a memory encoder for %d maps", st.path().c_str(), conv_[0].cin);
  mask_out_ = stack(st, {E + "mask_downsampler.final_conv"});
  feat_ = stack(st, {E + "feature_projection"});
  fuser_.load(st, E + "memory_fuser.layers.");
  LOGI("SAM 3.1 video tracker: %d layers, %.1f MiB on GPU, %.0f ms", (int)layers_.size(), bytes() / 1048576.0, t.ms());
}

size_t ManyNet::bytes() const {
  size_t n = neck_.bytes() + two_.bytes() + px_.bytes() + fuser_.bytes() + mask_out_.bytes() + feat_.bytes() + pos_.size() + pos01_.size() + places_.size();
  for (auto& l : layers_)
    for (const Linear* a : {&l.qkv, &l.o1, &l.cross, &l.o2, &l.up, &l.down}) n += a->bytes();
  for (auto& c : conv_) n += conv_bytes(c);
  return n;
}

Map ManyNet::level(int i, const Map& map) const {
  Map m = neck_.level(i, map);
  return i < 2 ? px_.fine(i, m) : std::move(m);
}

// ---------------- a frame's rows, with what is remembered ----------------
DBuf ManyNet::condition(const bf16_t* rows, const std::vector<Seen>& maps, const std::vector<Told>& pointers) const {
  const int M = grid * grid, n = (int)maps.size(), P = (int)pointers.size() * kSlots, Mk = n * M + P;
  DBuf x((size_t)M * D * 4);
  {
    kern::NormRowsArgs r;
    r.x16 = rows; r.ldx = r.lda = r.ldz = D; r.M = M; r.D = D; r.add32 = n ? pos01_.as<float>() : nullptr; r.z = x.as<float>();
    kern::norm_rows(r, st_main());
  }
  if (!n) return x;                          // (nothing to look back at: the rows as they are)
  if (n + 1 > kern::kMapUnits / 2) FAIL("SAM 3.1: %d memories at once", n);
  // ---- the pointers' rows and what is added to their keys ----
  DBuf ptr, far;
  if (P) {
    const size_t all = (size_t)(P + 63) / 64 * 64 * D;
    std::vector<uint16_t> a(all, 0), b(all, 0);
    for (size_t i = 0; i < pointers.size(); i++) {
      std::vector<float> s(D);
      for (int j = 0; j < D / 2; j++) {
        const float v = pointers[i].far / std::pow(10000.f, (float)(j & ~1) / (D / 2));
        s[j] = std::sin(v); s[D / 2 + j] = std::cos(v);
      }
      s = when_proj_.run(s);
      for (int k = 0; k < kSlots; k++)
        for (int j = 0; j < D; j++) {
          a[(i * kSlots + k) * D + j] = f2bf(pointers[i].pointers[k * D + j]);
          b[(i * kSlots + k) * D + j] = f2bf(s[j]);
        }
    }
    ptr = upload(a); far = upload(b);
  }
  // ---- the layers ----
  using U = kern::MapHeadsArgs::Unit;
  const kern::Layout yl = heads_layout();
  auto at = [&](const DBuf& b, int64_t ld, int row) { return b.as<bf16_t>() + kern::lay_row(yl, row, ld * 2) / 2; };
  auto part = [&](const Linear& l, int c) { return l.w.as<bf16_t>() + (size_t)c * D * l.K; };
  auto project = [&](const std::vector<U>& u, kern::Layout wl, int64_t ld) {
    kern::MapHeadsArgs a;
    a.unit = u.data(); a.n = (int)u.size(); a.wl = wl; a.yl = yl; a.ld = ld; a.cs = cs_.as<float>(); a.H = a.W = grid;
    kern::map_heads(a, st_main());
  };
  DBuf y((size_t)M * D * 2);
  for (size_t i = 0; i < layers_.size(); i++) {
    const Layer& l = layers_[i];
    float* xp = x.as<float>();
    l.n1.run(xp, M, D, false, y.as<bf16_t>());
    {
      DBuf s((size_t)kern::lay_bytes(yl, M, 3 * D * 2));
      std::vector<U> u;
      for (int c = 0; c < 3; c++) u.push_back({y.as<bf16_t>(), nullptr, part(l.qkv, c), nullptr, l.qkv.bias.as<float>() + c * D, nullptr, nullptr, s.as<bf16_t>(), (uint32_t)(c * D), (uint32_t)M, c < 2, 0});
      project(u, l.qkv.wl, 3 * D);
      attend({s, 3 * D}, M, {s, 3 * D, D}, {s, 3 * D, 2 * D}, M, D, 8, l.o1, xp);
    }
    l.n2.run(xp, M, D, false, y.as<bf16_t>());
    {
      DBuf q((size_t)kern::lay_bytes(yl, M, D * 2)), kv((size_t)kern::lay_bytes(yl, Mk, 2 * D * 2));
      const Linear& c = l.cross;
      project({{y.as<bf16_t>(), rows, part(c, 0), part(c, 1), l.bq.as<float>(), nullptr, nullptr, q.as<bf16_t>(), 0, (uint32_t)M, 1, 0}}, c.wl, D);
      std::vector<U> u;
      for (int m = 0; m < n; m++) {
        u.push_back({maps[m].rows, maps[m].picture, part(c, 2), part(c, 3), l.bk.as<float>(), pos_.as<bf16_t>(), when_.as<float>() + maps[m].far * D, at(kv, 2 * D, m * M), 0, (uint32_t)M, 1, 0});
        u.push_back({maps[m].rows, nullptr, part(c, 4), nullptr, c.bias.as<float>() + 4 * D, nullptr, nullptr, at(kv, 2 * D, m * M), D, (uint32_t)M, 0, 0});
      }
      if (P) {
        u.push_back({ptr.as<bf16_t>(), nullptr, part(c, 2), nullptr, l.bk.as<float>(), far.as<bf16_t>(), nullptr, at(kv, 2 * D, n * M), 0, (uint32_t)P, 0, 0});
        u.push_back({ptr.as<bf16_t>(), nullptr, part(c, 4), nullptr, c.bias.as<float>() + 4 * D, nullptr, nullptr, at(kv, 2 * D, n * M), D, (uint32_t)P, 0, 0});
      }
      project(u, c.wl, 2 * D);
      attend({q, D}, M, {kv, 2 * D}, {kv, 2 * D, D}, Mk, D, 8, l.o2, xp);
    }
    l.n3.run(xp, M, D, false, y.as<bf16_t>());
    {
      const DBuf h = gemm(l.up, y.as<bf16_t>(), D, M, kern::Act::GeluErf);
      gemm(l.down, h.as<bf16_t>(), l.up.N, M, xp, D, kern::OutMode::AddF32);
    }
    show("mem" + std::to_string(i), x, M, D, D, false);
  }
  norm_.run(x.as<float>(), M, D, true);
  show("conditioned", x, M, D, D, false);
  return x;
}

// ---------------- the objects ----------------
ManyNet::Out ManyNet::decode(DBuf keys, const Map* follow, uint32_t objects) const {
  constexpr int T = (2 + kMasks) * kSlots;
  std::vector<float> t = tok_;
  for (int s = 0; s < kSlots; s++) {
    const float* e = &(objects >> s & 1 ? valid_ : invalid_)[(size_t)s * D];
    for (int k = 0; k < kMasks; k++)
      for (int d = 0; d < D; d++) t[((size_t)2 * kSlots + s * kMasks + k) * D + d] += e[d];
  }
  DBuf x, ky;
  two_.run(keys, grid * grid, upload(t), T, places_, x, ky);
  show("tokens", x, T, D, D, false);
  const Map u = px_.run(ky, grid, follow[0], follow[1]);
  show("pixels", u.x, u.H * u.W, u.C, u.Cp(), true);
  const std::vector<float> r = download<float>(x.get(), (size_t)T * D);
  const std::vector<float> score = object_.run(r.data(), kSlots), iou = iou_.run(&r[(size_t)kSlots * D], kSlots);
  Out o;
  std::vector<std::vector<float>> w(kSlots);
  for (int s = 0; s < kSlots; s++) {
    if (!(objects >> s & 1)) continue;
    const float* v = &iou[(size_t)s * kMasks];
    const int b = (int)(std::max_element(v, v + kMasks) - v);
    const float* row = &r[((size_t)2 * kSlots + s * kMasks + b) * D];
    o.object[s] = score[s]; o.overlap[s] = v[b]; o.best[s] = b;
    o.token[s].assign(row, row + D);
    w[s] = hyper_[b].run(row, 1);
  }
  o.ld = 32;
  o.maps = px_.maps(u, w, o.ld);
  return o;
}
std::vector<float> ManyNet::without(const std::vector<float>& p) const { return gone_.run(p); }
std::vector<float> ManyNet::pointer(const std::vector<float>& token, bool there) const {
  std::vector<float> p = pointer_.run(token.data(), 1);
  return there ? p : without(p);
}
std::vector<float> ManyNet::clicked_pointer(const std::vector<float>& token, bool there) const {
  std::vector<float> p = clicked_.run(token.data(), 1);
  return there ? p : without(p);
}

// ---------------- a memory ----------------
DBuf ManyNet::projected(const bf16_t* now) const { return gemm(feat_, now, D, grid * grid); }
DBuf ManyNet::remember(const DBuf& projected, const float* maps, int n, int T, bool apart, const std::array<Slot, kSlots>& slot) const {
  const int M = grid * grid, N = 16 * grid;
  Map d = new_map(N, N, 2 * kSlots);
  {
    kern::MaskBankArgs a;
    a.x = maps; a.n = n; a.S = 4 * grid; a.T = T; a.N = N; a.apart = apart; a.y = d.x.as<bf16_t>();
    for (int s = 0; s < kSlots; s++) { a.map[s] = slot[s].map; a.cap[s] = slot[s].cap; a.flag[s] = slot[s].prompted ? 1.f : 0.f; }
    kern::mask_bank(a, st_main());
  }
  show("mask", d.x, N * N, d.C, d.Cp(), true);
  for (int i = 0; i < 4; i++) {
    d = conv_map(conv_[i], d, 2);
    kern::NormRowsArgs a;
    a.x16 = a.y = d.x.as<bf16_t>(); a.ldx = a.ldy = d.Cp(); a.M = d.H * d.W; a.D = d.C; a.gelu = true;
    a.w = conv_norm_[i].w.as<float>(); a.b = conv_norm_[i].b.as<float>(); a.eps = conv_norm_[i].eps;
    kern::norm_rows(a, st_main());
    show("down" + std::to_string(i), d.x, d.H * d.W, d.C, d.Cp(), true);
  }
  DBuf y((size_t)M * D * 2), x((size_t)M * D * 4);
  gemm(mask_out_, d.x.as<bf16_t>(), d.Cp(), M, y.get(), D);
  {
    kern::NormRowsArgs a;
    a.x16 = a.y = y.as<bf16_t>(); a.ldx = a.ldy = a.ldz = a.lda = D; a.M = M; a.D = D; a.add = projected.as<bf16_t>(); a.z = x.as<float>();
    kern::norm_rows(a, st_main());
  }
  fuser_.run(x.as<float>(), y.as<bf16_t>(), grid, [&](int i) { show("block" + std::to_string(i), x, M, D, D, false); });
  std::vector<float> none(D, 0.f);           // (a place without an object counts as one whose object is not there)
  for (int s = 0; s < kSlots; s++)
    if (!slot[s].there) for (int k = 0; k < D; k++) none[k] += no_object_[(size_t)s * D + k];
  const DBuf b = upload(none);
  DBuf r((size_t)M * D * 2);
  kern::NormRowsArgs a;
  a.x = x.as<float>(); a.y = r.as<bf16_t>(); a.ldx = a.ldy = a.D = D; a.M = M; a.b = b.as<float>();
  kern::norm_rows(a, st_main());
  show("memory", r, M, D, D, true);
  return r;
}

}  // namespace sam3

// ---------------- the stream ----------------
void Sam3Many::load(Sam3& m) {
  m_ = &m;
  net_ = &m.many();
  start();
}
void Sam3Many::start(const Options& o) {
  opt_ = o;
  at_ = -1;
  groups_.clear();
  now_ = Sam3::Picture();
  rows_.reset();
  projected_ = DBuf();
}
std::vector<Sam3Many::At> Sam3Many::all() {
  std::vector<At> r;
  for (auto& g : groups_) for (auto& o : g->objects) r.push_back({g.get(), &o});
  std::sort(r.begin(), r.end(), [](const At& a, const At& b) { return a.o->id < b.o->id; });
  return r;
}
std::vector<int> Sam3Many::ids() const {
  std::vector<int> r;
  for (auto& g : groups_) for (auto& o : g->objects) r.push_back(o.id);
  std::sort(r.begin(), r.end());
  return r;
}
Sam3Many::At Sam3Many::find(int id) {
  if (at_ < 0) FAIL("SAM 3 video: a prompt before the first frame");
  for (auto& g : groups_) for (auto& o : g->objects) if (o.id == id) return {g.get(), &o};
  return {nullptr, nullptr};
}
std::vector<float> Sam3Many::pointer(int id) const {
  for (auto& g : groups_) for (auto& o : g->objects) if (o.id == id) return o.pointer;
  FAIL("SAM 3 video: no object %d", id);
}
size_t Sam3Many::kept() const {
  size_t n = 0;
  std::vector<const DBuf*> once;
  for (auto& g : groups_)
    for (auto* v : {&g->prompted, &g->seen})
      for (auto& f : *v) {
        for (auto& r : f.rows) n += r.size();
        if (f.picture && std::find(once.begin(), once.end(), f.picture.get()) == once.end()) { once.push_back(f.picture.get()); n += f.picture->size(); }
      }
  return n;
}
Sam3::Picture& Sam3Many::clicks() {
  m_->add_clicks(now_);
  return now_;
}

std::vector<Sam3Many::Carried> Sam3Many::track(Sam3::Picture p) {
  if (!p.follow[2].x) FAIL("SAM 3 video: a frame without the tracker's pyramid");
  net_->dump = &dump;
  for (auto& g : groups_) leave(*g);
  at_++;
  now_ = std::move(p);
  rows_ = std::make_shared<DBuf>(std::move(now_.follow[2].x));
  projected_ = DBuf();
  const int S = side(), most = opt_.frames > 0 ? std::min(opt_.frames, kPointers) : kPointers;
  for (auto& gp : groups_) {
    Group& g = *gp;
    // ---- which frames: up to four with prompts, the nearest; the last six others; pointers of those and of up to 15 others
    const size_t P = g.prompted.size(), first = P > (size_t)kPrompted ? P - kPrompted : 0;
    std::vector<std::pair<const Frame*, int>> maps, told;  // the index of a memory's distance; a pointer's distance
    for (size_t i = first; i < P; i++) {
      const Frame& f = g.prompted[first ? P - 1 - (i - first) : i];  // (where some are left out the official selection has the newest first)
      const int d = at_ - f.at;
      if (!f.rows.empty()) maps.push_back({&f, d < 1 || d > kNear ? kNear : kNear - d});
      told.push_back({&f, d});
    }
    auto on = [&](int t) -> const Frame* {
      for (auto& f : g.seen) if (f.at == t) return &f;
      for (size_t i = 0; i < first; i++) if (g.prompted[i].at == t) return &g.prompted[i];
      return nullptr;
    };
    for (int d = kNear; d >= 1; d--)
      if (const Frame* f = on(at_ - d); f && !f->rows.empty()) maps.push_back({f, d - 1});
    for (int d = 1; d < most && at_ - d >= 0; d++)
      if (const Frame* f = on(at_ - d)) told.push_back({f, d});
    for (int b = 0; b < g.buckets(); b++) {
      uint32_t bits = 0;
      for (auto& o : g.objects) if (o.slot / kSlots == b) bits |= 1u << o.slot % kSlots;
      std::vector<ManyNet::Seen> seen;
      std::vector<ManyNet::Told> say;
      for (auto& [f, d] : maps) seen.push_back({f->rows[b].as<bf16_t>(), f->picture->as<bf16_t>(), d});
      for (auto& [f, d] : told) say.push_back({&f->pointers[(size_t)b * kSlots * D], most > 1 ? (float)d / (most - 1) : 0.f});
      const ManyNet::Out r = net_->decode(net_->condition(rows_->as<bf16_t>(), seen, say), now_.follow, bits);
      for (auto& o : g.objects) {
        if (o.slot / kSlots != b) continue;
        const int s = o.slot % kSlots;
        o.object = r.object[s]; o.overlap = r.overlap[s];
        o.pointer = net_->pointer(r.token[s], o.object > 0.f);
        o.logits = DBuf((size_t)S * S * 4);
        if (o.object > 0.f) {
          kern::MaskArgs a;
          a.x = r.maps.as<float>(); a.ldx = r.ld; a.H = a.W = a.Ho = a.Wo = S; a.c = s; a.yf = o.logits.as<float>();
          kern::mask_resize(a, st_main());
        } else {
          const float none = -1024.f;
          int v;
          memcpy(&v, &none, 4);
          HIP_CHECK(hipMemsetD32Async(o.logits.get(), v, (size_t)S * S, st_main()));
        }
        if (dump) dump("low", o.logits.get(), S * S, 1, 1, false);
      }
    }
    g.due = Group::Followed;
    g.cond = false;
  }
  std::vector<Carried> r;
  for (auto& a : all()) r.push_back({a.o->id, a.o->object, a.o->overlap});
  return r;
}
std::vector<Sam3Many::Result> Sam3Many::next(Sam3::Picture p) {
  track(std::move(p));
  std::vector<Result> r;
  for (auto& a : all()) r.push_back(result(*a.o));
  return r;
}
std::vector<float> Sam3Many::maps() const {
  const size_t n = (size_t)side() * side();
  std::vector<float> r;
  for (auto& a : const_cast<Sam3Many*>(this)->all()) {
    const std::vector<float> m = download<float>(a.o->logits.get(), n);
    r.insert(r.end(), m.begin(), m.end());
  }
  return r;
}

void Sam3Many::settle(const std::vector<float>& maps) {
  const std::vector<At> os = all();
  const int n = (int)os.size(), S = side(), N = 4 * S;
  if (maps.size() != (size_t)n * S * S) FAIL("SAM 3 video: %zu values for the maps of %d objects", maps.size(), n);
  if (!n) return;
  const Rows x = std::make_shared<DBuf>(upload(maps));
  DBuf area((size_t)n * 8);
  area.zero();
  kern::MaskAreasArgs a;
  a.x = x->as<float>(); a.n = n; a.S = S; a.N = N; a.area = area.as<uint32_t>();
  kern::mask_areas(a, st_main());
  const std::vector<uint32_t> c = download<uint32_t>(area.get(), (size_t)n * 2);
  for (int i = 0; i < n; i++) {
    Object& o = *os[i].o;
    const uint32_t whole = c[2 * i], own = c[2 * i + 1];
    o.map = i;
    o.hidden = n > 1 && (float)own / std::max(whole, 1u) < 0.3f;
    o.kept = whole && !o.hidden;
    os[i].g->maps = x;
    os[i].g->due = Group::Settled;
  }
}

// what the current frame leaves of a group
void Sam3Many::leave(Group& g) {
  if (g.due == Group::None) return;
  const int S = side(), n = (int)g.objects.size(), B = g.buckets();
  Frame f;
  f.at = at_; f.picture = rows_;
  f.pointers.assign((size_t)B * kSlots * D, 0.f);
  f.had.assign(B, 0);
  Rows maps = g.maps;
  if (g.due != Group::Settled) {
    maps = std::make_shared<DBuf>((size_t)n * S * S * 4);
    for (int i = 0; i < n; i++) HIP_CHECK(hipMemcpyDtoDAsync(maps->as<float>() + (size_t)i * S * S, g.objects[i].logits.get(), (size_t)S * S * 4, st_main()));
  }
  const int count = (int)(maps->size() / ((size_t)S * S * 4));
  if (!projected_) projected_ = net_->projected(rows_->as<bf16_t>());
  for (int b = 0; b < B; b++) {
    std::array<ManyNet::Slot, kSlots> slot;
    for (int i = 0; i < n; i++) {
      const Object& o = g.objects[i];
      if (o.slot / kSlots != b) continue;
      ManyNet::Slot& s = slot[o.slot % kSlots];
      const bool settled = g.due == Group::Settled;
      s.map = settled ? o.map : i;
      s.prompted = o.prompted;
      s.there = settled ? o.kept : o.object > 0.f;
      if (settled && o.hidden) s.cap = -10.f;
      std::copy(o.pointer.begin(), o.pointer.end(), f.pointers.begin() + (size_t)o.slot * D);
      f.had[b] |= 1u << o.slot % kSlots;
    }
    f.rows.push_back(net_->remember(projected_, maps->as<float>(), count, g.due == Group::Settled ? 4 * S : net_->size, g.due == Group::Prompted && n > 1, slot));
  }
  for (auto* v : {&g.prompted, &g.seen}) v->erase(std::remove_if(v->begin(), v->end(), [&](const Frame& o) { return o.at == at_; }), v->end());
  (g.cond ? g.prompted : g.seen).push_back(std::move(f));
  for (auto& o : g.objects) o.prompted = false;
  g.due = Group::None;
  g.maps.reset();
  // ---- what no later frame reads
  const int next = at_ + 1;
  auto old = [&](const Frame& o) { return o.at < next - (kPointers - 1); };
  g.seen.erase(std::remove_if(g.seen.begin(), g.seen.end(), old), g.seen.end());
  while ((int)g.prompted.size() > kPrompted && old(g.prompted.front())) g.prompted.erase(g.prompted.begin());
  for (auto& o : g.seen) if (o.at < next - kNear) { o.rows.clear(); o.picture.reset(); }
}

// ---------------- prompts ----------------
std::vector<uint8_t> Sam3Many::mask_of(const Object& o) const { return Sam3::mask_of(o.logits, 1, 0, side(), side(), now_.H, now_.W); }
Sam3Many::Result Sam3Many::result(const Object& o) const {
  Result r;
  r.id = o.id; r.object = o.object; r.overlap = o.overlap;
  r.mask = mask_of(o);
  return r;
}
Sam3Many::Result Sam3Many::shown(int id) const { return result(*const_cast<Sam3Many*>(this)->find(id).o); }

void Sam3Many::drop(int id) {
  const At a = at_ < 0 ? At{} : find(id);
  if (!a.o) return;
  Group& g = *a.g;
  leave(g);                                  // (this frame's memory still has it)
  const int b = a.o->slot / kSlots;
  g.objects.erase(g.objects.begin() + (a.o - g.objects.data()));
  if (g.objects.empty()) {
    groups_.erase(std::find_if(groups_.begin(), groups_.end(), [&](auto& p) { return p.get() == &g; }));
    return;
  }
  if (std::any_of(g.objects.begin(), g.objects.end(), [&](const Object& o) { return o.slot / kSlots == b; })) return;
  // nobody is left in this bucket
  g.used.erase(g.used.begin() + b);
  for (auto& o : g.objects) if (o.slot / kSlots > b) o.slot -= kSlots;
  for (auto* v : {&g.prompted, &g.seen})
    for (auto& f : *v) {
      if (!f.rows.empty()) f.rows.erase(f.rows.begin() + b);
      f.had.erase(f.had.begin() + b);
      f.pointers.erase(f.pointers.begin() + (size_t)b * kSlots * D, f.pointers.begin() + (size_t)(b + 1) * kSlots * D);
    }
}

// An object that shares its bucket gets one of its own: of the frames before, its pointers go with it, the memories stay behind (as in the official code)
Sam3Many::Group& Sam3Many::alone(int id) {
  At a = find(id);
  if (a.g->objects.size() == 1) return *a.g;
  leave(*a.g);
  auto g = std::make_unique<Group>();
  g->born = a.g->born;
  g->used = {1u};
  const int b = a.o->slot / kSlots, s = a.o->slot % kSlots;
  auto part = [&](const std::vector<Frame>& from, std::vector<Frame>& to) {
    for (auto& f : from) {
      if (!(f.had[b] >> s & 1)) continue;
      Frame n;
      n.at = f.at; n.had = {1u};
      n.pointers.assign((size_t)kSlots * D, 0.f);
      std::copy_n(f.pointers.begin() + (size_t)a.o->slot * D, D, n.pointers.begin());
      to.push_back(std::move(n));
    }
  };
  part(a.g->prompted, g->prompted); part(a.g->seen, g->seen);
  Object o = std::move(*a.o);
  a.o->logits = DBuf();
  o.slot = 0;
  a.o->id = id;
  drop(id);
  g->objects.push_back(std::move(o));
  groups_.push_back(std::move(g));
  return *groups_.back();
}

Sam3Many::Result Sam3Many::click(int id, const Sam3::Clicks& c) {
  if (c.points.empty() && !c.has_box) FAIL("SAM 3 video: no points and no box");
  net_->dump = &dump;
  Group* g;
  if (find(id).o) {
    g = &alone(id);
  } else {                                   // (what a user marks gets a bucket of its own)
    groups_.push_back(std::make_unique<Group>());
    g = groups_.back().get();
    g->born = at_;
    g->used = {1u};
    g->objects.emplace_back();
    g->objects[0].id = id;
  }
  Object& o = g->objects[0];
  std::vector<ClickHead::Point> p;
  const float S = (float)m_->size();
  if (c.has_box) { p.push_back({c.box[0] * S, c.box[1] * S, 2}); p.push_back({c.box[2] * S, c.box[3] * S, 3}); }
  for (auto& q : c.points) p.push_back({q.x * S, q.y * S, q.positive ? 1 : 0});
  // the last answer helps where the frame was followed before and corrected already
  std::vector<float> before;
  const int L = side();
  if (g->born < at_ && o.refined == at_) {
    before = download<float>(o.logits.get(), (size_t)L * L);
    for (float& v : before) v = std::clamp(v, -32.f, 32.f);
  }
  const Sam3::Picture& now = clicks();
  const ClickHead::Out h = m_->click_.run(now.clicks[2].x.as<bf16_t>(), m_->no_memory_.data(), now.clicks[0], now.clicks[1], p, before.empty() ? nullptr : before.data());
  int k = 1, token;
  if (p.size() < 2) {
    for (int i = 2; i < ClickHead::kMasks; i++) if (h.iou[i] > h.iou[k]) k = i;
    token = k;
  } else {
    k = m_->click_.single(h);
    token = 0;                               // (the one mask's token whichever mask it is)
  }
  o.object = h.object;
  o.overlap = h.iou[k];
  o.pointer = net_->clicked_pointer(h.token[token], h.object > 0.f);
  std::vector<float> low = h.object > 0.f ? m_->click_.logits(h, k) : std::vector<float>((size_t)L * L, -1024.f);
  o.logits = upload(low);
  Result r = result(o);
  {
    // what is remembered went through the frame's size and back
    kern::MaskArgs a;
    DBuf big((size_t)now_.W * now_.H * 4);
    a.x = o.logits.as<float>(); a.ldx = 1; a.H = a.W = L; a.Ho = now_.H; a.Wo = now_.W; a.yf = big.as<float>();
    kern::mask_resize(a, st_main());
    o.logits = upload(resize_antialias(download<float>(big.get(), (size_t)now_.W * now_.H).data(), now_.W, now_.H, L, L));
  }
  if (dump) dump("low", o.logits.get(), L * L, 1, 1, false);
  o.refined = at_;
  o.prompted = true;
  g->due = Group::Prompted;
  g->cond = true;
  return r;
}

// the pointer comes from the clicks' decoder, with the mask as its prompt; whether the object is there from the mask alone
void Sam3Many::point(Object& o, const Painted& p) {
  if (p.mask.size() != (size_t)p.W * p.H) FAIL("SAM 3 video: a mask of %zu values for %dx%d", p.mask.size(), p.W, p.H);
  const int L = side(), N = 4 * L;
  std::vector<float> big(p.mask.size()), small((size_t)L * L);
  bool any = false;
  for (size_t i = 0; i < big.size(); i++) { big[i] = p.mask[i] ? 1.f : 0.f; any |= p.mask[i] != 0; }
  if (p.W != N || p.H != N) big = resize_antialias(big.data(), p.W, p.H, N, N);
  const HostLinear& d = net_->mask_down;
  for (int y = 0; y < L; y++)
    for (int x = 0; x < L; x++) {
      float v = d.b[0];
      for (int t = 0; t < 16; t++) v += d.w[t] * big[(size_t)(4 * y + t / 4) * N + 4 * x + t % 4];
      small[(size_t)y * L + x] = v;
    }
  const Sam3::Picture& now = clicks();
  const ClickHead::Out h = m_->click_.run(now.clicks[2].x.as<bf16_t>(), m_->no_memory_.data(), now.clicks[0], now.clicks[1], {{0.f, 0.f, -1}}, small.data());
  o.pointer = net_->clicked_pointer(h.token[0], h.object > 0.f);
  if (!any) o.pointer = net_->without(o.pointer);
  o.object = any ? 10.f : -10.f;
  o.overlap = 1.f;
  o.prompted = true;
}

std::vector<std::vector<float>> Sam3Many::split(const std::vector<Painted>& p) const {
  const int L = side();
  const size_t n = (size_t)now_.W * now_.H;
  std::vector<std::vector<uint8_t>> at(p.size());
  std::vector<uint8_t> many(n, 0);
  for (size_t i = 0; i < p.size(); i++) {
    if (p[i].W == now_.W && p[i].H == now_.H) {
      at[i] = p[i].mask;
      for (auto& v : at[i]) v = v != 0;
    } else {
      std::vector<float> f(p[i].mask.size());
      for (size_t k = 0; k < f.size(); k++) f[k] = p[i].mask[k] ? 1.f : 0.f;
      f = resize_antialias(f.data(), p[i].W, p[i].H, now_.W, now_.H);
      at[i].resize(n);
      for (size_t k = 0; k < n; k++) at[i][k] = f[k] > 0.5f;
    }
    for (size_t k = 0; k < n; k++) many[k] = std::min(many[k] + at[i][k], 2);
  }
  std::vector<std::vector<float>> r;
  std::vector<float> f(n);
  for (auto& m : at) {
    for (size_t k = 0; k < n; k++) f[k] = m[k] && many[k] < 2 ? 1024.f : -1024.f;
    r.push_back(resize_antialias(f.data(), now_.W, now_.H, L, L));
  }
  return r;
}
void Sam3Many::put(Object& o, const std::vector<float>& logits) {
  o.logits = upload(logits);
  if (dump) dump("low", o.logits.get(), side() * side(), 1, 1, false);
}

void Sam3Many::correct(const std::vector<Painted>& p) {
  net_->dump = &dump;
  for (auto& gp : groups_) {
    std::vector<Painted> mine;
    for (auto& q : p) if (std::any_of(gp->objects.begin(), gp->objects.end(), [&](const Object& o) { return o.id == q.id; })) mine.push_back(q);
    if (mine.empty()) continue;
    const std::vector<std::vector<float>> low = split(mine);
    for (size_t i = 0; i < mine.size(); i++) {
      Object& o = *find(mine[i].id).o;
      point(o, mine[i]);
      put(o, low[i]);
    }
    gp->due = Group::Prompted;
  }
}

void Sam3Many::paint(const std::vector<Painted>& p) {
  if (p.empty()) return;
  net_->dump = &dump;
  if (find(p[0].id).o) {                     // a known object is corrected, by itself
    if (p.size() > 1) FAIL("SAM 3 video: object %d is not new", p[0].id);
    Group& g = alone(p[0].id);
    const std::vector<std::vector<float>> low = split(p);
    point(g.objects[0], p[0]);
    put(g.objects[0], low[0]);
    g.due = Group::Prompted;
    g.cond = true;
    return;
  }
  // to the group with the least room that is enough for all of them, else a new one
  Group* g = nullptr;
  int least = INT32_MAX;
  for (auto& a : groups_) {
    int room = 0;
    for (uint32_t u : a->used) room += kSlots - __builtin_popcount(u);
    if (room >= (int)p.size() && room < least) { least = room; g = a.get(); }
  }
  if (!g) {
    groups_.push_back(std::make_unique<Group>());
    g = groups_.back().get();
    g->born = at_;
    g->cond = true;
    g->used.assign((p.size() + kSlots - 1) / kSlots, 0);
  }
  const std::vector<std::vector<float>> low = split(p);
  size_t slot = 0;
  for (size_t i = 0; i < p.size(); i++) {
    if (find(p[i].id).o) FAIL("SAM 3 video: object %d is not new", p[i].id);
    while (g->used[slot / kSlots] >> slot % kSlots & 1) slot++;
    g->used[slot / kSlots] |= 1u << slot % kSlots;
    Object o;
    o.id = p[i].id; o.slot = (int)slot;
    point(o, p[i]);
    put(o, low[i]);
    g->objects.push_back(std::move(o));
  }
  g->due = Group::Prompted;
}

}  // namespace korat
