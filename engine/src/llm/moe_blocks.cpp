// Routed experts in a GGUF file's block formats (arch/blockq.h): what llm/moe.cpp does with them instead of bf16, int8 or int4 blobs. A blob: the tiles of gate and up as [16 gate | 16 up]
// rows, then those of down; the source: the file's rows of gate, up, down one behind the other, as large. Each projection may have a format of its own in each layer
#include "llm/moe.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include "arch/chonk.h"
#include "arch/gemma.h"
#include "arch/ssm.h"
#include "arch/wide.h"
#include "core/gguf.h"
#include "llm/model.h"
#include "models/low_linear.h"
#include "models/stored_forms.h"
#include "core/parallel.h"
#include "runtime/runtime.h"
#include "runtime/sched/moe.h"
#include "runtime/seg.h"

namespace korat::llm {
namespace bq = kern::bq;

namespace {
// a layer's stacks in the order of a source: gate and up, or both in one (Gemma 4), then down
std::vector<std::string> names(const Source& s, int l, const std::string& ex) {
  const std::string p = strf("layers.%d.%s.", l, ex.c_str());
  if (s.has(p + "gate_up_proj")) return {p + "gate_up_proj", p + "down_proj"};
  if (!s.has(p + "gate_proj")) return {p + "up_proj", p + "down_proj"};  // (no gate)
  return {p + "gate_proj", p + "up_proj", p + "down_proj"};
}
}  // namespace

// The matrices of a blob in their order: gate and up as one, or one behind the other where they have two formats, then down
std::vector<Moe::BlockPart> Moe::blocks_parts(int l) const {
  const auto& f = bfmt_[l];
  std::vector<BlockPart> v;
  size_t at = 0, src = 0;
  auto put = [&](bq::Fmt x, int N, int K, bool both) {
    v.push_back({x, N, K, at, src, both});
    at = align_up(at + (size_t)bq::bytes(x, N, K), 256);
    src += (size_t)bq::src_row(x, K) * N;
  };
  if (f[2] == f[0]) put(f[0], GU_, H_, true);
  else put(f[0], I_, H_, false), put(f[2], I_, H_, false);
  put(f[1], H_, I_, false);
  return v;
}
// where the scales of NVFP4 matrices stand in a source of layer l, one per 16 rows of its parts
size_t Moe::src_gains(int l) const {
  const BlockPart p = blocks_parts(l).back();
  return align_up(p.src + (size_t)bq::src_row(p.f, p.K) * p.N, 16);
}

// the file's row of a slot's rows of gate and up, up's behind gate's
std::vector<int> Moe::row_map() const {
  std::vector<int> r(GU_);
  if (relu2_) {
    for (int i = 0; i < GU_; i++) r[i] = i;
    return r;
  }
  const auto m = swiglu_map(I_);
  for (int i = 0; i < GU_; i++) r[(*m)[i]] = i;
  return r;
}

// all of them, or none
bool Moe::find_forms(const Source& s, const std::string& ex) {
  forms_.clear();
  if (s.gguf() || c_.chonk.on || relu2_) return false;
  auto name = [&](int64_t i) {
    static const char* const part[3] = {"gate_proj", "up_proj", "down_proj"};
    return strf("layers.%d.%s.%d.%s.weight", file_layer((int)(i / 3 / E_)), ex.c_str(), (int)(i / 3 % E_), part[i % 3]);
  };
  if (!s.expert_form(name((int64_t)(c_.layers - 1) * E_ * 3))) return false;  // (the last layer's first: makers leave the first layer as it is)
  std::vector<std::shared_ptr<const StoredForm>> v((size_t)c_.layers * E_ * 3);
  std::atomic<int64_t> none{-1};
  parallel_for((int64_t)v.size(), 64, [&](int64_t i) {
    v[i] = s.expert_form(name(i));
    if (!v[i]) return none.store(i);
    const int N = i % 3 == 2 ? H_ : I_, K = i % 3 == 2 ? I_ : H_;
    if (v[i]->N != N || v[i]->K != K) FAIL("%s: %lld x %lld", name(i).c_str(), (long long)v[i]->N, (long long)v[i]->K);
  });
  mixed_ = none >= 0;
  forms_ = std::move(v);
  return true;
}

bool Moe::blocks_plan(const Source& s, const std::string& ex, const LoadOpts& o) {
  blk_ = false;
  if (c_.chonk.on && !s.gguf()) return mx_plan(s, o);
  const bool forms = find_forms(s, ex);
  if ((!s.gguf() && !forms) || !o.experts.file || H_ % 32 || I_ % 32 || GU_ % 64 || H_ % 16) return false;
  if (forms && (mixed_ || !s.expert_changes.empty())) {
    LOGW("experts: %s: as bf16 values", mixed_ ? "not all of them are in 4 bits" : "an adapter changes them");
    return false;
  }
  std::vector<size_t> dn, size;
  bfmt_.clear();
  for (int i = 0; i < c_.layers; i++) {
    if (forms) {
      bq::Fmt f[3];
      for (int k = 0; k < 3; k++) {
        const int t = forms_[(size_t)i * E_ * 3 + k]->blocks();
        bool all = block_fmt(t, &f[k]) && (k == 2 ? I_ : H_) % bq::src_block(f[k]) == 0;
        for (int e = 1; e < E_ && all; e++) all = forms_[((size_t)i * E_ + e) * 3 + k]->blocks() == t;
        if (!all) {
          LOGW("experts of layer %d in %s: as bf16 values", file_layer(i), forms_[(size_t)i * E_ * 3 + k]->name());
          return false;
        }
      }
      if (f[0] != f[1] && I_ % 64) return false;
      bfmt_.push_back({f[0], f[2], f[1]});
      dn.push_back(blocks_parts(i).back().at);
      size.push_back(align_up(dn.back() + (size_t)bq::bytes(f[2], H_, I_), 4096));
      continue;
    }
    const std::vector<std::string> n = names(s, file_layer(i), ex);
    for (const std::string& t : n)
      if (!s.has(t)) return false;
    const TInfo &g = s.info(n[0]), &u = s.info(n[n.size() - 2]), &d = s.info(n.back());
    bq::Fmt a, b, c;
    if (g.dt != DT::OTHER || !block_fmt(g.gg, &a) || !block_fmt(u.gg, &c) || !block_fmt(d.gg, &b) || (a != c && I_ % 64)) {
      LOGW("experts of %s / %s / %s: as bf16 values", gguf::name(g.gg), gguf::name(u.gg), gguf::name(d.gg));
      return false;
    }
    if (H_ % bq::src_block(a) || H_ % bq::src_block(c) || I_ % bq::src_block(b)) return false;
    const int64_t E = there_.empty() ? E_ : there_[i];
    if (g.shape != std::vector<int64_t>{E, n.size() == 2 ? GU_ : I_, H_} || u.shape != g.shape || d.shape != std::vector<int64_t>{E, H_, I_}) FAIL("%s: shape", n[0].c_str());
    bfmt_.push_back({a, b, c});
    dn.push_back(blocks_parts(i).back().at);
    size.push_back(align_up(dn.back() + (size_t)bq::bytes(b, H_, I_), 4096));
  }
  bdn_ = std::move(dn);
  // Slots of how many sizes: a cache a size costs its staging and transient slots (some 50 experts), one size for all the difference to the largest. The best cut of the sizes, by dynamic
  // programming over the sorted ones
  std::vector<size_t> u(size);
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  std::vector<int> n(u.size(), 0);
  for (size_t x : size) n[std::lower_bound(u.begin(), u.end(), x) - u.begin()]++;
  const double extra = 16 + std::max(2 * k_, 32);
  std::vector<double> best(u.size() + 1, 1e300);
  std::vector<size_t> from(u.size() + 1, 0);
  best[0] = 0;
  static const int most = getenv("KORAT_MOE_SIZES") ? std::max(1, atoi(getenv("KORAT_MOE_SIZES"))) : 0;  // (1: one size, as every other format has)
  for (size_t j = 1; j <= u.size(); j++)
    for (size_t i = most == 1 ? 0 : j; i-- > 0;) {
      double e = 0;
      for (size_t q = i; q < j; q++) e += (double)n[q] * E_;
      const double c = best[i] + (e + extra) * (double)u[j - 1];
      if (c < best[j]) best[j] = c, from[j] = i;
    }
  if (most == 1) from.assign(from.size(), 0);
  bblob_.clear();
  for (size_t j = u.size(); j; j = from[j]) bblob_.insert(bblob_.begin(), u[j - 1]);
  bcls_.clear();
  for (size_t x : size) bcls_.push_back((int)(std::lower_bound(bblob_.begin(), bblob_.end(), x) - bblob_.begin()));
  blob_ = bblob_.back();
  bbits_ = o.experts.a && *o.experts.a == kern::DT::I8 ? 8 : 16;
  // packed row n of gate / up is the file's row map[n], up's behind gate's
  bmap_ = upload(row_map(), false);
  at_ = kern::DT::BF16;
  gs_ = rot_gu_ = rot_dn_ = 0;
  blk_ = true;
  return true;
}

void Moe::blocks_source(const Source& s, const std::string& ex, int cls, datapath::ExpertCache::Opts& co) const {
  std::vector<int> ls;  // the layers of this size
  for (int l = 0; l < c_.layers; l++)
    if (bcls_[l] == cls) ls.push_back(l);
  co.layers = (int)ls.size();
  if (!there_.empty()) {
    co.count.clear();
    for (int l : ls) co.count.push_back(there_[l]);
  }
  co.slot = bblob_[cls];
  co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
  co.convert = [](const uint16_t*, uint8_t*, hipStream_t) { FAIL("moe: experts in blocks have no bf16 rows"); };
  size_t src = co.slot;  // (never less: RAM then keeps the tiles, and no hit packs them again)
  for (int l : ls) src = std::max(src, src_gains(l) + (size_t)(GU_ + H_) / 16 * 4);
  co.src_size = src;
  const Source* sp = &s;
  std::vector<int> fl;
  for (int l : ls) fl.push_back(file_layer(l));
  std::vector<size_t> gat;  // (NVFP4: the matrices' own scales behind the rows)
  std::vector<std::vector<BlockPart>> ps;
  for (int l : ls) {
    ps.push_back(blocks_parts(l));
    const auto& f = bfmt_[l];
    gat.push_back(std::count(f.begin(), f.end(), bq::Fmt::F4) ? src_gains(l) : 0);
  }
  if (!forms_.empty()) {
    co.ckpt = [this, ls, gat, ps](int l, int e, uint8_t* dst) {
      const std::shared_ptr<const StoredForm>* const f = &forms_[((size_t)ls[l] * E_ + e) * 3];
      if (gat[l]) {
        float* g = (float*)(dst + gat[l]);
        for (size_t p = 0; p < ps[l].size(); p++)
          for (int i = 0; i < ps[l][p].N / 16; i++) *g++ = f[p + 1 == ps[l].size() ? 2 : ps[l][p].both ? i & 1 : (int)p]->gain;  // (a slot's rows: 16 of gate, 16 of up)
      }
      for (int k = 0; k < 3; k++) f[k]->rows_blocks(0, f[k]->N, dst), dst += (size_t)f[k]->N * gguf::row_bytes(f[k]->blocks(), f[k]->K);
    };
    co.pieces = nullptr;
  } else
  co.ckpt = [sp, ex, fl, gat, ps](int l, int e, uint8_t* dst) {
    if (gat[l]) {
      const std::vector<std::string> n = names(*sp, fl[l], ex);
      float* g = (float*)(dst + gat[l]);
      for (size_t p = 0; p < ps[l].size(); p++)
        for (int i = 0; i < ps[l][p].N / 16; i++) *g++ = sp->gain(p + 1 == ps[l].size() ? n.back() : n[n.size() < 3 ? 0 : ps[l][p].both ? i & 1 : p], e);  // (a slot's rows: 16 of gate, 16 of up)
    }
    for (const std::string& k : names(*sp, fl[l], ex)) {
      const SafeTensors& f = sp->file(k);
      const TInfo& t = sp->info(k);
      const size_t b = t.nbytes / (size_t)t.shape[0];
      if (gguf::wider_type(t.gg) >= 0) {  // (into the blocks of a type that has a kernel, values unchanged)
        const int64_t R = t.shape[1], C = t.shape[2];
        const size_t rs = gguf::row_bytes(t.gg, C), rd = gguf::row_bytes(gguf::wider_type(t.gg), C);
        std::vector<uint8_t> own(t.made >= 0 ? b : 0);
        if (t.made >= 0) f.read_at(t, (size_t)e * b, b, own.data());
        const uint8_t* const src = t.made >= 0 ? own.data() : (const uint8_t*)f.data(t) + (size_t)e * b;
        for (int64_t r = 0; r < R; r++) gguf::recode_row(t.gg, src + r * rs, dst + r * rd, C);
        dst += R * rd;
        continue;
      }
      f.read_at(t, (size_t)e * b, b, dst);
      dst += b;
    }
  };
  if (forms_.empty()) co.pieces = [sp, ex, fl, gat](int l, int e, std::vector<datapath::ExpertCache::Opts::Piece>& v) {
    if (gat[l]) return false;
    size_t to = 0;
    for (const std::string& k : names(*sp, fl[l], ex)) {
      const TInfo& t = sp->info(k);
      if (gguf::wider_type(t.gg) >= 0 || t.made >= 0) return false;  // (recoded, or worked out, on the way)
      const SafeTensors& f = sp->file(k);
      const size_t b = t.nbytes / (size_t)t.shape[0];
      v.push_back({f.file(t), f.file_offset(t) + (size_t)e * b, b, to});
      to += b;
    }
    return true;
  };
  co.convert_src = [this, ls](int at, const uint8_t* src, uint8_t* slot, hipStream_t st) {
    const int l = ls[at];
    const std::vector<BlockPart> ps = blocks_parts(l);
    const size_t g0 = src_gains(l);
    size_t g = g0;
    for (const BlockPart& p : ps) {
      bq::PackA a;
      a.src = src + p.src; a.rb = bq::src_row(p.f, p.K); a.f = p.f; a.N = p.N; a.K = p.K; a.row = p.both ? bmap_.as<int>() : nullptr; a.out = slot + p.at;
      if (p.f == bq::Fmt::F4) a.gain = (const float*)(src + g);
      g += (size_t)p.N / 16 * 4;
      bq::pack(a, st);
    }
    static const bool check = getenv("KORAT_BQ_CHECK") != nullptr;  // (as load_blocks: the tiles' values against the file's rows as core/gguf.cpp decodes them)
    if (!check) return;
    HIP_CHECK(hipStreamSynchronize(st));
    std::vector<uint8_t> h(ps.back().at + (size_t)bq::bytes(ps.back().f, H_, I_)), raw(g);
    HIP_CHECK(hipMemcpy(h.data(), slot, h.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(raw.data(), src, raw.size(), hipMemcpyDeviceToHost));
    long bad = 0;
    const std::vector<int> map = row_map();
    g = g0;
    for (const BlockPart& p : ps) {
      const size_t rb = (size_t)bq::src_row(p.f, p.K);
      const int t = block_type_of(p.f);
      std::vector<float> v(p.K), w(p.K);
      for (int n = 0; n < p.N && t >= 0; n++) {
        bq::row_values(h.data() + p.at, p.f, p.K, n, v.data());
        gguf::dequant_row(t, raw.data() + p.src + (size_t)(p.both ? map[n] : n) * rb, w.data(), p.K);
        if (p.f == bq::Fmt::F4) for (float& x : w) x *= ((const float*)(raw.data() + g))[n / 16];
        bad += !std::equal(v.begin(), v.end(), w.begin());
      }
      g += (size_t)p.N / 16 * 4;
    }
    LOGI("layer %d, an expert's gate, up and down: %ld rows differ from the file's", first_ + l, bad);
  };
}

// a cache a size, with the same part of its experts in VRAM and in RAM as the others
void Moe::blocks_caches(const Source& s, const std::string& ex, const datapath::ExpertCache::Opts& all) {
  const int C = (int)bblob_.size();
  std::vector<datapath::ExpertCache::Opts> co(C, all);
  double bytes = 0, fixed = 0;
  std::vector<double> b(C), fx(C);
  for (int c = 0; c < C; c++) {
    if (mx_) mx_source(s, co[c]);
    else if (fp8_) fp8_source(s, ex, co[c]);
    else blocks_source(s, ex, c, co[c]);
    b[c] = (double)co[c].layers * E_ * co[c].slot;
    fx[c] = 16.0 * (align_up(co[c].src_size, 4096) + (1 << 16)) + (double)std::max<size_t>(2 * k_, std::min<size_t>(32, ((size_t)256 << 20) / co[c].slot)) * co[c].slot;
    bytes += b[c]; fixed += fx[c];
  }
  std::vector<int> n(C, 0);
  where_.clear();
  for (int l = 0; l < c_.layers; l++) where_.push_back({bcls_[l], n[bcls_[l]]++});
  size_t room = 0;
  if (C > 1) {
    room = datapath::HostMem::get().room((size_t)bytes);
    LOGI("experts of %d sizes, %.2f to %.2f MB: %.2f GB (%.2f with slots of the largest)", C, bblob_[0] / 1e6, bblob_.back() / 1e6, bytes / 1e9, (double)c_.layers * E_ * bblob_.back() / 1e9);
  }
  for (int c = 0; c < C; c++) {
    const double part = b[c] / bytes;
    if (C > 1) {
      co[c].share = part;
      co[c].vram = (size_t)(fx[c] + std::max(0.0, (double)all.vram - fixed) * part);
      co[c].vram_slots = (size_t)(all.vram_slots * part);
      co[c].ram_cap = (size_t)(all.ram_cap * part);
      co[c].ram_first = std::max<size_t>(1, (size_t)(room * part));
      co[c].usage.clear();  // (its order of layers is not a file's)
    }
    caches_.push_back(std::make_unique<datapath::ExpertCache>(co[c]));
  }
}

void Moe::blocks_act(int layer, const bf16_t* xn, int64_t ldn, int M, DBuf& xq) const {
  bq::ActA q;
  q.x = xn; q.ldx = ldn; q.x32 = false; q.M = M; q.K = H_; q.bits = bbits_;
  const auto& f = bfmt_[layer];
  q.sums = f[0] != bq::Fmt::M4 || f[2] != bq::Fmt::M4;
  xq = DBuf((size_t)bq::x_bytes(M, H_, bbits_));
  q.q = xq.as<uint8_t>();
  if (!rt::seg_mx_rows(q, M)) bq::act(q, st_main());
}

int Moe::free_fmt(int layer, int p) const { return fp8_ ? kern::kFp8Blocks : (int)bfmt_[layer][p]; }
bool Moe::blocks_free(int layer, int M) const {
  const auto& f = bfmt_[layer];
  if (bbits_ != 16 || f[0] != f[2] || !(relu2_ ? cap_ == 16.f && f[0] == bq::Fmt::M4 : cap_ <= 0.f) || !sched::moe_layer_blocks(M).on) return false;
  // (the two launches that stand for the layer's where some of its experts are still on their way: MoeFreeA)
  kern::MoeFreeA g, d;
  g.fmt = free_fmt(layer, 0); g.N = GU_; g.K = g.ldx = H_; g.ldo = I_; g.swiglu = !relu2_; g.capped = relu2_; g.mode = kern::OutMode::StoreBF16;
  d.fmt = free_fmt(layer, 1); d.N = d.ldo = H_; d.K = d.ldx = I_;
  return kern::moe_blocks_ok(g.fmt) && kern::moe_blocks_ok(d.fmt) && kern::moe_free_ok(g) && kern::moe_free_ok(d);
}

// js: experts in device memory with their pairs (token k_ + place); the rows of h they take from `slot` on
void Moe::blocks_compute(int layer, const std::vector<std::pair<const uint8_t*, std::vector<int>*>>& js, const uint8_t* xq, int M, int P, int& slot, bf16_t* h, float* y, bool last) {
  // entries by rows: up to 8, up to 16
  const std::vector<BlockPart> parts = blocks_parts(layer);
  const bool two = parts.size() == 3;  // (gate and up of two formats: products of their own)
  std::vector<bq::Ent> gu[2], dn[2], up[2];
  const int s0 = slot;
  for (auto& [blob, pairs] : js) {
    const int n = (int)pairs->size();
    for (int i0 = 0; i0 < n; i0 += bq::kEntRows) {
      bq::Ent a{}, b{};
      a.w = blob; b.w = blob + bdn_[layer];
      a.n = b.n = std::min(bq::kEntRows, n - i0);
      for (int i = 0; i < a.n; i++) {
        const int p = (*pairs)[i0 + i];
        a.row[i] = p / k_;
        a.out[i] = slot;
        b.row[i] = slot++ - s0;
        b.out[i] = p;
      }
      gu[a.n > 8].push_back(a);
      dn[a.n > 8].push_back(b);
      if (two) a.w = blob + parts[1].at, up[a.n > 8].push_back(a);
    }
  }
  // pinned -> device in stream order; a call's own region, which the next layer reuses only behind its routing's wait (as moe.cpp's entries)
  bq::Ent* const hp = h_bent_ + bent_used_;
  // (few entries, a step's: read where the host wrote them, a kilobyte over PCIe, instead of a copy command a layer)
  const bool there = fp8_ && M <= 16;
  bq::Ent* const dp = there ? hp : d_bent_.as<bq::Ent>() + bent_used_;
  int at[3][2], n = 0;
  for (int p = 0; p < 3; p++)
    for (int c = 0; c < 2; c++) {
      const auto& v = p == 2 ? up[c] : p ? dn[c] : gu[c];
      at[p][c] = n;
      if (bent_used_ + n + (int)v.size() > bent_cap_) FAIL("moe: %d entries past %d", bent_used_ + n + (int)v.size(), bent_cap_);
      std::copy(v.begin(), v.end(), hp + n);
      n += (int)v.size();
    }
  bent_used_ += n;
  // (a NemoChonk's: stages of the open decode segment, the copy too, where its builds have the format. Not while others are on their way from the RAM or the disk: a segment of a few experts costs more than
  // the four launches it saves)
  const auto& f = bfmt_[layer];
  const bool m4 = f[0] == bq::Fmt::M4 && f[1] == bq::Fmt::M4 && f[2] == bq::Fmt::M4 && relu2_, step = last && relu2_ && cap_ == 16.f && bbits_ == 16 && M <= kern::kSegMaxRows && rt::seg_scope_open(), capped = m4 && cap_ == 16.f;
  if (there) std::atomic_thread_fence(std::memory_order_release);
  else if (!step || !rt::seg_copy_h2d(dp, hp, (size_t)n * sizeof(bq::Ent), M)) HIP_CHECK(hipMemcpyAsync(dp, hp, (size_t)n * sizeof(bq::Ent), hipMemcpyHostToDevice, st_main()));
  auto run = [&](int p, const uint8_t* x, int N, int K, void* out, int64_t ldo, bool glu, kern::OutMode mode, const float* gate = nullptr) {
    for (int c = 0; c < 2; c++) {
      bq::EntA a;
      a.e = dp + at[p][c]; a.ne = (int)(p == 2 ? up[c] : p ? dn[c] : gu[c]).size(); a.rows = c ? 16 : 8;
      a.x = x; a.f = bfmt_[layer][p]; a.N = N; a.K = K; a.out = out; a.ldo = ldo; a.swiglu = glu; a.mode = mode; a.gate = gate; a.bits = bbits_;
      if (a.ne && fp8_) fp8_ents(a.e, a.ne, a.rows, x, N, K, out, ldo, glu);
      else if (a.ne) bq::ents(a, st_main());
    }
  };
  // ... with the activation at their end (cap) or without: into rows [0, rows) of out; false: not these
  auto run_mx = [&](int p, const uint8_t* x, int x_rows, int N, int K, void* out, int64_t ldo, bool cap, int rows) {
    for (int c = 0; c < 2; c++) {
      bq::EntA a;
      a.e = dp + at[p][c]; a.ne = (int)(p ? dn[c] : gu[c]).size(); a.rows = c ? 16 : 8;
      a.x = x; a.f = bfmt_[layer][p]; a.N = N; a.K = K; a.out = out; a.ldo = ldo; a.mode = cap ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32; a.bits = bbits_;
      if (!a.ne || (step && rt::seg_mx_ents(a, cap, x_rows, rows, M))) continue;
      if (!cap) bq::ents(a, st_main());
      else if (!capped || !kern::ents_capped(a, st_main())) return false;
    }
    return true;
  };
  if (relu2_ && cap_ == 16.f && run_mx(0, xq, M, I_, H_, h, I_, true, slot)) {
  } else if (relu2_) {
    DBuf u((size_t)(slot - s0) * I_ * 4);
    run(0, xq, I_, H_, u.as<float>() - (int64_t)s0 * I_, I_, false, kern::OutMode::StoreF32);
    square_rows(u.as<float>(), I_, slot - s0, h + (size_t)s0 * I_, 0);
  } else if (two) {
    DBuf g((size_t)(slot - s0) * I_ * 4);  // the gate's sums, then up's products with them
    float* const g0 = g.as<float>() - (int64_t)s0 * I_;
    run(0, xq, I_, H_, g0, I_, false, kern::OutMode::StoreF32);
    run(2, xq, I_, H_, h, I_, false, kern::OutMode::StoreBF16, g0);
  } else {
    run(0, xq, 2 * I_, H_, h, I_, true, kern::OutMode::StoreBF16);
  }
  if (fp8_) {
    DBuf hq;
    fp8_act(h + (size_t)s0 * I_, I_, slot - s0, I_, hq);
    return run(1, hq.as<uint8_t>(), H_, I_, y, H_, false, kern::OutMode::StoreF32);
  }
  bq::ActA q;
  q.x = h + (size_t)s0 * I_; q.ldx = I_; q.x32 = false; q.M = slot - s0; q.K = I_; q.bits = bbits_;
  q.sums = f[1] != bq::Fmt::M4;
  DBuf hq((size_t)bq::x_bytes(q.M, I_, bbits_));
  q.q = hq.as<uint8_t>();
  if (!step || !rt::seg_mx_rows(q, M)) bq::act(q, st_main());
  if (relu2_) run_mx(1, hq.as<uint8_t>(), q.M, H_, I_, y, H_, false, P);
  else run(1, hq.as<uint8_t>(), H_, I_, y, H_, false, kern::OutMode::StoreF32);
}

}  // namespace korat::llm
