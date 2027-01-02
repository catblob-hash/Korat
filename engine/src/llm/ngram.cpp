#include "llm/ngram.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <cmath>
#include <sstream>
#include "core/common.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "llm/cpu.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "arch/llm_dims.h"
#include "arch/llm_kernels.h"
#include <atomic>

namespace korat::llm {

static std::vector<int64_t> host_i64(const Source& s, const std::string& name) {
  const TInfo& t = s.info(name);
  if (t.dt != korat::DT::I64) FAIL("%s: expected int64", name.c_str());
  std::vector<int64_t> v(t.numel());
  memcpy(v.data(), s.file(name).data(t), v.size() * 8);
  return v;
}

void NgramTable::load(const Source& s, const Config& c, int layer, CpuPool* pool) {
  pool_ = pool;
  ngram_ = c.ngram;
  hpn_ = c.heads_per_ngram;
  nh_ = (c.ngram - 1) * c.heads_per_ngram;
  dim_ = c.ple_dim / nh_;
  eos_ = c.ple_eos >= 0 ? c.ple_eos : c.eos.empty() ? 0 : c.eos[0];
  if (s.gguf()) return load_gguf(s, c, layer);
  const std::string p = strf("layers.%d.ple.ple_embedding.", layer);
  auto m = host_i64(s, p + "layer_multipliers");
  if ((int)m.size() != ngram_) FAIL("ngram multipliers: %zu", m.size());
  for (int i = 0; i < ngram_; i++) mult_[i] = m[i];
  hsize_ = host_i64(s, p + "ngram_heads_vocab_sizes");
  hoff_ = host_i64(s, p + "ngram_heads_offsets");
  if ((int)hsize_.size() != nh_ || (int)hoff_.size() != nh_) FAIL("ngram heads");
  // parts: ngram_embedding.shard_K.weight, in K order
  std::map<int, std::string> names;
  const std::string sp = p + "ngram_embedding.shard_";
  for (auto& n : s.x16_names(sp)) names[atoi(n.c_str() + sp.size())] = n;
  if (names.empty())
    for (auto& n : s.names())
      if (n.compare(0, sp.size(), sp) == 0) names[atoi(n.c_str() + sp.size())] = n;
  if (names.empty()) FAIL("%s: n-gram embedding not found", p.c_str());
  int64_t start = 0;
  for (auto& [k, n] : names) {
    Part pt;
    pt.start = start;
    if (s.has_x16(n)) {
      pt.f = std::make_unique<x16::File>();
      pt.f->open(s.x16_path(n));
      pt.rows = pt.f->h.shape[0];
      if (pt.f->h.shape[1] != dim_ || pt.f->h.block_elems % dim_) FAIL("%s: shape", n.c_str());
      pt.lut = x16::make_lut(pt.f->tables[0]);
    } else {
      const TInfo& t = s.info(n);
      if (t.dt != korat::DT::BF16 || t.shape[1] != dim_) FAIL("%s: expected bf16 [rows, %d]", n.c_str(), dim_);
      pt.rows = t.shape[0];
      pt.raw = (const uint16_t*)s.file(n).data(t);
    }
    start += pt.rows;
    parts_.push_back(std::move(pt));
  }
  if (!parts_.empty() && parts_[0].f) {
    std::vector<uint32_t> l;
    for (auto& p : parts_) l.insert(l.end(), p.lut.begin(), p.lut.end());
    HIP_CHECK(hip_malloc((void**)&luts_dev_, l.size() * 4));
    HIP_CHECK(hipMemcpy(luts_dev_, l.data(), l.size() * 4, hipMemcpyHostToDevice));
    io_ = std::make_unique<datapath::IoPool>(32);
  }
  LOGI("n-gram table of layer %d: %d heads x %d, %zu parts, %lld rows (%.1f GB bf16)", layer, nh_, dim_, parts_.size(),
       (long long)start, start * dim_ * 2.0 / 1e9);
}

void NgramTable::load_gguf(const Source& s, const Config& c, int layer) {
  const SafeTensors& st = *s.gguf();
  const std::string arch = st.meta("general.architecture");
  auto list = [&](const char* k, size_t n) {
    std::vector<int64_t> v;
    std::stringstream t(st.meta(arch + ".ple." + k));
    for (std::string x; std::getline(t, x, ',');) v.push_back((int64_t)std::stoull(x));
    if (v.size() < n) FAIL("%s: %s.ple.%s has %zu numbers, %zu wanted", st.path().c_str(), arch.c_str(), k, v.size(), n);
    v.resize(n);
    return v;
  };
  const std::vector<int64_t> m = list("layer_multipliers", ngram_);
  for (int i = 0; i < ngram_; i++) mult_[i] = m[i];
  hoff_ = list("head_offsets", nh_);
  hsize_ = list("head_vocab_sizes", nh_);
  const std::string n = strf("layers.%d.ple.ple_embedding.ngram_embedding", layer);
  if (!s.has(n + ".weight")) FAIL("%s: no per_layer_token_embd.weight: the n-gram table is a file of its own here, to lie beside the model as the last part of the split", st.path().c_str());
  const TInfo& t = s.info(n + ".weight");
  if (t.shape.size() != 2 || t.shape[1] != dim_ || t.gg < 0) FAIL("%s: per_layer_token_embd.weight: shape", st.path().c_str());
  Part p;
  p.rows = t.shape[0];
  for (int h = 0; h < nh_; h++) {
    if (hsize_[h] <= 0 || hoff_[h] < 0 || hoff_[h] + hsize_[h] > p.rows) FAIL("%s: n-gram head %d: rows %lld + %lld of %lld", st.path().c_str(), h, (long long)hoff_[h], (long long)hsize_[h], (long long)p.rows);
    for (int k = 0; k < h; k++)  // (each head has rows of its own; not so: numbers rounded by a converter)
      if (hoff_[h] < hoff_[k] + hsize_[k] && hoff_[k] < hoff_[h] + hsize_[h]) FAIL("%s: n-gram heads %d and %d share rows", st.path().c_str(), k, h);
  }
  p.gg = t.gg;
  p.rb = gguf::row_bytes(t.gg, dim_);
  std::string in;
  s.file(n + ".weight").lies(t, in, p.fd, p.off);
  if (t.gg == gguf::I8) {
    if (!s.has(n + ".scale")) FAIL("%s: per_layer_token_embd: bytes without a scale", st.path().c_str());
    p.scale = host_f32(s, n + ".scale").at(0);
  }
  parts_.push_back(std::move(p));
  io_ = std::make_unique<datapath::IoPool>(32);
  LOGI("n-gram table of layer %d: %d heads x %d, %lld rows of %s (%.1f GB)", layer, nh_, dim_, (long long)t.shape[0], t.gg == gguf::I8 ? "FP8" : gguf::name(t.gg), t.nbytes / 1e9);
}

void NgramTable::decode(const uint8_t* rows, const int64_t* at, int n, uint16_t* out) const {
  const Part& p = parts_[0];
  parallel_ranges(n, 512, [&](int64_t a, int64_t b) {
    std::vector<float> v(dim_);
    for (int64_t i = a; i < b; i++) {
      const uint8_t* const r = rows + at[i];
      uint16_t* const o = out + (size_t)i * dim_;
      if (p.gg == gguf::BF16) { memcpy(o, r, (size_t)dim_ * 2); continue; }
      if (p.gg == gguf::I8) {  // E4M3
        for (int k = 0; k < dim_; k++) {
          const int e = r[k] >> 3 & 15, m = r[k] & 7;
          const float x = (r[k] & 127) == 127 ? NAN : e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
          v[k] = (r[k] & 128 ? -x : x) * p.scale;
        }
      } else {
        gguf::dequant_row(p.gg, r, v.data(), dim_);
      }
      for (int k = 0; k < dim_; k++) o[k] = f2bf(v[k]);
    }
  });
}

void NgramTable::ids(const int* tok, int n, Ctx& ctx, int64_t* out) const {
  for (int i = 0; i < n; i++) {
    const int t = tok[i];
    const int c1 = ctx.c1;
    const int c2 = ctx.c1 == eos_ ? eos_ : ctx.c2;  // shifts never cross an end-of-sequence token
    const uint64_t a = (uint64_t)(int64_t)t * (uint64_t)mult_[0];
    const uint64_t m2 = a ^ ((uint64_t)(int64_t)c1 * (uint64_t)mult_[1]);
    const uint64_t m3 = m2 ^ ((uint64_t)(int64_t)c2 * (uint64_t)mult_[2]);
    for (int h = 0; h < nh_; h++) {
      const int order = 2 + h / hpn_;
      const int64_t mixed = (int64_t)(order == 2 ? m2 : m3);
      int64_t r = mixed % hsize_[h];
      if (r < 0) r += hsize_[h];
      out[(size_t)i * nh_ + h] = r + hoff_[h];
    }
    ctx.c2 = ctx.c1;
    ctx.c1 = t;
  }
}

NgramTable::NgramTable() = default;
NgramTable::~NgramTable() {
  io_.reset();
  if (luts_dev_) (void)hipFree(luts_dev_);
}

int NgramTable::locate(int64_t r, int64_t& block, int& row) const {
  int pi = (int)(std::upper_bound(parts_.begin(), parts_.end(), r, [](int64_t v, const Part& p) { return v < p.start; }) -
                 parts_.begin()) - 1;
  if (pi < 0 || r - parts_[pi].start >= parts_[pi].rows) FAIL("n-gram row %lld out of range", (long long)r);
  const int64_t lr = r - parts_[pi].start;
  const int rpb = parts_[pi].f ? (int)(parts_[pi].f->h.block_elems / dim_) : 1;
  block = lr / rpb;
  row = (int)(lr % rpb);
  return pi;
}

struct NgramTable::Fetch {
  int n = 0;
  std::vector<int> part;       // per block
  std::vector<int64_t> block;
  std::vector<size_t> off;     // byte offset of the block in the staging buffer
  std::vector<int> gidx;       // per id: row of the decoded block area (block slot * rows_per_block + row)
  std::vector<uint16_t> raw;   // bf16 checkpoint rows (no x16): rows in order
  std::vector<int64_t> at;     // GGUF rows: the byte of each id's in the staging buffer
  uint8_t* stage = nullptr;    // pinned (the table's staging buffer)
  size_t bytes = 0;
  datapath::RangeReads reads;
  Timer t;
};

std::shared_ptr<NgramTable::Fetch> NgramTable::begin(const int64_t* ids, int n) {
  auto f = std::make_shared<Fetch>();
  f->n = n;
  if (!parts_.empty() && parts_[0].gg >= 0) {  // a GGUF file's rows: those that share a 4 KB page in one read
    const Part& p = parts_[0];
    std::vector<int64_t> u(ids, ids + n);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    if (u.front() < 0 || u.back() >= p.rows) FAIL("n-gram row %lld out of range", (long long)(u.front() < 0 ? u.front() : u.back()));
    std::vector<size_t> to(u.size());
    std::vector<datapath::RangeReads::Range> rr;
    for (size_t i = 0; i < u.size(); i++) {
      const uint64_t a = p.off + (uint64_t)u[i] * p.rb, e = a + p.rb;
      if (!rr.empty() && a <= (rr.back().off + rr.back().len + 4095) / 4096 * 4096) rr.back().len = (size_t)(e - rr.back().off);
      else rr.push_back({p.fd, a, p.rb, f->bytes});
      to[i] = rr.back().dst + (size_t)(a - rr.back().off);
      f->bytes = rr.back().dst + rr.back().len;
    }
    f->at.resize(n);
    for (int i = 0; i < n; i++) f->at[i] = (int64_t)to[std::lower_bound(u.begin(), u.end(), ids[i]) - u.begin()];
    f->stage = stage_.reserve(f->bytes);
    const size_t per = std::max<size_t>(1, rr.size() / 128);
    f->reads.start(*io_, f->stage, std::move(rr), per);
    return f;
  }
  if (parts_.empty() || !parts_[0].f) {  // raw checkpoint rows: copy now
    f->raw.resize((size_t)n * dim_);
    lookup(ids, n, f->raw.data());
    return f;
  }
  // unique blocks, grouped by part (the GPU decoder shares a table per 4 blocks): sort (part, block) keys
  std::vector<uint64_t> key(n);
  std::vector<int> rowv(n);
  for (int i = 0; i < n; i++) {
    int64_t bl;
    const int pi = locate(ids[i], bl, rowv[i]);
    key[i] = ((uint64_t)pi << 40) | (uint64_t)bl;
  }
  std::vector<uint64_t> uk(key);
  std::sort(uk.begin(), uk.end());
  uk.erase(std::unique(uk.begin(), uk.end()), uk.end());
  const int rpb = (int)(parts_[0].f->h.block_elems / dim_);
  std::vector<int> slot_of(uk.size());
  int k = 0, prev = -1;
  for (size_t u = 0; u < uk.size(); u++) {
    const int pi = (int)(uk[u] >> 40);
    if (pi != prev) {  // pad the previous part's run to a multiple of 4 blocks
      while (k % 4) { f->part.push_back(prev); f->block.push_back(-1); k++; }
      prev = pi;
    }
    slot_of[u] = k++;
    f->part.push_back(pi);
    f->block.push_back((int64_t)(uk[u] & ((1ull << 40) - 1)));
  }
  while (k % 4) { f->part.push_back(prev); f->block.push_back(-1); k++; }
  f->gidx.resize(n);
  for (int i = 0; i < n; i++) {
    const size_t u = std::lower_bound(uk.begin(), uk.end(), key[i]) - uk.begin();
    f->gidx[i] = slot_of[u] * rpb + rowv[i];
  }
  f->off.resize(k);
  for (int b = 0; b < k; b++) {
    f->off[b] = f->bytes;
    if (f->block[b] >= 0) {
      const Part& p = parts_[f->part[b]];
      f->bytes += align_up(p.f->boff[f->block[b] + 1] - p.f->boff[f->block[b]], 16);
    }
  }
  f->stage = stage_.reserve(f->bytes);
  std::vector<datapath::RangeReads::Range> rr;
  for (int b = 0; b < k; b++) {
    if (f->block[b] < 0) continue;
    const Part& p = parts_[f->part[b]];
    const uint64_t a = p.f->boff[f->block[b]], e = p.f->boff[f->block[b] + 1];
    rr.push_back({p.f->fd, p.f->h.data_off + a, (size_t)(e - a), f->off[b]});
  }
  f->reads.start(*io_, f->stage, std::move(rr), std::max(1, k / 128));  // a few hundred jobs
  return f;
}

void NgramTable::finish(Fetch& f, uint16_t* out_dev, hipStream_t st) {
  if (!f.raw.empty()) {
    HIP_CHECK(hipMemcpyAsync(out_dev, f.raw.data(), f.raw.size() * 2, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipStreamSynchronize(st));
    return;
  }
  f.reads.wait();
  read_ms += f.t.ms();
  if (!f.at.empty()) {
    f.raw.resize((size_t)f.n * dim_);
    decode(f.stage, f.at.data(), f.n, f.raw.data());
    blocks_read += f.n;
    HIP_CHECK(hipMemcpyAsync(out_dev, f.raw.data(), f.raw.size() * 2, hipMemcpyHostToDevice, st));
    HIP_CHECK(hipStreamSynchronize(st));
    stage_.done(nullptr);
    return;
  }
  const int k = (int)f.part.size();
  blocks_read += k;
  const int be = (int)parts_[0].f->h.block_elems;
  std::vector<x16::Blk> d(k);
  for (int b = 0; b < k; b++) {
    const Part& p = parts_[f.part[b]];
    d[b] = {f.off[b], (uint64_t)b * be, f.block[b] < 0 ? 0u : (uint32_t)p.f->block_n((int)f.block[b]), (uint32_t)f.part[b]};
  }
  DBuf comp(std::max<size_t>(f.bytes, 16)), dd = upload(d), dec((size_t)k * be * 2), gi = upload(f.gidx);
  HIP_CHECK(hipMemcpyAsync(comp.get(), f.stage, f.bytes, hipMemcpyHostToDevice, st));
  x16::decode_gpu(comp.as<uint8_t>(), dd.as<x16::Blk>(), k, (const uint32_t*)luts_dev_, dec.as<bf16_t>(), st);
  kern::gather_rows_d(dec.get(), out_dev, gi.as<int>(), f.n, (int64_t)dim_ * 2, st);
  HIP_CHECK(hipStreamSynchronize(st));  // the staging buffer is reused by the next fetch
  stage_.done(nullptr);
}

void NgramTable::lookup(const int64_t* ids, int n, uint16_t* out) const {
  Timer t;
  if (!parts_.empty() && parts_[0].gg >= 0) {
    const Part& p = parts_[0];
    std::vector<uint8_t> b((size_t)n * p.rb);
    std::vector<int64_t> at(n);
    for (int i = 0; i < n; i++) {
      at[i] = (int64_t)(i * p.rb);
      if (ids[i] < 0 || ids[i] >= p.rows || !datapath::read_full(p.fd, &b[(size_t)at[i]], p.rb, p.off + (uint64_t)ids[i] * p.rb)) FAIL("n-gram row %lld", (long long)ids[i]);
    }
    decode(b.data(), at.data(), n, out);
    return;
  }
  // unique blocks needed
  struct Need {
    int part;
    int64_t block;
  };
  std::map<std::pair<int, int64_t>, int> blocks;
  std::vector<std::pair<int, int64_t>> where(n);  // (block slot, row in block) per id
  std::vector<Need> list;
  for (int i = 0; i < n; i++) {
    const int64_t r = ids[i];
    int pi = (int)(std::upper_bound(parts_.begin(), parts_.end(), r, [](int64_t v, const Part& p) { return v < p.start; }) -
                   parts_.begin()) - 1;
    if (pi < 0 || r - parts_[pi].start >= parts_[pi].rows) FAIL("n-gram row %lld out of range", (long long)r);
    const Part& p = parts_[pi];
    const int64_t lr = r - p.start;
    if (p.raw) {
      memcpy(out + (size_t)i * dim_, p.raw + lr * dim_, (size_t)dim_ * 2);
      where[i] = {-1, 0};
      continue;
    }
    const int rpb = (int)(p.f->h.block_elems / dim_);
    auto key = std::make_pair(pi, lr / rpb);
    auto it = blocks.find(key);
    int slot;
    if (it == blocks.end()) {
      slot = (int)list.size();
      blocks[key] = slot;
      list.push_back({pi, lr / rpb});
    } else {
      slot = it->second;
    }
    where[i] = {slot, lr % rpb};
  }
  if (list.empty()) return;
  const int be = (int)parts_[list[0].part].f->h.block_elems;
  std::vector<uint16_t> dec((size_t)list.size() * be);
  auto work = [&](int k) {
    const Part& p = parts_[list[k].part];
    const int64_t b = list[k].block;
    const uint64_t a = p.f->boff[b], e = p.f->boff[b + 1];
    std::vector<uint8_t> buf(e - a);
    if (!datapath::read_full(p.f->fd, buf.data(), buf.size(), p.f->h.data_off + a)) FAIL("n-gram read failed");
    x16::decode_block_lut(buf.data(), p.f->block_n((int)b), p.lut.data(), dec.data() + (size_t)k * be);
  };
  if (pool_ && list.size() > 2) pool_->run((int)list.size(), work);
  else
    for (int k = 0; k < (int)list.size(); k++) work(k);
  for (int i = 0; i < n; i++)
    if (where[i].first >= 0)
      memcpy(out + (size_t)i * dim_, dec.data() + (size_t)where[i].first * be + where[i].second * dim_, (size_t)dim_ * 2);
  const_cast<NgramTable*>(this)->read_ms += t.ms();
  const_cast<NgramTable*>(this)->blocks_read += list.size();
}

}  // namespace korat::llm
