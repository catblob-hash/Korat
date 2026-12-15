// wz container: encoding, packing, archive reading and CPU decoding (see wz.h).
#include "runtime/datapath/codec/wz/wz.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>

namespace korat::wz {
namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void par_for(int threads, size_t n, const std::function<void(size_t)>& f) {
  threads = std::max(1, std::min<int>(threads, (int)std::min<size_t>(n, 1024)));
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  for (int k = 0; k < threads; k++)
    th.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < n;) f(i);
    });
  for (auto& t : th) t.join();
}

void pwrite_all(int fd, const void* p, size_t n, uint64_t off) {
  const uint8_t* b = (const uint8_t*)p;
  while (n) {
    const ssize_t w = ::pwrite(fd, b, std::min<size_t>(n, 1u << 30), (off_t)off);
    if (w <= 0) throw std::runtime_error("wz: write failed");
    b += w;
    off += (uint64_t)w;
    n -= (size_t)w;
  }
}

inline size_t up(size_t v, size_t a) { return (v + a - 1) / a * a; }

}  // namespace

const char* canon_name(int c) {
  switch (c) {
    case kSign16: return "sign16";
    case kSign32: return "sign32";
    case kSign64: return "sign64";
    case kByte80: return "fp8";
    case kNib8: return "e2m1";
    case kGgMxfp4: return "gg-mxfp4";
    case kGgNvfp4: return "gg-nvfp4";
    default: return "none";
  }
}

template <bool kWrite>
static size_t negzero_impl(int canon, uint8_t* p, size_t n) {
  size_t c = 0;
  auto nib = [&](uint8_t* b) {
    const uint8_t v = *b;
    uint8_t o = v;
    if ((v & 0x0f) == 8) { o &= 0xf0; c++; }
    if ((v >> 4) == 8) { o &= 0x0f; c++; }
    if (kWrite) *b = o;
  };
  switch (canon) {
    case kSign16:
      for (size_t i = 0; i + 2 <= n; i += 2)
        if (p[i] == 0 && p[i + 1] == 0x80) { c++; if (kWrite) p[i + 1] = 0; }
      break;
    case kSign32:
      for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t v;
        memcpy(&v, p + i, 4);
        if (v == 0x80000000u) { c++; if (kWrite) p[i + 3] = 0; }
      }
      break;
    case kSign64:
      for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        if (v == 0x8000000000000000ull) { c++; if (kWrite) p[i + 7] = 0; }
      }
      break;
    case kByte80:
      for (size_t i = 0; i < n; i++)
        if (p[i] == 0x80) { c++; if (kWrite) p[i] = 0; }
      break;
    case kNib8:
      for (size_t i = 0; i < n; i++) nib(p + i);
      break;
    case kGgMxfp4:
      for (size_t b = 0; b + 17 <= n; b += 17)
        for (int j = 1; j < 17; j++) nib(p + b + j);
      break;
    case kGgNvfp4:
      for (size_t b = 0; b + 36 <= n; b += 36)
        for (int j = 4; j < 36; j++) nib(p + b + j);
      break;
    default: break;
  }
  return c;
}
size_t canonicalise(int canon, uint8_t* p, size_t n) { return negzero_impl<true>(canon, p, n); }
size_t count_negzero(int canon, const uint8_t* p, size_t n) { return negzero_impl<false>(canon, (uint8_t*)p, n); }

std::vector<ggz::Spec> candidates(const Tensor& t) {
  std::vector<ggz::Spec> v;
  if (t.raw) return v;
  if (t.width == 0) {
    ggz::Spec s = ggz::spec(t.gg);
    if (!s.cls.empty()) v.push_back(std::move(s));
    return v;
  }
  v.push_back(ggz::spec_elem(t.width));
  if (t.width == 1 && t.scale) {
    v.push_back(ggz::spec_bytes_prev(0, 7));
    v.push_back(ggz::spec_bytes_prev(3, 7));
  }
  if (t.width == 1 && !t.scale) {
    // codes: the previous code's magnitude (fp8 exponent top bits / sign-magnitude fp4 hi nibble: bits 4-6;
    // two's complement int8 / int4 hi nibble: sign and top bits 5-7)
    v.push_back(ggz::spec_bytes_prev(4, 7));
    v.push_back(ggz::spec_bytes_prev(5, 7));
  }
  if (t.width == 2 || t.width == 4) {
    v.push_back(ggz::spec_elem(t.width, 0, 3));
    v.push_back(ggz::spec_elem(t.width, 0, 7));
  }
  return v;
}

Region encode_tensor(const Tensor& t, const uint8_t* src, const Options& o) {
  Region R;
  const ggz::TierPlan tp = ggz::tier_plan(o.tier);
  if (tp.raw || t.raw || t.bytes < kMinCoded) return R;
  if (!o.only.empty() && t.name.find(o.only) == std::string::npos) return R;
  std::vector<ggz::Spec> cand = candidates(t);
  if (cand.empty()) return R;
  // value mode: canonical signed zero
  std::vector<uint8_t> canon;
  const uint8_t* data = src;
  if (o.value && t.canon != kNone) {
    const size_t nz = count_negzero(t.canon, src, t.bytes);
    if (nz) {
      canon.assign(src, src + t.bytes);
      R.negzero = canonicalise(t.canon, canon.data(), canon.size());
      data = canon.data();
    }
  }
  const double t0 = now_s();
  // the cheapest candidate; a candidate with more models must save > 0.2 % of the raw size
  int best = -1;
  double best_bits = 0;
  ggz::Plan plan;
  ggz::Models models;
  for (size_t c = 0; c < cand.size(); c++) {
    const ggz::Spec& s = cand[c];
    const size_t nu = t.bytes / s.bsz;
    if (nu == 0) continue;
    ggz::Models m;
    ggz::Plan p;
    try {
      p = ggz::choose_plan(s, data, nu, tp.budget, &m, o.threads, 0);  // 0: 10- or 12-bit probabilities
    } catch (const std::exception&) {
      continue;  // too many models
    }
    const double b = ggz::plan_bits(p);
    const bool better = best < 0 || (m.n > models.n ? b < best_bits - 0.002 * 8.0 * t.bytes : b < best_bits);
    if (better) {
      best = (int)c;
      best_bits = b;
      plan = std::move(p);
      models = std::move(m);
    }
  }
  if (best < 0 || plan.ncoded == 0) return R;
  const int bsz = plan.bsz;
  const size_t nu = t.bytes / bsz, tail = t.bytes - nu * bsz;
  // element units are small: scale L so a chunk is as large as a 128-byte-unit chunk (state overhead)
  const int L = t.width ? std::max(tp.L, (int)std::lround(tp.L * 128.0 / bsz)) : tp.L;
  ggz::Code code;
  try {
    ggz::encode(plan, models, data, nu, L, &code, o.threads);
  } catch (const std::exception&) {
    return R;
  }
  R.enc_s = now_s() - t0;
  // region layout
  RegHdr h{};
  memcpy(h.magic, "WZR1", 4);
  h.bsz = (uint32_t)bsz;
  h.ncoded = (uint32_t)plan.ncoded;
  h.nraw = (uint32_t)plan.nraw;
  h.nmodels = (uint32_t)models.n;
  h.pbits = (uint32_t)models.pbits;
  h.L = (uint32_t)L;
  h.tail = (uint32_t)tail;
  h.spec_type = (uint32_t)plan.type;
  h.nunits = nu;
  h.nchunks = code.nchunks();
  h.steps_off = sizeof(RegHdr);
  h.freq_off = up(h.steps_off + 6 * (size_t)bsz, 8);
  h.choff_off = up(h.freq_off + 512 * (size_t)models.n, 8);
  h.chunks_off = up(h.choff_off + 8 * (h.nchunks + 1), 16);
  h.tail_off = h.chunks_off + code.bytes.size();
  const size_t total = h.tail_off + tail;
  if ((double)total > (1.0 - ggz::kMinGain) * (double)t.bytes) return R;  // does not pay: raw
  R.bytes.assign(total, 0);
  uint8_t* q = R.bytes.data();
  memcpy(q, &h, sizeof h);
  for (int i = 0; i < bsz; i++) {
    const ggz::Step& s = plan.steps[i];
    uint8_t* e = q + h.steps_off + 6 * i;
    e[0] = s.pos; e[1] = s.coded; e[2] = s.model; e[3] = s.csrc; e[4] = s.cshift; e[5] = s.cmask;
  }
  memcpy(q + h.freq_off, models.freq.data(), 512 * (size_t)models.n);
  memcpy(q + h.choff_off, code.off.data(), 8 * (h.nchunks + 1));
  memcpy(q + h.chunks_off, code.bytes.data(), code.bytes.size());
  memcpy(q + h.tail_off, data + nu * bsz, tail);
  R.coded = true;
  R.est_bits = best_bits;
  R.plan = plan;
  R.models = models;
  if (o.verify) {
    const double v0 = now_s();
    RegView v;
    std::string err;
    std::vector<uint8_t> out(t.bytes);
    R.ok = parse_region(R.bytes.data(), R.bytes.size(), &v, &err) && decode_region(v, out.data(), o.threads) &&
           memcmp(out.data(), data, t.bytes) == 0;
    R.ver_s = now_s() - v0;
  }
  return R;
}

PackStats pack(const std::string& in, const std::string& out, const Options& o, bool quiet) {
  const int fd = ::open(in.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("wz: cannot open " + in);
  struct stat sb;
  fstat(fd, &sb);
  const size_t size = (size_t)sb.st_size;
  const uint8_t* map = size ? (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : nullptr;
  if (size && map == MAP_FAILED) throw std::runtime_error("wz: mmap failed");
  madvise((void*)map, size, MADV_SEQUENTIAL);
  Source src = scan(map, size, in);
  const int ofd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (ofd < 0) throw std::runtime_error("wz: cannot create " + out);
  PackStats st;
  st.src = size;
  std::vector<TRec> recs;
  std::vector<std::string> labels;
  std::map<std::string, uint32_t> label_id;
  std::string names;
  uint64_t pos = kAlign;
  FileHdr fh{};
  memcpy(fh.magic, "MWZv1\0\0\0", 8);
  fh.version = 1;
  fh.flags = o.value ? 1u : 0u;
  fh.src_size = size;
  fh.src_kind = src.kind;
  const ggz::TierPlan tp = ggz::tier_plan(o.tier);
  fh.L = (uint32_t)tp.L;
  fh.budget = (float)tp.budget;
  for (size_t i = 0; i < src.t.size(); i++) {
    const Tensor& t = src.t[i];
    if (!t.bytes) continue;
    const uint8_t* data = map + t.off;
    Region R = encode_tensor(t, data, o);
    if (R.coded && !R.ok) {
      st.bad++;
      fprintf(stderr, "wz: %s: CPU verification FAILED, stored raw\n", t.name.c_str());
      R = Region{};
    }
    TRec r{};
    r.src_off = t.off;
    r.src_bytes = t.bytes;
    r.reg_off = pos;
    r.gg = t.gg;
    r.width = (uint8_t)t.width;
    r.canon = (uint8_t)t.canon;
    r.coded = R.coded;
    r.negzero = R.negzero;
    r.name_off = (uint32_t)names.size();
    names += t.name;
    names.push_back('\0');
    auto li = label_id.find(t.label);
    if (li == label_id.end()) {
      li = label_id.emplace(t.label, (uint32_t)labels.size()).first;
      labels.push_back(t.label);
    }
    r.label = li->second;
    if (R.coded) {
      r.reg_bytes = R.bytes.size();
      pwrite_all(ofd, R.bytes.data(), R.bytes.size(), pos);
    } else {
      r.reg_bytes = t.bytes;
      pwrite_all(ofd, data, t.bytes, pos);
    }
    pos = up(pos + r.reg_bytes, kAlign);
    recs.push_back(r);
    st.by_label[t.label].first += t.bytes;
    st.by_label[t.label].second += r.reg_bytes;
    fh.src_tensor_bytes += t.bytes;
    fh.coded_bytes += r.reg_bytes;
    if (!quiet)
      fprintf(stderr, "%-60s %-28s %10.2f MB -> %.4f%s%s\n", t.name.c_str(), t.label.c_str(), t.bytes / 1e6,
              (double)r.reg_bytes / t.bytes, R.coded ? "" : " raw", R.negzero ? " (canonical -0)" : "");
  }
  // gaps: source bytes outside every tensor
  std::vector<GapRec> gaps;
  {
    std::vector<std::pair<uint64_t, uint64_t>> iv;
    for (auto& r : recs) iv.push_back({r.src_off, r.src_off + r.src_bytes});
    std::sort(iv.begin(), iv.end());
    uint64_t at = 0, gd = 0;
    auto gap = [&](uint64_t a, uint64_t b) {
      if (b <= a) return;
      gaps.push_back(GapRec{a, b - a, gd});
      gd += b - a;
    };
    for (auto& [a, b] : iv) {
      gap(at, a);
      at = std::max(at, b);
    }
    gap(at, size);
    fh.gap_off = pos;
    fh.gap_bytes = gd;
    for (auto& g : gaps) pwrite_all(ofd, map + g.src_off, g.len, fh.gap_off + g.data_off);
    pos = up(pos + gd, 16);
  }
  std::string lab;
  for (auto& l : labels) { lab += l; lab.push_back('\0'); }
  fh.ntensors = (uint32_t)recs.size();
  fh.ngaps = (uint32_t)gaps.size();
  fh.nlabels = (uint32_t)labels.size();
  fh.dir_off = pos;
  fh.dir_bytes = recs.size() * sizeof(TRec) + gaps.size() * sizeof(GapRec) + lab.size() + names.size();
  {
    std::vector<uint8_t> dir(fh.dir_bytes);
    uint8_t* d = dir.data();
    memcpy(d, recs.data(), recs.size() * sizeof(TRec));
    d += recs.size() * sizeof(TRec);
    memcpy(d, gaps.data(), gaps.size() * sizeof(GapRec));
    d += gaps.size() * sizeof(GapRec);
    memcpy(d, lab.data(), lab.size());
    d += lab.size();
    memcpy(d, names.data(), names.size());
    pwrite_all(ofd, dir.data(), dir.size(), fh.dir_off);
  }
  std::vector<uint8_t> h0(kAlign, 0);
  memcpy(h0.data(), &fh, sizeof fh);
  pwrite_all(ofd, h0.data(), h0.size(), 0);
  st.out = fh.dir_off + fh.dir_bytes;
  if (ftruncate(ofd, (off_t)st.out) != 0) throw std::runtime_error("wz: truncate failed");
  ::close(ofd);
  munmap((void*)map, size);
  ::close(fd);
  return st;
}

// ---------------- reading ----------------
bool Archive::open(const std::string& path, std::string* err) {
  fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) { *err = "cannot open " + path; return false; }
  struct stat sb;
  fstat(fd, &sb);
  size = (size_t)sb.st_size;
  if (size < kAlign) { *err = "too small"; return false; }
  map = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) { map = nullptr; *err = "mmap failed"; return false; }
  memcpy(&h, map, sizeof h);
  if (memcmp(h.magic, "MWZv1\0\0\0", 8) || h.version != 1) { *err = "not a wz v1 file"; return false; }
  if (h.dir_off + h.dir_bytes > size) { *err = "directory past the end"; return false; }
  const uint8_t* d = map + h.dir_off;
  const size_t need = h.ntensors * sizeof(TRec) + h.ngaps * sizeof(GapRec);
  if (need > h.dir_bytes) { *err = "short directory"; return false; }
  t.resize(h.ntensors);
  memcpy(t.data(), d, h.ntensors * sizeof(TRec));
  d += h.ntensors * sizeof(TRec);
  gaps.resize(h.ngaps);
  memcpy(gaps.data(), d, h.ngaps * sizeof(GapRec));
  d += h.ngaps * sizeof(GapRec);
  const char* s = (const char*)d;
  const char* e = (const char*)map + h.dir_off + h.dir_bytes;
  for (uint32_t i = 0; i < h.nlabels; i++) {
    const char* z = (const char*)memchr(s, 0, e - s);
    if (!z) { *err = "bad label table"; return false; }
    labels.emplace_back(s, z);
    s = z + 1;
  }
  const char* nb = s;
  for (auto& r : t) {
    if (r.reg_off + r.reg_bytes > size || r.label >= labels.size() || nb + r.name_off >= e) {
      *err = "bad tensor record";
      return false;
    }
    names.emplace_back(nb + r.name_off);
  }
  return true;
}
Archive::~Archive() {
  if (map) munmap((void*)map, size);
  if (fd >= 0) ::close(fd);
}

bool parse_region(const uint8_t* reg, size_t bytes, RegView* v, std::string* err) {
  if (bytes < sizeof(RegHdr)) { *err = "short region"; return false; }
  const RegHdr* h = (const RegHdr*)reg;
  if (memcmp(h->magic, "WZR1", 4) || h->bsz == 0 || h->bsz > (uint32_t)ggz::kMaxBsz ||
      h->nmodels > (uint32_t)ggz::kMaxModels || h->tail_off + h->tail > bytes || h->chunks_off > h->tail_off ||
      h->choff_off + 8 * (h->nchunks + 1) > h->chunks_off || h->L == 0) {
    *err = "bad region header";
    return false;
  }
  v->h = h;
  ggz::Plan& p = v->plan;
  p = ggz::Plan{};
  p.type = (int)h->spec_type;
  p.bsz = (int)h->bsz;
  p.nmodels = (int)h->nmodels;
  p.steps.resize(h->bsz);
  std::vector<int> seen(h->bsz, 0);
  for (uint32_t i = 0; i < h->bsz; i++) {
    const uint8_t* e = reg + h->steps_off + 6 * i;
    ggz::Step& s = p.steps[i];
    s.pos = e[0]; s.coded = e[1]; s.model = e[2]; s.csrc = e[3]; s.cshift = e[4]; s.cmask = e[5];
    if (s.pos >= h->bsz || s.csrc >= h->bsz || s.cmask > 7 || s.cshift > 7 ||
        (s.coded && s.model + s.cmask >= (int)h->nmodels)) {
      *err = "bad step";
      return false;
    }
    seen[s.pos]++;
    (s.coded ? p.ncoded : p.nraw)++;
  }
  for (int x : seen)
    if (x != 1) { *err = "steps do not cover the unit"; return false; }
  if (p.ncoded != (int)h->ncoded || p.nraw != (int)h->nraw) { *err = "step counts"; return false; }
  if (h->pbits != (uint32_t)ggz::kProbBits && h->pbits != (uint32_t)ggz::kProbBitsHi) {
    *err = "bad probability precision";
    return false;
  }
  v->models.n = (int)h->nmodels;
  v->models.pbits = (int)h->pbits;
  v->models.freq.assign((const uint16_t*)(reg + h->freq_off), (const uint16_t*)(reg + h->freq_off) + 256 * h->nmodels);
  for (int m = 0; m < v->models.n; m++) {
    uint32_t sum = 0;
    for (int s = 0; s < 256; s++) sum += v->models.freq[(size_t)m * 256 + s];
    if (sum != (1u << h->pbits)) { *err = "bad frequency table"; return false; }
  }
  v->choff = (const uint64_t*)(reg + h->choff_off);
  v->chunks = reg + h->chunks_off;
  v->tail = reg + h->tail_off;
  if (v->choff[0] != 0 || v->choff[h->nchunks] != h->tail_off - h->chunks_off) { *err = "chunk table"; return false; }
  for (uint64_t c = 0; c < h->nchunks; c++)
    if (v->choff[c + 1] < v->choff[c]) { *err = "chunk table order"; return false; }
  const uint64_t cb = (uint64_t)ggz::kLanes * h->L;
  if ((h->nunits + cb - 1) / cb != h->nchunks) { *err = "chunk count"; return false; }
  return true;
}

bool decode_region(const RegView& v, uint8_t* out, int threads) {
  std::vector<uint8_t> sym;
  std::vector<uint32_t> fc;
  ggz::make_luts(v.models, &sym, &fc);
  const RegHdr* h = v.h;
  const uint64_t cb = (uint64_t)ggz::kLanes * h->L;
  std::atomic<bool> ok{true};
  par_for(threads, h->nchunks, [&](size_t c) {
    const uint64_t b0 = c * cb, n = std::min<uint64_t>(cb, h->nunits - b0);
    if (!ggz::decode_chunk(v.plan, sym.data(), fc.data(), v.chunks + v.choff[c], v.choff[c + 1] - v.choff[c], (int)n,
                           out + b0 * h->bsz, v.models.pbits))
      ok = false;
  });
  memcpy(out + h->nunits * h->bsz, v.tail, h->tail);
  return ok;
}

bool decode_tensor(const Archive& a, size_t i, uint8_t* out, int threads) {
  const TRec& r = a.t[i];
  if (!r.coded) {
    memcpy(out, a.region(i), r.src_bytes);
    return true;
  }
  RegView v;
  std::string err;
  if (!parse_region(a.region(i), r.reg_bytes, &v, &err)) return false;
  if (v.h->nunits * v.h->bsz + v.h->tail != r.src_bytes) return false;
  return decode_region(v, out, threads);
}

void unpack(const std::string& in, const std::string& out, int threads) {
  Archive a;
  std::string err;
  if (!a.open(in, &err)) throw std::runtime_error("wz: " + in + ": " + err);
  const int ofd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (ofd < 0) throw std::runtime_error("wz: cannot create " + out);
  if (ftruncate(ofd, (off_t)a.h.src_size) != 0) throw std::runtime_error("wz: truncate failed");
  for (auto& g : a.gaps) pwrite_all(ofd, a.map + a.h.gap_off + g.data_off, g.len, g.src_off);
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < a.t.size(); i++) {
    const TRec& r = a.t[i];
    if (!r.coded) {
      pwrite_all(ofd, a.region(i), r.src_bytes, r.src_off);
      continue;
    }
    buf.resize(r.src_bytes);
    if (!decode_tensor(a, i, buf.data(), threads)) throw std::runtime_error("wz: corrupt region of " + a.names[i]);
    pwrite_all(ofd, buf.data(), r.src_bytes, r.src_off);
  }
  ::close(ofd);
}

}  // namespace korat::wz
