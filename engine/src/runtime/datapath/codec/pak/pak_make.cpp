// Compressing a model file (pak.h). The file is read once, in windows; a window's tensors are counted, planned, sized, coded,
// decoded again and compared on the GPU, and written. Windows run side by side, so drive, link and GPU work at the same time.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include "core/common.h"
#include "core/os.h"
#include "core/parallel.h"
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "runtime/datapath/codec/wz/wz.h"
#include "runtime/datapath/pinned.h"
#include "runtime/runtime.h"

namespace korat::pak {
namespace {

constexpr size_t kWindow = (size_t)32 << 20;  // whole pieces of the hash; a tensor's bytes in one window are a part of their own
constexpr size_t kOver = 4096;                // a window's last unit may end past it
constexpr int kLanes = 3, kReaders = 4;
constexpr size_t kTables = (size_t)48 << 20;  // counts, tables and jobs of a window
constexpr int kL = 32;                        // blocks a lane and chunk (small units: as many as make the same bytes)
constexpr size_t kLeast = (size_t)1 << 30;    // stays free on the drive

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// tensors nothing is gained with, or that are read a few rows at a time all over (a decoder works on whole chunks)
bool left_as_is(const wz::Tensor& t) {
  if (t.raw || t.bytes < kMinCoded) return true;
  if (t.width == 1 && t.shape.size() < 2 && !t.scale) return true;  // (a tokenizer's file, kept as a tensor: the backend reads those itself)
  // (tables of words: every pass reads its tokens' rows out of the file's mapping)
  for (const char* n : {"ngram_embedding.", "per_layer_token_embd", "embed_tokens.weight", "token_embd.weight", "word_embeddings.weight", "shared.weight"})
    if (t.name.find(n) != std::string::npos) return true;
  return false;
}

struct Src {
  int fd = -1, fd_direct = -1;
  size_t size = 0;
  std::string path;
  ~Src() { os::close(fd_direct); os::close(fd); }
  // [off, off + n), off at a page and `to` at one; past the file's end nothing is written
  void read(uint8_t* to, size_t off, size_t n) const {
    const size_t end = std::min(size, off + n);
    size_t at = off;
    while (at < end && fd_direct >= 0) {
      const int64_t r = os::pread(fd_direct, to + (at - off), align_up(end - at, kAlign), at);
      if (r > 0) at += (size_t)r;
      else if (r < 0 && os::interrupted()) continue;
      else break;
      if (at < end) at &= ~(kAlign - 1);
    }
    while (at < end) {
      const int64_t r = os::pread(fd, to + (at - off), end - at, at);
      if (r > 0) at += (size_t)r;
      else if (r < 0 && os::interrupted()) continue;
      else FAIL("%s: read failed at %zu: %s", path.c_str(), at, os::error().c_str());
    }
  }
};

std::unique_ptr<Src> open_src(const std::string& path) {
  auto s = std::make_unique<Src>();
  s->path = path;
  s->fd = os::open_read(path);
  if (s->fd < 0) FAIL("cannot open %s: %s", path.c_str(), os::error().c_str());
  s->fd_direct = os::open_read(path, true);
  s->size = os::size(s->fd);
  return s;
}

void write_at(int fd, const uint8_t* p, size_t n, uint64_t off) {
  while (n) {
    const int64_t r = os::pwrite(fd, p, n, off);
    if (r < 0 && os::interrupted()) continue;
    if (r <= 0) FAIL("the compressed file cannot be written: %s", os::error().c_str());
    p += r, n -= (size_t)r, off += (uint64_t)r;
  }
}

// page-locked and device memory of one window's work
struct Lane {
  hipStream_t st = nullptr;
  uint8_t *in = nullptr, *out = nullptr, *hmeta = nullptr;            // host
  uint8_t *raw = nullptr, *coded = nullptr, *back = nullptr, *meta = nullptr;  // device
  static constexpr size_t kIn = kWindow + kOver + kAlign, kOut = kWindow + kWindow / 8;
  std::vector<uint8_t> own;  // the window as read, where direct reads do not reach page-locked memory
  Lane() {
    HIP_CHECK(hipStreamCreate(&st));
    in = (uint8_t*)pinned_alloc(kIn), out = (uint8_t*)pinned_alloc(kOut), hmeta = (uint8_t*)pinned_alloc(kTables);
    HIP_CHECK(hip_malloc((void**)&raw, kIn));
    HIP_CHECK(hip_malloc((void**)&coded, kOut + 8192));
    HIP_CHECK(hip_malloc((void**)&back, kIn));
    HIP_CHECK(hip_malloc((void**)&meta, kTables));
  }
  ~Lane() {
    if (st) (void)hipStreamSynchronize(st);
    for (uint8_t* p : {in, out, hmeta}) if (p) pinned_free(p);
    for (uint8_t* p : {raw, coded, back, meta}) if (p) (void)hipFree(p);
    if (st) (void)hipStreamDestroy(st);
  }
};

// a tensor's bytes in a window, and what became of them
struct Piece {
  const wz::Tensor* t;
  size_t src, bytes;  // of the file
  int bsz = 0, L = 0;
  size_t nunits = 0;
  std::vector<ggz::Spec> cand;
  std::vector<size_t> hist;  // where each one's counts lie in the lane's tables
  ggz::Plan plan;
  ggz::Models models;
  bool code = false;
  size_t job = 0, nchunks = 0, out = 0, coded = 0;
  std::vector<uint32_t> chunk;
};

// what a window left behind, in the file's order
struct Done {
  std::vector<Extent> raw;
  std::vector<std::pair<Part, std::vector<uint8_t>>> parts;
};

struct Packer {
  const Src& s;
  const std::vector<wz::Tensor>& ts;
  int fd = -1;  // the new file, past the page cache where that goes
  std::string dir;
  std::vector<Done> done;
  std::vector<Hash> hashes;
  std::mutex mu;
  std::condition_variable cv;
  size_t next = 0, turn = 0;  // the window handed out next, the one whose place in the file is settled next
  uint64_t at = kAlign;
  std::string err;
  std::atomic<uint64_t> read{0};

  // Where the window at w begins: a unit of a tensor belongs to the window it begins in
  size_t begin(size_t w) const {
    if (w >= s.size) return s.size;
    auto it = std::upper_bound(ts.begin(), ts.end(), w, [](size_t o, const wz::Tensor& t) { return o < t.off + t.bytes; });
    if (it == ts.end() || it->off >= w || left_as_is(*it)) return w;
    const std::vector<ggz::Spec> c = wz::candidates(*it);
    return c.empty() ? w : cut(*it, (size_t)c[0].bsz, w);
  }
  static size_t cut(const wz::Tensor& t, size_t bsz, size_t w) { return w <= t.off ? (size_t)t.off : std::min<size_t>(t.off + t.bytes, t.off + (w - t.off + bsz - 1) / bsz * bsz); }

  std::vector<Piece> pieces_of(size_t w0, size_t w1) const {
    std::vector<Piece> v;
    auto it = std::upper_bound(ts.begin(), ts.end(), w0, [](size_t o, const wz::Tensor& t) { return o < t.off + t.bytes; });
    for (; it != ts.end() && it->off < w1; ++it) {
      const wz::Tensor& t = *it;
      if (left_as_is(t)) continue;
      Piece p{&t};
      p.cand = wz::candidates(t);
      if (p.cand.empty()) continue;
      p.bsz = p.cand[0].bsz;
      p.src = cut(t, (size_t)p.bsz, w0);
      p.bytes = cut(t, (size_t)p.bsz, w1) - p.src;
      if (p.bytes < 16384) continue;  // (what is left over at a window's edge)
      p.nunits = p.bytes / p.bsz;
      p.L = t.width ? std::max(kL, (int)std::lround(kL * 128.0 / p.bsz)) : kL;
      p.nchunks = (p.nunits + 32 * (size_t)p.L - 1) / (32 * (size_t)p.L);
      v.push_back(std::move(p));
    }
    return v;
  }

  void window(Lane& l, size_t w) {
    const size_t w0 = w * kWindow, w1 = std::min(s.size, w0 + kWindow);
    uint8_t* host = l.in;
    if (!pinned_direct_io(l.in)) {
      l.own.resize(Lane::kIn + kAlign);
      host = (uint8_t*)align_up((size_t)l.own.data(), kAlign);
    }
    const size_t pieces = (w1 - w0 + kHashPiece - 1) / kHashPiece;
    parallel_for((int64_t)pieces, kReaders, [&](int64_t i) {
      const size_t o = w0 + (size_t)i * kHashPiece, n = std::min(kHashPiece, w1 - o);
      s.read(host + (o - w0), o, n + ((size_t)i + 1 == pieces ? kOver : 0));
      hashes[o / kHashPiece] = hash_piece(host + (o - w0), n);
    });
    if (host != l.in) {
      const size_t n = std::min(s.size - w0, kWindow + kOver);
      parallel_ranges((int64_t)n, 1 << 20, [&](int64_t a, int64_t b) { memcpy(l.in + a, host + a, (size_t)(b - a)); });
    }
    std::vector<Piece> ps = pieces_of(w0, w1);
    HIP_CHECK(hipMemcpyAsync(l.raw, l.in, std::min(s.size - w0, kWindow + kOver), hipMemcpyHostToDevice, l.st));
    if (!ps.empty()) plan(l, ps, w0);
    size_t from = begin(w0);
    const size_t to = begin(w1);
    size_t u = code(l, ps, w0, from);  // the end of the window's coded parts in l.out; before them there is room for what comes before the first
    // What stays as it is: everything between them. A run that goes on from the window before begins the output, one that goes on in the
    // next ends it, at a page: so a tensor of many windows lies in one piece
    Done d;
    auto keep = [&](size_t a, size_t b) {
      if (b <= a) return;
      const bool first = d.raw.empty() && d.parts.empty(), on = b == w1 && w1 < s.size;
      size_t o = first && !on ? 0 : u;
      if (on) o = first && a == w0 ? 0 : align_up(u + (b - a), kAlign) - (b - a);
      if (std::max(u, o + (b - a)) + kAlign > Lane::kOut) FAIL("a window that does not fit");
      memset(l.out + (o == 0 ? b - a : u), 0, o == 0 ? std::max(lead_, b - a) - (b - a) : o - u);
      memcpy(l.out + o, l.in + (a - w0), b - a);
      d.raw.push_back({a, b - a, o});
      u = std::max(u, align_up(o + (b - a), 16));
    };
    for (Piece& p : ps) {
      if (!p.code) continue;
      keep(from, p.src);
      from = p.src + p.bytes;
      Part q{};
      q.src = p.src, q.bytes = p.bytes, q.at = p.out, q.coded = p.coded, q.nunits = p.nunits;
      q.bsz = (uint32_t)p.bsz, q.L = (uint32_t)p.L, q.nmodels = (uint32_t)p.models.n, q.pbits = (uint32_t)p.models.pbits, q.tail = (uint32_t)(p.bytes - p.nunits * p.bsz);
      q.nchunks = (uint32_t)p.nchunks, q.type = p.plan.type;
      std::vector<uint8_t> h(File::head_size(q), 0);
      uint8_t* e = h.data();
      for (const ggz::Step& st : p.plan.steps) { e[0] = st.pos, e[1] = st.coded, e[2] = st.model, e[3] = st.csrc, e[4] = st.cshift, e[5] = st.cmask; e += 6; }
      e = h.data() + ((6 * (size_t)p.bsz + 7) & ~(size_t)7);
      memcpy(e, p.models.freq.data(), 512 * (size_t)p.models.n);
      e += 512 * (size_t)p.models.n;
      memcpy(e, p.chunk.data(), 4 * p.chunk.size());
      e += 4 * p.chunk.size();
      memcpy(e, l.in + (p.src + p.nunits * p.bsz - w0), q.tail);
      d.parts.emplace_back(q, std::move(h));
    }
    keep(from, to);
    const size_t all = align_up(u, kAlign);
    memset(l.out + u, 0, all - u);
    uint64_t where;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return turn == w || !err.empty(); });
      if (!err.empty()) return;
      where = at;
      at += all;
      turn++;
      cv.notify_all();
    }
    for (Extent& e : d.raw) e.at += where;
    for (auto& p : d.parts) p.first.at += where;
    std::error_code ec;
    const auto sp = std::filesystem::space(std::filesystem::u8path(dir), ec);
    if (!ec && sp.available < all + kLeast) FAIL("not enough room on the drive for the compressed model (%.1f GB are free)", sp.available / 1e9);
    if (all) write_out(l, all, where);
    done[w] = std::move(d);
    read += w1 - w0;
  }

  void write_out(Lane& l, size_t n, uint64_t where) {
    if (pinned_direct_io(l.out)) return write_at(fd, l.out, n, where);
    l.own.resize(Lane::kIn + kAlign);
    uint8_t* const b = (uint8_t*)align_up((size_t)l.own.data(), kAlign);
    for (size_t o = 0; o < n; o += kWindow) {
      const size_t k = std::min(kWindow, n - o);
      parallel_ranges((int64_t)k, 1 << 20, [&](int64_t a, int64_t e) { memcpy(b + a, l.out + o + a, (size_t)(e - a)); });
      write_at(fd, b, k, where + o);
    }
  }

  // counts every candidate's symbols on the GPU and settles each piece's plan
  void plan(Lane& l, std::vector<Piece>& ps, size_t w0) {
    size_t u = 0;
    struct G { size_t pos; int npos, nh; size_t hist; Piece* p; };
    std::vector<G> gs;
    std::map<std::string, std::pair<size_t, std::pair<int, int>>> lists;  // the positions of a spec, once
    for (Piece& p : ps)
      for (const ggz::Spec& sp : p.cand) {
        std::string key = std::to_string(sp.type) + "/" + std::to_string(sp.bsz);
        for (auto& c : sp.cls) key += "," + std::to_string(c.cmask) + (c.cshift.empty() ? "" : ":" + std::to_string(c.cshift[0]));
        auto it = lists.find(key);
        if (it == lists.end()) {
          int h = 0;
          const std::vector<ggz::HPos> v = ggz::positions(sp, &h);
          if (u + v.size() * sizeof v[0] > kTables / 4) FAIL("too many kinds of weights in one window");
          memcpy(l.hmeta + u, v.data(), v.size() * sizeof v[0]);
          it = lists.emplace(key, std::make_pair(u, std::make_pair((int)v.size(), h))).first;
          u = align_up(u + v.size() * sizeof v[0], 64);
        }
        gs.push_back({it->second.first, it->second.second.first, it->second.second.second, 0, &p});
      }
    const size_t h0 = u;
    size_t k = 0;
    for (Piece& p : ps) {
      size_t c = 0;
      for (; c < p.cand.size(); c++) {
        G& g = gs[k + c];
        if (u + (size_t)g.nh * 1024 > kTables) break;  // (a window of thousands of small ones: the first candidates only)
        g.hist = u;
        p.hist.push_back(u);
        u += (size_t)g.nh * 1024;
      }
      for (size_t j = c; j < p.cand.size(); j++) gs[k + j].nh = 0;
      k += p.cand.size();
    }
    HIP_CHECK(hipMemcpyAsync(l.meta, l.hmeta, h0, hipMemcpyHostToDevice, l.st));
    HIP_CHECK(hipMemsetAsync(l.meta + h0, 0, u - h0, l.st));
    for (G& g : gs)
      if (g.nh) HIP_CHECK(ggz::gather(l.raw + (g.p->src - w0), g.p->nunits, g.p->bsz, (const ggz::HPos*)(l.meta + g.pos), g.npos, g.nh, (uint32_t*)(l.meta + g.hist), l.st));
    HIP_CHECK(hipMemcpyAsync(l.hmeta + h0, l.meta + h0, u - h0, hipMemcpyDeviceToHost, l.st));
    HIP_CHECK(hipStreamSynchronize(l.st));
    parallel_for((int64_t)ps.size(), 4, [&](int64_t i) {
      Piece& p = ps[(size_t)i];
      double best = 0;
      for (size_t c = 0; c < p.hist.size(); c++) {
        const ggz::Spec& sp = p.cand[c];
        const uint32_t* h = (const uint32_t*)(l.hmeta + p.hist[c]);
        const ggz::Stats st = ggz::stats(sp, h);
        ggz::Models m;
        ggz::Plan q;
        try {
          q = ggz::choose_plan(sp, st, p.nunits, 0, &m, 0);
        } catch (const std::exception&) {
          continue;  // (more tables than the decoder holds)
        }
        const double b = ggz::plan_bits(q);
        // (more tables have to pay for the decoder's room)
        if (!p.code || (m.n > p.models.n ? b < best - 0.002 * 8.0 * (double)p.bytes : b < best)) p.code = true, best = b, p.plan = std::move(q), p.models = std::move(m);
      }
      p.code = p.code && p.plan.ncoded && best / 8 < (1 - ggz::kMinGain) * (double)p.bytes;
    });
  }

  static thread_local size_t lead_;
  // sizes, codes, decodes and compares the pieces that are coded; their bytes in l.out from lead_ on, whose end it returns
  size_t code(Lane& l, std::vector<Piece>& ps, size_t w0, size_t from) {
    lead_ = 0;
    std::vector<Piece*> go[2];
    for (Piece& p : ps)
      if (p.code) go[p.models.pbits == ggz::kProbBitsHi].push_back(&p);
    size_t u = 0, out = 0;
    auto put = [&](const void* p, size_t n) { if (u + n > kTables) FAIL("a window's tables do not fit"); const size_t a = u; memcpy(l.hmeta + u, p, n); u = align_up(u + n, 64); return a; };
    struct Set { std::vector<ggz::GJob> jobs, back; std::vector<ggz::GTensor> te, td; ggz::Launch le, ld; size_t words = 0, aj = 0, ate = 0, abj = 0, atd = 0; } set[2];
    std::vector<ggz::Pair> pairs;
    for (int hi = 0; hi < 2; hi++) {
      Set& S = set[hi];
      if (go[hi].empty()) continue;
      int nm = 0, bsz = 0;
      for (Piece* p : go[hi]) nm = std::max(nm, p->models.n), bsz = std::max(bsz, p->bsz);
      const int pb = hi ? ggz::kProbBitsHi : ggz::kProbBits;
      S.le = ggz::encode_launch(nm, bsz, pb), S.ld = ggz::launch_for(nm, bsz, pb);
      for (Piece* p : go[hi]) {
        const std::vector<uint32_t> e = ggz::enc_tables(p->models), d = ggz::gpu_lut(p->models);
        const uint32_t id = (uint32_t)S.te.size();
        // (thousands of small ones: what the tables have no room for stays as it is)
        if (u + (e.size() + d.size()) * 4 > kTables / 2) {
          p->code = false;
          continue;
        }
        S.te.push_back(ggz::make_gtensor(p->plan, (uint64_t)(l.meta + put(e.data(), e.size() * 4))));
        S.td.push_back(ggz::make_gtensor(p->plan, (uint64_t)(l.meta + put(d.data(), d.size() * 4))));
        p->job = S.jobs.size();
        const size_t cb = 32 * (size_t)p->L;
        for (size_t c = 0; c < p->nchunks; c++) S.jobs.push_back({(uint64_t)(l.raw + (p->src - w0) + c * cb * p->bsz), 0, (uint32_t)std::min(cb, p->nunits - c * cb), id});
        while (S.jobs.size() % (size_t)S.le.waves) S.jobs.push_back({0, 0, 0, id});
      }
      go[hi].erase(std::remove_if(go[hi].begin(), go[hi].end(), [](Piece* p) { return !p->code; }), go[hi].end());
      S.ate = put(S.te.data(), S.te.size() * sizeof S.te[0]);
      S.atd = put(S.td.data(), S.td.size() * sizeof S.td[0]);
      S.aj = put(S.jobs.data(), S.jobs.size() * sizeof S.jobs[0]);
      S.words = u;
      u = align_up(u + S.jobs.size() * 4, 64);
      if (u > kTables) FAIL("a window's tables do not fit");
    }
    if (go[0].empty() && go[1].empty()) return 0;
    HIP_CHECK(hipMemcpyAsync(l.meta, l.hmeta, u, hipMemcpyHostToDevice, l.st));
    for (Set& S : set)
      if (!S.jobs.empty()) {
        HIP_CHECK(ggz::encode((const ggz::GJob*)(l.meta + S.aj), (int)S.jobs.size(), (const ggz::GTensor*)(l.meta + S.ate), S.le, (uint32_t*)(l.meta + S.words), false, l.st));
        HIP_CHECK(hipMemcpyAsync(l.hmeta + S.words, l.meta + S.words, S.jobs.size() * 4, hipMemcpyDeviceToHost, l.st));
      }
    HIP_CHECK(hipStreamSynchronize(l.st));
    const size_t second = u;
    for (int hi = 0; hi < 2; hi++) {
      Set& S = set[hi];
      const uint32_t* words = (const uint32_t*)(l.hmeta + S.words);
      for (size_t i = 0; i < go[hi].size(); i++) {
        Piece* p = go[hi][i];
        p->chunk.assign(1, 0);
        for (size_t c = 0; c < p->nchunks; c++) p->chunk.push_back(p->chunk.back() + (uint32_t)(ggz::chunk_bytes(p->plan, (int)S.jobs[p->job + c].nblk, words[p->job + c]) / 16));
        p->coded = (size_t)p->chunk.back() * 16;
        if (p->coded + File::head_size(Part{0, 0, 0, 0, 0, 0, (uint32_t)p->bsz, 0, (uint32_t)p->models.n, 0, 0, (uint32_t)p->nchunks, 0, 0}) > (1 - ggz::kMinGain) * (double)p->bytes) {
          p->code = false;
          for (size_t c = 0; c < p->nchunks; c++) S.jobs[p->job + c].nblk = 0;
          continue;
        }
        p->out = out;
        out = align_up(out + p->coded, kAlign);
        if (out > Lane::kOut) FAIL("a window that does not fit");
        const size_t cb = 32 * (size_t)p->L;
        for (size_t c = 0; c < p->nchunks; c++) {
          ggz::GJob& j = S.jobs[p->job + c];
          j.dst = (uint64_t)(l.coded + p->out + (size_t)p->chunk[c] * 16);
          S.back.push_back({j.dst, (uint64_t)(l.back + (p->src - w0) + c * cb * p->bsz), j.nblk, (uint32_t)i});
        }
        while (S.back.size() % (size_t)S.ld.waves) S.back.push_back({0, 0, 0, (uint32_t)i});
        pairs.push_back({(uint64_t)(l.raw + (p->src - w0)), (uint64_t)(l.back + (p->src - w0)), p->nunits * p->bsz});
      }
      if (S.jobs.empty()) continue;
      S.aj = put(S.jobs.data(), S.jobs.size() * sizeof S.jobs[0]);
      if (!S.back.empty()) S.abj = put(S.back.data(), S.back.size() * sizeof S.back[0]);
    }
    if (pairs.empty()) return 0;
    for (Piece& p : ps)
      if (p.code) {
        lead_ = align_up(p.src - from, kAlign);
        break;
      }
    if (lead_ + out > Lane::kOut) FAIL("a window that does not fit");
    for (Piece& p : ps) p.out += lead_;
    const size_t ap = put(pairs.data(), pairs.size() * sizeof pairs[0]);
    std::vector<uint32_t> wrong(1 + pairs.size(), 0);  // the decoder's word, the pairs' counts
    const size_t ae = put(wrong.data(), wrong.size() * 4);
    HIP_CHECK(hipMemcpyAsync(l.meta + second, l.hmeta + second, u - second, hipMemcpyHostToDevice, l.st));
    HIP_CHECK(hipMemsetAsync(l.coded, 0, out, l.st));
    HIP_CHECK(hipMemsetAsync(l.back, 0xA5, Lane::kIn, l.st));
    for (Set& S : set)
      if (!S.back.empty()) {
        HIP_CHECK(ggz::encode((const ggz::GJob*)(l.meta + S.aj), (int)S.jobs.size(), (const ggz::GTensor*)(l.meta + S.ate), S.le, (uint32_t*)(l.meta + S.words), true, l.st));
        HIP_CHECK(ggz::decode((const ggz::GJob*)(l.meta + S.abj), (int)S.back.size(), (const ggz::GTensor*)(l.meta + S.atd), S.ld, (uint32_t*)(l.meta + ae), l.st));
      }
    HIP_CHECK(ggz::compare((const ggz::Pair*)(l.meta + ap), (int)pairs.size(), (uint32_t*)(l.meta + ae + 4), l.st));
    HIP_CHECK(hipMemcpyAsync(l.out + lead_, l.coded, out, hipMemcpyDeviceToHost, l.st));
    HIP_CHECK(hipMemcpyAsync(l.hmeta + ae, l.meta + ae, wrong.size() * 4, hipMemcpyDeviceToHost, l.st));
    HIP_CHECK(hipStreamSynchronize(l.st));
    memcpy(wrong.data(), l.hmeta + ae, wrong.size() * 4);
    size_t k = 1;
    for (auto& g : go)
      for (Piece* p : g)
        if (p->code && wrong[k++])
          LOGE("%s (%s): bytes [%zu, %zu) of the file: %u of %zu pages come back wrong; %d tables of %d bits, %d coded and %d raw bytes a unit of %d, %zu units", p->t->name.c_str(), p->t->label.c_str(), p->src, p->src + p->bytes,
               wrong[k - 1], p->nunits * p->bsz / 4096, p->models.n, p->models.pbits, p->plan.ncoded, p->plan.nraw, p->bsz, p->nunits);
    if (wrong[0] || std::any_of(wrong.begin() + 1, wrong.end(), [](uint32_t v) { return v != 0; })) FAIL("what was coded does not decode to the same bytes; nothing is kept");
    return lead_ + out;
  }
};
thread_local size_t Packer::lead_ = 0;

}  // namespace

Hash hash_file(const std::string& path) {
  const auto s = open_src(path);
  std::vector<Hash> h((s->size + kHashPiece - 1) / kHashPiece);
  parallel_for((int64_t)h.size(), 8, [&](int64_t i) {
    static thread_local std::vector<uint8_t> buf;
    buf.resize(kHashPiece + 2 * kAlign);
    uint8_t* const b = (uint8_t*)align_up((size_t)buf.data(), kAlign);
    const size_t o = (size_t)i * kHashPiece, n = std::min(kHashPiece, s->size - o);
    s->read(b, o, n);
    h[(size_t)i] = hash_piece(b, n);
  });
  return hash_all(h, s->size);
}

// a head written over the one that is there
static void put_head(const std::string& path, const Head& h, const std::string& name) {
  std::vector<uint8_t> b(kAlign, 0);
  memcpy(b.data(), &h, sizeof h);
  memcpy(b.data() + sizeof h, name.data(), name.size());
  const int fd = os::open_write(path);
  if (fd < 0) FAIL("cannot write %s: %s", path.c_str(), os::error().c_str());
  try {
    write_at(fd, b.data(), b.size(), 0);
    if (!os::flush(fd)) FAIL("cannot write %s: %s", path.c_str(), os::error().c_str());
  } catch (...) {
    os::close(fd);
    throw;
  }
  os::close(fd);
}

// the original's bytes out of the compressed file as it lies on the drive, against its hash
static void prove(const std::string& packed, const Ask& ask) {
  const auto f = open(packed);
  const size_t n = f->h.src_bytes;
  std::vector<Hash> h((n + kHashPiece - 1) / kHashPiece);
  std::atomic<bool> stop{false};
  parallel_for((int64_t)h.size(), 8, [&](int64_t i) {
    if (stop || (ask.stop && ask.stop())) { stop = true; return; }
    static thread_local std::vector<uint8_t> buf;
    buf.resize(kHashPiece);
    const size_t o = (size_t)i * kHashPiece, k = std::min(kHashPiece, n - o);
    read(*f, o, k, buf.data());
    h[(size_t)i] = hash_piece(buf.data(), k);
  });
  if (stop) FAIL("cancelled");
  if (!(hash_all(h, n) == f->h.src_hash)) FAIL("%s does not give the original's bytes back; the original stays", packed.c_str());
}

Made make(const std::string& src, const Ask& ask) {
  namespace fs = std::filesystem;
  const double t0 = now_s();
  const fs::path sp = fs::u8path(src);
  const std::string packed = src + kExt, tmp = packed + ".part";
  Made m;
  std::error_code ec;
  int64_t mtime = 0;
  if (!os::modified(src, mtime)) {
    Head h;
    if (read_head(packed, &h)) {  // (it went with the last compression)
      m.already = true, m.src = h.src_bytes, m.out = h.bytes, m.hash = h.src_hash;
      return m;
    }
    FAIL("%s is not there", src.c_str());
  }
  const bool link = fs::is_symlink(sp, ec);
  // the original goes: only once its bytes have come back out of the compressed file on the drive
  auto drop = [&] {
    if (!ask.drop) return;
    if (link) { LOGW("%s is a link: what it leads to stays", src.c_str()); return; }
    int64_t now = 0;
    Head h;
    if (!read_head(packed, &h)) FAIL("%s cannot be read; the original stays", packed.c_str());
    prove(packed, ask);
    if (!os::modified(src, now) || now != h.src_mtime || fs::file_size(sp, ec) != h.src_bytes) FAIL("%s changed meanwhile; it stays", src.c_str());
    if (!fs::remove(sp, ec)) FAIL("%s cannot be deleted: %s", src.c_str(), ec.message().c_str());
  };
  const auto s = open_src(src);
  m.src = s->size;
  // compressed already: by its size and time, else by its bytes (a copy, a file moved about)
  Head old;
  std::string name;
  if (read_head(packed, &old, &name) && old.version == kVersion && old.codec == kRans32x4 && old.src_bytes == s->size) {
    if (old.src_mtime != mtime && hash_file(src) == old.src_hash) {
      old.src_mtime = mtime;
      put_head(packed, old, name);
    }
    if (old.src_mtime == mtime) {
      m.already = true, m.out = old.bytes, m.hash = old.src_hash;
      drop();
      m.seconds = now_s() - t0;
      return m;
    }
  }
  const uint8_t* map = os::map(s->fd, s->size);
  if (!map) FAIL("cannot map %s: %s", src.c_str(), os::error().c_str());
  wz::Source what;
  try {
    what = wz::scan(map, s->size, src);
  } catch (...) {
    os::unmap(map, s->size);
    throw;
  }
  os::unmap(map, s->size);
  if (what.kind == wz::kSrcRaw || what.t.empty()) FAIL("%s is neither a safetensors nor a GGUF file", src.c_str());

  Packer p{*s, what.t};
  p.dir = sp.has_parent_path() ? sp.parent_path().string() : std::string(".");
  const size_t nw = (s->size + kWindow - 1) / kWindow;
  p.done.resize(nw);
  p.hashes.resize((s->size + kHashPiece - 1) / kHashPiece);
  p.fd = os::create(tmp, true);
  int plain = -1;
  auto gone = [&] {
    os::close(p.fd);
    os::close(plain);
    p.fd = plain = -1;
    fs::remove(fs::u8path(tmp), ec);
  };
  try {
    if (p.fd < 0) FAIL("cannot write %s: %s", tmp.c_str(), os::error().c_str());
    auto work = [&] {
      (void)hipSetDevice(dev().id);
      try {
        Lane l;
        for (;;) {
          size_t w;
          {
            std::lock_guard<std::mutex> lk(p.mu);
            if (!p.err.empty() || p.next == nw) return;
            w = p.next++;
          }
          if (ask.stop && ask.stop()) FAIL("cancelled");
          p.window(l, w);
          if (ask.progress) {
            std::lock_guard<std::mutex> lk(p.mu);
            ask.progress(p.read, s->size);
          }
        }
      } catch (std::exception& e) {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.err.empty()) p.err = e.what();
        p.cv.notify_all();
      }
    };
    std::vector<std::thread> th;
    for (int k = 0; k < std::min<int>(kLanes, (int)nw); k++) th.emplace_back(work);
    for (auto& t : th) t.join();
    if (!p.err.empty()) FAIL("%s", p.err.c_str());

    std::vector<Extent> raw;
    std::vector<Part> parts;
    std::vector<uint8_t> heads;
    for (Done& d : p.done) {
      for (const Extent& e : d.raw)
        if (!raw.empty() && raw.back().src + raw.back().bytes == e.src && raw.back().at + raw.back().bytes == e.at) raw.back().bytes += e.bytes;
        else raw.push_back(e);
      for (auto& [q, h] : d.parts) {
        q.head = heads.size();
        parts.push_back(q);
        heads.insert(heads.end(), h.begin(), h.end());
      }
    }
    std::vector<uint8_t> dir(raw.size() * sizeof(Extent) + parts.size() * sizeof(Part) + heads.size());
    uint8_t* d = dir.data();
    if (!raw.empty()) memcpy(d, raw.data(), raw.size() * sizeof(Extent));
    d += raw.size() * sizeof(Extent);
    if (!parts.empty()) memcpy(d, parts.data(), parts.size() * sizeof(Part));
    d += parts.size() * sizeof(Part);
    if (!heads.empty()) memcpy(d, heads.data(), heads.size());
    Head h{};
    memcpy(h.magic, "KORATPAK", 8);
    h.version = kVersion, h.codec = kRans32x4;
    h.src_bytes = s->size, h.src_hash = hash_all(p.hashes, s->size), h.src_mtime = mtime;
    h.dir_off = p.at, h.dir_bytes = dir.size(), h.dir_hash = hash_piece(dir.data(), dir.size());
    h.bytes = h.dir_off + h.dir_bytes;
    h.head_bytes = what.t.front().off;
    h.nraw = (uint32_t)raw.size(), h.nparts = (uint32_t)parts.size();
    name = sp.filename().string();  // (UTF-8 on every OS: core/os.h)
    if (name.size() > kAlign - sizeof h) name.clear();
    h.name_bytes = (uint32_t)name.size();
    if ((double)h.bytes > 0.99 * (double)s->size) FAIL("%s would not get smaller: its weights have nothing to spare", src.c_str());
    if (!os::flush(p.fd)) FAIL("the compressed file cannot be written: %s", os::error().c_str());
    plain = os::open_write(tmp);
    if (plain < 0) FAIL("cannot write %s: %s", tmp.c_str(), os::error().c_str());
    write_at(plain, dir.data(), dir.size(), h.dir_off);
    if (!os::flush(plain)) FAIL("the compressed file cannot be written: %s", os::error().c_str());
    os::close(plain);
    plain = -1;
    put_head(tmp, h, name);
    os::close(p.fd);
    p.fd = -1;
    int64_t now = 0;
    if (!os::modified(src, now) || now != mtime) FAIL("%s changed while it was read", src.c_str());
    (void)open(tmp);  // (its directory, as a reader checks it)
    fs::rename(fs::u8path(tmp), fs::u8path(packed), ec);
    if (ec) FAIL("%s cannot be put in place: %s", packed.c_str(), ec.message().c_str());
    m.out = h.bytes, m.hash = h.src_hash;
  } catch (...) {
    gone();
    throw;
  }
  drop();
  m.seconds = now_s() - t0;
  return m;
}

void restore(const std::string& packed, const std::string& to) {
  const auto f = open(packed);
  std::error_code ec;
  if (std::filesystem::exists(std::filesystem::u8path(to), ec)) FAIL("%s is there already", to.c_str());
  const std::string tmp = to + ".part";
  const int fd = os::create(tmp);
  if (fd < 0) FAIL("cannot write %s: %s", tmp.c_str(), os::error().c_str());
  try {
    const size_t n = f->h.src_bytes;
    std::vector<Hash> h((n + kHashPiece - 1) / kHashPiece);
    parallel_for((int64_t)h.size(), 8, [&](int64_t i) {
      static thread_local std::vector<uint8_t> buf;
      buf.resize(kHashPiece);
      const size_t o = (size_t)i * kHashPiece, k = std::min(kHashPiece, n - o);
      read(*f, o, k, buf.data());
      h[(size_t)i] = hash_piece(buf.data(), k);
      write_at(fd, buf.data(), k, o);
    });
    if (!(hash_all(h, n) == f->h.src_hash)) FAIL("%s is damaged: other bytes than the original's come out", packed.c_str());
    if (!os::flush(fd)) FAIL("cannot write %s: %s", tmp.c_str(), os::error().c_str());
  } catch (...) {
    os::close(fd);
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    throw;
  }
  os::close(fd);
  std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(to), ec);
  if (ec) FAIL("%s cannot be put in place: %s", to.c_str(), ec.message().c_str());
}

}  // namespace korat::pak
