#include "runtime/datapath/uploader.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include "core/os.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/shape.h"
#include "runtime/runtime.h"

namespace korat {

// ---- uploader ----
struct Uploader::Job {
  void* ddst = nullptr;          // device destination (plain ranges)
  void* hdst = nullptr;          // host destination (plain file ranges)
  const uint8_t* src = nullptr;  // host memory source; file source when null
  FileSrc f;
  size_t off = 0, n = 0;
  std::shared_ptr<const RowDst> rows;  // row placement (read_rows): the chunk holds rows [r0, r0 + n / rb)
  int64_t r0 = 0;
  size_t rb = 0;
  UploadBatch* batch = nullptr;
};

namespace {
// Bulk reads: 8 readers x 8 MB requests in flight saturate the box's PCIe 5.0 x4 NVMe (13 GB/s on the first 6 GB of a

// buffers: one being read while the other is copied out. Direct I/O does not reach them when they are the driver's pages
// (pinned.h): the reader then reads into its own ordinary buffer (thread_buffer) and copies. In a long queue that hides
// behind the other readers' reads; where a caller waits for one matrix at a time (a load that converts them) it comes on
// top, a fifth on a busy CPU. Smaller requests, more readers and Linux AIO did not help there. So they lie in huge pages where
// there are any (pinned_huge_alloc), which it does reach.
const int kThreads = 8;
const int kSlots = 2;
const size_t kFree = 8;   // staging buffers that reads for a place not yet free leave alone (one a reader): other reads never wait for them
const size_t kFreeCoded = 2;  // buffers of the ring for compressed files that closed batches leave to opened ones, which have no others
constexpr int kBase = 2;  // Landed::ring: the staging buffers
const size_t kChunk = datapath::kReadChunk;
const size_t kAlign = 4096;  // O_DIRECT offset / length / buffer alignment
const size_t kMapRoom = (size_t)128 << 10;  // behind the rows: where each goes, for the GPU that puts them there
const size_t kSlotBytes = kChunk + 2 * kAlign + kMapRoom;

struct Block;
struct Slot {
  uint8_t* buf = nullptr;
  hipEvent_t ev = nullptr;  // last copy out of buf
  Block* of = nullptr;      // (the ring's)
};
// The ring: buffers for what is read ahead of its place, in blocks
struct Block {
  uint8_t* mem = nullptr;
  size_t bytes = 0;
  std::vector<Slot> slots;
  size_t home = 0;       // of its buffers, once it is to go
  bool leaving = false;
};
struct Ring {
  size_t each = 0;       // bytes of a buffer
  std::vector<std::unique_ptr<Block>> blocks;
  std::deque<Slot*> free;  // the one given back first at the front
  std::map<const void*, int> asked;  // buffers
  std::multimap<int64_t, Uploader::Job> jobs;  // reads of gated batches, by rank
  double read = 0, crossed = 0;  // bytes that went through it, and bytes RAM read and wrote for them
  int have = 0;          // buffers, but for those of blocks that are to go
};
// Host-memory copies up to 1 MiB go inline through their own 16 staging buffers: the readers may all be busy with
// 8 MB bulk reads.
const size_t kSmall = (size_t)1 << 20;
const int kSmallSlots = 16;

struct UpState {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Uploader::Job> q_sync;   // a caller is waiting: first
  std::deque<Uploader::Job> q_async;  // UploadBatch reads
  std::multimap<int64_t, Uploader::Job> q_later;  // ... whose turn is given (UploadBatch::rank)
  std::multimap<int64_t, Uploader::Job> q_open;   // ... of gated batches that have been opened
  std::vector<Slot> slots;
  std::deque<Slot*> free;   // of them, the one given back first at the front
  std::mutex small_mu;
  std::vector<Slot> small;  // staging of the inline copies
  int small_next = 0;
  hipEvent_t flush_ev = nullptr;
  Ring ring[2];             // [packed]
  std::mutex ring_mu;       // who changes them, one at a time
  std::condition_variable gate_cv, place_cv;
  std::deque<UploadBatch*> opened;  // in the order in which their events come
  std::deque<std::pair<UploadBatch*, std::shared_ptr<UploadBatch::Landed>>> land;  // what may go to its place
};
UpState* g_up = nullptr;
thread_local UploadBatch* tl_batch = nullptr;

void read_fail(const FileSrc& f, size_t off, const char* what, bool os_error = true) {
  FAIL("file read failed at offset %zu of %zu (%s)%s%s", off, f.size, what, os_error ? ": " : "",
       os_error ? os::error().c_str() : "");
}

// File bytes [off, off + n) into the staging buffer `buf` (page-aligned, kSlotBytes); returns where they start.
// Cached pages are copied from the page cache (Linux RWF_NOWAIT stops at the first page that would need I/O; Windows
// has no such read, os::pread_cached), the rest is read past the cache (O_DIRECT / FILE_FLAG_NO_BUFFERING) over the
// enclosing aligned range (populate: buffered, into the page cache: the system file cache on Windows), by way of the
// thread's own buffer when direct I/O does not reach `buf`.
// (A compressed file's: decoded by the GPU, into `buf` as well.)
const uint8_t* read_chunk(const FileSrc& f, size_t off, size_t n, uint8_t* buf, bool populate) {
  if (f.pak) {
    pak::read(*f.pak, off, n, buf, populate);
    return buf;
  }
  const size_t base = off & ~(kAlign - 1);
  uint8_t* p = buf + (off - base);
  size_t got = 0;
  if (f.fd_direct >= 0) {
    while (got < n) {
      const int64_t r = os::pread_cached(f.fd, p + got, n - got, off + got);
      if (r > 0) got += (size_t)r;
      else if (r < 0 && os::interrupted()) continue;
      else break;  // not cached (or no such read); EOF
    }
    if (got < n && !populate) {
      const size_t a0 = (off + got) & ~(kAlign - 1), a1 = align_up(off + n, kAlign), need = off + n - a0;
      uint8_t* const own = pinned_direct_io(buf) ? buf : datapath::thread_buffer(n + 2 * kAlign);
      uint8_t* q = own + (a0 - base);
      size_t done = 0;
      while (done < need) {
        const datapath::rate::DriveRead timed(f.fd_direct, a1 - a0 - done);
        const int64_t r = os::pread(f.fd_direct, q + done, a1 - a0 - done, a0 + done);
        if (r > 0) done += (size_t)r;
        else if (r < 0 && os::interrupted()) continue;
        else if (r == 0 || (os::refused() && done == 0)) break;  // EOF (reported below) / alignment refused
        else read_fail(f, a0 + done, "direct read");
      }
      if (done >= need) {
        if (own != buf) datapath::stream_copy(p + got, own + (off - base) + got, n - got);
        got = n;
      }
    }
  }
  while (got < n) {
    const int64_t r = os::pread(f.fd, p + got, n - got, off + got);
    if (r > 0) got += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else if (r == 0) read_fail(f, off + got, "unexpected end of file", false);
    else read_fail(f, off + got, "read");
  }
  return p;
}

// Copies placing source rows [r0, r0 + nrows) (at `src`, packed) per `d`: runs of rows contiguous in the
// destination, grouped into rectangles where runs repeat with constant source / destination strides (row-group
// interleaves, per-head permutations, padded rows).
struct Rect {
  size_t soff, doff, width, height, spitch, dpitch;
};
// runs of source rows [r0, r0 + nrows) contiguous in the destination (source order; a padded row is a run of its own)
struct Run {
  int64_t s, len, d;
};
void row_runs(int64_t r0, int64_t nrows, size_t rb, const RowDst& d, std::vector<Run>& runs) {
  auto drow = [&](int64_t r) { return d.map ? (int64_t)(*d.map)[d.map_base + r] : d.map_base + r; };
  runs.clear();
  const bool packed = d.pitch == rb;  // padded rows are never contiguous
  for (int64_t r = r0; r < r0 + nrows;) {
    const int64_t dr = drow(r);
    int64_t len = 1;
    if (packed)
      while (r + len < r0 + nrows && drow(r + len) == dr + len) len++;
    runs.push_back({r, len, dr});
    r += len;
  }
}
void plan_rows(int64_t r0, int64_t nrows, size_t rb, const RowDst& d, std::vector<Rect>& out) {
  std::vector<Run> runs;
  row_runs(r0, nrows, rb, d, runs);
  std::vector<char> used(runs.size(), 0);
  for (size_t i = 0; i < runs.size(); i++) {
    if (used[i]) continue;
    const Run& a = runs[i];
    const size_t width = (size_t)a.len * rb;
    size_t best_p = 0, best_h = 1;
    for (size_t p = 1; p <= 16 && i + p < runs.size(); p++) {
      const Run& b = runs[i + p];
      if (used[i + p] || b.len != a.len) continue;
      const int64_t ds = b.s - a.s, dd = b.d - a.d;
      if (dd <= 0 || (size_t)dd * d.pitch < width) continue;
      size_t h = 2;
      while (i + h * p < runs.size()) {
        const Run& c = runs[i + h * p];
        const Run& prv = runs[i + (h - 1) * p];
        if (used[i + h * p] || c.len != a.len || c.s - prv.s != ds || c.d - prv.d != dd) break;
        h++;
      }
      if (h > best_h) { best_h = h; best_p = p; }
    }
    Rect rc{(size_t)(a.s - r0) * rb, (size_t)a.d * d.pitch, width, 1, width, width};
    if (best_h > 1) {
      rc.height = best_h;
      rc.spitch = (size_t)(runs[i + best_p].s - a.s) * rb;
      rc.dpitch = (size_t)(runs[i + best_p].d - a.d) * d.pitch;
      for (size_t k = 0; k < best_h; k++) used[i + k * best_p] = 1;
    }
    used[i] = 1;
    out.push_back(rc);
  }
}

// ---- placed reads: host destinations filled by the read itself ----
// A read into host memory carries the final address of every piece of its file range (a scatter read), so rows land
// stacked, interleaved and permuted where they belong without a copy after the read, where that is not slower:
// - bytes the page cache holds: the kernel copies them straight to their places (a buffered scatter read takes any
//   address and length): one copy instead of two (page cache -> staging -> place), 11.9 vs 8.5 GB/s for 4 GB of a
//   Qwen-Image bf16 file into placed host layouts (load_test, 8 readers);
// - bytes from the NVMe (O_DIRECT): a piece goes straight to its place only when it keeps its file position within a

//   through staging + copy at the same page position, but 10.9 at any other one (8 B, 64 B, 256 B, 2 KB off alike),
//   and pieces < 64 KB off the page boundaries get one NVMe command each (rows padded by 128 B: 9.6 GB/s). Tensors
//   in checkpoints sit at arbitrary file offsets, so most pieces are at another page position: cold, they read into
//   the staging buffer (page-aligned like the file range) and are copied, which is the faster way for them. Piece
//   edges go at 4 KB of the file: the NVMe maps 4 KB units, and requests starting at 512 B sectors in between cost
//   another 10% (Qwen bf16 9.2 vs 10.2 GB/s). A sector two pieces share is read into the staging buffer too;
// - nothing from the NVMe goes straight into the driver's pages (pinned.h): direct I/O does not reach them.
const size_t kPage = 4096;
const size_t kDirectMin = (size_t)64 << 10;

struct Piece {
  size_t off, n;  // file bytes [off, off + n)
  uint8_t* dst;   // where they belong
};
struct PlacedScratch {
  std::vector<os::IoVec> iov, cur;
  std::vector<Piece> fix;
  std::vector<Piece> pieces, rest;
  std::vector<Run> runs;
};

std::atomic<size_t> g_placed_direct{0}, g_placed_copied{0};
int g_placed = -1, g_placed_nvme = -1;
bool placed_on() {  // KORAT_PLACED_READS=0: every host read through the staging buffer (A/B tests)
  if (g_placed < 0) g_placed = getenv("KORAT_PLACED_READS") ? atoi(getenv("KORAT_PLACED_READS")) != 0 : 1;
  return g_placed != 0;
}
bool placed_any_phase() {  // KORAT_PLACED_NVME=1 (measurements): NVMe pieces >= 64 KB go direct at any page position
  if (g_placed_nvme < 0) g_placed_nvme = getenv("KORAT_PLACED_NVME") ? atoi(getenv("KORAT_PLACED_NVME")) != 0 : 0;
  return g_placed_nvme != 0;
}

// the pieces of `v` from byte `skip` on, at most os::kMaxIoVecs of them
void iov_from(const std::vector<os::IoVec>& v, size_t skip, std::vector<os::IoVec>& out) {
  out.clear();
  size_t i = 0;
  while (i < v.size() && skip >= v[i].n) skip -= v[i++].n;
  for (; i < v.size() && (int)out.size() < os::kMaxIoVecs; i++, skip = 0)
    out.push_back({(uint8_t*)v[i].p + skip, v[i].n - skip});
}

// The request's pieces for file range [a0, a1) (a0 at buf): the whole G-units of each piece that may go direct to its
// place, everything else into buf at its place in the range; sc.fix gets what is to be copied out of buf after the
// read. G == 1: a buffered read, every piece whole. Returns the bytes placed directly.
size_t plan_placed(const std::vector<Piece>& pc, size_t a0, size_t a1, size_t G, size_t MA, bool nvme, uint8_t* buf,
                   PlacedScratch& sc) {
  const bool reach = !nvme || pc.empty() || pinned_direct_io(pc.front().dst);
  auto& iov = sc.iov;
  iov.clear();
  sc.fix.clear();
  auto add = [&](uint8_t* p, size_t n) {
    if (!iov.empty() && (uint8_t*)iov.back().p + iov.back().n == p) iov.back().n += n;
    else iov.push_back({p, n});
  };
  size_t x = a0, direct = 0;  // x: where the request's pieces stand in the file
  for (const Piece& p : pc) {
    const size_t ds = align_up(p.off, G), de = (p.off + p.n) & ~(G - 1);  // its whole units
    const uintptr_t m0 = (uintptr_t)(p.dst + (ds - p.off));
    bool go = reach && ds < de && m0 % MA == 0;
    if (go && nvme) go = m0 % kPage == ds % kPage || (placed_any_phase() && de - ds >= kDirectMin);
    if (!go) {
      sc.fix.push_back(p);
      continue;
    }
    if (x < ds) add(buf + (x - a0), ds - x);
    add((uint8_t*)m0, de - ds);
    direct += de - ds;
    x = de;
    if (ds > p.off) sc.fix.push_back({p.off, ds - p.off, p.dst});
    if (de < p.off + p.n) sc.fix.push_back({de, p.off + p.n - de, p.dst + (de - p.off)});
  }
  if (x < a1) add(buf + (x - a0), a1 - x);
  return direct;
}

// The file range spanning sc.pieces (file order, disjoint, within one staging buffer) read into the pieces, `buf` as
// the staging buffer. false (nothing placed: the caller reads the plain way) when the destination memory refuses
// direct I/O.
bool read_placed(const FileSrc& f, PlacedScratch& sc, uint8_t* buf, bool populate) {
  const std::vector<Piece>& pc = sc.pieces;
  if (pc.empty()) return true;
  const bool direct = f.fd_direct >= 0 && !populate;
  const size_t end = pc.back().off + pc.back().n;
  auto& cur = sc.cur;
  // buffered first, every piece whole: with a direct descriptor only what the page cache holds (RWF_NOWAIT), else all
  // of it (populate: into the page cache, which keeps it)
  const size_t b0 = pc.front().off;
  size_t placed = plan_placed(pc, b0, end, 1, 1, false, buf, sc), done = 0;
  while (done < end - b0) {
    iov_from(sc.iov, done, cur);
    const int64_t r = direct ? os::preadv_cached(f.fd, cur.data(), (int)cur.size(), b0 + done)
                             : os::preadv(f.fd, cur.data(), (int)cur.size(), b0 + done);
    if (r > 0) done += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else if (direct) break;  // not cached; EOF
    else if (r == 0) read_fail(f, b0 + done, "unexpected end of file", false);
    else read_fail(f, b0 + done, "read");
  }
  if (done >= end - b0) {
    g_placed_direct += placed;
    return true;
  }
  placed = std::min(placed, done);
  // the rest past the page cache, from the 4 KB boundary at or before where the cached part stopped
  size_t MA = kAlign, g = 0, m = 0;
  if (os::dio_align(f.fd_direct, g, m) && m <= kAlign) MA = m;
  const size_t a0 = (b0 + done) & ~(kAlign - 1), a1 = align_up(end, kAlign);
  sc.rest.clear();
  for (const Piece& p : pc)
    if (p.off + p.n > a0) {
      const size_t cut = p.off < a0 ? a0 - p.off : 0;
      sc.rest.push_back({p.off + cut, p.n - cut, p.dst + cut});
    }
  placed += plan_placed(sc.rest, a0, a1, kAlign, MA, true, buf, sc);
  const size_t need = end - a0;  // past it only the last unit's rest (and the end of the file)
  done = 0;
  while (done < need) {
    iov_from(sc.iov, done, cur);
    size_t left = 0;
    for (const auto& v : cur) left += v.n;
    const datapath::rate::DriveRead timed(f.fd_direct, left);
    const int64_t r = os::preadv(f.fd_direct, cur.data(), (int)cur.size(), a0 + done);
    if (r > 0) done += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else if (r < 0 && os::faulted()) return false;  // memory direct I/O cannot reach: through the staging buffer
    else break;  // EOF (reported below); refused: buffered for the rest
  }
  while (done < need) {  // buffered (any alignment)
    iov_from(sc.iov, done, cur);
    const int64_t r = os::preadv(f.fd, cur.data(), (int)cur.size(), a0 + done);
    if (r > 0) done += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else if (r == 0) read_fail(f, a0 + done, "unexpected end of file", false);
    else read_fail(f, a0 + done, "read");
  }
  size_t copied = 0;
  for (const Piece& p : sc.fix) {
    memcpy(p.dst, buf + (p.off - a0), p.n);
    copied += p.n;
  }
  g_placed_direct += placed;
  g_placed_copied += copied;
  return true;
}

// a file job into host memory through read_placed (false: read it the plain way)
bool place_host(const Uploader::Job& j, PlacedScratch& sc, uint8_t* buf) {
  if (j.f.pak && !j.rows && j.hdst) {  // (decoded straight to where they go)
    pak::read(*j.f.pak, j.off, j.n, (uint8_t*)j.hdst, j.batch->populate);
    return true;
  }
  if (j.src || j.f.pak || !(j.rows ? !j.rows->device : j.hdst != nullptr) || !os::scatter_reads() || !placed_on()) return false;
  sc.pieces.clear();
  if (j.rows) {
    const RowDst& d = *j.rows;
    row_runs(j.r0, (int64_t)(j.n / j.rb), j.rb, d, sc.runs);
    for (const Run& r : sc.runs)
      sc.pieces.push_back({j.off + (size_t)(r.s - j.r0) * j.rb, (size_t)r.len * j.rb, (uint8_t*)d.base + (size_t)r.d * d.pitch});
  } else {
    sc.pieces.push_back({j.off, j.n, (uint8_t*)j.hdst});
  }
  return read_placed(j.f, sc, buf, j.batch->populate);
}
// ---- rows built in fragments (RowDst::layout) ----
struct ShapeScratch {
  std::vector<uint8_t> moved;  // rows moved inside blocks: the chunk's rows in destination order
  std::vector<std::pair<int64_t, int64_t>> order;
  std::vector<int64_t> dst;
  std::vector<size_t> at, step;
  std::vector<datapath::FragRect> rects;
};

// The second half of a job for the device, whose first a reader does (file -> staging buffer): queues on the copy stream what takes the bytes to their place. Null: they are there (a host destination)
// -> the staging buffer is read there (false: it is free again)
using Put = std::function<bool()>;

// a job of whole tiles of a GGUF file's blocks (RowDst::fmt)
Put blocks_job(const Uploader::Job& j, Slot& s) {
  const RowDst& d = *j.rows;
  const uint8_t* const p = read_chunk(j.f, j.off, j.n, datapath::thread_buffer(j.n + 2 * kAlign), j.batch->populate);
  const auto f = (kern::bq::Fmt)d.fmt;
  const int nr = (int)(j.n / j.rb);
  const size_t tb = (size_t)kern::bq::tile_bytes(f, d.K), at = (size_t)((d.map_base + j.r0) / kern::bq::kTile) * tb, all = (size_t)((nr + kern::bq::kTile - 1) / kern::bq::kTile) * tb;
  uint8_t* const to = d.device ? s.buf : (uint8_t*)d.base + at;
  if ((uintptr_t)to % 64) FAIL("read_rows: blocks need a 64-byte aligned destination");
  if (d.device) HIP_CHECK(hipEventSynchronize(s.ev));  // the slot's last copy out (the read ran meanwhile)
  static thread_local std::vector<uint8_t> moved;
  if (d.from) moved.resize(16 * j.rb);
  for (int r = 0; r < (nr + 63) / 64 * 64; r += 16) {
    const int n = std::max(0, std::min(16, nr - r));
    if (d.from)
      for (int i = 0; i < n; i++) memcpy(&moved[(size_t)i * j.rb], p + ((size_t)(*d.from)[(size_t)(d.map_base + j.r0 + r + i)] - (size_t)(d.map_base + j.r0)) * j.rb, j.rb);
    datapath::blocks16(to + (size_t)(r / 64) * tb, d.from ? moved.data() : p + (size_t)r * j.rb, (int64_t)j.rb, n, f, d.K, r / 16 % 4, d.gain);
  }
  datapath::frag_fence();
  if (!d.device) return nullptr;
  return [dst = (uint8_t*)d.base + at, src = s.buf, all] {
    HIP_CHECK(hipMemcpyAsync(dst, src, all, hipMemcpyHostToDevice, dev().copy));
    return true;
  };
}

// Fragments are built by the GPU: RAM is written by the drive and read by the card, and no CPU core has a part in it. A launch on the copy stream reads the staging buffer itself, over the link, and puts
// the rows in their place (place_there)
// (Windows: not tried there, the readers build the fragments. KORAT_PLACE=cpu: here too)
bool gpu_places(const Uploader::Job& j) {
#ifdef _WIN32
  return (void)j, false;
#else
  static const bool on = [] { const char* e = getenv("KORAT_PLACE"); return !e || strcmp(e, "cpu"); }();
  return on && j.rows && j.rows->device && j.rows->layout == kern::Layout::Frag && !j.src && (!j.rows->map || (j.n / j.rb) * 4 + 64 <= kMapRoom);
#endif
}
// Rows that lie in a staging buffer at p, `n` bytes, and behind them where each goes
struct Lying {
  std::shared_ptr<const RowDst> d;
  const uint8_t* p = nullptr;
  size_t n = 0, rb = 0;
  int64_t nr = 0, first = 0;
  const int* map = nullptr;
  void place() const { datapath::place_there(d->base, d->layout, d->pitch, p, nr, rb, first, map, dev().copy); }
};
Lying lay_job(const Uploader::Job& j, Slot& s) {
  HIP_CHECK(hipEventSynchronize(s.ev));
  Lying l;
  l.p = read_chunk(j.f, j.off, j.n, s.buf, j.batch->populate);
  l.d = j.rows, l.n = j.n, l.rb = j.rb, l.nr = (int64_t)(j.n / j.rb), l.first = j.rows->map_base + j.r0;
  if (j.rows->map) l.map = (const int*)memcpy((int*)align_up((uintptr_t)l.p + j.n, (uintptr_t)64), j.rows->map->data() + l.first, (size_t)l.nr * 4);
  return l;
}

// a job of whole groups of 16 rows: read (into ordinary memory: the shaped bytes go into the slot), shaped, and (device)
// its copies queued on the copy stream
Put shape_job(const Uploader::Job& j, ShapeScratch& sc, Slot& s) {
  const RowDst& d = *j.rows;
  const uint8_t* p = read_chunk(j.f, j.off, j.n, datapath::thread_buffer(j.n + 2 * kAlign), j.batch->populate);
  const int64_t nr = (int64_t)(j.n / j.rb), ng = nr / 16;
  sc.dst.resize((size_t)ng);
  bool whole = true;
  for (int64_t g = 0; g < ng; g++) {
    const int64_t r = d.map_base + j.r0 + g * 16;
    const int64_t first = d.map ? (int64_t)(*d.map)[r] : r;
    sc.dst[g] = first / 16;
    if (d.map) {
      whole &= first % 16 == 0;
      for (int i = 1; i < 16 && whole; i++) whole = (*d.map)[r + i] == first + i;
    }
  }
  if (!whole) {  // rows moved inside blocks (datapath::can_shape): each destination group gathered from this chunk
    sc.order.resize((size_t)nr);
    for (int64_t i = 0; i < nr; i++) sc.order[i] = {(*d.map)[d.map_base + j.r0 + i], i};
    std::sort(sc.order.begin(), sc.order.end());
    if (sc.moved.size() < j.n) sc.moved.resize(j.n);
    for (int64_t i = 0; i < nr; i++) {
      const int64_t g0 = sc.order[i / 16 * 16].first;
      if (g0 % 16 || sc.order[i].first != g0 + i % 16) FAIL("read_rows: a group of 16 fragment rows spans read chunks");
      memcpy(sc.moved.data() + i * j.rb, p + sc.order[i].second * j.rb, j.rb);
    }
    for (int64_t g = 0; g < ng; g++) sc.dst[g] = sc.order[g * 16].first / 16;
    p = sc.moved.data();
  }
  const size_t gb = 16 * j.rb;
  if (!d.device) {
    if ((uintptr_t)d.base % 64) FAIL("read_rows: fragments need a 64-byte aligned destination");
    for (int64_t g = 0; g < ng; g++)
      datapath::shape_piece(d.layout, (uint8_t*)d.base + datapath::piece_at(d.layout, sc.dst[g], j.rb), datapath::piece_step(d.layout, d.rows), p + g * gb, j.rb);
    datapath::frag_fence();
    return nullptr;
  }
  if (kern::lay_steps(d.layout)) datapath::plan_steps(sc.dst, d.rows, j.rb, sc.at, sc.step, sc.rects);
  else datapath::plan_frags(sc.dst, j.rb, sc.at, sc.step, sc.rects);
  HIP_CHECK(hipEventSynchronize(s.ev));  // the slot's last copy out (the read ran meanwhile)
  for (int64_t g = 0; g < ng; g++) datapath::shape_piece(d.layout, s.buf + sc.at[g], sc.step[g], p + g * gb, j.rb);
  datapath::frag_fence();
  return [base = (uint8_t*)d.base, from = s.buf, rects = sc.rects] {
    for (const datapath::FragRect& r : rects) {
      if (r.height == 1) HIP_CHECK(hipMemcpyAsync(base + r.doff, from + r.soff, r.width, hipMemcpyHostToDevice, dev().copy));
      else HIP_CHECK(hipMemcpy2DAsync(base + r.doff, r.dpitch, from + r.soff, r.spitch, r.width, r.height, hipMemcpyHostToDevice, dev().copy));
    }
    return true;
  };
}
// Rows as they are, and plain ranges: into the staging buffer, out of it by the copy engine
Put copy_job(const Uploader::Job& j, Slot& s) {
  HIP_CHECK(hipEventSynchronize(s.ev));
  const uint8_t* p = s.buf;
  if (j.src) memcpy(s.buf, j.src, j.n);
  else p = read_chunk(j.f, j.off, j.n, s.buf, j.batch->populate);
  if (!j.rows)
    return [dst = j.ddst, p, n = j.n] {
      HIP_CHECK(hipMemcpyAsync(dst, p, n, hipMemcpyHostToDevice, dev().copy));
      return true;
    };
  const RowDst& d = *j.rows;
  std::vector<Rect> rects;
  plan_rows(j.r0, (int64_t)(j.n / j.rb), j.rb, d, rects);
  // the copy engine's rectangle copies need 4-byte aligned bases (else HIP falls back to a blit kernel after
  // the runtime raises an exception per copy): a tensor at an odd file offset (bitsandbytes checkpoints put
  // 80-odd-byte quant_state tensors between the weights) is moved down to the alignment in the staging buffer
  // (it starts page-aligned, so there is room)
  if ((uintptr_t)p & 3)
    for (const Rect& r : rects)
      if (r.height > 1) {
        uint8_t* q = (uint8_t*)((uintptr_t)p & ~(uintptr_t)3);
        memmove(q, p, j.n);
        p = q;
        break;
      }
  return [base = (uint8_t*)d.base, p, rects = std::move(rects)] {
    for (const Rect& r : rects) {
      if (r.height == 1) HIP_CHECK(hipMemcpyAsync(base + r.doff, p + r.soff, r.width, hipMemcpyHostToDevice, dev().copy));
      else HIP_CHECK(hipMemcpy2DAsync(base + r.doff, r.dpitch, p + r.soff, r.spitch, r.width, r.height, hipMemcpyHostToDevice, dev().copy));
    }
    return true;
  };
}
// The reader's half of any job for the device
Put read_job(const Uploader::Job& j, ShapeScratch& shp, Slot& s) {
  if (gpu_places(j))
    return [l = lay_job(j, s)] { return l.place(), true; };
  if (j.rows && j.rows->layout == kern::kBlocks) return blocks_job(j, s);
  if (j.rows && j.rows->layout != kern::Layout::Rows) return shape_job(j, shp, s);
  return copy_job(j, s);
}
// A compressed file's bytes for the device: decoded there and put in place by a kernel, no staging buffer of the host's between
// (false: a job of another kind)
bool packed_kind(const Uploader::Job& j) {
  if (!j.f.pak || !(j.rows ? j.rows->device : j.ddst != nullptr)) return false;
  return !j.rows || ((j.rows->layout == kern::Layout::Rows || j.rows->layout == kern::Layout::Frag) && (!j.rows->map || (int64_t)(j.n / j.rb) <= datapath::kPlaceRows));
}
// what takes the decoded bytes at `at` to their place
void put_packed(const Uploader::Job& j, const uint8_t* at, hipStream_t st) {
  if (!j.rows) {
    HIP_CHECK(hipMemcpyAsync(j.ddst, at, j.n, hipMemcpyDeviceToDevice, st));
    return;
  }
  const RowDst& d = *j.rows;
  datapath::place_device(d.base, d.layout, d.pitch, at, (int64_t)(j.n / j.rb), j.rb, d.map_base + j.r0, d.map ? d.map->data() + d.map_base + j.r0 : nullptr, st);
}
bool to_device(const Uploader::Job& j) { return j.rows ? j.rows->device : j.ddst != nullptr; }
}  // namespace

// What a reader has read for a gated batch: where it lies and what takes it to its place
struct UploadBatch::Landed {
  Put put;
  Slot* slot = nullptr;
  int ring = 0;
};

namespace {
void block_free(Block* b) {
  for (Slot& s : b->slots) {
    (void)hipEventSynchronize(s.ev);
    (void)hipEventDestroy(s.ev);
  }
  pinned_free(b->mem);
  delete b;
}
// a buffer back into its ring (g_up->mu held); a block that is to go and has all of its buffers: to free, once the lock is not held any more
Block* give(int ring, Slot* s) {
  if (ring == kBase) {
    g_up->free.push_back(s);
    g_up->cv.notify_one();
    return nullptr;
  }
  Ring& r = g_up->ring[ring];
  if (!s->of->leaving) {
    r.free.push_back(s);
    g_up->cv.notify_one();
    return nullptr;
  }
  if (++s->of->home < s->of->slots.size()) return nullptr;
  Block* const b = s->of;
  for (auto it = r.blocks.begin(); it != r.blocks.end(); ++it)
    if (it->get() == b) {
      it->release();
      r.blocks.erase(it);
      break;
    }
  return b;
}
void give_back(int ring, Slot* s) {
  Block* b;
  {
    std::lock_guard<std::mutex> lk(g_up->mu);
    b = give(ring, s);
  }
  if (b) block_free(b);
}
}  // namespace

UploadBatch::~UploadBatch() {
  try {
    bool never;
    {
      std::lock_guard<std::mutex> lk(mu_);
      never = gated && gate_ == Gate::Closed;
    }
    if (never) drop();
    wait();
  } catch (std::exception& e) {
    LOGE("upload batch: %s", e.what());
  }
}

void UploadBatch::add(size_t n) {
  std::lock_guard<std::mutex> lk(mu_);
  left_ += n;
  total_ += n;
}

void UploadBatch::done(const std::string& err) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!err.empty() && err_.empty()) err_ = err;
  if (--left_ == 0) cv_.notify_all();
}

void UploadBatch::wait() {
  std::string err;
  {
    std::unique_lock<std::mutex> lk(mu_);
    if (gated && gate_ == Gate::Closed && left_) FAIL("reads ahead of a place nobody has opened");
    cv_.wait(lk, [&] { return left_ == 0 && gate_ != Gate::Opened; });  // (the thread that waits for its event is through with it)
    std::swap(err, err_);
    if (gate_ == Gate::Gone) return;
  }
  Uploader::get().flush();
  if (!err.empty()) FAIL("%s", err.c_str());
}

void UploadBatch::drop() {
  size_t n = 0;
  {
    std::lock_guard<std::mutex> lk(g_up->mu);
    for (auto it = g_up->q_later.begin(); it != g_up->q_later.end();)
      if (it->second.batch == this) it = g_up->q_later.erase(it), n++;
      else ++it;
    for (Ring& r : g_up->ring)
      for (auto it = r.jobs.begin(); it != r.jobs.end();)
        if (it->second.batch == this) it = r.jobs.erase(it), n++;
        else ++it;
  }
  std::vector<std::shared_ptr<Landed>> gone;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (gated && gate_ == Gate::Closed) {  // (what is being read goes as it lands)
      gate_ = Gate::Gone;
      gone = std::move(parked_);
      parked_.clear();
    }
  }
  for (auto& l : gone) give_back(l->ring, l->slot);
  std::lock_guard<std::mutex> lk(mu_);
  left_ -= n + gone.size();
  if (!left_) cv_.notify_all();
}

void UploadBatch::open(hipEvent_t after) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!gated || gate_ != Gate::Closed) FAIL("a batch of reads opened twice");
    after_ = after;
    gate_ = Gate::Opened;
  }
  std::lock_guard<std::mutex> lk(g_up->mu);
  for (Ring& r : g_up->ring)
    for (auto it = r.jobs.lower_bound(rank); it != r.jobs.end() && it->first == rank;)
      if (it->second.batch == this) g_up->q_open.emplace(rank, std::move(it->second)), it = r.jobs.erase(it);
      else ++it;
  g_up->opened.push_back(this);
  g_up->gate_cv.notify_one();
  g_up->cv.notify_all();
}

// its event has come
void UploadBatch::free_now() {
  std::vector<std::shared_ptr<Landed>> now;
  {
    std::lock_guard<std::mutex> lk(mu_);
    gate_ = Gate::Free;
    now = std::move(parked_);
    parked_.clear();
    early_ = now.size();
    cv_.notify_all();
  }
  if (now.empty()) return;  // (from here on it may be gone)
  std::lock_guard<std::mutex> lk(g_up->mu);
  for (auto& l : now) g_up->land.emplace_back(this, std::move(l));
  g_up->place_cv.notify_all();
}

void UploadBatch::land(std::shared_ptr<Landed> l) {
  bool gone = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (gate_ == Gate::Closed || gate_ == Gate::Opened) {
      parked_.push_back(std::move(l));
      return;
    }
    gone = gate_ == Gate::Gone;
  }
  if (gone) {
    give_back(l->ring, l->slot);
    done("");
    return;
  }
  std::lock_guard<std::mutex> lk(g_up->mu);
  g_up->land.emplace_back(this, std::move(l));
  g_up->place_cv.notify_one();
}

UploadBatch* UploadBatch::current() { return tl_batch; }
UploadBatch::Use::Use(UploadBatch& b) : prev(tl_batch) { tl_batch = &b; }
UploadBatch::Use::~Use() { tl_batch = prev; }

Uploader& Uploader::get() {
  static Uploader* u = new Uploader();  // never destroyed: the readers outlive main()
  return *u;
}

Uploader::Uploader() {
  g_up = new UpState();
  g_up->slots.resize((size_t)kThreads * kSlots);
  uint8_t* mem = (uint8_t*)pinned_huge_alloc(kSlotBytes * g_up->slots.size());
  if (!mem) mem = (uint8_t*)pinned_alloc(kSlotBytes * g_up->slots.size());
  for (int k = 0; k < 2; k++) g_up->ring[k].each = ahead_buffer(k != 0);
  for (auto& s : g_up->slots) {
    s.buf = mem;
    mem += kSlotBytes;
    HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(s.ev, dev().copy));
    g_up->free.push_back(&s);
  }
  g_up->small.resize(kSmallSlots);
  uint8_t* sm = (uint8_t*)pinned_alloc(kSmall * kSmallSlots);
  for (auto& s : g_up->small) {
    s.buf = sm;
    sm += kSmall;
    HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(s.ev, dev().copy));
  }
  HIP_CHECK(hipEventCreateWithFlags(&g_up->flush_ev, hipEventDisableTiming));
  for (int t = 0; t < kThreads; t++) std::thread([this, t] { worker(t); }).detach();
  std::thread([] { gates(); }).detach();
  for (int t = 0; t < 3; t++) std::thread([] { placer(); }).detach();  // (as many as the GPU decodes requests of a compressed file at a time, pak_read.cpp)
}

size_t Uploader::ahead_buffer(bool packed) { return packed ? align_up(pak::kFetchRoom, kAlign) : kSlotBytes; }

// Written by the drive and read by the card; and, where direct I/O does not reach the buffers or a CPU builds the layout, read and written once more
static int crosses(const Uploader::Job& j, const Slot& s, bool packed) {
  return pinned_direct_io(s.buf) && (packed || gpu_places(j) || !j.rows || j.rows->layout == kern::Layout::Rows) ? 2 : 4;
}
double Uploader::crossings(bool packed) {
  get();
  std::lock_guard<std::mutex> lk(g_up->mu);
  const Ring& r = g_up->ring[packed];
  return r.crossed > 0 ? r.crossed / r.read : pinned_direct_io(g_up->slots[0].buf) ? 2 : 4;
}

// `n` more buffers (nothing: there is no memory for them)
static Block* make_block(int n, size_t each, bool must) {
  auto b = std::make_unique<Block>();
  b->bytes = align_up((size_t)n * each, (size_t)2 << 20);
  b->mem = (uint8_t*)pinned_huge_alloc(b->bytes);
  if (!b->mem && (must || pinned_unmoved(b->bytes))) b->mem = (uint8_t*)(must ? pinned_alloc(b->bytes) : pinned_try_alloc(b->bytes));
  if (!b->mem) return nullptr;
  b->slots.resize((size_t)n);
  for (int i = 0; i < n; i++) {
    Slot& s = b->slots[(size_t)i];
    s.buf = b->mem + (size_t)i * each;
    s.of = b.get();
    HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(s.ev, dev().copy));
  }
  return b.release();
}

void Uploader::ahead(const void* who, bool packed, size_t bytes) {
  Ring& r = g_up->ring[packed];
  std::vector<Block*> gone;
  int more = 0;
  bool first = false;
  {
    std::lock_guard<std::mutex> lk(g_up->mu);
    if (bytes) r.asked[who] = std::max(kAheadLeast, (int)((bytes + r.each - 1) / r.each));
    else r.asked.erase(who);
    int want = 0;
    for (auto& [w, n] : r.asked) want = std::max(want, n);
    for (size_t i = r.blocks.size(); i-- > 0;) {  // (the first one of eight last: it was there first)
      Block* const b = r.blocks[i].get();
      if (b->leaving || r.have - (int)b->slots.size() < want) continue;
      b->leaving = true;
      r.have -= (int)b->slots.size();
      for (auto it = r.free.begin(); it != r.free.end();)
        if ((*it)->of == b) it = r.free.erase(it), b->home++;
        else ++it;
      if (b->home == b->slots.size()) gone.push_back(r.blocks[i].release()), r.blocks.erase(r.blocks.begin() + (std::ptrdiff_t)i);
    }
    first = want && !r.have;
    more = want - r.have;
  }
  for (Block* b : gone) block_free(b);
  auto grow = [&r](int n, bool must) {
    std::lock_guard<std::mutex> one(g_up->ring_mu);
    {
      std::lock_guard<std::mutex> lk(g_up->mu);  // (somebody else's wish may have come first, or this one is over)
      int want = 0;
      for (auto& [w, a] : r.asked) want = std::max(want, a);
      n = std::min(n, want - r.have);
    }
    if (n <= 0) return;
    Block* const b = make_block(n, r.each, must);
    if (!b) return;
    std::lock_guard<std::mutex> lk(g_up->mu);
    r.blocks.emplace_back(b);
    r.have += n;
    for (Slot& s : b->slots) r.free.push_back(&s);
    g_up->cv.notify_all();
  };
  if (more <= 0) return;
  if (first) grow(std::min(more, kAheadLeast), true), more -= kAheadLeast;
  if (more <= 0) return;
  static auto* const pool = new datapath::IoPool(1);  // (never destroyed. Huge pages may have to be gathered first: up to a millisecond each)
  pool->submit([grow, more] {
    (void)hipSetDevice(dev().id);
    try {
      grow(more, false);
    } catch (const std::exception& e) {
      LOGW("reading ahead: no more buffers: %s", e.what());
    }
  });
}

size_t Uploader::ahead_held(const void* who, bool packed) const {
  std::lock_guard<std::mutex> lk(g_up->mu);
  const Ring& r = g_up->ring[packed];
  if (!r.asked.count(who)) return 0;
  size_t n = 0;
  for (auto& b : r.blocks) n += b->bytes;
  return n;
}

void Uploader::gates() {
  (void)hipSetDevice(dev().id);
  for (;;) {
    UploadBatch* b;
    {
      std::unique_lock<std::mutex> lk(g_up->mu);
      g_up->gate_cv.wait(lk, [] { return !g_up->opened.empty(); });
      b = g_up->opened.front();
      g_up->opened.pop_front();
    }
    if (b->after_) (void)hipEventSynchronize(b->after_);
    b->free_now();
  }
}

void Uploader::placer() {
  (void)hipSetDevice(dev().id);
  for (;;) {
    std::pair<UploadBatch*, std::shared_ptr<UploadBatch::Landed>> l;
    {
      std::unique_lock<std::mutex> lk(g_up->mu);
      g_up->place_cv.wait(lk, [] { return !g_up->land.empty(); });
      l = std::move(g_up->land.front());
      g_up->land.pop_front();
    }
    std::string err;
    try {
      if (l.second->put()) HIP_CHECK(hipEventRecord(l.second->slot->ev, dev().copy));
    } catch (std::exception& e) {
      err = e.what();
    }
    give_back(l.second->ring, l.second->slot);
    l.first->done(err);
  }
}

void Uploader::worker(int id) {
  (void)hipSetDevice(dev().id);
  (void)id;
  PlacedScratch sc;
  ShapeScratch shp;
  using Jobs = std::multimap<int64_t, Job>;
  // The next read there is a buffer for, and which (g_up->mu held): first those a caller waits for, then a load's, then by their turn: units still being read for the first time, what is read ahead
  auto next = [](Job& j, Slot*& s, int& ring) {
    UpState& u = *g_up;
    s = nullptr;
    ring = -1;
    auto base = [&](size_t left) {
      if (u.free.size() <= left) return false;
      s = u.free.front(), ring = kBase;
      u.free.pop_front();
      return true;
    };
    for (auto* q : {&u.q_sync, &u.q_async}) {
      if (q->empty()) continue;
      if (!packed_kind(q->front()) && !base(0)) return false;
      j = std::move(q->front());
      q->pop_front();
      return true;
    }
    auto of_ring = [&](int k, size_t left) {
      if (u.ring[k].free.size() <= left) return false;
      s = u.ring[k].free.front(), ring = k;
      u.ring[k].free.pop_front();
      return true;
    };
    std::array<Jobs*, 4> by = {&u.q_open, &u.q_later, &u.ring[0].jobs, &u.ring[1].jobs};
    std::sort(by.begin(), by.end(), [](const Jobs* a, const Jobs* b) { return (a->empty() ? INT64_MAX : a->begin()->first) < (b->empty() ? INT64_MAX : b->begin()->first); });
    for (Jobs* q : by) {
      if (q->empty()) continue;
      const bool packed = packed_kind(q->begin()->second);
      const bool ok = q == &u.q_later ? packed || base(0) : q == &u.q_open ? of_ring(packed, 0) || (!packed && base(kFree)) : of_ring(packed, packed ? kFreeCoded : 0);
      if (!ok) continue;
      j = std::move(q->begin()->second);
      q->erase(q->begin());
      return true;
    }
    return false;
  };
  for (;;) {
    Job j;
    Slot* s = nullptr;
    int ring = -1;
    {
      std::unique_lock<std::mutex> lk(g_up->mu);
      g_up->cv.wait(lk, [&] { return next(j, s, ring); });
    }
    static const int slow = [] { const char* e = getenv("KORAT_COLD_SLOW_MS"); return e ? atoi(e) : 0; }();  // tests: what runs before its weights are there shows
    if (slow && j.batch->rank >= 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow));
    UploadBatch* const batch = j.batch;
    std::string err;
    try {
      if (batch->gated) {
        auto l = std::make_shared<UploadBatch::Landed>();
        l->slot = s;
        l->ring = ring;
        if (ring == 1) {
          auto there = pak::fetch_ahead(*j.f.pak, j.off, j.n, batch->populate, s->buf);
          l->put = [j, there, buf = s->buf] {
            pak::read_device(*j.f.pak, j.off, j.n, j.batch->populate, buf, *there, [&](const uint8_t* at, hipStream_t st) { put_packed(j, at, st); });
            return false;
          };
        } else {
          l->put = read_job(j, shp, *s);
        }
        {
          std::lock_guard<std::mutex> lk(g_up->mu);
          Ring& r = g_up->ring[ring == 1];
          r.read += (double)j.n;
          r.crossed += (double)j.n * crosses(j, *s, ring == 1);
        }
        batch->land(std::move(l));  // (it counts the job, and gives the buffer back)
        continue;
      }
      if (!s) {
        pak::read_device(*j.f.pak, j.off, j.n, batch->populate, [&](const uint8_t* at, hipStream_t st) { put_packed(j, at, st); });
      } else if (to_device(j) || (j.rows && j.rows->layout != kern::Layout::Rows)) {
        if (const Put put = read_job(j, shp, *s)) {
          if (put()) HIP_CHECK(hipEventRecord(s->ev, dev().copy));
        }
      } else {
        // bytes for host memory: placed by the read itself where that pays, else read into the staging buffer and copied out
        HIP_CHECK(hipEventSynchronize(s->ev));
        uint8_t* const buf = pinned_direct_io(s->buf) ? s->buf : datapath::thread_buffer(j.n + 2 * kAlign);
        if (!place_host(j, sc, buf)) {
          const uint8_t* p = buf;
          if (j.src) memcpy(buf, j.src, j.n);
          else p = read_chunk(j.f, j.off, j.n, buf, batch->populate);
          if (j.rows) {
            const RowDst& d = *j.rows;
            std::vector<Rect> rects;
            plan_rows(j.r0, (int64_t)(j.n / j.rb), j.rb, d, rects);
            for (const Rect& r : rects)
              for (size_t h = 0; h < r.height; h++) memcpy((uint8_t*)d.base + r.doff + h * r.dpitch, p + r.soff + h * r.spitch, r.width);
          } else {
            memcpy(j.hdst, p, j.n);
          }
        }
      }
    } catch (std::exception& e) {
      err = e.what();
    }
    if (s) give_back(ring, s);
    batch->done(err);
  }
}

void Uploader::enqueue(std::vector<Job>& jobs, UploadBatch& b, bool async) {
  if (jobs.empty()) return;
  b.add(jobs.size());
  if (b.gated) {
    if (!async || b.rank < 0) FAIL("reads ahead of a place have a rank and are waited for later");
    bool any[2] = {};
    for (auto& j : jobs) {
      if (!to_device(j)) FAIL("reads ahead of a place in host memory");
      any[packed_kind(j)] = true;
    }
    for (int i = 0; i < 2; i++) {
      bool have = true;
      if (any[i]) {
        std::lock_guard<std::mutex> lk(g_up->mu);
        have = g_up->ring[i].have > 0;
      }
      if (!have) ahead(g_up, i != 0, 1);  // (nobody asked for one: the least there can be, for good)
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_up->mu);
    auto& q = async ? g_up->q_async : g_up->q_sync;
    for (auto& j : jobs) {
      j.batch = &b;
      if (b.gated) {
        const bool packed = packed_kind(j);
        g_up->ring[packed].jobs.emplace(b.rank, std::move(j));
      } else if (async && b.rank >= 0) g_up->q_later.emplace(b.rank, std::move(j));
      else q.push_back(std::move(j));
    }
  }
  g_up->cv.notify_all();
}

static void split(size_t off, size_t bytes, std::vector<Uploader::Job>& jobs, const Uploader::Job& proto,
                  void* ddst, void* hdst, const uint8_t* src) {
  // chunk edges at multiples of kChunk of the source offset: aligned O_DIRECT requests
  for (size_t pos = 0; pos < bytes;) {
    const size_t o = off + pos, n = std::min(bytes - pos, kChunk - o % kChunk);
    Uploader::Job j = proto;
    if (ddst) j.ddst = (uint8_t*)ddst + pos;
    if (hdst) j.hdst = (uint8_t*)hdst + pos;
    if (src) j.src = src + pos;
    j.off = o;
    j.n = n;
    jobs.push_back(std::move(j));
    pos += n;
  }
}

void Uploader::copy(void* dst, const void* src, size_t bytes) {
  if (bytes <= kSmall) {  // weight vectors, indices: the readers may all be busy with 8 MB reads
    if (!bytes) return;
    std::lock_guard<std::mutex> lk(g_up->small_mu);
    Slot& s = g_up->small[g_up->small_next];
    g_up->small_next = (g_up->small_next + 1) % kSmallSlots;
    HIP_CHECK(hipEventSynchronize(s.ev));
    memcpy(s.buf, src, bytes);
    HIP_CHECK(hipMemcpyAsync(dst, s.buf, bytes, hipMemcpyHostToDevice, dev().copy));
    HIP_CHECK(hipEventRecord(s.ev, dev().copy));
    return;
  }
  UploadBatch b;
  std::vector<Job> jobs;
  split(0, bytes, jobs, Job(), dst, nullptr, (const uint8_t*)src);
  enqueue(jobs, b, false);
  b.wait();
}

void Uploader::copy_file(void* dst, const FileSrc& f, size_t off, size_t bytes) {
  UploadBatch b;
  std::vector<Job> jobs;
  Job proto;
  proto.f = f;
  split(off, bytes, jobs, proto, dst, nullptr, nullptr);
  enqueue(jobs, b, false);
  b.wait();
}

void Uploader::read_file(void* dst, const FileSrc& f, size_t off, size_t bytes) {
  UploadBatch b;
  std::vector<Job> jobs;
  Job proto;
  proto.f = f;
  split(off, bytes, jobs, proto, nullptr, dst, nullptr);
  enqueue(jobs, b, false);
  b.wait();
}

void Uploader::read_rows(const FileSrc& f, size_t off, int64_t rows, size_t row_bytes, const RowDst& dst) {
  if (rows <= 0) return;
  if (row_bytes == 0 || row_bytes > kChunk) FAIL("read_rows: row of %zu bytes", row_bytes);
  if (dst.pitch < row_bytes) FAIL("read_rows: pitch %zu < row %zu", dst.pitch, row_bytes);
  auto d = std::make_shared<const RowDst>(dst);
  int64_t per = (int64_t)(kChunk / row_bytes);  // whole rows per chunk
  if (dst.layout == kern::kBlocks) {      // whole tiles, no larger than a slot in either form
    const size_t tb = std::max((size_t)kern::bq::tile_bytes((kern::bq::Fmt)dst.fmt, dst.K), row_bytes * kern::bq::kTile);
    per = (int64_t)(kChunk / tb) * kern::bq::kTile / dst.among * dst.among;
    if (!per || dst.map || dst.map_base % dst.among || dst.among % kern::bq::kTile || (dst.from && (int64_t)dst.from->size() < dst.map_base + rows) || (int64_t)row_bytes != kern::bq::src_row((kern::bq::Fmt)dst.fmt, dst.K)) FAIL("read_rows: rows of %zu bytes as blocks", row_bytes);
  } else if (dst.layout != kern::Layout::Rows) {  // whole tiles (long rows: whole fragments)
    per = per >= kern::kFragRows ? per / kern::kFragRows * kern::kFragRows : per / 16 * 16;
    if (!per || dst.pitch != row_bytes || dst.map_base % 16 || rows % 16) FAIL("read_rows: %lld rows of %zu bytes as fragments", (long long)rows, row_bytes);
  }
  std::vector<Job> jobs;
  for (int64_t r = 0; r < rows; r += per) {
    Job j;
    j.f = f;
    j.rows = d;
    j.r0 = r;
    j.rb = row_bytes;
    j.off = off + (size_t)r * row_bytes;
    j.n = (size_t)std::min(per, rows - r) * row_bytes;
    jobs.push_back(std::move(j));
  }
  if (tl_batch) {
    enqueue(jobs, *tl_batch, true);
  } else {
    UploadBatch b;
    enqueue(jobs, b, false);
    b.wait();
  }
}

void Uploader::read_ranges(const FileSrc& f, const std::vector<std::pair<size_t, size_t>>& ranges, uint8_t* dst) {
  UploadBatch b;
  std::vector<Job> jobs;
  Job proto;
  proto.f = f;
  size_t pos = 0;
  for (auto& r : ranges) {
    split(r.first, r.second, jobs, proto, nullptr, dst + pos, nullptr);
    pos += r.second;
  }
  enqueue(jobs, b, false);
  b.wait();
}

void Uploader::placed_stats(size_t& direct, size_t& copied) {
  direct = g_placed_direct.load();
  copied = g_placed_copied.load();
}

void Uploader::flush() {
  // every upload issued so far is on the copy stream (the synchronous calls return after queueing theirs)
  HIP_CHECK(hipEventRecord(g_up->flush_ev, dev().copy));
  HIP_CHECK(hipStreamWaitEvent(st_main(), g_up->flush_ev, 0));
}

}  // namespace korat
