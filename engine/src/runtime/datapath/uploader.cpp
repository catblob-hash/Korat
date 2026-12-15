#include "runtime/datapath/uploader.h"
#include <cstring>
#include <deque>
#include <thread>
#include "core/os.h"
#include "runtime/datapath/pinned.h"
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
// file, 12 sustained over 21-27 GB; kforge hwdb board 7550-148c-2435: pcie-and-nvme). Each reader has two staging
// buffers: one being read while the other is copied out.
const int kThreads = 8;
const int kSlots = 2;
const size_t kChunk = (size_t)8 << 20;
const size_t kAlign = 4096;  // O_DIRECT offset / length / buffer alignment
const size_t kSlotBytes = kChunk + 2 * kAlign;

struct Slot {
  uint8_t* buf = nullptr;
  hipEvent_t ev = nullptr;  // last copy out of buf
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
  std::vector<Slot> slots;
  std::mutex small_mu;
  std::vector<Slot> small;  // staging of the inline copies
  int small_next = 0;
  hipEvent_t flush_ev = nullptr;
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
// enclosing aligned range (populate: buffered, into the page cache: the system file cache on Windows).
const uint8_t* read_chunk(const FileSrc& f, size_t off, size_t n, uint8_t* buf, bool populate) {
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
      uint8_t* q = buf + (a0 - base);
      size_t done = 0;
      while (done < need) {
        const int64_t r = os::pread(f.fd_direct, q + done, a1 - a0 - done, a0 + done);
        if (r > 0) done += (size_t)r;
        else if (r < 0 && os::interrupted()) continue;
        else if (r == 0 || (os::refused() && done == 0)) break;  // EOF (reported below) / alignment refused
        else read_fail(f, a0 + done, "direct read");
      }
      if (done >= need) got = n;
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
void plan_rows(int64_t r0, int64_t nrows, size_t rb, const RowDst& d, std::vector<Rect>& out) {
  struct Run {
    int64_t s, len, d;
  };
  auto drow = [&](int64_t r) { return d.map ? (int64_t)(*d.map)[d.map_base + r] : d.map_base + r; };
  std::vector<Run> runs;
  const bool packed = d.pitch == rb;  // padded rows are never contiguous
  for (int64_t r = r0; r < r0 + nrows;) {
    const int64_t dr = drow(r);
    int64_t len = 1;
    if (packed)
      while (r + len < r0 + nrows && drow(r + len) == dr + len) len++;
    runs.push_back({r, len, dr});
    r += len;
  }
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
}  // namespace

UploadBatch::~UploadBatch() {
  try {
    wait();
  } catch (std::exception& e) {
    LOGE("upload batch: %s", e.what());
  }
}

void UploadBatch::add(size_t n) {
  std::lock_guard<std::mutex> lk(mu_);
  left_ += n;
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
    cv_.wait(lk, [&] { return left_ == 0; });
    std::swap(err, err_);
  }
  Uploader::get().flush();
  if (!err.empty()) FAIL("%s", err.c_str());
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
  uint8_t* mem = (uint8_t*)pinned_alloc(kSlotBytes * g_up->slots.size());
  for (auto& s : g_up->slots) {
    s.buf = mem;
    mem += kSlotBytes;
    HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(s.ev, dev().copy));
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
}

void Uploader::worker(int id) {
  (void)hipSetDevice(dev().id);
  Slot* mine = &g_up->slots[(size_t)id * kSlots];
  int k = 0;
  std::vector<Rect> rects;
  for (;;) {
    Job j;
    {
      std::unique_lock<std::mutex> lk(g_up->mu);
      g_up->cv.wait(lk, [] { return !g_up->q_sync.empty() || !g_up->q_async.empty(); });
      auto& q = g_up->q_sync.empty() ? g_up->q_async : g_up->q_sync;
      j = std::move(q.front());
      q.pop_front();
    }
    std::string err;
    try {
      Slot& s = mine[k];
      k = (k + 1) % kSlots;
      HIP_CHECK(hipEventSynchronize(s.ev));
      const uint8_t* p = s.buf;
      if (j.src) memcpy(s.buf, j.src, j.n);
      else p = read_chunk(j.f, j.off, j.n, s.buf, j.batch->populate);
      if (j.batch->after && ((j.rows && j.rows->device) || j.ddst)) HIP_CHECK(hipEventSynchronize(j.batch->after));
      if (j.rows) {
        const RowDst& d = *j.rows;
        rects.clear();
        plan_rows(j.r0, (int64_t)(j.n / j.rb), j.rb, d, rects);
        // the copy engine's rectangle copies need 4-byte aligned bases (else HIP falls back to a blit kernel after
        // the runtime raises an exception per copy): a tensor at an odd file offset (bitsandbytes checkpoints put
        // 80-odd-byte quant_state tensors between the weights) is moved down to the alignment in the staging buffer
        // (it starts page-aligned, so there is room)
        if (d.device && ((uintptr_t)p & 3))
          for (const Rect& r : rects)
            if (r.height > 1) {
              uint8_t* q = (uint8_t*)((uintptr_t)p & ~(uintptr_t)3);
              memmove(q, p, j.n);
              p = q;
              break;
            }
        for (const Rect& r : rects) {
          uint8_t* dst = (uint8_t*)d.base + r.doff;
          const uint8_t* src = p + r.soff;
          if (!d.device) {
            for (size_t h = 0; h < r.height; h++) memcpy(dst + h * r.dpitch, src + h * r.spitch, r.width);
          } else if (r.height == 1) {
            HIP_CHECK(hipMemcpyAsync(dst, src, r.width, hipMemcpyHostToDevice, dev().copy));
          } else {
            HIP_CHECK(hipMemcpy2DAsync(dst, r.dpitch, src, r.spitch, r.width, r.height, hipMemcpyHostToDevice, dev().copy));
          }
        }
        if (d.device) HIP_CHECK(hipEventRecord(s.ev, dev().copy));
      } else if (j.ddst) {
        HIP_CHECK(hipMemcpyAsync(j.ddst, p, j.n, hipMemcpyHostToDevice, dev().copy));
        HIP_CHECK(hipEventRecord(s.ev, dev().copy));
      } else {
        memcpy(j.hdst, p, j.n);
      }
    } catch (std::exception& e) {
      err = e.what();
    }
    j.batch->done(err);
  }
}

void Uploader::enqueue(std::vector<Job>& jobs, UploadBatch& b, bool async) {
  if (jobs.empty()) return;
  b.add(jobs.size());
  {
    std::lock_guard<std::mutex> lk(g_up->mu);
    auto& q = async ? g_up->q_async : g_up->q_sync;
    for (auto& j : jobs) {
      j.batch = &b;
      q.push_back(std::move(j));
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
  const int64_t per = (int64_t)(kChunk / row_bytes);  // whole rows per chunk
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

void Uploader::flush() {
  // every upload issued so far is on the copy stream (the synchronous calls return after queueing theirs)
  HIP_CHECK(hipEventRecord(g_up->flush_ev, dev().copy));
  HIP_CHECK(hipStreamWaitEvent(st_main(), g_up->flush_ev, 0));
}

}  // namespace korat
