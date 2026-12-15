// Data path: storage -> host -> device. File ranges are read by a pool of reader threads into pinned staging
// buffers and copied to the GPU on the copy stream; request sizes and parallelism are set in uploader.cpp.
#pragma once
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "core/common.h"

namespace korat {

// A file the Uploader can read: a buffered descriptor and one past the page cache (os::open_read direct: O_DIRECT /
// FILE_FLAG_NO_BUFFERING; -1 when the file system refuses it).
struct FileSrc {
  int fd = -1;
  int fd_direct = -1;
  size_t size = 0;
};

// Where Uploader::read_rows puts file rows: source row r (counted from `map_base`) lands in row map[r] (identity
// without a map) of `base`, rows `pitch` bytes apart. Device destinations are written by the copy engine with
// rectangular (2D) copies straight from the staging buffers, so concatenations, row-group interleaves, head
// permutations and row padding cost nothing beyond the read itself; host destinations by memcpy.
struct RowDst {
  void* base = nullptr;
  bool device = true;
  size_t pitch = 0;
  std::shared_ptr<const std::vector<int>> map;
  int64_t map_base = 0;
};

// A group of asynchronous reads (Uploader::read_rows issued while the group is current on the thread, see Use).
// Weight reads don't depend on each other: a loader queues a whole model's reads, the readers stream them at full
// NVMe bandwidth while the loader goes on, and wait() (or the destructor) waits for them once.
class UploadBatch {
 public:
  UploadBatch() = default;
  UploadBatch(const UploadBatch&) = delete;
  UploadBatch& operator=(const UploadBatch&) = delete;
  ~UploadBatch();
  // all reads done and their copies queued; then orders the main stream after them. Throws the first read error.
  void wait();
  // file bytes read again soon (a weight stream's file units that fit in free RAM): read through the page cache
  // (buffered, the OS keeps them while it has the RAM) instead of O_DIRECT
  bool populate = false;
  // device copies of this batch start after this event (a weight stream's slot: the compute of the unit that held
  // it); the reads run ahead, the reader thread waits for it before its copy
  hipEvent_t after = nullptr;
  // makes `b` the thread's current batch for the scope
  static UploadBatch* current();  // the batch current on this thread (null: synchronous reads)
  struct Use {
    explicit Use(UploadBatch& b);
    ~Use();
    UploadBatch* prev;
  };

 private:
  friend class Uploader;
  std::mutex mu_;
  std::condition_variable cv_;
  size_t left_ = 0;
  std::string err_;
  void add(size_t n);
  void done(const std::string& err);
};

// Host -> device uploads through pinned staging buffers, filled by a pool of reader threads. File ranges take the
// page cache where their pages are already cached (Linux preadv2 RWF_NOWAIT; Windows cannot tell) and direct reads for
// the rest: NVMe
// bandwidth (13 GB/s here vs 2.7 GB/s for faulting an mmap in) without evicting the page cache. Copies to the
// device run on the copy stream: flush() orders later main-stream work after everything issued so far.
class Uploader {
 public:
  static Uploader& get();
  // synchronous: return once the bytes are read and their copies queued (sources may be reused)
  void copy(void* dst, const void* src, size_t bytes);                   // host memory -> device
  void copy_file(void* dst, const FileSrc& f, size_t off, size_t bytes);  // file range -> device
  void read_file(void* dst, const FileSrc& f, size_t off, size_t bytes);  // file range -> host memory
  // `rows` rows of `row_bytes` at file offset `off`, placed per `dst`. Asynchronous when an UploadBatch is current
  // on this thread (the destination must stay alive until it is waited for), else synchronous.
  void read_rows(const FileSrc& f, size_t off, int64_t rows, size_t row_bytes, const RowDst& dst);
  // file ranges (offset, bytes) one after another into host memory, read in parallel (synchronous)
  void read_ranges(const FileSrc& f, const std::vector<std::pair<size_t, size_t>>& ranges, uint8_t* dst);
  void flush();  // main stream waits (on the GPU) for all uploads issued so far

  struct Job;

 private:
  Uploader();
  void enqueue(std::vector<Job>& jobs, UploadBatch& b, bool async);
  void worker(int id);
};

}  // namespace korat
