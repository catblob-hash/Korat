// Data path: storage -> host -> device. File ranges are read by a pool of reader threads into pinned staging
// buffers and copied to the GPU on the copy stream; request sizes and parallelism are set in uploader.cpp.
#pragma once
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "arch/layout.h"
#include "core/common.h"

namespace korat {

namespace pak { struct File; }

// A file the Uploader can read: a buffered descriptor and one past the page cache (os::open_read direct: O_DIRECT /
// FILE_FLAG_NO_BUFFERING; -1 when the file system refuses it).
// pak: a compressed model file (codec/pak/pak.h) that stands for it: offsets and bytes are the original's, the GPU decodes
// them on their way; there are no descriptors then.
struct FileSrc {
  int fd = -1;
  int fd_direct = -1;
  size_t size = 0;
  std::shared_ptr<const pak::File> pak;
};

// Where Uploader::read_rows puts file rows: source row r (counted from `map_base`) lands in row map[r] (identity
// without a map) of `base`, rows `pitch` bytes apart. Device destinations are written by the copy engine with
// rectangular (2D) copies straight from the staging buffers; host destinations by the read itself (each read request
// carries the final address of every run of rows: a scatter read), the staging buffer only taking the sectors two
// runs share and runs too small to go direct. So concatenations, row-group interleaves, head permutations and row
// padding cost nothing beyond the read, and the file stays as it is.
// layout Frag: the matrix is built in fragments (arch/layout.h; pitch = the row bytes, rows and map per can_shape): the
// reader thread shapes its rows out of the staging read (datapath/shape.h) into pinned memory for the copy engine, or
// straight into a host destination.
struct RowDst {
  void* base = nullptr;
  bool device = true;
  size_t pitch = 0;
  std::shared_ptr<const std::vector<int>> map;
  int64_t map_base = 0;
  kern::Layout layout = kern::Layout::Rows;
  int64_t rows = 0;  // of the whole matrix (Layout::Step8 / Step4 alone ask)
  // layout kern::kBlocks: the rows are a GGUF file's blocks of format `fmt` (kern::bq::Fmt), K values each, and become the tiles of arch/blockq.h, one after another from `base` on (no map;
  // map_base a multiple of 64). gain: NVFP4. from: tile row n is source row from[n] (both counted from `base`'s first), moved inside aligned groups of `among` rows, which map_base starts one of
  int fmt = 0, K = 0;
  float gain = 1.f;
  std::shared_ptr<const std::vector<int>> from;
  int among = 64;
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
  // Reads ahead of a place (a weight stream's slot that still holds another unit): they are made as far as the ring has room (Uploader::ahead) and wait there,
  // in page-locked memory; nothing is written before open() has said that the place is free, once `after` (null: now) has come. What is still to be read then may take buffers no closed batch gets:
  // so whatever fills the ring, an opened one gets on. Set before the reads are queued
  bool gated = false;
  void open(hipEvent_t after);
  struct Landed;  // (uploader.cpp)
  double there() const { return total_ ? (double)early_ / (double)total_ : 0; }  // how much of it had been read when its place was free (after wait())
  // >= 0: reads whose turn is given (a model's units in the order in which they run): behind all others, the lowest first
  int64_t rank = -1;
  void drop();  // its reads that have not begun are not made any more, and what waits in the ring goes (nobody will look at what they were for)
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
  // of a gated one: closed; opened, but its event has not come; free: what is read goes to its place; given up
  enum class Gate { Closed, Opened, Free, Gone } gate_ = Gate::Closed;
  hipEvent_t after_ = nullptr;
  size_t total_ = 0, early_ = 0;  // jobs
  std::vector<std::shared_ptr<Landed>> parked_;
  void land(std::shared_ptr<Landed> l);
  void free_now();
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
  // The ring through which gated batches are read: `who` wants `bytes` of page-locked memory for it (0: none any more; the largest wish counts, eight buffers while there is any batch).
  // packed: for compressed files, whose coded bytes wait there. Grows in the background
  void ahead(const void* who, bool packed, size_t bytes);
  size_t ahead_held(const void* who, bool packed) const;  // bytes of RAM it takes, if `who` asked for it
  // a buffer of the ring: bytes of RAM it takes, and bytes of weights that wait in it
  static size_t ahead_buffer(bool packed);
  static constexpr size_t kAheadWeights = (size_t)8 << 20;
  static constexpr int kAheadLeast = 8;  // buffers: one a reader
  static double crossings(bool packed);  // how often a byte from the drive crosses RAM on its way to the card, as seen of late
  void flush();  // main stream waits (on the GPU) for all uploads issued so far
  // bytes read into host memory so far: straight to their final place, and copied out of a staging buffer
  // (sectors shared by two runs, runs too small to go direct) by those placed reads
  static void placed_stats(size_t& direct, size_t& copied);

  struct Job;

 private:
  Uploader();
  void enqueue(std::vector<Job>& jobs, UploadBatch& b, bool async);
  void worker(int id);
  static void gates();   // the thread that waits for opened batches' events
  static void placer();  // those that put what was read in its place
};

}  // namespace korat
