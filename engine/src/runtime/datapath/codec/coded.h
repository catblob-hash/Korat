// Weights outside VRAM are coded, without loss, and only the GPU codes or decodes them: this is the form a unit of weights
// (stream.h) has in RAM and in the spill file. The coding is that of compressed model files (ggz; pak/pak.h).
//
// The image of a unit is cut into pieces of 32 MB. A piece is whole by itself: its tables, its jobs and its coded bytes lie in
// one run of memory and count their addresses from its beginning, so it goes to the card with one copy and is decoded there by
// a launch or two, straight to where the kernels read the weights. There is room for three pieces: while one is decoded the
// next is on its way. VRAM never holds more than those three coded.
//
// A thread queues it all, and a launch only once its piece has come: a launch that waits for a copy in its queue keeps that queue
// blocked, and with it every launch of the main stream takes five times as long (runtime.h copy_stream; Krea 2 with 16 of 28 blocks
// outside VRAM: 5 % of a step).
//
// RX 9070 XT, PCIe 5.0 x16, 2026-12-30 (tests/test_coded.cpp): bf16 matrices come in at 80 GB/s of weights (66 % of their size), int8 at 61
// (87 %), int4 at 63 (85 %); as they are, at 55.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/runtime.h"
#include "runtime/sched/unpack.h"

namespace korat::datapath {

// The ways a matrix may be coded, whatever its format (coded.cpp), all by units of kWayUnit bytes. The shortest for the bytes that were counted, or -1: none is worth it.
// counts: every way's tables one after another, as gather fills them (way_tables() of 256 numbers in all)
constexpr int kWayUnit = 68;
const std::vector<ggz::Spec>& coding_ways();
int way_tables();
int best_way(const uint32_t* counts, size_t nunits);

// Bytes of a unit on the card, and their place in its image
struct Span {
  uint8_t* dev = nullptr;
  size_t off = 0, bytes = 0;
};

// What the coded bytes of an image are (the bytes themselves lie in page-locked memory or in the spill file)
class Coded {
 public:
  size_t bytes() const { return bytes_; }
  size_t raw() const { return raw_; }  // of the weights
  static constexpr size_t kChunk = (size_t)ggz::kLanes * 30 * kWayUnit;  // bytes of weights in one: units a lane short enough that a wave has 64 KB (a launch lasts as long as one takes, 0.17 ms)
  static constexpr size_t kPieceWeights = 512 * kChunk;                 // ... of weights under one set of tables, at most
  // Chunks of a piece that is full, of a format of which `fit` workgroups fit a WGP (sched/unpack.h): by its room, for that is what counts. (Cut into whole rounds of the decoder instead, 512 chunks of bf16
  // and not 790, a launch does a fifth more a second, but the link is what waits, and with less on its way at a time Qwen3.5-9B took 4 % longer a step)
  static size_t piece_chunks(int fit) { return (size_t)((double)kPiece / ((fit > 2 ? 0.87 : 0.66) * (double)kChunk)); }
  static constexpr size_t kPiece = (size_t)34 << 20;                    // coded bytes and tables of a piece: a run that is not worth coding, and the tables of the others
  bool plain() const { return plain_; }  // the image as it is, one run of bytes (place_in_ram, worth.h: where decoding costs more than it saves)

 private:
  friend class CodedLink;
  friend class Decoder;
  // jobs and runs: offsets in the piece; their own addresses: from the piece's beginning, and places in the image
  struct Go {
    uint32_t jobs = 0, n = 0;
    ggz::Launch l;
    sched::UnpackLaunch unpack;  // fixed work, not a time: the data path keeps learning
  };
  struct Piece {
    size_t at = 0, bytes = 0;
    uint32_t tensors = 0, puts = 0, nputs = 0, tables_end = 0;
    Go go[2];  // by the precision of the tables
  };
  std::vector<Piece> pieces_;
  size_t bytes_ = 0, raw_ = 0;
  bool plain_ = false;
};

// The last work of something queued on the link
class CodedMark {
 public:
  CodedMark() = default;
  ~CodedMark();
  CodedMark(const CodedMark&) = delete;
  CodedMark& operator=(const CodedMark&) = delete;
  // work queued on st from now on comes after it. Waits until it is queued itself: for the last piece's copy, not for its launch
  void before(hipStream_t st) const;
  bool done() const;
  void sync() const;  // the host waits
  // for who waits for it on a stream of his own: it tells from now on (waits until the work is queued). For what the link does behind it: `link`, no wait
  hipEvent_t event(bool link = false) const;

 private:
  friend class CodedLink;
  void queued() const;
  hipEvent_t ev_ = nullptr;
  int state_ = 0;  // (the link's mu_) 0: of nothing, 1: not queued yet, 2: ev_ tells
};

class CodedKernel;
class Decoder;
class CodedLink {
 public:
  static CodedLink& get();
  // VRAM the link will take that it does not have yet (it keeps it: 0 from its first use on)
  static size_t vram();

  // Queues a unit's coded bytes at `from` (page-locked) to the card and into the image at `to`, which nothing reads any more once `after` (null: now) has come
  void fetch(std::shared_ptr<const Coded> c, const uint8_t* from, uint8_t* to, hipEvent_t after, CodedMark& mark);
  // ... into buffers of its own (parts of the image; bytes between them are padding). Waits for a fetch of this kind before
  void fetch(std::shared_ptr<const Coded> c, const uint8_t* from, const std::vector<Span>& to, hipEvent_t after, CodedMark& mark);

  // Codes the bytes at `src` behind `after`. room(bytes): page-locked memory for them, null ends it (-> null). The host waits twice
  // for sizes on the way; the sources and *at are free / filled once `mark` is done.
  // ways: a byte a span, how its values are coded best: found out where it is < 0 and kept for the next image of the kind
  std::shared_ptr<const Coded> code(const std::vector<Span>& src, std::vector<int8_t>& ways, hipEvent_t after,
                                    const std::function<uint8_t*(size_t)>& room, uint8_t** at, CodedMark& mark);
  // The same without coding: the image as it is, `bytes` long
  std::shared_ptr<const Coded> keep(const std::vector<Span>& src, size_t bytes, hipEvent_t after, const std::function<uint8_t*(size_t)>& room, uint8_t** at, CodedMark& mark);
  // Copies one after the other behind `after`, down to page-locked memory or up from it: a later one may write where an earlier one has read
  struct Move {
    uint8_t *host, *dev;
    size_t bytes;
    bool up;
  };
  void move(std::vector<Move> v, hipEvent_t after, CodedMark& mark);
  // Who reads what comes coded (coded_kernel.h), timed on the first weights that were coded
  const CodedKernel& kernel() const;
  // ... timed once more, on the image coded at `from`: right after loading the card's clock is still low. Waits, some 15 ms
  std::vector<std::pair<double, double>> time_again(const Coded& c, const uint8_t* from);  // -> (bytes of weights, seconds)
  // FAILs if a chunk fetched before did not decode (bytes changed in RAM or on the drive; not all of them tell). Looks at what earlier calls asked for
  void check();
  // the streams again: do they still not hold the main stream up (runtime.h copy_stream_pair)? Waits for them and the main stream.
  // -> others took their place
  bool look();

 private:
  friend class CodedMark;
  CodedLink();
  void start();  // streams, memory and the thread
  struct Room {
    uint8_t* at = nullptr;       // for a piece
    hipEvent_t there = nullptr;  // its copy has come
    hipEvent_t free = nullptr;   // the last launch that reads it is over
  };
  struct Desk;  // host and device memory of code(): tables, jobs, counts
  // What the thread does, one after the other: a fetch, or a piece of work of its own on the streams (alone: nothing on its way)
  struct Task {
    std::shared_ptr<const Coded> c;
    const uint8_t* from = nullptr;
    uint8_t* to = nullptr;
    const uint8_t* tables = nullptr;  // the pieces' tables with other addresses
    std::vector<Span> own;            // (as they are: the buffers they go to, else `to`)
    hipEvent_t after = nullptr;
    CodedMark* mark = nullptr;
    std::function<void()> work;
  };
  struct Under {  // a piece on its way
    std::shared_ptr<Task> t;
    size_t n;
    Room* r;
  };
  void add(Task t);
  void run();
  void copy(const std::shared_ptr<Task>& t, size_t n);
  void launch(const Under& u);
  void bring(const Task& t);
  void mark(CodedMark& m, hipStream_t st = nullptr);  // (null: the launches')
  Room& next();

  std::mutex mu_;  // tasks, marks' states
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Task>> tasks_;
  std::string failed_;
  std::once_flag once_;
  std::atomic<bool> there_{false};
  // the thread's
  static constexpr int kRooms = 3;
  hipStream_t copies_ = nullptr, launches_ = nullptr;
  Room room_[kRooms];
  std::deque<Under> under_;
  unsigned turn_ = 0;
  std::unique_ptr<Decoder> kernel_;
  uint32_t* err_host_ = nullptr;

  // copies of the streams' own that are timed now and then (rates.h h2d_saw)
  struct Timed {
    hipEvent_t from = nullptr, to = nullptr;
    size_t bytes = 0;  // 0: none under way
  } timed_;
  CodedMark err_mark_;
  bool err_asked_ = false;
  uint8_t* patch_ = nullptr;  // (fetch into buffers of their own)
  size_t patch_n_ = 0;
  CodedMark patch_mark_;
  std::mutex own_mu_, code_mu_;
  std::unique_ptr<Desk> desk_;
};

}  // namespace korat::datapath
