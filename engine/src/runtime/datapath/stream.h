// Data path: weights that take turns in VRAM, a unit at a time (DiT blocks, LLM dense layers, text-encoder layers,
// Vidu units). A unit is a set of byte ranges ("parts") at fixed offsets of one image; each unit is
//   resident  its parts own VRAM (the model's DBufs), nothing moves;
//   streamed  its image lives in pinned RAM and is copied into one of two VRAM slots ahead of use (the next streamed
//             unit in execution order is always on its way while one is computed);
//   spilled   its image lives in this stream's spill file on NVMe (RAM went to something worth more): read into a
//             pinned bounce buffer ahead of use, then copied like a streamed unit;
//   file      (streams with a reload source) read from the model file ahead of use, two units in flight: direct units
//             (the file holds their image as computed) straight into a slot, the rest by the model's own loader into
//             fresh VRAM buffers. The model file is their NVMe tier: no spill copy is written. Direct units of streams
//             that keep RAM images (DiT blocks) are read through RAM while it is above the high watermark: into a new
//             image that stays, then copied like a streamed unit (one read; no separate fill competing with the pass).
//             Their RAM tier is the OS page cache: re-read units that fit in free RAM (a stable prefix of the pass, so a
//             pass over a file larger than RAM does not thrash) are read buffered and come from RAM next time; the OS
//             drops them when it needs the memory, nothing is pinned. A unit whose reload costs clearly more than reading
//             its image back from NVMe (a conversion at load: bf16 read and quantised to int8 on every pass) has that
//             image written to the spill file after its second read, in the background, and is spilled from then on.
// The bytes are the same in every place, so results do not depend on it. Streamed images are a client of the
// host-memory scheduler (hostmem.h): when the system needs RAM they are spilled, cheapest first (a model that is not
// running is worth little; units the model file holds as they are are just dropped); when RAM frees up they come
// back. VRAM: demote() moves resident units to RAM, or back to the model file when RAM is short (another model needs
// the VRAM: no unload), promote() moves them back while VRAM allows.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "core/common.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/spill.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/uploader.h"
#include "runtime/runtime.h"

namespace korat::datapath {

class WeightStream : public HostClient {
 public:
  // a range of a unit's image; own: the model's VRAM buffer of it while resident; ext: where the model's kernels
  // find it while streamed (set to the slot at acquire). Units without parts get the slot base from acquire().
  struct Part {
    DBuf* own = nullptr;
    const void** ext = nullptr;
    size_t off = 0, bytes = 0;
  };
  explicit WeightStream(std::string name = "weights");
  ~WeightStream() override;
  WeightStream(const WeightStream&) = delete;
  WeightStream& operator=(const WeightStream&) = delete;

  // units in execution order: parts, image bytes, and the unit's pinned host image (taken over; pinned_alloc'd) or
  // nullptr when it is resident
  void add(std::vector<Part> parts, size_t bytes, void* host);
  // the reload source: fills out[k] with a fresh VRAM buffer of unit u's part k (in the calling thread's UploadBatch,
  // waited for before use); main thread only
  using Reload = std::function<void(int u, std::vector<DBuf>& out)>;
  // a direct unit's image read straight from the model file into dst (laid out as the unit: part k at off[k]);
  // device: dst is VRAM. Asynchronous inside the calling thread's UploadBatch, else synchronous.
  using ReadRows = std::function<void(int u, uint8_t* dst, bool device, const std::vector<size_t>& off)>;
  // keep_ram: units used every pass of a job (DiT blocks) keep a pinned RAM image when demoted while RAM allows;
  // without it (an encoder run once a job) the page cache is their RAM tier
  void set_reload(Reload f, ReadRows rows = nullptr, bool keep_ram = false) {
    reload_ = std::move(f);
    read_rows_ = std::move(rows);
    keep_ram_ = keep_ram;
  }
  void set_direct(int u) { u_[u].direct = true; }  // the model file holds unit u's image as computed
  // a unit read from the model file on use; part offsets / sizes as given (bytes > 0) or from its first reload
  void add_file(std::vector<Part> parts, size_t bytes = 0);
  int n_file() const;  // streamed units with no RAM / spill image
  void start();  // after the last add: slots for the streamed units, the first copies
  void clear();  // frees host images, slots, the spill file (resident parts stay the model's)
  int units() const { return (int)u_.size(); }
  int n_streamed() const { return (int)order_.size(); }
  bool streamed(int u) const { return u < (int)u_.size() && !u_[u].resident; }
  size_t slot_bytes() const { return slot_[0].size() + slot_[1].size(); }
  size_t image_bytes(int u) const { return u_[u].bytes; }

  // unit u's weights usable by the work enqueued on the main stream from now on; streamed: the slot base (its parts'
  // ext point into it), resident: nullptr
  const uint8_t* acquire(int u);
  // the main stream's work enqueued so far is the last to read unit u's slot
  void release(int u);
  // writable host image of a streamed unit: in RAM (read back if spilled), its spill copy dropped
  uint8_t* host_rw(int u);
  // a device copy of streamed unit u's image to change in place (LoRA merges; in slot 0); edit_end() (or the next
  // edit of another unit) writes it back to the host image
  uint8_t* edit(int u);
  void edit_end();
  size_t part_off(int u, int k) const { return u_[u].parts[k].off; }

  // VRAM: resident units to RAM until `bytes` came free (the slots they need counted), spread over the execution
  // order (each copy overlaps the resident units before it) -> VRAM freed. Short of RAM, the images go straight to
  // the spill file.
  size_t demote(size_t bytes);
  bool demote_unit(int u);
  // streamed units back to VRAM while `room` bytes allow, the most crowded first -> VRAM taken
  size_t promote(size_t room);
  size_t vram_bytes() const;  // resident parts + slots
  void release_slots();       // frees the two slots while the stream is idle (the next acquire makes them again)
  // every stream of the process (the engine's VRAM governance: demote before unloading a model)
  static std::vector<WeightStream*> all();

  // ---- HostClient: the host images ----
  const char* host_name() const override { return name_.c_str(); }
  size_t host_bytes() const override;
  double host_victim_value() override;
  double host_grow_value() override;
  size_t host_want() override;
  size_t host_shrink(size_t bytes) override;
  size_t host_grow(size_t bytes) override;

 private:
  struct Unit {
    std::vector<Part> parts;
    size_t bytes = 0;
    bool resident = true;
    uint8_t* host = nullptr;  // pinned image (streamed and in RAM)
    bool spill_ok = false;    // the spill file holds its image
    int ver = 0;              // host_rw count (a spill written meanwhile is stale)
    bool laid = true;         // offsets / sizes known (file units: after their first reload)
    int reads = 0;            // file reads so far
    bool pc = false;          // file unit in the page-cache subset (read buffered from its second read on)
    double rload_s = 0;       // its last reload: the loader's synchronous time (conversions; queued reads are not in it)
    bool direct = false;      // the model file holds its image as computed (ReadRows)
    bool spilling = false;    // its image is being written to the spill file
  };
  void issue();
  void restart(int u);
  void rebuild();  // order_ / slots after a placement change
  bool spill_open();
  void spill_write(int u, const uint8_t* src);
  void spill_read(int u, uint8_t* dst);
  size_t spill_off(int u) const { return (size_t)u * spill_stride_; }
  bool in_flight(int u);  // a copy out of u's host image may still run (lock held)
  int next_use_dist(int u) const;
  void quiesce();  // no copy or IO job of the slots running
  int streamed_gap(int u) const;  // execution-order distance from u to the nearest other streamed unit

  std::string name_;
  std::vector<Unit> u_;
  std::vector<int> order_;  // streamed units in execution order
  std::vector<int> pos_;    // unit -> index in order_ (-1)
  size_t max_bytes_ = 0;
  DBuf slot_[2];
  hipStream_t cs_ = nullptr;
  hipEvent_t ready_[2] = {nullptr, nullptr}, freed_[2] = {nullptr, nullptr};
  int slot_unit_[2] = {-1, -1};
  size_t slot_size_ = 0;
  int edit_u_ = -1;
  int64_t next_ = 0;
  std::atomic<int64_t> cons_{0};
  bool dirty_ = false, started_ = false;
  // file units: the slot's fresh buffers and their reads
  Reload reload_;
  std::vector<DBuf> rtmp_[2];
  std::unique_ptr<UploadBatch> rb_[2];
  bool rload_[2] = {false, false};
  bool rdirect_[2] = {false, false};  // slot k is being filled straight from the model file (rb_[k])
  bool rthru_[2] = {false, false};    // slot k's unit is read from the model file into a new RAM image, then copied
  ReadRows read_rows_;
  bool keep_ram_ = false;
  bool direct_file(const Unit& x) const { return x.direct && read_rows_ && x.laid && x.ver == 0; }
  std::vector<size_t> offs(int u) const;
  void ensure_slots(size_t need);  // both slots at least `need` bytes (zeroed when made: padding is never written)
  void plan_pcache();  // pass start: the file units that fit in free RAM
  double rt_[2] = {0, 0};  // host time of the slot's reload call
  // converted file units -> the spill file: device -> pinned capture buffer on cap_s_, written on an IO thread
  void maybe_capture(int u, int k);
  hipStream_t cap_s_ = nullptr;
  uint8_t* capbuf_[2] = {nullptr, nullptr};
  hipEvent_t cap_ev_[2] = {nullptr, nullptr};
  bool cap_busy_[2] = {false, false};
  int cap_slot_[2] = {-1, -1};  // slot k's buffers are being copied into this capture buffer
  int caps_ = 0;                // captures not written yet (mu_)
  std::atomic<bool> grow_{false};  // a unit cached in the spill file meanwhile: slots resized at the next pass start
  bool cap_said_ = false;
  // KORAT_WS_STATS=1: one line per pass (where the units came from, what the main thread waited for)
  struct PassStats {
    int file = 0, spill = 0, host = 0, caps = 0;
    double file_host_s = 0, file_wait_s = 0, spill_wait_s = 0;
    int64_t t0 = 0, t1 = 0;
  } ps_;
  std::atomic<int> ps_writes_{0};
  std::atomic<int64_t> ps_read_ns_{0};
  void pass_stats();  // the last pass, at the start of the next one
  // spilled units: bounce buffers (one per slot) filled on IO threads
  uint8_t* bounce_[2] = {nullptr, nullptr};
  std::atomic<int> pending_[2];  // 1: an IO job still has to enqueue slot k's copy
  std::exception_ptr io_err_;
  SpillFile spill_;  // units at u * spill_stride_
  size_t spill_stride_ = 0;
  mutable std::mutex mu_;          // unit host pointers / flags, slot bookkeeping (short holds)
  std::condition_variable cv_;
  std::recursive_mutex op_;        // placement changes (main thread) vs. the host-memory governor's shrink / grow
  // value: passes per second (30 s average, fading while idle)
  mutable std::mutex rate_mu_;
  EventRate passes_;
  double pass_rate() const;
  bool registered_ = false;
};

}  // namespace korat::datapath
