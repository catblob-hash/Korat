// Data path: weights that take turns in VRAM, a unit at a time (DiT blocks, LLM dense layers, text-encoder layers,
// Vidu units). A unit is a set of byte ranges ("parts") at fixed offsets of one image; each unit is
//   resident  its parts own VRAM (the model's DBufs), nothing moves;
//   streamed  its image lies coded in pinned RAM (codec/coded.h) and goes to the card and is decoded there, into one of two VRAM
//             slots, ahead of use (the next streamed unit in execution order is always on its way while one is computed);
//   spilled   its coded image lies in this stream's spill file on NVMe (RAM went to something worth more): read into a
//             pinned bounce buffer ahead of use, then like a streamed unit;
//   file      (streams with a reload source) read from the model file ahead of use: direct units (the file holds their
//             image as computed) in the order in which they run, all through the pass and into the next one, as far as a ring of
//             page-locked buffers has room (Uploader::ahead), and from there into a slot as soon as that is free; the rest by the
//             model's own loader into fresh VRAM buffers, two units in flight. The model file is their NVMe tier: no spill copy is written. In streams that keep RAM
//             images (DiT blocks) a unit just read is coded on the card and kept in RAM while that is above the high
//             watermark: streamed from then on. For the others RAM is the OS page cache: re-read units that fit in free
//             RAM (a stable prefix of the pass, so a pass over a file larger than RAM does not thrash) are read buffered
//             and come from RAM next time; the OS drops them when it needs the memory, nothing is pinned. A unit whose
//             reload costs clearly more than reading its image back from NVMe (a conversion at load: bf16 read and
//             quantised to int8 on every pass) has that image, coded, written to the spill file after its second read,
//             in the background, and is spilled from then on.
// So weights are coded where they lie outside VRAM and never in it, and the GPU alone codes and decodes them. How many of the
// streamed units lie coded in RAM and how many as they are is one function's to say (worth.h place_in_ram), of what is measured: the link, RAM, the drive, the
// computing of a pass and how much longer it takes over coded weights, for which passes are timed. What has been decoded into RAM is not coded again. A streamed unit stays in RAM while a slot has it too, but
// where RAM cannot hold them all and it pays every other one turns: in RAM or in VRAM, not in both (Turn).
// The bytes are the same in every place, so results do not depend on it. Streamed images are a client of the
// host-memory scheduler (hostmem.h): when the system needs RAM they are spilled, cheapest first (a model that is not
// running is worth little; units the model file holds as they are are just dropped); when RAM frees up they come
// back. VRAM: demote() moves resident units to
// RAM, or back to the model file when RAM is short (another model needs the VRAM: no unload), promote() moves them back
// while VRAM allows. A resident unit has no copy in RAM.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "core/common.h"
#include "runtime/datapath/codec/coded.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/spill.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/pinned.h"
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

  // units in execution order: parts and image bytes of one that is resident (demote_unit moves it out)
  void add(std::vector<Part> parts, size_t bytes);
  // the reload source: fills out[k] with a fresh VRAM buffer of unit u's part k (in the calling thread's UploadBatch,
  // waited for before use); main thread only
  using Reload = std::function<void(int u, std::vector<DBuf>& out)>;
  // a direct unit's image read straight from the model file into dst in VRAM (laid out as the unit: part k at
  // off[k]). Asynchronous inside the calling thread's UploadBatch, else synchronous.
  using ReadRows = std::function<void(int u, uint8_t* dst, const std::vector<size_t>& off)>;
  // keep_ram: units used every pass of a job (DiT blocks) keep a pinned RAM image when demoted while RAM allows;
  // without it (an encoder run once a job) the page cache is their RAM tier
  void set_reload(Reload f, ReadRows rows = nullptr, bool keep_ram = false) {
    reload_ = std::move(f);
    read_rows_ = std::move(rows);
    keep_ram_ = keep_ram;
  }
  void set_direct(int u) { u_[u].direct = true; }  // the model file holds unit u's image as computed
  // Before the units are added: bytes of each streamed unit (0: not known). busy: a pass's copies hide behind its
  // computing, as far as one can say before it ran (a DiT, not a language model's step)
  // stored: bytes the drive holds of one of theirs (1: a file that is not compressed)
  void expect(const std::vector<size_t>& sizes, bool busy, double stored);
  // resident unit u is still being read, by `b`: the pass that comes to it waits for that (here). So a model computes from its first unit on while the rest is read
  void coming(int u, std::shared_ptr<UploadBatch> b);
  void here(int u);
  // a unit read from the model file on use; part offsets / sizes as given (bytes > 0) or from its first reload
  void add_file(std::vector<Part> parts, size_t bytes = 0);
  int n_file() const;  // streamed units with no RAM / spill image
  int turning() const { return turn_.on ? ((int)order_.size() + 1) / 2 : 0; }  // units that are in RAM or in VRAM, not in both
  void start();  // after the last add: slots for the streamed units, the first copies
  void clear();  // frees host images, slots, the spill file (resident parts stay the model's)
  int units() const { return (int)u_.size(); }
  int n_streamed() const { return (int)order_.size(); }
  bool streamed(int u) const { return u < (int)u_.size() && !u_[u].resident; }
  size_t slot_bytes() const { return slot_[0].size() + slot_[1].size(); }
  size_t coded_bytes(int u) const;  // of a streamed unit's image in RAM or the spill file; not known yet: its image's
  size_t image_bytes(int u) const { return u_[u].bytes; }

  // unit u's weights usable by the work enqueued on the main stream from now on; streamed: the slot base (its parts'
  // ext point into it), resident: nullptr
  const uint8_t* acquire(int u);
  // the main stream's work enqueued so far is the last to read unit u's slot
  void release(int u);
  // a device copy of streamed unit u's image to change in place (LoRA merges; in slot 0); edit_end() (or the next
  // edit of another unit) codes it anew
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
  // passes a second over the units, wherever they lie, the last ten minutes counting most: what a byte of VRAM is worth to this stack beside another's (every byte
  // that is not there crosses the same bus once a pass). Loaded and not run yet: about to be, more than any rate
  double use_rate() const;
  // VRAM demote() can hand back: the resident parts, less the two slots a first streamed unit needs
  size_t lendable() const;
  // the weights of resident unit u were changed in place (a LoRA merge): what the model file and the spill file hold is stale
  void touch(int u);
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
    uint8_t* host = nullptr;  // its pinned image (streamed and in RAM)
    std::shared_ptr<const Coded> code;  // of the image in RAM or in the spill file
    bool spill_ok = false;    // the spill file holds its coded image
    int ver = 0;              // changes in place (what was coded meanwhile is stale)
    size_t held() const { return host ? align_up(code->bytes(), 4096) : 0; }
    bool laid = true;         // offsets / sizes known (file units: after their first reload)
    int reads = 0;            // file reads so far
    bool pc = false;          // file unit in the page-cache subset (read buffered from its second read on)
    double rload_s = 0;       // its last reload: the loader's synchronous time (conversions; queued reads are not in it)
    bool direct = false;      // the model file holds its image as computed (ReadRows)
    bool taking = false;      // its image is being coded, for RAM or the spill file
    std::vector<uint8_t*> bits;  // it turns (Turn) and lies in RAM: its pieces
  };
  void issue();
  void lay(int u, const std::vector<DBuf>& out);
  struct Image {
    std::shared_ptr<const Coded> code;
    uint8_t* host = nullptr;
  };
  Image image(int u, const std::vector<Span>& src);
  void restart(int u);
  void rebuild();  // order_ / slots after a placement change
  bool spill_open();
  void spill_write(int u, const uint8_t* src, size_t bytes);
  void spill_read(int u, uint8_t* dst);
  std::vector<Span> own_spans(const Unit& x) const;  // the parts where they lie while the unit is resident
  size_t spill_off(int u) const { return (size_t)u * spill_stride_; }
  bool in_flight(int u);  // a copy out of u's host image may still run (lock held)
  int next_use_dist(int u) const;
  void quiesce();  // no copy or IO job of the slots running
  bool no_io_jobs();  // none that would use the coded link
  int streamed_gap(int u) const;  // execution-order distance from u to the nearest other streamed unit

  std::string name_;
  std::vector<Unit> u_;
  std::vector<int> order_;  // streamed units in execution order
  std::vector<int> pos_;    // unit -> index in order_ (-1)
  size_t max_bytes_ = 0;
  DBuf slot_[2];
  CodedMark ready_[2];
  hipEvent_t freed_[2] = {nullptr, nullptr};
  std::map<size_t, std::vector<int8_t>> ways_;  // how the parts are coded best (CodedLink::code), by their number: units of a stack are alike
  std::vector<int8_t>& ways(size_t parts);
  std::atomic<double> ratio_{1.0};  // coded bytes of a byte, by the last image coded
  int slot_unit_[2] = {-1, -1};
  size_t slot_size_ = 0;
  int edit_u_ = -1;
  int64_t next_ = 0;
  std::atomic<int64_t> cons_{0};
  bool dirty_ = false, started_ = false;
  HoldWatch watch_;  // does the coded link hold the main stream up?
  int watch_rest_ = 0, watch_gap_ = 1;  // passes until it is asked again: twice as many each time no better streams were found (looking costs 7 ms)
  // file units: the slot's fresh buffers and their reads
  Reload reload_;
  std::vector<DBuf> rtmp_[2];
  std::unique_ptr<UploadBatch> rb_[2];
  bool rload_[2] = {false, false};
  bool rdirect_[2] = {false, false};  // slot k is being filled straight from the model file (rb_[k])
  ReadRows read_rows_;
  bool keep_ram_ = false;
  bool may_pin(size_t bytes) const;  // one more RAM image
  std::atomic<size_t> grant_{0};     // RAM the governor gave for units of the model file: taken as passes read them
  bool direct_file(const Unit& x) const { return x.direct && read_rows_ && x.laid && x.ver == 0; }
  std::vector<size_t> offs(int u) const;
  void ensure_slots(size_t need);  // both slots at least `need` bytes (zeroed when made: padding is never written)
  void plan_pcache();  // pass start: the file units that fit in free RAM
  double rt_[2] = {0, 0};  // host time of the slot's reload call
  // units read from the model file -> coded, into RAM or the spill file, on a thread; until its sources are read (src_busy_) slot k stays
  // or units coded in RAM that are to lie there as they are
  void maybe_take(int u, int k);
  // where the streamed units are to lie: away_ of them with the drive, evenly among the others (what is read ahead is a part of a unit: two of them in a row would find the ring empty), share_ of the
  // others coded, spread too
  double share_ = 1;
  int away_ = 0;
  int expect_n_ = 0, came_ = 0;
  bool coded_turn(int u) const;
  bool stays_away(int j) const;  // the j-th streamed one
  int plain_most_ = -1, coded_most_ = -1;  // how many are to lie in RAM as they are, and coded (-1: nothing was weighed yet)
  bool takes_coded(int u, bool read) const;  // (lock held) the form in which u, just read, is taken into RAM now; else: u lies there coded, does it stay so?
  // Reads ahead of the slots: the units the drive brings next, each for the slot it will have
  struct Ahead {
    int64_t at;  // next_ when its turn comes
    int unit;
    std::unique_ptr<UploadBatch> b;
  };
  std::deque<Ahead> ahead_;  // (the main thread's)
  int ring_ = 0;             // buffers of the ring it asked for
  void ask_ring(int buffers);
  size_t ring_held() const;
  std::unique_ptr<UploadBatch> read_unit(int u, int64_t at);  // its reads queued, for the slot it will have then
  void read_ahead();
  void settle(bool again);   // units that are to lie elsewhere now give their RAM to those that are to have it; again: also those that are to be coded, and are read once more for it
  double stored_ = 1;
  size_t room(size_t have) const;  // RAM for streamed units, `have` bytes of which they hold
  // Units that turn (worth.h InRam::turning): every other streamed one, as it is. While a slot has it it lies nowhere else, and when the slot's next unit comes it goes down, each piece where one has come free: RAM for one unit
  // less, and the way down in every pass. Only units the model file holds as they are computed: whatever comes between two passes just drops what only a slot has
  struct Turn {
    std::atomic<bool> on{false};
    size_t piece = 0, tail = 0;     // an image: `per` pieces, and a few KB behind them that stay in RAM
    int per = 0, most = 0, have = 0;  // units there may be memory for, and is
    std::vector<uint8_t*> blocks;   // what was allocated
    std::vector<uint8_t*> loose;    // pieces nothing needs any more, once the copies queued so far have run
    uint8_t* tails = nullptr;
    size_t held = 0;                // bytes of RAM in all
    int only[2] = {-1, -1};         // the unit that only this slot has
    CodedMark gone[2];              // it is down
  } turn_;
  std::atomic<int> turn_to_{-1};    // the next pass begins with it (1), or ends it (0)
  std::vector<double> times_;       // seconds of the last passes, as timed
  double turn_was_ = 0;             // ... of one before units turned: the function proposes it, the clock decides
  bool turn_no_ = false;            // it was no shorter: not again in this placement
  bool can_turn() const;            // (lock held)
  bool turns(int u) const { return turn_.on && (size_t)u < pos_.size() && pos_[u] >= 0 && pos_[u] % 2 == 0; }
  void turn_begin();
  size_t turn_end(bool wait);       // -> bytes of RAM given back; wait: on the main thread. Else nothing where a copy is under way
  bool turn_slot(int u, int k, bool more, bool& went);  // (lock held) slot k's unit goes down, u comes up (-> true) if it lies in pieces
  // passes timed on the GPU: from one to the next, and how long the main stream waited for units
  std::vector<hipEvent_t> look_;  // two a streamed unit, behind a pass's first and last
  int look_state_ = 0, look_n_ = 0;  // 0: nothing, 1: a pass is being timed, 2: its times are to come; units timed
  int64_t looks_ = 0;
  std::vector<double> computes_;  // seconds a pass computed, the last ones
  std::vector<double> slips_;     // ... and a unit from the drive held it up beyond what was reckoned (worth.h Machine::slip); of the plan there is
  double slip_ = 0;
  // Another plan than the one there is: only once that one was timed, and it stays only if its own passes are shorter. The function proposes, the clock decides (as with units that turn)
  struct Lies {
    int plain = -1, coded = -1, away = 0, ring = 0;
    double share = 1;
  } before_;
  double before_s_ = 0;      // a pass of `before_`; 0: nothing is on trial
  double settled_ = -1;      // bytes of room for which the last trial was decided: no other one until that changes by a unit
  void lies(const Lies& to, bool again);
  bool timed_ = false;            // the decoder, once more on this stream's weights
  std::vector<std::shared_ptr<UploadBatch>> coming_;  // by unit
  int coming_n_ = 0;
  void look_pass();
  void look_wait(int u, bool over);
  void weigh();
  hipEvent_t src_ev_[2] = {nullptr, nullptr};
  bool src_busy_[2] = {false, false};
  int takes_ = 0;               // not finished yet (mu_)
  PinnedBuf take_buf_;          // on its way to the spill file
  std::atomic<bool> grow_{false};  // a unit cached in the spill file meanwhile: slots resized at the next pass start
  bool take_said_ = false;
  // KORAT_WS_STATS=1: one line per pass (where the units came from, what the main thread waited for)
  struct PassStats {
    int file = 0, spill = 0, host = 0, takes = 0;
    double file_host_s = 0, file_wait_s = 0, spill_wait_s = 0;
    double early = 0;  // of the units from the model file: how much had been read when their slots came free, summed
    int64_t t0 = 0, t1 = 0;
  } ps_;
  std::atomic<int> ps_writes_{0};
  std::atomic<int64_t> ps_read_ns_{0};
  void pass_stats();  // the last pass, at the start of the next one
  // spilled units: bounce buffers (one per slot) filled on IO threads
  uint8_t* bounce_[2] = {nullptr, nullptr};
  std::atomic<int> pending_[2];  // 1: an IO job still has to enqueue slot k's copy
  std::exception_ptr io_err_;
  SpillFile spill_;  // units' coded images at u * spill_stride_
  size_t spill_stride_ = 0;
  mutable std::mutex mu_;          // unit host pointers / flags, slot bookkeeping (short holds)
  std::condition_variable cv_;
  std::recursive_mutex op_;        // placement changes (main thread) vs. the host-memory governor's shrink / grow
  // value: passes per second (30 s average, fading while idle)
  mutable std::mutex rate_mu_;
  EventRate passes_;
  EventRate reads_{600};  // passes over the units, streamed or not (use_rate)
  double pass_rate() const;
  bool registered_ = false;
};

}  // namespace korat::datapath
