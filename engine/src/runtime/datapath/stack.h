// Data path: a model's stack of units (DiT blocks, text-encoder layers, LLM dense layers, Vidu block linears) placed
// and loaded by one policy. The model describes its units (UnitSource: sizes, where the weights go, how to load and
// re-read them); the stack decides which units stay in VRAM, loads every unit straight into its place (VRAM, a pinned
// RAM image, or nothing but its metadata when it is read from the model file on use) and hands them to a
// WeightStream, which moves them between VRAM, RAM, the spill file and the model file at run time.
#pragma once
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "runtime/datapath/stream.h"

namespace korat::datapath {

class UnitSource {
 public:
  virtual ~UnitSource() = default;
  virtual int units() const = 0;
  // unit u's weights: where they live while resident (own) and where the kernels find them (ext); offsets / sizes
  // are the stack's. Asked after the unit's load / load_meta.
  virtual std::vector<WeightStream::Part> parts(int u) = 0;
  // a pass's copies hide behind its computing, as far as one can say before it ran (WeightStream::expect)
  virtual bool busy() const { return false; }
  // bytes the drive holds of one byte of weights: 1 for a model file that is not compressed
  virtual double stored() const { return 1; }
  // the bytes of unit u's weights, known from the model file before loading; 0: only a load tells
  virtual size_t image_bytes(int u) const { return (void)u, 0; }
  // loads unit u (with its small tensors), its weights into VRAM; inside the caller's UploadBatch
  virtual void load(int u) = 0;
  // Without a re-read source (can_reload false) a unit the RAM cannot hold goes to the spill file instead.
  virtual bool can_reload() const { return true; }
  // load(u) and load_meta(u) only queue reads of the weights, and nothing looks at them before the unit's turn in a pass
  virtual bool early(int u) { return direct(u); }
  // a unit read from the model file on use: only what stays resident (metadata, small tensors); its parts' bytes, or
  // empty when its first re-read lays it out
  virtual std::vector<size_t> load_meta(int u) {
    FAIL("unit %d: no load_meta", u);
  }
  // the re-read source: unit u's weights into fresh VRAM buffers, in part order (main thread)
  virtual void reload(int u, std::vector<DBuf>& out) {
    (void)out;
    FAIL("unit %d: no reload source", u);
  }
  // the model file holds unit u's image as computed: rows straight into dst in VRAM, part k at off[k]
  virtual bool direct(int u) { (void)u; return false; }
  virtual void read_rows(int u, uint8_t* dst, const std::vector<size_t>& off) { (void)u, (void)dst, (void)off; }
};

class UnitStack {
 public:
  explicit UnitStack(std::string name) : ws_(std::move(name)) {}
  UnitStack(const UnitStack&) = delete;
  UnitStack& operator=(const UnitStack&) = delete;

  // ---- placement: which units are streamed ----
  struct Fit {
    size_t free = 0;      // VRAM free for the load
    size_t reserve = 0;   // the model's working memory next to its weights
    size_t margin = 0;    // kept free on top once anything is streamed
    int force = -1;       // tests / debug: stream this many units
    bool exact = false;   // `reserve` is what the work really takes, not a round number with room to spare: nothing over the budget stays resident
    bool least = false;   // of one stack: the units of the sizes that send the fewest bytes a pass over the bus (worth.h spread_units), not the fewest units
    const char* what = "";
  };
  // The fewest units, spread evenly over the stack (each copy overlaps the resident units before it), such that the
  // resident ones, two slots of the largest streamed one and reserve + margin fit. One or two units over the budget
  // stay resident (their two slots would take as much). Every unit streamed when even that does not fit. Unit bytes
  // may be estimates (from the file's tensor headers): placement never changes results.
  static std::vector<int> plan(const std::vector<size_t>& unit_bytes, const Fit& f);
  // Several stacks under one budget (one model's kinds of units): the stacks used fewest times per job are streamed
  // first, whole, before the next is touched (of stacks used equally often the larger one first: its streamed units
  // lie further apart); each stack's units spread as plan().
  static std::vector<std::vector<int>> plan_group(const std::vector<std::vector<size_t>>& unit_bytes,
                                                  const std::vector<double>& uses, const Fit& f);

  // ---- loading ----
  // keep_ram: units used on every pass (DiT blocks, LLM layers) keep RAM images while RAM allows; without it (an
  // encoder run once a job) streamed units start in the model file and the page cache is their RAM tier
  void begin(std::shared_ptr<UnitSource> src, const std::vector<int>& streamed, bool keep_ram);
  // the next unit (in order), inside the caller's UploadBatch if any. Units whose weights the model file has as computed are not
  // waited for: resident ones are read in the order in which they run, behind everything else, and a pass waits for each as it comes to it (WeightStream::here);
  // of streamed ones only the metadata is loaded, the first pass reads them into their slots, in the same order, and from there into RAM. Others go into VRAM, and the
  // streamed ones of them out again (RAM, or the spill file) while the next is read; an encoder's, or those RAM has no room for, are read again on use
  void load(int u);
  // after the caller waited for its batch: the re-read source attached, slots made, the first copies issued
  void finish();
  void clear();

  bool streamed(int u) const { return u < (int)plan_.size() && plan_[u] >= 0; }  // as planned at load
  WeightStream& ws() { return ws_; }
  const WeightStream& ws() const { return ws_; }
  int n_streamed() const { return ws_.n_streamed(); }
  size_t slot_bytes() const { return ws_.slot_bytes(); }
  const uint8_t* acquire(int u) { return ws_.acquire(u); }
  void here(int u) { ws_.here(u); }  // for who looks at a resident unit's weights outside a pass
  void release(int u) { ws_.release(u); }
  // a device copy of streamed unit u's part k to change in place (LoRA merges); edit_end() writes it back
  uint8_t* edit(int u, int k) {
    uint8_t* p = ws_.edit(u);  // first: a unit read from the model file is laid out by it
    return p + ws_.part_off(u, k);
  }
  void edit_end() { ws_.edit_end(); }

 private:
  WeightStream ws_;
  std::shared_ptr<UnitSource> src_;
  std::vector<int> plan_;  // per unit: index among the streamed ones, -1 resident
  bool keep_ram_ = false;
  int next_ = 0;
  std::deque<std::pair<int, std::unique_ptr<UploadBatch>>> moving_;  // streamed units in VRAM, being read or about to be coded: two at most, in the slots' room
  void move_out();
};

}  // namespace korat::datapath
