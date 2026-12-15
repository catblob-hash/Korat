// Data path: a model's stack of units (DiT blocks, text-encoder layers, LLM dense layers, Vidu block linears) placed
// and loaded by one policy. The model describes its units (UnitSource: sizes, where the weights go, how to load and
// re-read them); the stack decides which units stay in VRAM, loads every unit straight into its place (VRAM, a pinned
// RAM image, or nothing but its metadata when it is read from the model file on use) and hands them to a
// WeightStream, which moves them between VRAM, RAM, the spill file and the model file at run time.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/stream.h"

namespace korat::datapath {

class UnitSource {
 public:
  virtual ~UnitSource() = default;
  virtual int units() const = 0;
  // unit u's weights: where they live while resident (own) and where the kernels find them (ext); offsets / sizes
  // are the stack's. Asked after the unit's load / load_meta.
  virtual std::vector<WeightStream::Part> parts(int u) = 0;
  // the RAM image layout of the units `us`, known from the model file before loading: each part's offset (the
  // largest of that part over `us`) and the image bytes; empty when only a load tells (the units then go through VRAM)
  virtual std::vector<size_t> layout(const std::vector<int>& us, size_t& bytes) {
    (void)us;
    bytes = 0;
    return {};
  }
  // loads unit u (with its small tensors): its weights into VRAM (host null) or into a RAM image (part k at off[k]);
  // inside the caller's UploadBatch
  virtual void load(int u, uint8_t* host, const std::vector<size_t>& off) = 0;
  // Without a re-read source (can_reload false) a unit the RAM cannot hold goes to the spill file instead.
  virtual bool can_reload() const { return true; }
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
  // the model file holds unit u's image as computed: rows straight into dst (VRAM or RAM), part k at off[k]
  virtual bool direct(int u) { (void)u; return false; }
  virtual void read_rows(int u, uint8_t* dst, bool device, const std::vector<size_t>& off) {
    (void)u, (void)dst, (void)device, (void)off;
  }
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
    const char* what = "";
  };
  // The fewest units, spread evenly over the stack (each copy overlaps the resident units before it), such that the
  // resident ones, two slots of the largest streamed one and reserve + margin fit. One or two units over the budget
  // stay resident (their two slots would take as much). Every unit streamed when even that does not fit. Unit bytes
  // may be estimates (from the file's tensor headers): placement never changes results.
  static std::vector<int> plan(const std::vector<size_t>& unit_bytes, const Fit& f);
  // Several stacks under one budget (one model's kinds of units): the stacks used fewest times per job are streamed
  // first, whole, before the next is touched; each stack's units spread as plan().
  static std::vector<std::vector<int>> plan_group(const std::vector<std::vector<size_t>>& unit_bytes,
                                                  const std::vector<double>& uses, const Fit& f);

  // ---- loading ----
  // keep_ram: units used on every pass (DiT blocks, LLM layers) keep RAM images while RAM allows; without it (an
  // encoder run once a job) streamed units start in the model file and the page cache is their RAM tier
  void begin(std::shared_ptr<UnitSource> src, const std::vector<int>& streamed, bool keep_ram);
  // the next unit (in order), inside the caller's UploadBatch if any: resident into VRAM; streamed into its RAM image
  // when the host has room above the high watermark, else only its metadata (read from the model file on use); units
  // used every pass without a known image layout, or without a re-read source, are loaded into VRAM and then moved
  // out (a RAM image, or the spill file)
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
  std::vector<size_t> off_;
  size_t bytes_ = 0;
  bool keep_ram_ = false;
  int next_ = 0;
  std::unique_ptr<PinnedPrealloc> pin_;
};

}  // namespace korat::datapath
