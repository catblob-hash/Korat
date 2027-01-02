// Data path, MoE scheduling: the one expert cache of both MoE engines (the LLM engine's llm/moe.cpp and the
// DeepSeek-V4.1 engine's ds4/experts.cpp). Experts are keyed by (layer, expert) and live in up to three places:
//   VRAM slots  the compute layout, read in place by the model's kernels; a fixed number (the VRAM budget at load)
//   RAM slots   pinned host memory that grows and shrinks at run time with the system's free memory (hostmem.h):
//               the source's bytes where those are a coding, or the compute layout; coded, without loss (coder.h), and decoded by
//               the GPU on the way up, where VRAM and RAM hold few of the experts (codes_pay)
//   NVMe        the source, per layer: an mx4v2 store (DS4), a raw store in the compute layout, an x16 master
//               (bf16 rows, LLM; the model converts), or the model's checkpoint (compute layout or bf16 rows)
// One replacement policy for every tier: LRFU scores (sum of lam^age over the steps that used an expert). A miss
// takes a VRAM slot only when it outranks the expert it would replace, else it runs from a transient slot, so a
// working set larger than VRAM keeps a stable resident set instead of cycling (LRU over a loop hits nothing). RAM
// evicts copies of VRAM-resident experts first (shadow-first), except the next VRAM victims. Values per byte of the
// RAM tier are what the host-memory scheduler compares with its other clients.
//
// Per call the model asks for its experts (begin), computes the VRAM hits, then takes the misses batch by batch as
// they land in device memory (next_ready; or one at a time in id order with acquire), computes the experts left to
// the CPU (cpu(), only with CPU compute on), and closes the call (end). The cache owns the bytes' path: NVMe reads in
// parts over many threads (an NVMe needs ~32 MB in flight), part-wise H2D into staging during decode, batched GPU
// decode (mx4v2 / x16) and the model's conversion, write-back of the compute layout into RAM.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "core/common.h"
#include "runtime/datapath/codec/mx4v2/mx4v2_gpu.h"
#include "runtime/datapath/codec/x16.h"
#include "runtime/datapath/codec/x16_gpu.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/io.h"
#include "runtime/datapath/moe/coder.h"
#include "runtime/datapath/uploader.h"
#include "runtime/runtime.h"

namespace korat::datapath {

// the head of an mx4v2 store file, read with the trunk's file I/O (buffered or direct fd)
bool read_mx4v2_head(int fd, Mx4v2Head* out, std::string* err);

struct ExpertStats {
  int64_t calls = 0, uses = 0, expert_uses = 0;  // forward calls, (token, expert) pairs, distinct experts per call summed
  int64_t vram_hits = 0, ram_hits = 0, cpu_experts = 0, inflight_hits = 0, nvme_reads = 0;
  int64_t prefetch_reads = 0, prefetch_used = 0, admitted = 0, transient = 0;
  int64_t vram_evict = 0, vram_evict_lost = 0, ram_evict_shadow = 0, ram_evict_other = 0, ram_writeback = 0, ram_lost = 0;
  int64_t decoded = 0, streamed = 0;
  int64_t cpu_pairs = 0;
  double bytes_h2d = 0, bytes_nvme = 0, bytes_used = 0;
  double ms_wait_io = 0, ms_total = 0, route_wait_ms = 0, cpu_ms = 0;  // ms_total, route wait, cpu: measured by the model
  // KORAT_MOE_TIMELINE=1 (KORAT_DS4_TIMELINE), decode calls with NVMe reads: routing known -> first part read (head)
  // -> last part read -> GPU done with the layer's experts (tail); ideal = those bytes at the measured NVMe rate
  int64_t tl_calls = 0, tl_reads = 0;
  double tl_head = 0, tl_read = 0, tl_tail = 0, tl_ideal = 0, tl_bytes = 0, tl_issue = 0;
  std::string str() const;
  ExpertStats& operator+=(const ExpertStats& o);
};

// KORAT_MOE_WATCH=1 (debugging): wait for both streams with a deadline; on a hang or a GPU error print the layer,
// phase and row count, then exit (attributes faults and hangs to a phase; serializes the streams)
void moe_watch(hipStream_t a, hipStream_t b, int layer, int M, const char* what);
bool moe_watching();  // KORAT_MOE_WATCH set (test before evaluating st_main() for moe_watch)

class ExpertCache : public HostClient {
 public:
  enum class Kind { None, Raw, Mx4v2, X16, Bf16 };  // what an expert's source bytes are
  struct Opts {
    int layers = 0, first_layer = 0, experts = 0, topk = 0;
    std::vector<int> count;  // experts of each layer where some have fewer (the first ones of `experts`)
    size_t slot = 0;  // bytes of one expert in the compute layout (a VRAM slot)
    // stores: <store>/L<l>.mx4v2 or <store>/experts_L<l>.raw (DS4); per absolute layer x16 masters (LLM)
    std::string store;
    std::vector<std::string> x16_gu, x16_dn;
    // layers without a store: one expert from the model's checkpoint into host memory (called on IO threads), as
    // ckpt_kind says: Raw = the compute layout; Bf16 = gate_up [2I][H] (slot row order) then down [H][I] bf16 rows
    std::function<void(int layer, int e, uint8_t* dst)> ckpt;
    // ... where they need no change on the way: where they lie. They are then read as store files are, in parts over all IO threads. false: this one by `ckpt`
    struct Piece { FileSrc f; size_t off = 0, n = 0, dst = 0; const void* from = nullptr; };  // from: bytes that are in memory already (small ones, read ahead)
    std::function<bool(int layer, int e, std::vector<Piece>& v)> pieces;
    Kind ckpt_kind = Kind::Raw;
    // bf16 experts (X16 / Bf16 sources): I, H, gate_up row r -> slot row gu_rows[r], and the model's conversion of
    // bf16 rows (slot row order, device) into the compute layout (empty: the compute layout is those bf16 rows, as
    // `layout` says: the x16 decoder writes it so, and so does `ckpt`)
    int inter = 0, hidden = 0;
    std::shared_ptr<const std::vector<int>> gu_rows;
    std::function<void(const uint16_t* bf16, uint8_t* slot, hipStream_t)> convert;
    // a checkpoint's experts in another form than bf16 rows (ckpt_kind Bf16, `convert` set): their bytes, and the conversion of such a source by layer
    size_t src_size = 0;
    std::function<void(int layer, const uint8_t* src, uint8_t* slot, hipStream_t)> convert_src;
    kern::Layout layout = kern::Layout::Rows;
    size_t vram = 0;        // VRAM for the cache (slots, transient slots, staging)
    size_t vram_slots = 0;  // > 0: bytes of VRAM cache slots, whatever `vram` says
    size_t ram_cap = 0;  // > 0: RAM tier at most this many bytes (else what the host-memory scheduler grants)
    size_t ram_first = 0;  // > 0: ... at most this many at first (several caches of one model: each its part)
    double share = 1.0;    // of what KORAT_MOE_VRAM_MB and KORAT_MOE_RAM_MB say: this cache's part
    bool cpu = false;    // the CPU may compute RAM experts (RAM keeps the compute layout)
    std::string usage;   // routing counts [layer][expert] f64 (initial fill order; "" = lowest ids)
  };
  // the CPU side of the CPU-or-PCIe branch for RAM experts (CPU compute on)
  struct Cpu {
    std::function<double(int tokens)> time;  // seconds for one expert used by `tokens` tokens
    double fixed = 20e-6;                     // per call (dispatch, result upload)
    int stream_min = 0;                       // > 0: stream RAM experts with >= this many tokens, CPU the rest
  };

  explicit ExpertCache(const Opts& o);
  ~ExpertCache() override;
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;
  void set_cpu(const Cpu& c) { cpuc_ = c; }

  // ---- one call ----
  // `experts`: the call's distinct experts of `layer` (increasing ids), `tokens`: pairs using each (may be empty:
  // one each). Touches them, finds the VRAM hits, decides each miss's place (VRAM slot or transient, CPU) and starts
  // the reads of what no tier holds.
  void begin(int layer, const std::vector<int>& experts, const std::vector<int>& tokens, int T);
  // whether VRAM holds every one of them: their slots -> at, good until the next begin() (which a caller that launched with them still owes, for the books)
  bool resident(int layer, const std::vector<int>& experts, std::vector<const uint8_t*>& at) const;
  bool hit(int i) const { return cur_[i].where == 0; }
  const uint8_t* ptr(int i) const { return cur_[i].dst; }  // a hit's VRAM slot
  // experts left to the CPU: (index, host compute layout), valid until end()
  const std::vector<std::pair<int, const uint8_t*>>& cpu_list() const { return cpu_list_; }
  // the next batch of misses in device memory (blocks until at least one is); the kernels the model enqueues after
  // this call read them. false once every miss was delivered.
  bool next_ready(std::vector<std::pair<int, const uint8_t*>>& out);
  // expert i of the call in device memory (in id order; blocks on its read)
  const uint8_t* acquire(int i);
  // after the call's demand reads: read the best-ranked predicted experts of the next layer that no tier holds
  void issue_idle_prefetch();
  void end();  // every kernel of the call is enqueued and the CPU experts are done

  // ---- hints ----
  void prefetch(int layer, const int* experts, int n);  // start NVMe reads of these experts
  // candidates for the NVMe idle window after the next call's misses: experts of `layer`, best first
  void set_idle_prefetch(int layer, const int* ranked, int n, int max_reads);
  void prefetch_layer(int layer);  // the whole layer into RAM (when RAM holds two layers)
  // time base of the scores (a token position); without it every call of the first layer is one step
  void set_now(int64_t pos) {
    now_ = pos;
    explicit_now_ = true;
  }
  // more than VRAM + RAM can hold: misses read from NVMe (pre-gating pays off)
  bool may_miss() const;
  hipStream_t copy_stream() const { return cst_; }
  ExpertStats& stats() { return st_; }
  std::string desc() const;
  std::string waits() const;  // for a report: what the streams have not done yet
  // slots in VRAM and in RAM now, their bytes, all experts
  struct Holds {
    int vram = 0, ram = 0, all = 0;
    double vram_b = 0, ram_b = 0;
  };
  Holds holds() const;
  size_t vram_bytes() const;
  int crossover() const;  // tokens from which streaming one RAM expert beats the CPU
  void save_usage(const std::string& path) const;

  // ---- HostClient (the RAM tier) ----
  const char* host_name() const override { return "expert cache"; }
  size_t host_bytes() const override;
  double host_victim_value() override;
  double host_grow_value() override;
  size_t host_want() override;
  size_t host_shrink(size_t bytes) override;
  size_t host_grow(size_t bytes) override;

 private:
  struct LayerSrc;
  struct VSlot {
    int key = -1;
    int64_t call = -1;       // last call that used it
    int64_t batch = -1;      // last delivery batch that wrote or read it (in-call reuse)
    int64_t wb = -1;         // write-back serial reading it (D2H into RAM)
  };
  struct RSlot {
    int key = -1;
    std::atomic<int> state{0};  // 0 empty, 1 reading, 2 ready, 3 failed, 4 filling (write-back), 5 moving, 6 lost (did not fit coded), -1 absent
    int pin = 0;                // call experts waiting for it (not evictable)
    int64_t protect = 0;           // prefetched: not evictable while call_ < protect
    bool prefetched = false;
    bool shadow = false;        // its expert also sits in VRAM
    std::atomic<int> parts_left{0};
    std::atomic<bool> failed{false};
    int stage = -1;             // staging buffer its read streams into (decode demand reads)
    int64_t wb = -1;               // write-back serial filling it
    std::atomic<int64_t> t_first{0}, t_last{0};
    int64_t h2d = -1;              // delivery batch of the last H2D out of the slot (tev_)
    bool h2d_pending = false;
  };
  struct CallExpert {
    int e = 0, key = 0, n = 1;
    int where = 0;          // 0 VRAM hit, 1 delivered from RAM / NVMe, 3 CPU
    uint8_t* dst = nullptr; // device slot it is (or will be) in; CPU: host compute layout
    int vslot = -1;         // admitted: its VRAM slot
    int rs = -1;            // RAM slot (source or compute layout) or read buffer index (rb)
    bool rb = false;        // rs indexes the read buffers (compute-layout RAM: NVMe reads land there)
    bool fresh = false, started = false, delivered = false;
  };

  // sources
  void open_sources();
  size_t src_bytes(int layer, int e) const;  // bytes of the source blob (4 KiB multiple for store kinds)
  void start_read(int key, uint8_t* dst, std::atomic<int>* state, std::atomic<int>* parts_left, std::atomic<bool>* failed,
                  std::atomic<int64_t>* t_first, std::atomic<int64_t>* t_last, int stage);
  // RAM / read buffers
  int ram_get(int key, bool prefetch, int stage, bool demand);  // -> RAM slot with its read started (-1: none free)
  int rb_get(int key, bool demand, int stage);                  // compute layout: read buffer for an NVMe read
  int ram_victim(bool demand, double kmin);                     // RAM slot to reuse (-1: none)
  void ram_index(int s, bool in);                               // (un)list slot s as an eviction candidate
  void ram_drop(int s);                                         // evict slot s (lock held)
  uint8_t* rptr(int s) const;
  bool may_grow() const;  // the RAM tier, by one chunk
  bool keeps();           // what is read from the disk stays in the page cache
  bool keeps_ = false;
  int64_t keeps_until_ = 0;
  uint8_t* rbptr(int b) const { return rb_mem_ + (size_t)b * sbytes_; }
  bool ram_ready(int s) { return settled(s) && rs_[s].state.load() == 2; }
  // VRAM
  int vram_admit(int key, double k);  // -> VRAM slot for key, -1: not admitted
  void vram_wait_free(int v);         // copy stream: after the slot's last readers and write-back
  uint8_t* slot(int v) const { return vram_.as<uint8_t>() + (size_t)v * o_.slot; }
  uint8_t* tslot(int t) const { return slot(nv_ + t); }  // transient slots follow the cache slots
  bool direct(int layer) const;  // the source bytes are the compute layout's bytes (a plain copy)
  bool settled(int s);           // RAM slot s holds its bytes and nothing is writing them (lock held)
  void forget(CallExpert& c, int i);  // its RAM copy was none: it is read from its source (lock held)
  bool codes_pay() const;
  void learn();                  // the coder's tables, out of a few experts of every layer
  uint8_t* stage_ptr(int s) const { return stage_.as<uint8_t>() + (size_t)s * stage_bytes_; }
  // delivery
  void consume();  // the main stream's work so far is the last reader of the previous batch
  void deliver(const std::vector<int>& idx);
  void transform(const std::vector<int>& items, const std::vector<const uint8_t*>& src_dev);
  void fill();
  // scores
  // score without the uses of the current step: admission compares these (an expert of this layer has its use of
  // this step already, the experts of later layers not yet; with it, every layer of a prefill pass would evict the
  // next layers' experts)
  double kprior(int key) const;
  double touch(int key, double add = 1.0);
  double value_of(double k) const;  // value per byte of a RAM entry with score k

  Opts o_;
  Cpu cpuc_;
  int nl_ = 0, E_ = 0, L0_ = 0;
  std::vector<std::unique_ptr<LayerSrc>> src_;  // by absolute layer
  bool ram_compute_ = false;  // RAM holds the compute layout (write-back), else the source bytes
  std::unique_ptr<ExpertCoder> coder_;  // ... coded; null: plain (the CPU reads it)
  bool learning_ = false;
  size_t sbytes_ = 0;         // largest source blob (aligned)
  size_t rbytes_ = 0;         // bytes of a RAM slot
  // VRAM
  DBuf vram_;
  int nv_ = 0;
  std::vector<VSlot> vs_;
  std::vector<int> vfree_;
  std::unordered_map<int, int> vwhere_;
  std::set<std::pair<double, int>> vset_;  // (score, slot) of resident experts: eviction order
  // transient slots (misses that are not admitted), a ring after the cache slots in vram_
  int nt_ = 0, tnext_ = 0;
  std::vector<int64_t> t_batch_, t_wb_;
  // source staging (device) + bf16 decode temps (X16 / Bf16 sources with a conversion)
  DBuf stage_, tmp_, djobs_, ddesc_;
  size_t stage_bytes_ = 0, tmp_bytes_ = 0;
  int nstage_ = 0, snext_ = 0;
  std::vector<hipEvent_t> stage_ev_;
  Mx4v2Models mx_models_;
  DBuf luts_;  // x16 decode tables
  Mx4v2Job* hjobs_ = nullptr;
  x16::Blk* hdesc_ = nullptr;
  size_t desc_cap_ = 0;
  static constexpr int kJobRing = 8;
  hipEvent_t job_ev_[kJobRing] = {};
  int job_next_ = 0;
  // RAM tier: chunks of slots, grown and shrunk by the host-memory scheduler
  mutable std::mutex rmu_;
  std::condition_variable rcv_;
  std::unique_ptr<RSlot[]> rs_;
  int rmax_ = 0, cslots_ = 0;              // slots addressable, slots per chunk
  std::vector<uint8_t*> chunk_;            // chunk memory (nullptr: not allocated)
  int floor_chunks_ = 0;                   // chunks never given back (source layout: the read targets)
  std::vector<int> rfree_;
  std::unordered_map<int, int> rwhere_;
  std::set<std::pair<double, int>> rset_, rshadow_;  // eviction candidates: (score, slot)
  size_t ram_bytes_ = 0;
  // read buffers (compute-layout RAM: NVMe reads land here first)
  uint8_t* rb_mem_ = nullptr;
  int nrb_ = 0;
  std::unique_ptr<RSlot[]> rbs_;
  std::unordered_map<int, int> rbwhere_;
  int64_t rb_tick_ = 0;
  std::vector<int64_t> rb_last_;
  // streams and events
  hipStream_t cst_ = nullptr, wst_ = nullptr;  // copy stream, write-back stream
  hipEvent_t call_ev_ = nullptr;
  static constexpr int kRing = 256;
  hipEvent_t bev_[kRing] = {}, wev_[kRing] = {}, tev_[kRing] = {};  // batch consumed (main), write-back done, transform done
  hipEvent_t rev_[kRing] = {};                                      // what a write-back takes down is read (coded: before it is down)
  int64_t batch_ = 0, call_batch0_ = 0, wb_ = 0;
  bool cst_waited_ = false;
  hipEvent_t h2d_ev(const RSlot& r) const { return tev_[r.h2d % kRing]; }  // a later batch's event covers it too
  std::vector<int> last_batch_;  // indices into cur_ of the previous batch (consume() records their event)
  std::unique_ptr<IoPool> io_;
  size_t part_ = 0;
  // policy
  bool lrfu_ = true, shadow_on_ = true;
  double lam_ = 0.97, loglam_ = 0;
  int64_t now_ = 0;
  bool explicit_now_ = false;
  std::vector<double> K_;  // per key: log(score) - stamp * log(lam) (time-invariant between uses)
  std::vector<int64_t> last_; // per key: step of its last use
  std::vector<double> usage_;
  double vthr_ = -1e300;   // score of the 8th VRAM victim (shadow-first keeps their RAM copies)
  double ups_ = 0;         // score steps per second (EWMA), for values in time
  int64_t ups_t_ = 0;
  int64_t ups_now_ = 0;
  int64_t last_call_ns_ = 0;
  bool want_more_ = false;  // a RAM victim was taken while the tier could grow
  std::vector<std::pair<int, int>> demote_;  // (VRAM slot, RAM slot): VRAM victims copied down before reuse
  int idle_layer_ = -1, idle_max_ = 0;
  std::vector<int> idle_cand_;
  // the current call
  int64_t call_ = 0;
  int layer_ = 0, T_ = 0;
  std::vector<CallExpert> cur_;
  std::vector<int> todo_, unstarted_;
  std::vector<std::pair<int, const uint8_t*>> cpu_list_;
  int acq_next_ = 0;
  bool waiting_ = false;
  Timer tw_;
  bool timeline_ = false;
  hipEvent_t tl_ev_ = nullptr;
  int64_t t0_ = 0, t_issued_ = 0, tf_ = 0, tlast_ = 0;
  int nfresh_ = 0;
  double fbytes_ = 0;
  ExpertStats st_;
};

}  // namespace korat::datapath
