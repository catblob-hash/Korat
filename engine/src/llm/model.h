// LLM engine model: Qwen3.5-family text models (dense / MoE / Qwen4) with batched decode over many sequences and
// chunked prefill in the same forward pass.
//
// Runtime state lives in VRAM per sequence slot: K / V cache rows of the attention layers (capacity max_ctx), the
// Gated DeltaNet conv / recurrent states (fp32). Weights of the dense part live in VRAM in the precision the user
// chose; MoE experts are handled by ExpertStore (VRAM cache / pinned RAM / NVMe, CPU or GPU compute).
#pragma once
#include "runtime/datapath/slots.h"
#include "runtime/datapath/stack.h"
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "arch/llm_kernels.h"
#include "llm/config.h"
#include "llm/ngram.h"
#include "llm/weights.h"
#include "models/layers.h"

namespace korat::llm {

class Moe;
class NgramTable;
class CpuPool;

struct LoadOpts {
  StagePrec dense;   // attention / DeltaNet / dense FFN / shared expert / hyper-connection projections
  StagePrec experts; // routed experts
  StagePrec head;    // lm_head
  int max_seqs = 4;          // sequences in flight (recurrent-state slots)
  int max_ctx = 8192;        // longest sequence
  int64_t kv_tokens = 0;        // paged K / V pool in tokens (0 = the VRAM left after weights and state, minus reserve;
                             // given: reserved before the dense weights, which may then stream)
  size_t expert_vram = 0;    // bytes of VRAM for the expert cache (0 = what is left after the rest, minus reserve)
  size_t expert_ram = 0;     // bytes of pinned RAM for experts (0 = default)
  size_t vram_reserve = (size_t)1536 << 20;  // left free for activations
  size_t dense_vram = 0;     // bytes of VRAM for dense layers (0 = all that fits); the rest streams from RAM
  int stream_layers = -1;    // force this many streamed dense layers (debug; -1 = by budget)
  int64_t prefix_ram = -1;      // pinned RAM for prefix-cache state snapshots (-1 = default, 0 = no prefix cache)
};

struct Item {
  int slot = 0;
  std::vector<int> tokens;  // appended to the sequence
  int logits = 1;           // 0 none, 1 last row, 2 all rows
  // logit penalties (forward_topk): logit = (logit > 0 ? logit * a : logit * b) + c for each listed token
  std::vector<int> pen_tok;
  std::vector<float> pen_a, pen_b, pen_c;
};

struct StepStats {
  double ms = 0;
  int rows = 0;
};

class Model {
 public:
  Model();
  ~Model();
  void load(const std::string& path, const std::string& config_path, const LoadOpts& o);
  const Config& cfg() const { return c_; }
  // sequence slots
  int alloc_slot();
  void free_slot(int s);
  int slot_len(int s) const { return slots_[s].len; }
  int max_ctx() const { return (int)cap_; }
  int max_seqs() const { return (int)slots_.size(); }
  // paged K / V cache: pages of page_size() tokens, taken when a pass appends to a sequence, returned by free_slot
  int page_size() const;
  int64_t total_pages() const { return npages_; }
  int64_t free_pages() const { return (int64_t)free_pages_.size(); }
  // pages a slot needs before n more tokens can be appended
  int pages_needed(int s, int n) const;
  // Prefix cache: a saved prefix is a token sequence [0, n) with its K / V pages (shared, reference-counted: full
  // pages are never written again, the partial last page is copied on reuse) and the recurrent (DeltaNet) state after
  // token n - 1 in pinned RAM. Saved where the caller asks (Serve: request cache_at positions); a new sequence starts
  // from the longest saved prefix of its prompt. Least recently used entries go first when pages or state buffers run
  // out. The state buffers are a client of the host-memory scheduler (runtime/datapath/hostmem.h): the pool grows
  // while saves evict for lack of one and RAM allows, and gives snapshots back (least recently used first) when the
  // system needs RAM. Models with other per-sequence state (Qwen4: QSA keys, n-gram context) have none.
  struct PrefixHit {
    int entry = -1;
    int n = 0;
  };
  bool prefix_enabled() const { return prefix_on_; }
  PrefixHit prefix_lookup(const std::vector<int>& tokens) const;  // longest saved prefix with n < tokens.size()
  void prefix_restore(int s, int entry);                         // fresh slot s continues from the entry
  // tokens = slot s's sequence (its whole length); returns the entry's id (an identical entry's), 0 if not saved
  uint64_t prefix_save(int s, const std::vector<int>& tokens);
  void prefix_forget(uint64_t id);                               // drops the entry with this id if it is still there
  void prefix_evict(int64_t want_free, int keep = -1);              // LRU entries until free_pages() >= want_free
  struct PrefixStats {
    int entries = 0, capacity = 0;
    int64_t hits = 0, hit_tokens = 0, saves = 0, evictions = 0, pages = 0;
  };
  PrefixStats prefix_stats() const;
  // One forward pass over the items' new tokens (decode items = 1 token; prefill chunks any length). Returns the
  // requested logits rows (fp32, vocab wide) in item order.
  std::vector<float> forward(const std::vector<Item>& items);
  // the same pass, returning the K best (penalised) candidates of every logits row instead of the full rows
  struct Cand {
    std::vector<float> val;
    std::vector<int> idx;
  };
  std::vector<Cand> forward_topk(const std::vector<Item>& items, int K);
  std::string desc() const;
  Moe* moe() { return moe_.get(); }
  // KORAT_PROFILE=1: per-section GPU time (syncs at section boundaries), printed and reset by prof_report
  std::string prof_report();

 private:
  // Qwen4 gated residual: di = [input_mix_weight_down ; block_inject_weight] (R + S rows), up = input_mix_weight_up
  struct Hc {
    Linear di, up;
    DBuf norm;  // (1 + w) [S*H]
    bool inj = true;
  };
  struct Ple {
    Linear key, value;
    DBuf nk, nq, nc, conv_w;
    std::unique_ptr<NgramTable> table;
    DBuf state;  // [slots][3 * dil][S*H] fp32
    std::vector<NgramTable::Ctx> ctx;  // per slot
    std::shared_ptr<NgramTable::Fetch> fetch;  // reads of the current pass (begun before the first layer)
  };
  struct Layer {
    bool linear = false;
    Hc ahc, mhc;
    std::unique_ptr<Ple> ple;
    DBuf ln1, ln2;                 // (1 + w) norms (not Qwen4)
    // Gated DeltaNet: qkvz = [in_proj_qkv ; in_proj_z], ab = [in_proj_a ; in_proj_b] (bf16)
    Linear qkvz, ab;
    DBuf conv_w, A_log, dt_bias, gnorm;
    // attention: qkv = [q_proj ; k_proj ; v_proj]
    Linear qkv;
    DBuf qn, kn;
    Linear idx_qk;          // Qwen4 QSA indexer: index_qk_proj [(nh + 1) * D][hidden]
    DBuf idx_qn, idx_kn;    // its q / k layernorms (1 + w)
    Linear o;                      // out_proj / o_proj
    // dense FFN
    Linear gate_up, down;
    // MoE (non-expert parts)
    Linear router, sh_gate_up, sh_down, sh_gate;
    int attn_idx = -1, lin_idx = -1;
  };
  struct Slot {
    bool used = false;
    int len = 0;
    std::vector<int> pages;  // K / V pages in position order
  };
  struct Rows;  // per-forward row bookkeeping

  std::vector<float> forward_impl(const std::vector<Item>& items, int K, std::vector<Cand>* cands);
  void load_layer(int l, Layer& L);
  Hc load_hc(const std::string& prefix, bool inj);
  // sublayers: input rows `in` (fp32 [M][H]) with prologue `pro` (RMSNormW with `vec`, or F32), result written to
  // `out` (fp32 [M][H]) with `mode` (AddF32 into the residual, or StoreF32 for Qwen4's injection)
  void mixer(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, kern::OutMode mode,
             const Rows& R);
  void ffn(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, const Rows& R);
  // Qwen4: mixed sublayer input from the streams (+ injection weights when hc.inj)
  void hc_in(const Hc& hc, const float* x, int M, float* mixed, float* inj);
  void ple(Layer& L, float* x, const Rows& R);
  // y = lin(x) for M rows; GEMV for small M, WMMA GEMM otherwise
  void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode);
  void lin_swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo);
  WT act(const StagePrec& p, const Linear& L) const { return p.act(L.wt); }

  Config c_;
  LoadOpts o_;
  std::unique_ptr<Source> src_;
  std::vector<Layer> layers_;
  DBuf final_norm_;
  Linear lm_head_;
  // embeddings (host, from the mapping)
  const uint8_t* emb_ = nullptr;
  size_t emb_bytes_ = 0;
  std::thread emb_pre_;  // reads the embedding table into the page cache after load
  std::atomic<bool> emb_stop_{false};
  bool emb_i8_ = false;
  int emb_group_ = 0;  // ComfyUI convrot: rows stored Hadamard-rotated with this group
  std::vector<float> emb_scale_;
  // state
  std::vector<Slot> slots_;
  // paged K / V pools [attn layers][pages][kv_heads][page][head_dim] (V transposed per page), page table [slots][maxp]
  DBuf kpool_, vpool_, d_ptab_;
  DBuf d_attn_sync_;  // decode attention split-merge counters [slots][kv_heads] (kern::AttnDecA::sync), kept zero
  DBuf d_gdn_sync_;   // GDN decode slice / conv-state counters [slots][lin_nv + lin_nk] (kern::GdnDecA::sync), kept zero
  int64_t npages_ = 0;
  int maxp_ = 0;
  std::vector<int> free_pages_;
  std::vector<int> page_ref_;  // holders of each page: slots and prefix entries
  std::vector<int> dirty_idx_, dirty_val_;  // page-table entries to upload before the next pass
  kern::KvPages kv_layer(int attn_idx) const;
  void take_pages(int s, int n);
  void page_unref(int p);
  // prefix cache (prefix.cpp)
  struct Prefix {
    bool live = false;
    bool dropped = false;     // its snapshot went back to the system (RAM governor): pages wait for prefix_reap()
    std::vector<int> tokens;  // [0, n)
    std::vector<int> pages;   // ceil(n / page) pages, one reference each
    int buf = -1;             // state snapshot buffer
    uint64_t used = 0;        // LRU clock
    uint64_t id = 0;          // unique over the run (entry indices are reused)
  };
  std::vector<Prefix> prefix_;
  int pmax_ = 0;                  // entry cap (--prefix-ram-gb, else 1024)
  double phit_rate_ = 0;          // restores per second (EWMA)
  int64_t phit_t_ = 0;
  mutable std::recursive_mutex pmu_;  // prefix entries / buffers: the serve thread vs. the RAM governor
  mutable int ppin_ = -1;             // the last lookup's entry (kept until its restore)
  // the state snapshots: pinned slots of the data path's RAM tier (they follow the system's RAM)
  struct PrefixOwner : datapath::SlotPool::Owner {
    Model* m;
    explicit PrefixOwner(Model* mm) : m(mm) {}
    void held(std::vector<Held>& out, bool values) override;
    void dropped(int entry) override;
  } powner_{this};
  datapath::SlotPool pslots_{"prefix cache", pmu_, powner_};
  double prefix_value(const Prefix& p) const;  // seconds of prefill saved per second, per byte of its snapshot
  void prefix_reap();                           // pages of entries the governor dropped (serve thread)
  void prefix_free_all();
  size_t state_b_ = 0;          // recurrent state of one sequence
  uint64_t prefix_clock_ = 0;
  bool prefix_on_ = false;
  PrefixStats pst_;
  void prefix_init();
  void prefix_drop(int e);
  void state_copy(int s, uint8_t* host, bool save);  // slot s's DeltaNet state <-> host buffer (st_main)
  DBuf conv_, rec_;        // [lin layers][slots][3][C], [lin layers][slots][nv][dk][dv] fp32
  DBuf qsa_kc_, qsa_tail_; // [attn layers][slots][cap / ratio][D], [attn layers][slots][ratio][D] fp32
  DBuf d_inv_freq_;
  int64_t cap_ = 0;
  std::unique_ptr<Moe> moe_;
  std::unique_ptr<CpuPool> pool_;  // n-gram reads
  // the dense layers' weight matrices, one unit per layer: resident, or streamed from RAM / NVMe through two VRAM
  // slots (layers that do not fit, or demoted later to make room)
  struct DenseSource;
  datapath::UnitStack stack_{"LLM dense"};
  std::vector<Linear*> layer_lins(Layer& L);
  std::vector<size_t> dense_bytes() const;  // each dense layer's streamable weights on the GPU (from the headers)
  Hc mixer_;                       // Qwen4 final hyper-connection mixer
  std::vector<float> inv_freq_;
  bool warned_qsa_ = false;
  bool prof_on_ = false;
  std::map<std::string, std::pair<double, int64_t>> prof_;
  Timer prof_t_;
  void prof(const char* name);  // close the section that ends here
};

}  // namespace korat::llm
