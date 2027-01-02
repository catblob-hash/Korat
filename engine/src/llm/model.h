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
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include "arch/chonk.h"
#include "arch/kv4.h"
#include "arch/llm_kernels.h"
#include "llm/config.h"
#include "llm/dflash.h"
#include "llm/lora.h"
#include "models/lora_files.h"
#include "llm/ngram.h"
#include "llm/weights.h"
#include "models/layers.h"

namespace korat::rt { class SegScope; }

namespace korat::llm {

class Moe;
class GgufModel;
class NgramTable;
class CpuPool;
struct FrameItem;

struct LoadOpts {
  StagePrec dense;   // attention / DeltaNet / dense FFN / shared expert / hyper-connection projections
  StagePrec experts; // routed experts
  StagePrec head;    // lm_head
  std::string with;  // a model's second file (Drama 3 as llama.cpp's pair)
  std::vector<LoraSpec> merged;  // LoRAs added while the linears load, for the model's life (Source::adapt; Drama 3's: models/speech_lora.h)
  int max_seqs = 4;          // sequences in flight (recurrent-state slots)
  int max_ctx = 8192;        // longest sequence
  int64_t kv_tokens = 0;        // paged K / V pool in tokens (0 = the VRAM left after weights and state, minus reserve;
                             // given: reserved before the dense weights, which may then stream)
  size_t expert_vram = 0;    // bytes of VRAM for the expert cache (0 = what is left after the rest, minus reserve)
  size_t expert_ram = 0;     // bytes of pinned RAM for experts (0 = default)
  size_t vram_reserve = 0;   // left free for activations (0: what a pass of `chunk` rows takes, work_room)
  int chunk = 2048;          // the longest pass over a prompt
  size_t dense_vram = 0;     // bytes of VRAM for dense layers (0 = all that fits); the rest streams from RAM
  int stream_layers = -1;    // force this many streamed dense layers (debug; -1 = by budget)
  std::optional<kern::DT> kv;  // NemoChonk: K / V in fp8 or in 16 bits (not said: as its configuration has them); Muse Glimmer: those of the layers without a window in bf16 (not said) or int4 (arch/kv4.h)
  bool kv_nvfp4 = false;       // ... `kv` int4 is NVFP4
  int drafts = -1;             // ... tokens its next-token layer drafts (-1: as many as it is made for, 0: the layer stays on the disk)
  bool mtp = false;          // the file's next-token layer too (mtp.cpp), for speculative decoding
  std::string mtp_file;      // ... out of a file of its own (llama.cpp's mtp-*.gguf)
  int draft = 0;             // a block drafter (dflash.cpp) in place of that layer: 1 where one lies beside the model and is worth its memory, 2: at any rate
  std::string draft_file;    // ... that file or folder
  bool encoder = false;      // hidden states only (Gemma: Model::hidden): no head, no prefix cache, one layer's K / V for all
  Source::View view;            // which tensors of the files are the model's, by which names (empty: as they are)
  int loops = 0;             // rounds of a looped model's middle layers (Config::Loop); 0: as its files say
  int64_t prefix_ram = -1;      // pinned RAM for prefix-cache state snapshots (-1 = default, 0 = no prefix cache)
  std::vector<LoraFile> loras;   // adapters (lora.h)
  bool kv_ram = false;       // K / V in page-locked RAM, read over the bus: for attention that chooses its keys (QSA), whose steps read some thousand tokens of a context of any length
};


// staging lies there too, a round number for 2048 rows
size_t work_room(const Config& c, const LoadOpts& o, int rows);
constexpr size_t kVramStep = 2ull << 20;  // what the driver rounds a large buffer up to (208 of them in 52 layers: 0.13 GB more than their bytes)
size_t matrix_bytes(const Source& s, const std::string& name, const WConv& dc, bool packing);  // ... a matrix once it is loaded, by the file's header (packing: bf16 in 12 bits)

struct Item {
  int slot = 0;
  std::vector<int> tokens;  // appended to the sequence
  int logits = 1;           // 0 none, 1 last row, 2 all rows, 3 the rows `at` of this item's (forward)
  // a run (spec.cpp): the sampled token and guesses at those behind it. Every row has the bits a step of its own would give it, and the sequence can go back to any
  // of them: Model::accept. Up to Model::most_run() tokens
  bool run = false;
  int next = INT32_MIN;     // (kNoToken) the token behind this item's last where it is known (a prompt's): the next-token layer reads it
  std::vector<int> at;
  std::vector<int> pos;     // models with M-RoPE: (time, row, column) of every token; empty: the numbers in the sequence plus what set_turn said
  bool prompt = false;      // a prompt's tokens, also where there is but one of them (of a NemoChonk: chonk_parts)
  bool again = false;       // ... an answer's, read once more: up to 16, each with the numbers it had as a step
  // logit penalties (forward_topk): logit = (logit > 0 ? logit * a : logit * b) + c for each listed token
  std::vector<int> pen_tok;
  std::vector<float> pen_a, pen_b, pen_c;
  int raw = -1;             // 0 and up: Cand::raw with so many of the best (forward_topk)
  std::vector<int> given;   // ... a token a logits row, whose value is wanted (Cand::given)
  std::vector<int> pen_from, pen_to;  // (with `logits` 2) the rows [from, to) of this item a penalty is for; empty: all. One a row and token
};

constexpr int kRunRows = 16;   // most rows of a run
constexpr int kRunOwing = 12;  // ... where states are owed its rows: the next pass takes them in beside its own (kern::GdnRunA: 31 together)
constexpr int kNoToken = INT32_MIN;  // (ids below 0 are rows of an encoder)

struct StepStats {
  double ms = 0;
  int rows = 0;
};

// how the layers without a window keep their K / V (--kv); what this model or this card has no kernels for is an error
kern::KvFmt full_kv_fmt(const Config& c, const LoadOpts& o);

class Model {
 public:
  size_t reserve() const { return o_.vram_reserve; }  // VRAM left free for a pass (work_room)
  Model();
  ~Model();
  void load(const std::string& path, const std::string& config_path, const LoadOpts& o);
  const Config& cfg() const { return c_; }
  // sequence slots
  int alloc_slot();
  void free_slot(int s);
  int slot_len(int s) const { return slots_[s].len; }
  // the adapters slot s is read with, a strength each (empty: none); before its first token
  void set_lora(int s, const std::vector<float>& strengths);
  const Adapters* adapters() const { return lora_.get(); }
  // behind a pass with a run of slot s: its first n tokens are the sequence's, the others were never there. Not called: all of them are
  void accept(int s, int n);
  // The next-token layer's guesses (mtp.cpp): for each slot the token sampled last (not read yet), k tokens behind it, the likeliest at each place
  bool has_mtp() const { return c_.mtp > 0 || c_.chonk.drafts > 0; }
  // ... or the block drafter's (dflash.cpp), if there is one
  bool has_draft() const { return draft_ != nullptr; }
  bool can_guess() const { return has_mtp() || has_draft(); }
  int most_guesses() const;
  // ... and the most SpecPlan is to look at: 7, more of a drafter whose blocks are longer, beside a model without recurrent states
  int plan_guesses() const;
  // the most rows a pass with runs may have for each to have the bits of a step of its own: 16 with activations in whole numbers, whose sums are exact, else 8 (beyond, sums take another order)
  int run_rows() const;
  struct Guess { int slot = 0, token = 0; };
  // reach: among the first so many tokens of the vocabulary (0: all). They are numbered by how common they are, and a guess's time is mostly the head's
  // more: asked behind each guess with its probability for each sequence (among the 8 likeliest), false ends it
  using More = std::function<bool(const std::vector<float>&)>;
  std::vector<std::vector<int>> guess(const std::vector<Guess>& g, int k, int reach = 0, const More& more = nullptr);
  // what the block drafter chose from (tests): of each place its candidates, their logits, its row of the gate, their scores behind the token chosen in front of them
  struct Lattice {
    std::vector<float> val, gate, score;
    std::vector<int> idx;
  };
  std::vector<std::vector<int>> draft_guess(const std::vector<Guess>& g, int k, int reach = 0, const More& more = nullptr, std::vector<Lattice>* all = nullptr);
  int max_ctx() const { return (int)cap_; }
  int max_seqs() const { return (int)slots_.size(); }
  // paged K / V cache: pages of page_size() tokens, taken when a pass appends to a sequence, returned by free_slot
  int page_size() const;
  int64_t total_pages() const { return npages_; }
  int64_t free_pages() const { return (int64_t)free_pages_.size(); }
  void stretch(int s, int n);  // (timing alone: prefix.cpp)
  // pages a slot needs before n more tokens can be appended
  int pages_needed(int s, int n) const;
  // layers with a sliding window have a pool of their own (window.cpp): whether both have room for n more tokens of slot s; saved prefixes go
  // (least recently used first) until they have; whether the windows of one more sequence fit beside those of `running` others
  bool fits(int s, int n) const;
  void make_room(int s, int n);
  bool window_fits(int running) const;
  // Prefix cache: a saved prefix is a token sequence [0, n) with its K / V pages (shared, reference-counted: full
  // pages are never written again, the partial last page is copied on reuse) and the rest of the sequence's state after
  // token n - 1 in pinned RAM (the recurrent DeltaNet state; Qwen4's QSA keys and n-gram convolution state). Saved where the caller asks (Serve: request cache_at positions); a new sequence starts
  // from the longest saved prefix of its prompt. Least recently used entries go first when pages or state buffers run
  // out. The state buffers are a client of the host-memory scheduler (runtime/datapath/hostmem.h): the pool grows
  // while saves evict for lack of one and RAM allows, and gives snapshots back (least recently used first) when the
  // system needs RAM.
  struct PrefixHit {
    int entry = -1;
    int n = 0;
  };
  bool prefix_enabled() const { return prefix_on_; }
  // longest saved prefix with n < tokens.size(), read with the same adapters. key[n - 1]: a hash of what the first n tokens are besides (the codes of frames); empty: nothing
  PrefixHit prefix_lookup(const std::vector<int>& tokens, const std::vector<float>& lora, const std::vector<uint64_t>& key = {}) const;
  PrefixHit prefix_lookup(const std::vector<int>& tokens, const std::vector<uint64_t>& key) const;  // ... with the adapters a slot has by itself
  PrefixHit prefix_lookup(const std::vector<int>& tokens) const { return prefix_lookup(tokens, std::vector<uint64_t>()); }
  void prefix_restore(int s, int entry);                         // fresh slot s continues from the entry
  // tokens = slot s's sequence (its whole length); returns the entry's id (an identical entry's), 0 if not saved
  uint64_t prefix_save(int s, const std::vector<int>& tokens, uint64_t key = 0);
  void prefix_speed(int tokens, double ms);  // a pass that only prefilled: what a prefix saves
  void prefix_forget(uint64_t id);                               // drops the entry with this id if it is still there
  void prefix_evict(int64_t want_free, int keep = -1);              // LRU entries until free_pages() >= want_free
  struct PrefixStats {
    int entries = 0, capacity = 0;
    int64_t hits = 0, hit_tokens = 0, saves = 0, evictions = 0, pages = 0;
  };
  PrefixStats prefix_stats() const;
  // Input rows from elsewhere (an audio encoder's) in place of rows of the embedding table: n rows of `hidden` bf16 values, kept until
  // soft_drop. Returns the token id of the first, below 0; row i is that id - i. Rows that are kept already give their ids again: a
  // saved prefix with them is found as any other
  // `both_ways`: they are a picture's, which see each other whatever their order where the model has it so (Gemma): one chunk of a prefill
  int soft_add(const std::vector<uint16_t>& rows, bool both_ways = false);
  // ... whose rows come later, or went and come again under the ids they had: n ids; whether an id's rows are there; the rows. deep: what DeepStack adds behind each of
  // the first layers, as many rows each (Qwen3-VL). soft_free: the rows go, the ids stay theirs
  // stands: the token the prompt has at such a row (a picture's placeholder), for what goes by tokens (Qwen4's n-gram layer)
  int soft_reserve(int n, bool both_ways = false, int stands = -1);
  int plain_id(int id) const;  // of a token: itself, of a row from elsewhere the token it stands for
  bool soft_there(int id) const;
  void soft_put(int id, std::vector<uint16_t> rows, std::vector<std::vector<uint16_t>> deep = {});
  void soft_free(int id);
  const std::vector<uint16_t>& soft_rows(int id) const { return soft_.at(-1 - id).rows; }
  size_t soft_bytes() const;
  // M-RoPE: what the tokens of slot s without positions of their own (Item::pos) add to their numbers: those behind a prompt with pictures
  int fork(int s);  // a new slot that goes on from where s is (-1: none free, or no pages): its pages are shared, its states copied
  void set_turn(int s, int delta) { slots_[s].turn = delta; }
  void soft_drop(int id);
  // One forward pass over the items' new tokens (decode items = 1 token; prefill chunks any length). Returns the
  // requested logits rows (fp32, vocab wide) in item order.
  std::vector<float> forward(const std::vector<Item>& items);
  // the same pass, returning the K best (penalised) candidates of every logits row instead of the full rows
  struct Cand {
    std::vector<float> val;
    std::vector<int> idx;
    // (Item::raw) the row as the model gave it, no penalty in it: its best, the logarithm of the sum of e^x over all its values, those of Item::given
    std::vector<std::pair<int, float>> raw;
    float lse = 0.f, given = 0.f;
  };
  std::vector<Cand> forward_topk(const std::vector<Item>& items, int K);
  // of the last such pass, a row of what it returned (of some hundreds: the last ones): the K best of the tokens whose bit is set; a value without penalties
  Cand masked_topk(int row, const std::vector<uint32_t>& mask, int K);
  float raw_value(int row, int token);
  // The hidden states of a prompt as transformers' output_hidden_states has them, layer 0 the scaled embeddings, layer i the residual behind i layers, the last one
  // behind the final norm: tap(layer, rows [n][hidden] fp32 on the device, valid until the work queued by the call is done). Positions count from pos0 (a prompt
  // padded on the left: the padding's length; the padding itself is left out, nothing sees it). Gemma only
  using Tap = std::function<void(int layer, const float* x, int n)>;
  void hidden(const std::vector<int>& ids, int pos0, const Tap& tap);
  // where layer l keeps its keys and values: a slot's rows [0, slot_len) by the page table (arch/llm_dims.h)
  kern::KvPages kv_pages(int l) const { return kv_layer(layers_.at(l).attn_idx); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // the layers' placement (for an engine that shares the VRAM)
  // The next tokens come from the run [lo, lo + n) of the vocabulary and may be guided by a second prompt: of every logits row, or with `pairs` of every two (the prompt's, then the other one's: u + scale (c - u)), the K best and what a
  // sampler needs of all of them. The head multiplies that run of its rows alone
  struct Run {
    int lo = 0, n = 0;
    bool pairs = false;
    float scale = 1.f, temperature = 1.f;
    // ... or of every three: with all of it, without the words, without words and style: u + scale (s - u) + words (c - s) (arch/song.h). No RunCand::mass
    bool triples = false;
    float words = 1.f;
    bool best = false;   // the K best are all that is asked for (rows by themselves): no mass, no run_row
    // instead of the best: the run's values as they are, rows [r0, r0 + n) of the logits rows asked for, device memory [n][ld], valid during the call (with `plain`)
    std::function<void(const float* v, int64_t ld, int r0, int n)> rows;
    bool plain = false;      // the best alone, no `mass`, no pairs: the steps stay in one launch. From lo 0 on the whole head multiplies and only its first n rows are looked at
  };
  struct RunCand : Cand {  // idx: from lo on
    double mass = 0;       // sum over the run of e^((value - the largest) / temperature)
  };
  std::vector<RunCand> forward_run(const std::vector<Item>& items, const Run& r, int K);
  std::vector<float> run_row(int i);  // the last call's row i, all its n values
  // Sequences whose rows are tokens and audio frames (drama.h; Fish Audio Drama 3): one pass over the items' new rows; what the last row of each item without a `next` is
  // followed by, a token and ten codes [items][11] (-1: not asked for)
  std::vector<int> forward_frames(const std::vector<FrameItem>& items);
  int frame_column(int tok) const;  // of the draws: 0 .. 4095 a frame by its first code, 4096 the end, 4097 a line's end, -1 any other token
  int frame_token(int column) const;
  std::function<void(const char* what, const float* v, int rows, int width)> tower_tap;  // tests: every stage of a pass's audio decoder
  // What a drafter reads (llm/draft.h): with `taps` set every pass leaves out [rows][n] = the sum over i of w[i] bf16(the residual behind visit at[i])
  struct Taps {
    std::vector<int> at;       // visits of layers (Config::visits; a model without a loop: its layers), rising
    std::vector<Linear> w;     // each [n][hidden]
    int n = 0, rows = 0;
    DBuf out;                  // fp32
  };
  Taps* taps = nullptr;
  // The next pass of slot s, of several tokens, is a trial: afterwards keep_rows says how many of its tokens stay. The recurrent layers' states are kept as they were, and
  // what goes into them: the rows that stay go in again (no layer is computed twice). Layers with K / V of all positions and Gated DeltaNets only
  void try_rows(int s);
  void keep_rows(int n, bool again = false);  // again (tests): the recurrences run once more also where all rows stay
  std::vector<float> state_of(int s) const;   // (tests) those states
  void set_len(int s, int n) { slots_[s].len = n; if (trial_) trial_->slot = -1; }  // (tests) what goes wrong without keep_rows
  void table_row(int t, float* v) const;    // of the file's table, fp32
  void token_row(int t, bf16_t* e) const;  // the row of the embedding table, as a pass reads it
  std::string desc() const;
  int most_run() const { return c_.chonk.on ? c_.chonk.places : c_.n_linear() || c_.ssm.on ? kRunOwing : kRunRows; }  // rows of a run
  void chonk_accept(int s, int n);
  std::vector<std::vector<int>> chonk_guess(const std::vector<Guess>& g, int k, const More& more);
  std::vector<float>* guess_logits = nullptr;  // tests: the logits behind each guess are added here
  // tests: the residual after every layer of a pass [M][H] fp32 -> <prefix><layer>.f32 ("": off; not Qwen4)
  void set_dump(const std::string& prefix) { dump_ = prefix; }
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
  struct GemmaL {            // what a Gemma layer has besides (gemma.cpp)
    DBuf pn1, pn2;           // norms behind the attention and the feed-forward
    DBuf in_a, in_f;         // kern::pack_post of the norms in front of the attention and the feed-forward, with the one behind the sublayer before
    float scalar = 1.f;
  };
  struct ChonkL;             // what a layer of a NemoChonk has besides (chonk.h)
  struct Chonk;
  struct ChonkS;
  Linear lin_as_is(const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place);
  // a pass of up to 8 rows with a run in it: each linear with the sums of a one-row step, so with 16-bit activations no unit of more rows than those keep (exact sums need no care)
  bool as_steps_ = false;    // this pass has runs whose rows get a step's bits (step_rows)
  int steps_of_ = 0;         // ... a step of so many rows: its sequences
  DBuf ones_;                // 16 x 1.0, 16 x 1e4 (a sigmoid that is 1)
  bool first_rows(const Linear& L, const QAct& qa, int M, int n, float* out, int64_t ldo);  // the first n outputs alone; false: this linear cannot
  static bool can_first_rows(const Linear& L);
  int step_rows(const Linear& L, kern::DT xt, int M, bool swiglu) const;  // rows a block then (0: all)
  // the linear with what its adapters add, for few rows or weights whose product has no room for it
  void lora_lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode);
  struct Layer {
    Layer();
    ~Layer();
    Layer(Layer&&) noexcept;
    Layer& operator=(Layer&&) noexcept;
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
    bool win = false;       // sees Config::window keys: its K / V are in win_ (attn_idx: there)
    std::unique_ptr<GemmaL> gm;
    std::unique_ptr<ChonkL> ck;
  };
  struct RunLog;             // what the rows of a run leave for the states they have not changed yet (spec.cpp)
  struct Pend {              // ... of one slot: rows [r0, r0 + n) of the log are the sequence's
    std::shared_ptr<RunLog> log;
    int r0 = 0, n = 0, all = 0;
    std::vector<int> tok;
    std::vector<NgramTable::Ctx> ctx;  // in front of them, an n-gram layer each
  };
  struct Wait {
    std::shared_ptr<DBuf> x;  // the model's residual behind its last layer (Qwen4: its streams), fp32 rows, and which of them
    int row = 0;
    int next = kNoToken;      // the token behind it
  };
  struct Slot {
    bool used = false;
    int len = 0;
    std::vector<int> pages;  // K / V pages in position order
    std::vector<int> wpages;  // ... of the windowed layers: page wfirst and on (window.cpp)
    int wfirst = 0;
    int turn = 0;            // set_turn
    int place = 0;           // NemoChonk: which of its states is the one behind token len - 1
    int paired = 0;          // ... so many of its tokens the next-token layer has read, each with the one behind it
    int prompt = -1;         // set_prompt
    std::vector<float> lora; // set_lora
    Pend pend;               // rows of the last run its states still lack
    int owed = 0;            // updates the Gated DeltaNet states are owed (owe_)
    std::vector<Wait> wait;  // the next-token layer: the last rows it has not read
    Wait last;               // ... the sequence's last row, for a saved prefix
    std::vector<Wait> dwait; // the block drafter: the last rows whose keys it has not made (the sums of draft_tap)
  };
  struct Rows;  // per-forward row bookkeeping

  // a pass of the next-token layer alone (mtp.cpp): item i's rows stand at at[i] and on, `h` holds the rows it reads beside the tokens'
  struct MtpPass {
    std::vector<int> at;
    const float* h = nullptr;      // [rows][width]: the model's residual behind its last layer
    bool own = false;              // ... or this layer's
    bool keys_only = false;        // nothing but the layer's keys and values
    int reach = 0;                 // Model::guess
    DBuf out;                      // its residual
  };
  std::vector<float> forward_impl(const std::vector<Item>& items, int K, std::vector<Cand>* cands, const Run* run = nullptr, MtpPass* mp = nullptr);
  const Linear& run_head(const Run& r, int& r0, int& n);  // the head's rows [r0, r0 + n), whole tiles, which hold r's
  // the logits of the last forward_topk
  struct Kept { DBuf lg, raw; int64_t ld = 0; int r0 = 0, rows = 0; } kept_;  // rows [r0, r0 + rows): those of its last slice
  std::vector<Kept> part_kept_;                 // ... of a pass in parts (chonk_apart), and the part and the row there of each of its rows
  std::vector<std::pair<int, int>> part_of_;
  Kept& kept_of(int& row);
  Linear run_head_;
  int run_r0_ = -1, run_n_ = 0, run_ld_ = 0;
  DBuf run_rows_;                    // forward_run's guided rows, columns from run_r0_ on
  std::vector<float> run_stat_;
  int run_a_ = 0;                    // lo - run_r0_
  void load_layer(int l, Layer& L);
  Linear lin_of(const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place = {});  // load_lin, or a GGUF file's
  Linear adapted(Linear L, const std::vector<std::string>& parts, const RowPlace& place);  // ... with what the adapters have for these parts
  void load_plain_layer(int l, Layer& L);  // a layer of a plain transformer (Qwen3)
  Hc load_hc(const std::string& prefix, bool inj);
  int main_layers() const { return c_.layers - c_.mtp; }  // (the next-token layer is the last of layers_)
  // runs (spec.cpp)
  void gdn_rows(const Layer& L, const bf16_t* mixed, const bf16_t* ab, int n, bf16_t* out, int s, const Pend& p, int M);  // (M: the pass's rows)
  void run_begin(const std::vector<Item>& items);
  int sync_rows() const { return std::max(max_seqs(), kern::kSegMaxRows); }  // rows d_attn_sync_, d_gdn_sync_ have counters for
  void ple_settle(Ple& P, int s);
  void settle(int s);                // the rows of the last run into slot s's states
  // Decode steps that round otherwise (sched::Free::Decode): the Gated DeltaNet states are written every owe_p_-th step of a sequence only, the updates between lie beside them
  // (kern::GdnDecA::owe). Whoever reads a state calls settle() first
  size_t owe_bytes(int P) const;     // of every slot
  void owe_begin();                  // owe_p_, owe_ (behind the states)
  bool owes(const std::vector<Item>& items) const;  // this pass is such a step
  void settle_owed(const std::vector<int>& slots);  // in one launch
  void owe_args(const Layer& L, kern::GdnDecA& g, const void* table, int first = 0) const;  // first: the slot the table's are told from
  void ensure_pages(int s, int len);
  void share_page(int s, int page);
  void copy_page(int s, int page);
  void gdn_one(const Layer& L, const bf16_t* mixed, const bf16_t* ab, float* conv, float* rec, bf16_t* out);
  DBuf d_zero_;                      // zeros
  DBuf run_sync_;                    // [linear layers][slots][key heads] counters
  DBuf run_conv_, run_rec_, run_out_;  // a run's states where they are made step by step
  // the next-token layer (mtp.cpp)
  struct Mtp {
    Linear fc;                       // [hidden][2 hidden]: columns for the token's row, then for the model's (Qwen4: a stream's)
    DBuf ne, nh, norm;               // the norms in front of it, of both; the one behind the layer (Qwen4: the mixer)
    Hc mixer;
  };
  std::unique_ptr<Mtp> mtp_;
  void mtp_names();
  void load_mtp();
  void mtp_begin(const std::vector<Item>& items);                // what waits and must be read before this pass
  void mtp_next(Rows& R, const std::vector<Item>& items, const std::vector<int>& item_r0);  // the tokens behind the pass's rows
  void mtp_in(const Rows& R, const int* idx, const float* h, bool own, int M, float* x);    // the layer's input
  bool mtp_layer(DBuf& x, const Rows& R, bool keys_only, DBuf& fin);                        // false: keys only, nothing for the head
  void mtp_after(const std::vector<Item>& items, const std::vector<int>& item_r0, const Rows& R, const std::shared_ptr<DBuf>& x);
  std::vector<Cand> mtp_read(const std::vector<int>& slots, int best, DBuf* out, std::vector<int>* last, int reach = 0);  // best: so many of the likeliest (0: keys only)  // the waiting rows whose next token is known
  bool keys_only_ = false;           // mixer: a layer's keys and values alone
  // the block drafter (dflash.cpp)
  std::unique_ptr<Draft> draft_;
  bool draft_worth(const Draft& T) const;
  void draft_open();
  void draft_load();
  void draft_state();
  void draft_mean(const float* x, int M, float* out);
  void draft_tap(int l, const float* x, const float* mixed, int M, DBuf& sum);
  bool draft_reads(int l) const;   // ... whether it takes something there
  void draft_turns(Rows& R, const std::vector<int>& pos);
  void draft_cache(int l, const bf16_t* rows, int ld, int heads, int M, bf16_t* q, const Rows& R);
  kern::KvPages draft_kv(int l) const;
  void draft_context(const float* sum, int n, const Rows& R);
  void draft_flush(const std::vector<int>& slots);
  void draft_begin(const std::vector<Item>& items);
  void draft_after(const std::vector<Item>& items, const std::vector<int>& item_r0, DBuf sum);
  void draft_layers(float* x, int M, int B, int far, const Rows& R);
  void embed_row(int t, float* o) const;  // of a token: fp32 values of its bf16 row
  void as_steps(bool on);
  // sublayers: input rows `in` (fp32 [M][H]) with prologue `pro` (RMSNormW with `vec`, or F32), result written to
  // `out` (fp32 [M][H]) with `mode` (AddF32 into the residual, or StoreF32 for Qwen4's injection)
  void mixer(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, kern::OutMode mode,
             const Rows& R);
  DBuf index_keys(const Layer& L, const float* in, kern::Pro pro, const float* vec, const Rows& R);
  void plain_attn(const Layer& L, const float* in, float* out, const Rows& R);  // ... its attention, added into `out`
  // attention of the pass's rows q [M][heads D] over a layer's pages (arch/llm_win.h)
  struct AttnW { kern::KvPages kv; int heads = 0, D = 0, window = 0; float scale = 0.f; };
  void attn_rows(const AttnW& w, const bf16_t* q, bf16_t* out, const Rows& R, bool steps = false);  // (steps: the decode rows alone)
  struct Resid;
  void deep_rows(const Rows& R, int l, float* x);  // DeepStack: what the encoder adds behind layer l
  int n_once_ = 0;                 // layers with a K / V pool of all positions in one round of the layers
  // Gemma (gemma.cpp)
  // Muse Glimmer (muse.cpp); its norms behind the sublayers are GemmaL's
  void muse_check();
  void load_muse_layer(int l, Layer& L);
  void muse_rows(Rows& R);         // the pass's cos / sin
  void muse_scales(Rows& R, const bf16_t* e);  // ... the factors of its embedding rows
  std::vector<float> emb_norms_;   // ... a token's, once it was asked for
  void muse_settle(Resid& r);
  float* muse_attn(const Layer& L, Resid& r, const Rows& R);
  float* muse_ffn(const Layer& L, int l, Resid& r, const Rows& R);
  DBuf muse_layers(DBuf x, Rows& R, const float** at, DBuf& dsum);
  void gemma_check();
  void gemma_rope();
  void load_gemma_layer(int l, Layer& L);
  void gemma_rows(Rows& R);        // the pass's cos / sin, embedding factors
  void gemma_embed(const Rows& R, float* x);
  DBuf gemma_layers(DBuf x, Rows& R, const float** at);
  // NemoChonk (chonk.cpp)
  struct ChonkPair { int slot, pos, tok, row; };  // a row of the pass before (-1: the slot's waiting one) and the token behind it
  std::unique_ptr<Chonk> chonk_;
  void chonk_setup();
  void load_chonk_layer(int l, Layer& L);
  void chonk_load_rest();
  std::vector<Linear*> chonk_lins(Layer& L);
  size_t chonk_page_bytes() const;
  kern::MqaPages chonk_pages(int attn_idx) const;
  void chonk_rows(Rows& R, const std::vector<uint8_t>& keeps);
  void emb_row(int tok, bf16_t* e);
  void chonk_read(ChonkS& r, int n, const float* const* f, const float* const* v, bf16_t* const* y, const ChonkL* idx, bf16_t* z);
  void chonk_lin(const Linear& L, const bf16_t* x, int M, bf16_t* out, const float* norm = nullptr, const float* x32 = nullptr);
  // Of what sums a pass's linears are made (chonk.cpp chonk_parts): as the number of rows has it, a step's, a prompt's
  enum class Sums { Any, Step, Prompt } sums_ = Sums::Any;
  bool apart_ = false;
  std::pair<int, std::vector<int>> part_rows_;  // dumps of a pass in parts: the part, its rows' places in the pass
  std::vector<std::vector<int>> chonk_parts(const std::vector<Item>& items) const;
  std::vector<float> chonk_apart(const std::vector<std::vector<int>>& parts, const std::vector<Item>& items, int K, std::vector<Cand>* cands);
  void chonk_prompt(const Linear& L, const QAct& q, int M, void* out, int64_t ldo, kern::OutMode mode);
  bool chonk_step(const Linear& L, const QAct& q, int M, void* out, int64_t ldo, kern::OutMode mode, bool capped = false);
  void chonk_rows16(const Linear& L, const bf16_t* x, int M, void* out, kern::OutMode mode);
  bool chonk_up(const Linear& L, const QAct& q, int M, bf16_t* out);
  void chonk_half(const Linear& up, const Linear& down, const bf16_t* x, int M, bf16_t* out);
  DBuf chonk_gdp(const Layer& L, const bf16_t* y, const Rows& R);
  DBuf chonk_attn(const Layer& L, const bf16_t* y, const bf16_t* z, const Rows& R);
  void chonk_layer(const Layer& L, int parts, int e, ChonkS& r, const Rows& R);
  DBuf chonk_layers(Rows& R);
  void chonk_after(const std::vector<Item>& items, const std::vector<int>& r0, const std::vector<uint8_t>& keeps);
  void chonk_last(const std::vector<std::pair<int, int>>& v, const DBuf& rows);
  void chonk_pairs(const std::vector<ChonkPair>& v, const DBuf& rows, DBuf* out);
  void take_draft_pages(const std::vector<Guess>& d, int depth);
  void chonk_runs();
  std::vector<int> chonk_best(const DBuf& h, const std::vector<int>& at, std::vector<float>* sure = nullptr);
  void chonk_page_copy(int from, int to);
  size_t chonk_snapshot_bytes() const;
  void chonk_snapshot(int s, uint8_t* host, bool save);
  // The residual and the output of the sublayer before, which waits for its norm and its place in the residual until the next linear reads that (one step then,
  // rt::seg_quant_post) or somebody else does (gemma_settle)
  struct Resid {
    int M = 0;
    float* x = nullptr;
    const float* o = nullptr;      // the waiting output, its norm's weights, the factor behind it
    const DBuf* w = nullptr;
    float s = 1.f;
    DBuf buf[2];                   // outputs, a new residual behind each
    // where this sublayer writes, asked for once its input is taken (nothing waits, x is where it stays): the buffer x is not in, since the next
    // prologue puts the new residual behind this output while others still read x
    float* out() const {
      if (o) FAIL("internal: a sublayer's output is still waiting");
      const float* const b = buf[0].as<float>();
      return buf[x >= b && x < b + buf[0].size() / 4 ? 1 : 0].as<float>();
    }
  };
  void gemma_settle(Resid& r);
  void gemma_in(QAct& qa, Resid& r, const DBuf* w, const DBuf& pack, const Linear& L);  // quant_act of the residual for L, behind norm w (null: none)
  // (each returns its output, r.out())
  float* gemma_attn(const Layer& L, Resid& r, const Rows& R);
  float* gemma_ffn(const Layer& L, Resid& r, const Rows& R);
  void lin_gelu(const Linear& L, const QAct& qa, int M, bf16_t* out, kern::Layout ol);  // lin_swiglu with the GELU gate
  void dump_rows(int l, const float* x, int M);
  struct RopeTab;                  // cos / sin rows, kept
  std::shared_ptr<RopeTab> rtab_;
  Tap tap_;                        // of a pass of hidden()
  int pos0_ = 0;
  // out_zero: out is taken as zero (the MoE combine stores; a dense FFN zeroes it first)
  void ffn(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, const Rows& R,
           bool out_zero = false);
  // Qwen4: mixed sublayer input from the streams (+ injection weights when hc.inj)
  // o: the last sublayer's output, injected into the streams x first (with inj, which then becomes this one's)
  void hc_in(const Hc& hc, float* x, int M, float* mixed, float* inj, const float* o);
  void ple(Layer& L, float* x, const Rows& R);
  // y = lin(x) for M rows; GEMV for small M, WMMA GEMM otherwise
  // (bias false: without L.bias where that is a step of its own, by_gemv: the caller adds it)
  void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode, bool bias = true);
  bool in_blocks_ = false;  // a GGUF file with matrices that stay in its block formats
  bool pack(Linear& L, bool swiglu, bool head = false, int layer = -1);
  // the audio decoder beside the layers (drama.cpp)
  struct Tower;
  struct FramePass;
  std::shared_ptr<Tower> tower_;
  FramePass* frames_ = nullptr;    // of a pass of forward_frames
  int tower_layers() const;
  void load_tower();
  Linear frame_head();
  void rows16(const std::string& name, int64_t r0, int64_t n, uint16_t* out) const;
  void frame_rows(Rows& R, const std::vector<int>& item_r0);
  void frame_embed(int m, bf16_t* e) const;
  void tower_pass(const float* x, Rows& R);
  bool packed_ = false;  // some dense layers' weights lie in 12 bits (Linear::pk)
  void lin_swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo, kern::Layout ol = kern::Layout::Rows);
  WT act(const StagePrec& p, const Linear& L) const { return p.act(L.wt); }

  // Layers that run several times (loop.cpp): the layers in the order they run, each visit's place in the pools, whether a round begins there
  struct Visit { int l = 0, attn = -1, lin = -1; bool enter = false; };
  struct LoopIn {
    Linear proj;
    DBuf scale, decay, table;      // [H], [H] fp32; the first states by position [rows][H] bf16
    DBuf w;                        // what the pass's first round wrote [M][H]
    int rows = 0;
  };
  std::vector<Visit> visits_;
  struct Trial {
    int slot = -1, start = 0, n = 0;
    DBuf conv, rec;                // [linear layers] the slot's states before it
    std::vector<DBuf> mz, ab;      // the layers' inputs of the recurrence
  };
  std::unique_ptr<Trial> trial_;
  void tap_rows(int visit, const float* x, int M);
  // the recurrence of a linear layer over n rows of one sequence (mixed [q | k | v | z], ab the gates), its output to rows r0 .. of out
  void delta_rows(const Layer& L, const bf16_t* mixed, const bf16_t* ab, int n, int slot, bf16_t* out, kern::Layout ol, int r0);
  friend class Drafter;
  std::unique_ptr<LoopIn> loop_;
  void loop_load();
  void loop_enter(float* x, bool first, const Rows& R);
  Config c_;
  LoadOpts o_;
  std::unique_ptr<Source> src_;
  std::unique_ptr<Adapters> lora_;
  std::unique_ptr<GgufModel> gg_;  // a GGUF file (gguf_model.h)
  std::unique_ptr<GgufModel> gq_;  // ... of a Gemma or Muse Glimmer, whose rows of the table get a factor (gemma.cpp, muse.cpp): the matrices alone
  std::vector<float> gg_rows_;  // table rows of a long pass on their way to the card
  std::vector<Layer> layers_;
  DBuf final_norm_;
  Linear lm_head_;
  // embeddings (host, from the mapping)
  const uint8_t* emb_ = nullptr;
  size_t emb_bytes_ = 0;
  std::thread emb_pre_;  // reads the embedding table into the page cache after load
  std::atomic<bool> emb_stop_{false};
  bool emb_i8_ = false;
  DT emb_dt_ = DT::BF16;  // of a plain transformer's table (bf16, fp16, fp32: rounded to bf16 row by row)
  Linear heads_of(const std::vector<std::string>& parts, const std::shared_ptr<std::vector<int>>& to, const WConv& conv);  // drama.cpp: row r of the stack goes to to[r]
  bool as_published_ = false;  // a GGUF file whose tensors are the published ones, rows, norms and rates (audio.cpp's)
  int emb_gg_ = -1;       // a GGUF file's table: its type (gg_: read there), and its own scale
  float emb_gain_ = 1.f;
  const StoredForm* emb_form_ = nullptr;  // a table whose codes and scales lie apart (models/stored_forms.h)
  int emb_group_ = 0;  // ComfyUI convrot: rows stored Hadamard-rotated with this group
  std::vector<float> emb_scale_;
  std::vector<uint16_t> emb_own_;  // the table with what merged adapters change of it
  // state
  std::vector<Slot> slots_;
  // paged K / V pools [attn layers][pages][kv_heads][page][head_dim] (V transposed per page), page table [slots][maxp]
  // ... or in RAM (LoadOpts::kv_ram)
  struct RamPool {
    ~RamPool();
    void take(size_t n);
    uint8_t* p = nullptr;
    size_t n = 0;
  };
  RamPool kram_, vram_;
  uint8_t* kv_base(bool v) const { return kram_.p ? (v ? vram_.p : kram_.p) : const_cast<uint8_t*>((v ? vpool_ : kpool_).as<uint8_t>()); }
  DBuf kpool_, vpool_, d_ptab_;
  DBuf d_attn_sync_;  // decode attention split-merge counters [slots][kv_heads] (kern::AttnDecA::sync), kept zero
  DBuf d_gdn_sync_;   // GDN decode slice / conv-state counters [slots][lin_nv + lin_nk] (kern::GdnDecA::sync), kept zero
  int64_t npages_ = 0;
  int n_full_ = 0;             // layers with a K / V pool of all positions
  int full_kv() const { return c_.gemma() ? c_.gm.full_kv : c_.kv_heads; }   // K / V heads and head width of those layers
  int full_dim() const { return c_.gemma() ? c_.gm.full_dim : c_.head_dim; }
  size_t full_page_bytes() const { return (size_t)full_kv() * kern::kv_page_bytes(full_kv_fmt(c_, o_), full_dim()); }  // a page of one of them, of K or of V
  int own_full() const;
  int maxp_ = 0;
  // Windowed layers (window.cpp): a pool of pages of their own, [layers][pages], the pages at their absolute places in a page table of its own.
  // A slot holds those its next token can see; the others go back after every pass
  struct WinKind {
    int window = 0, layers = 0, kv_heads = 0, D = 0;
    int64_t np = 0;
    DBuf k, v, ptab;
    std::vector<int> free, ref, dirty_idx, dirty_val;
  } win_;
  void win_kind();
  int place_kv();
  int win_hold() const;            // pages a sequence holds between passes
  size_t win_page_bytes() const;
  size_t win_min_bytes() const;
  int64_t win_alloc(size_t room, size_t page_b, int64_t np);
  void win_log() const;
  int win_needed(const Slot& s, int n) const;
  void win_take(int s, int n);
  void win_send(Rows& R);
  void win_slide(Slot& s, int len);
  void win_unref(int p);
  void win_free(Slot& s);
  void win_restore(int s, int n, const std::vector<int>& pages, int first);
  bool evict_lru(int keep);
  kern::KvPages kv_of(const Layer& L) const;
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
    uint64_t key = 0;         // what they are besides (prefix_lookup)
    std::vector<int> pages;   // ceil(n / page) pages, one reference each
    std::vector<int> wpages;  // ... of the windowed layers: page wfirst and on
    int wfirst = 0;
    int buf = -1;             // state snapshot buffer
    std::vector<float> lora;  // the sequence's
    std::vector<NgramTable::Ctx> ngram;  // each n-gram layer's previous tokens
    uint64_t used = 0;        // LRU clock
    int64_t t = 0;            // when that was (ns)
    uint64_t id = 0;          // unique over the run (entry indices are reused)
  };
  std::vector<Prefix> prefix_;
  int pmax_ = 0;                  // entry cap (--prefix-ram-gb, else 1024)
  double phit_rate_ = 0;          // restores per second (EWMA)
  int64_t phit_t_ = 0;
  double pfill_tps_ = 0;          // prompt tokens per second (EWMA of the passes that only prefill)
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
  size_t state_b_ = 0;          // a snapshot: one sequence's state besides K / V
  uint64_t prefix_clock_ = 0;
  bool prefix_on_ = false;
  PrefixStats pst_;
  void prefix_init();
  void prefix_drop(int e);
  void state_copy(int s, int n, uint8_t* host, bool save);  // slot s's state after n tokens <-> host buffer (st_main)
  DBuf owe_;               // [lin layers][slots][nv][kern::gdn_owe_kb(owe_p_) KB]
  int owe_p_ = 0;          // 0: every step writes the states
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
  // A layer's matrices take turns in VRAM by themselves where the order of a pass is that simple (cut_ 3: the mixer's, gate and up, down): what streams needs two slots of the largest unit, and a
  // whole layer is a large one. hold: part k of layer l is read from now on, the part before no more; let_go: the layer's last one neither
  int cut_ = 1;
  void hold(int l, int k);
  void let_go(int l);
  int held_ = -1;
  std::vector<Linear*> unit_lins(int u);
  bool streams(int l) const;       // any part of the layer
  std::vector<size_t> dense_bytes(bool packing) const;  // each dense layer's streamable weights on the GPU (from the headers)
  Hc mixer_;                       // Qwen4 final hyper-connection mixer
  std::vector<float> inv_freq_;
  float rope_mscale_ = 1.f;  // the factor on cos and sin (YaRN)
  bool warned_qsa_ = false;
  std::string dump_;
  struct Soft {
    int n = 0;                 // rows
    bool two = false;          // they see each other both ways
    int stands = -1;           // the token in their place
    std::vector<uint16_t> rows;  // empty: not there yet
    std::vector<std::vector<uint16_t>> deep;
  };
  std::map<int, Soft> soft_;   // first row's number -> the rows (id = -1 - number)
  const Soft* soft_of(int id, int* row) const;  // the rows a token id below 0 is one of, and which
  int soft_next_ = 0;
  bool prof_on_ = false;
  std::map<std::string, std::pair<double, int64_t>> prof_;
  Timer prof_t_;
  void prof(const char* name);  // close the section that ends here
};

}  // namespace korat::llm
