// The layers of an ordinary transformer (RMSNorm, attention with heads of any width arch/llm_dims.h takes, SwiGLU) over rows on the card,
// for models whose input rows are no token embeddings and whose output is no vocabulary: the talker of a speech model, the small
// network inside its audio frames (models/depth_loop.h). The rows of a pass belong to sequences with paged K / V caches of their own.
// The kernels are those of the language-model engine (src/llm); in an open rt::SegScope the passes of a step queue as its stages.
#pragma once
#include <string>
#include <vector>
#include "arch/llm_win.h"
#include "models/layers.h"

namespace korat {

class PlainNet {
 public:
  struct Cfg {
    int H = 0, layers = 0, heads = 0, kv_heads = 0, D = 0, ffn = 0;
    float eps = 1e-6f;
    bool qk_norm = true;
    double theta = 1e6;
    std::vector<float> inv_freq;  // [D / 2]; empty: 1 / theta^(2 i / D)
    int window = 0;               // a row sees itself and the window - 1 before it (arch/llm_win.h); 0: all
    // biases of q, k, v, o_proj and down_proj where the file has them. What o_proj and down_proj add to a row goes onto it behind the norm that reads the row next, so
    // the last layer's is still missing when run() is done: last_norm() adds it (project() does not). H at most 2048
    bool biases = false;
    // GPT-2: LayerNorms with their shift, a feed-forward without a gate (the tanh GELU), biases everywhere, no rotation: its positions are in the rows. Names <prefix>h.N.{ln_1,
    // attn.c_attn, attn.c_proj, ln_2, mlp.c_fc, mlp.c_proj}, <prefix>ln_f, its matrices [inputs][outputs]
    bool gpt2 = false;
    bool feeds = false;           // feed() too: every layer's k and v rows a second time
  };
  // rows of a pass, those that are a sequence's only row first. Device pointers written before the launch
  struct Rows {
    int M = 0, nd = 0, max_len = 0;                 // rows, decode rows, the longest of len
    const int *slot = nullptr, *pos = nullptr;      // [M]
    const int* len = nullptr;                       // [nd]: keys a decode row sees, its own with them
    const float* cs = nullptr;                      // [M][D / 2] (cos, sin)
    struct Seg { int slot, r0, n, start; };
    std::vector<Seg> pre;                           // the other rows: runs of a sequence's
  };

  // names: <prefix>layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj},
  // <prefix>norm
  void load(const SafeTensors& st, const std::string& prefix, const Cfg& c, const StagePrec& prec);
  bool loaded() const { return !layers_.empty(); }
  const Cfg& cfg() const { return c_; }
  size_t bytes() const { return bytes_; }
  const float* norm() const { return norm_.as<float>(); }  // the last norm's weights

  // K / V pages for `slots` sequences of up to `cap` rows, `pages` of them at first (more are made when they run out: kept rows are copied)
  void open(int slots, int cap, int pages);
  int cap() const { return maxp_ * kern::KV_PAGE; }
  size_t page_bytes() const { return (size_t)c_.layers * 2 * c_.kv_heads * c_.D * kern::KV_PAGE * 2; }
  void take(int slot, int len);  // the slot holds pages for `len` rows
  void drop(int slot);
  void slide(int slot, int len);  // (a window) gives back the pages that no row from position `len` on sees
  // the page table as the passes read it: [slots][pages a slot], to be uploaded with a pass's rows, then named here
  const std::vector<int>& table() const { return tab_; }
  void at(const int* table) { d_tab_ = table; }

  void rope(int pos, float* cs) const;                      // [D / 2] (cos, sin)
  // x [M][H] fp32: every layer added in place. ln2: norms in front of the feed-forwards other than the file's, one a layer
  void run(float* x, const Rows& r, const std::vector<DBuf>* ln2 = nullptr) const;
  // K and V of the rows h [M][H] fp32 in every layer's cache, as if h were what each layer reads: context a network is given from outside
  void feed(const float* h, const Rows& r) const;
  void last_norm(float* x, int M, bf16_t* y, int64_t ldy) const;  // y = bf16(the last norm of x)
  // y = lin(norm(x)), M rows; also what a head is
  void project(const Linear& lin, const float* x, int M, void* y, int64_t ldy, kern::OutMode mode) const;
  // y = lin(x) of bf16 rows
  void plain(const Linear& lin, const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode) const;
  Linear linear_of(const SafeTensors& st, const std::string& name, bool bias = false) const;  // in the network's precision, packed as its own
  Linear of_rows(const uint16_t* rows, int N, int K) const;                                      // ... of bf16 rows made here

 private:
  struct Layer {
    DBuf ln1, ln2, qn, kn;
    DBuf qb, ob, db;  // biases
    DBuf s1, s2, ub;  // GPT-2: the norms' shifts, the bias of the feed-forward's first linear (gate_up: that one)
    Linear qkv, o, gate_up, down, kv;
  };
  void cache_rows(const Layer& L, int l, const Rows& r, const void* qkv, int64_t ld, bf16_t* q, kern::KvPages& kv) const;
  void attn(const Layer& L, int l, float* x, const Rows& r) const;
  void ffn(const Layer& L, const DBuf& ln2, float* x, int M) const;
  void norm_into(QAct& qa, DBuf& rows, const Linear& L, const DBuf& w, const DBuf* add, float* x, int M, const DBuf* shift = nullptr) const;
  Linear turned(const SafeTensors& st, const std::string& name) const;  // a matrix stored [inputs][outputs]
  void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) const;
  void grow(int pages);

  Cfg c_;
  StagePrec prec_;
  std::vector<Layer> layers_;
  DBuf norm_, norm_s_;
  size_t bytes_ = 0;
  DBuf k_, v_;  // [layers][pages][kv heads][page][D]
  int pages_ = 0, slots_ = 0, maxp_ = 0;
  std::vector<int> free_, tab_, held_, first_;  // pages; [slots][maxp]; one past a slot's last page, its first
  const int* d_tab_ = nullptr;
};

}  // namespace korat
