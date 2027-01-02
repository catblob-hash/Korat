// Book-keeping of the rows of one forward pass (Model::forward_impl; gemma.cpp, window.cpp).
#pragma once
#include <array>
#include <cstring>
#include <memory>
#include <vector>
#include "llm/model.h"
#include "runtime/datapath/copy.h"

namespace korat::llm {

// (spec.cpp) of a pass with runs, the rows its states have not taken yet: each Gated DeltaNet layer's projections and gates, the n-gram layer's
struct Model::RunLog {
  int M = 0;               // rows of the pass
  std::vector<DBuf> mz;    // a layer's projections [M][C + VD], behind them its gates [M][2 nv]
  std::vector<DBuf> gvn;
};

struct Model::Rows {
  int M = 0, nd = 0;  // rows; decode rows are [0, nd): one of each decode item [0, n1), then those of the runs
  int n1 = 0;
  std::vector<int> tok, pos, slot;
  std::vector<int> turn;  // M-RoPE: [M][3], the positions the angles come from
  struct Seg {
    int slot, r0, n, start;
  };
  std::vector<Seg> pre;   // prefill chunks (rows [r0, r0 + n))
  std::vector<Seg> runs;  // runs (within [n1, nd))
  std::shared_ptr<RunLog> log;
  int next = 0;           // the next-token layer: rows of tokens behind the pass's (d_emb, behind the M)
  // the pass's small inputs: gathered on the host, one copy to the device (nine copies cost a one-row decode step
  // ~0.2 ms). put() before send(), the views hold device pointers after it
  struct View {
    size_t off = 0;
    const DBuf* b = nullptr;
    template <class T> T* as() const { return (T*)(b->as<char>() + off); }
  };
  template <class T> T* room(View& v, size_t n) {  // valid until the next put() / room()
    v.off = host.size();
    v.b = &dev;
    host.resize((v.off + n * sizeof(T) + 63) / 64 * 64);
    return (T*)(host.data() + v.off);
  }
  template <class T> void put(View& v, const std::vector<T>& a) {
    T* p = room<T>(v, a.size());
    if (!a.empty()) memcpy(p, a.data(), a.size() * sizeof(T));
  }
  void send() {
    dev = DBuf(std::max<size_t>(host.size(), 1));
    if (!host.empty()) h2d(dev.get(), host.data(), host.size());
  }
  // (a long prompt's rows are tens of megabytes: the memory is that of the pass before, and nobody clears what is written over)
  struct Bare : std::allocator<uint8_t> {
    template <class U> struct rebind { using other = Bare; };
    template <class U> void construct(U*) {}
    template <class U, class V> void construct(U* p, V&& v) { *p = v; }
  };
  std::vector<uint8_t, Bare> host;
  Rows() { host.swap(spare()), host.clear(); }
  ~Rows() {
    if (host.capacity() > spare().capacity()) host.swap(spare());
  }
  static std::vector<uint8_t, Bare>& spare() {
    static thread_local std::vector<uint8_t, Bare> v;
    return v;
  }
  DBuf dev;
  bool owe = false;       // Model::owes: d_owe is kern::GdnDecA::owe
  int owe_first = 0;      // the slot its slots are told from
  bool owe_all = false;   // ... and the rows' are all from there on
  View d_owe;
  View d_slot, d_pos, d_len, d_hi, cs, d_r0;  // d_r0: first row of each row's item
  View d_emb, d_lrows;                        // token embeddings (bf16), rows the head reads
  int max_dec_len = 0;    // of the rows [0, n1)
  bool sparse = false;    // every row chooses its keys (QSA): nothing reads all of them
  // QSA (the same for every attention layer of the pass): positions that complete an index group (slot, group, the
  // item's start, its first row), rows in the incomplete tail group (row, slot, position), and the rows that select
  // (row, slot, position; mg = the most groups of any)
  View q_gs, q_gg, q_gst, q_gr0, q_tr, q_ts, q_tp, q_sr, q_ss, q_sp;
  int q_ng = 0, q_nt = 0, q_rs = 0, q_mg = 0;
  // n-gram embedding state: per item its slot, first row and rows
  View p_ss, p_sr, p_sn;
  int p_n = 0;
  View pt_idx, pt_val;  // new pages for the device page table (pt_n of them)
  int pt_n = 0;
  View wt_idx, wt_val;  // ... of the windowed layers' (window.cpp)
  int wt_n = 0;
  View d_next;            // ... per row the embedding row of the token behind it
  View d_drow;            // DeepStack: the rows that get something, and what (layer after layer)
  std::vector<View> d_deep;
  int n_deep = 0;
  // Gemma (gemma.cpp): cos / sin of the layers without a window (cs: of those with one), the rows' embedding factors
  View cs_full, d_escale;
  View d_ident;               // 0, 1 .. (the fp32 rows of a GGUF table to their place)
  // K / V in four bits, heads of 256 (Model::four_*): the pages a pass writes, in bf16, before they are packed; its rows' places in them, their number, page numbers 0, 1 ..
  View d_wpos, d_wpage, d_wslot;
  int w_pages = 0, w_run = -1;
  DBuf rows32;                // ... those rows, where a pass has many
  // NemoChonk (chonk.cpp): the runs of the delta products, the rows that choose their keys (a place each, or -1), the places' keys, tiles of four places (slot, keys)
  View ck_runs, ck_sel, ck_len, ck_tile;
  int ck_nruns = 0, ck_tiles = 0, ck_most = 0, ck_longest = 0;
};

RowPlace llm_place(RowPlace::Kind k = RowPlace::Keep);  // how a matrix of a language model's layers lies (model.cpp)
// the K best of n rows of logits (model.cpp); rows [m0, m0 + n) of prepared activations
void best_rows(const float* x, int64_t ldx, int n, int V, int K, float* val, int* idx, int M);
void act_rows(QAct& v, const QAct& qa, int m0, int n);
// small bf16-weight linears on bf16 rows (model.cpp)
void lin_bf16(const Linear& L, const bf16_t* x, int64_t ldx, int M, void* out, int64_t ldo, kern::OutMode mode);

// a linear's rows run on the decode kernels, which know no bias (model.cpp)
bool by_gemv(const Linear& L, kern::DT xt, int M, bool swiglu = false);
void hadamard_inplace(float* v, int K, int G);

// the matrix behind the last norm, as a language model has it: rows filled up to whole tiles, bf16 in 12 bits where they fit; and the rows [r0, r0 + n) of it, whole tiles, that hold the
// tokens [lo, lo + count): they stay the head's where they need not be made anew (model.cpp)
Linear head_of(const SafeTensors& st, const std::string& name, const StagePrec& prec);
Linear head_rows(const Linear& head, int lo, int count, int& r0, int& n);

}  // namespace korat::llm
