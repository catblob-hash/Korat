// DeepSeek-V4.1 (Flash) text model on one RX 9070 XT: weights as released (FP8 E4M3 with 32x32 E8M0 block scales
// for the dense linears, MXFP4 routed experts, bf16 / fp32 small tensors), numerics as the official inference code.
//
// Dense part (attention, mHC, shared experts, routers, engram projections, head) lives in VRAM. Routed experts go
// through the expert data path (experts.h): VRAM cache <- RAM cache <- NVMe store. Engram tables stay on NVMe (24
// rows of 264 bytes per token and engram layer). One sequence, chunked prefill + decode.
#pragma once
#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "core/safetensors.h"
#include "arch/ds4_kernels.h"

namespace korat::ds4 {

struct Config {
  int dim = 5120, layers = 40, vocab = 129280, heads = 64, head_dim = 512, rope_dim = 64, q_lora = 1280;
  int o_groups = 8, o_lora = 1024, window = 128;
  int experts = 384, topk = 6, inter = 2304;
  float route_scale = 1.5f, swiglu_limit = 10.f, eps = 1e-20f;
  std::vector<int> ratio;  // per layer
  std::vector<int> kv_src, idx_src;
  int cand_src = 20, cand_blocks = 2048, cand_bs = 8;
  int idx_heads = 32, idx_dim = 128, idx_topk = 512;
  int hc = 4, sinkhorn = 20;
  float hc_eps = 1e-6f;
  double rope_theta = 10000, compress_theta = 160000, rope_factor = 16;
  int orig_seq = 65536, beta_fast = 32, beta_slow = 1;
  std::vector<int> engram_layers;
  int bos = 0, eos = 1;
  bool is_kv_src(int l) const;
  bool is_idx_src(int l) const;
};
Config load_config(const std::string& hf_dir);

// HF checkpoint: index json in hf_dir, shards in shard_dir
class Ckpt {
 public:
  Ckpt(const std::string& hf_dir, const std::string& shard_dir);
  bool has(const std::string& n) const { return map_.count(n) > 0; }
  const SafeTensors& file(const std::string& n) const;
  const TInfo& info(const std::string& n) const { return file(n).info(n); }
  const uint8_t* data(const std::string& n) const { return file(n).data(n); }
  DBuf upload(const std::string& n) const;           // raw bytes
  std::vector<float> f32(const std::string& n) const; // bf16 / f32 -> f32 (host)
  DBuf upload_f32(const std::string& n) const;
  const std::string& shard_dir() const { return sdir_; }
  // free every open shard's small-tensor cache (a layer shard's 1152 expert scales are 424 MB; nothing reads them
  // through data() after the model is loaded)
  void release_small() const {
    for (auto& kv : files_)
      if (kv.second) kv.second->release_small();
  }

 private:
  std::string sdir_;
  std::map<std::string, std::string> map_;
  mutable std::map<std::string, std::unique_ptr<SafeTensors>> files_;
};

struct Lin {
  DBuf w, s;
  kern::ds4::W d;
};

class Experts;
class Engram;

struct RunOpts {
  int layers = 0;           // 0 = all
  int first_layer = 0;      // layer-range mode: start here, input from <input>.h.f32 / <input>.pre.f32
  std::string input;
  int max_ctx = 16384;
  int chunk = 512;          // prefill chunk (attention pieces of the layer-major prefill)
  int max_prefill = 4096;   // longest prompt prefilled layer-major in one pass
  bool engram = true;
  double expert_vram_gb = 0;  // 0 = what is left
  double expert_ram_gb = 0;   // > 0: RAM tier at most this (else it follows the host's free memory)
  std::string store;        // mx4 store dir ("" = raw shards)
  std::string engram_json;  // hash tables (ds4_ref.py export-engram)
  std::string dump_dir;     // per-layer residual dumps (all rows)
  std::string trace;        // routing trace output file
};

class Model {
 public:
  Model(const std::string& hf_dir, const std::string& shard_dir, const RunOpts& o);
  ~Model();
  const Config& cfg() const { return c_; }
  int len() const { return len_; }
  void reset();
  // append tokens (prefilled in chunks); returns logits of the last row (fp32 [vocab]) when want_logits, plus all
  // rows' logits into all_logits when non-null
  void forward(const std::vector<int>& tokens, std::vector<float>* last_logits, std::vector<float>* all_logits = nullptr);
  int argmax(const std::vector<float>& logits) const;
  Experts& experts() { return *ex_; }
  std::string prof_report();

 private:
  struct Layer {
    int id = 0, ratio = 0;
    bool kv_src = false, idx_src = false, engram = false;
    DBuf attn_norm, ffn_norm, q_norm, kv_norm, sink;
    DBuf hc_fn[2], hc_scale[2], hc_base[2];
    Lin wq_a, wq_b, wkv, wo_a, wo_b;
    Lin c_wkv, c_wgate;
    DBuf c_norm;
    Lin i_wq_b, i_wproj, i_wk;
    DBuf i_knorm;
    Lin gate;
    DBuf gate_bias;
    Lin sh13, sh2;
    Lin e_wkv;
    DBuf e_w;
    // runtime
    DBuf ring;          // [R][512] window KV
    DBuf comp, idxk;    // kv sources: [cmax][512], [cmax][128]
    DBuf craw;          // ratio-2 kv sources: pending raw (kv, score) rows, [2][2][512] fp32
    int comp_len = 0;   // compressed groups written
    int craw_first = -1;  // position of the pending raw row (-1 = none)
  };

  void load_layer(int l, Layer& L);
  Lin load_lin(const std::string& name, bool to_bf16_math = false);
  Lin load_lin_cat(const std::string& a, const std::string& b);
  void run_chunk(const int* toks, int T, bool want_all_logits, std::vector<float>* all_logits,
                 std::vector<float>* last_logits);
  void run_prefill_lm(const int* toks, int T, std::vector<float>* last_logits);
  void write_dumps();
  void layer_fwd(Layer& L, int T);
  void attention(Layer& L, int T);
  void moe(Layer& L, int T);
  void compress_tail(Layer& L, int T, int g0, int ng, bf16_t* lat);
  // one-token decode, fused launches (arch/ds4_dec.hip): the MoE output of a layer is added to the residual streams
  // by the next hyper-connection step (moe_pend_)
  void layer_dec(Layer& L);
  void attention_dec(Layer& L);
  void moe_dec(Layer& L);
  void hc_step(int post, const bf16_t* y, const float* post_prev, const float* comb_prev, const Layer* L, int which,
               float* pre, float* post_o, float* comb, const float* pre_x, const float* w, bf16_t* x, bf16_t* xq,
               bool post_only);
  void engram_rows(Layer& L, int T);
  // linear: x (act-quantised or plain bf16 per the weight) [M][K] -> out bf16 or fp32
  void lin(const Lin& W, const bf16_t* x, int64_t ldx, int M, bf16_t* ob, float* of, int64_t ldo, int xgrp = 0,
           bool add = false);
  void prof(const char* name);
  static constexpr int kHeadRows = 128;  // rows of vocab logits per head launch (logits_)
  void lin_q(const Lin& W, const bf16_t* x, int64_t ldx, int M, bf16_t* xq, bf16_t* ob, float* of, int64_t ldo, int xgrp = 0);
  // dequantised FP8 weights for the GEMM path (prefill), LRU by matrix
  struct DqEnt {
    DBuf buf;
    int64_t last = 0;
  };
  std::map<const uint8_t*, DqEnt> dqc_;
  size_t dqc_bytes_ = 0, dqc_limit_ = (size_t)512 << 20;
  int64_t dqc_tick_ = 0;
  bf16_t* dq_cached(const Lin& Wl);
  void dbg_dump(const char* name, int l, const bf16_t* x, int T, int N);
  void ddump(const char* name, int l, const void* x, size_t bytes);

  Config c_;
  RunOpts o_;
  std::unique_ptr<Ckpt> ck_;
  std::vector<Layer> L_;
  int nl_ = 0;
  DBuf final_norm_;
  Lin head_;
  const uint8_t* emb_ = nullptr;  // host bf16 [vocab][dim] (mapping)
  std::vector<float> freq0_, freq1_;
  DBuf dfreq0_, dfreq1_;
  std::unique_ptr<Experts> ex_;
  std::unique_ptr<Engram> eg_;
  int len_ = 0, R_ = 0, cmax_ = 0, chunk_ = 0;
  int pf_len_ = 0;  // length of the prompt (first forward call): its queries use the official prefill attention layout
  std::vector<int> tokens_;
  // activations (chunk-sized)
  DBuf h_, x_, xq_, y_, yf_, qa_, qr_, qrq_, q_, kv_, ao_, oa_, oaq_, lat_, ikn_, iq_, wt_, score_, tk_, cand_,
      cscr_, gu_, hq_, so_, logits_, part_, pre_mix_, apre_, apost_, acomb_, fpre_, fpost_, fcomb_, ridx_, rw_, emb_d_,
      craw_kv_, craw_sc_, dq_, nexttok_, probs_;
  int nc_ = 0;            // compressed indices per query in tk_ (latest index source)
  int tk_ncomp_ = 0;
  Layer* kvs_ = nullptr;  // latest kv source this forward
  std::vector<int> h_idx_;
  std::vector<float> h_w_;
  std::vector<int64_t> eng_ids_;
  struct EngRows {
    std::vector<int64_t> ids;
    std::vector<uint8_t> w;  // [rows][256] e4m3 then [rows][8] e8m0
    std::future<void> fut;
  };
  std::vector<EngRows> eng_rows_;
  std::vector<int> h_pidx_;
  DBuf pidx_, pw_;
  DBuf rpk_;                // decode routing packed for one D2H: idx [8][k], weights [8][k], predicted idx [8][k]
  int* h_rpk_ = nullptr;    // in pin_ (a forward pass)
  hipEvent_t rev_ = nullptr;
  int prefetch_ = 1;
  bool fixed_experts_ = false;  // KORAT_DS4_FIXED_EXPERTS (timing tests): route every token to experts 0..k-1
  bool dec_fused_ = true;       // KORAT_DS4_DEC=old: one-token steps through the general path
  int hc_slices_ = 20;          // KORAT_DS4_HC_SLICES: 20 = hc_mix_partial's summation order (bit-identical; 40 / 80
                                // sum the mixes in another fp32 order, no faster)
  bool attn_mma_ = true;        // KORAT_DS4_ATTN=scalar: multi-row attention on the per-lane fp32 chains (k_sparse_attn)
                                // instead of WMMA (same roundings, the dot products summed in another order)
  bool dq_path_ = false;        // KORAT_DS4_DQ=1: prefill FP8 linears on dequantised bf16 copies (dq_cached) instead of
                                // kern::gemm DT::FP8B (bit-identical, half the weight bytes, no 512 MB cache)
  bool moe_pend_ = false;
  DBuf h2_, hcs_, cnt_, mixb_;  // ping-pong residual streams, hc_dec scratch, last-workgroup counters, summed mixes
  DBuf asc_;                    // decode attention scores
  kern::ds4::HcFin fin_pend_;   // the last hc step's sinkhorn finish, run by the next GEMV group
  kern::ds4::HcFin take_fin() {
    const kern::ds4::HcFin f = fin_pend_;
    fin_pend_ = kern::ds4::HcFin();
    return f;
  }
  int f0_ = 0;
  int pos_cur_ = 0, maxpf_ = 0;
  int* tk_cur_ = nullptr;
  uint8_t* cand_cur_ = nullptr;
  DBuf hA_, preA_, preB_, fpostA_, fcombA_, xA_, xqA_, yfA_, lgA_, tkA_, candA_;
  std::vector<float> in_h_, in_pre_;
  // dumps
  std::vector<std::vector<float>> dump_h_;
  FILE* trace_ = nullptr;
  int prof_on_ = 0;  // KORAT_PROFILE=1: host sync per section; =2: events on the main stream, no syncs
  std::map<std::string, std::pair<double, int64_t>> prof_;
  Timer prof_t_;
  std::vector<std::pair<const char*, hipEvent_t>> prof_ev_;
  std::vector<hipEvent_t> prof_pool_;
  void prof_start();
  void prof_flush();
  float* h_pin_ = nullptr;   // in pin_ (a forward pass)
  PinnedStage pin_{"DS4 staging"};  // [embeddings / engram rows | decode routing]; the governor's while idle
  size_t pin_bytes_ = 0, rpk_off_ = 0;
};

}  // namespace korat::ds4
