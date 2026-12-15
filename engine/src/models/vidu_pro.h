// Vidu S3 Pro backbone (Shengshu, GensPI/Vidu-S3 avatar-pro / editing-pro): a 29-layer transformer (hidden 4096, 32
// heads of 128) whose video MLP is a GELU MoE (256 experts of 1920, sigmoid top-8 with a selection bias) in every
// layer but the first (dense GELU 24576); the audio (Avatar) and caption streams use dense GELU MLPs of 16320. Follows
// engine/transformer/models/moe_backbone.py and modules/moe.py: Pro RMSNorm (weights multiply the bf16 normalised
// value), Avatar RoPE "exp" (unfused), Editing RoPE "pow" (fused fma), Avatar history keys stored before their norm.
//
// Weights: the official W4A8 export (sign-magnitude int4 in planar K128 bytes, uint8 scales per 16 columns, an fp32
// scale per output channel, fp32 inverse smoothing per input channel; activations int8 per row). The experts (about
// 2.3 GB a layer, 64 GB in all) stay in the checkpoint and are read from NVMe into two VRAM slots one layer ahead of
// the compute, every pass; everything else is resident, the caption weights are read per block when a prompt is
// encoded.
#pragma once
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"
#include "models/vidu_common.h"

namespace korat {

class UploadBatch;

class ViduPro {
 public:
  enum class Task { Avatar, Editing };
  static constexpr int HD = 128, CH = 48;

  ViduPro();
  ~ViduPro();
  static bool is_vidu_pro(const SafeTensors& st);
  void load(const std::string& path, const WConv& conv, WT act, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  Task task() const { return task_; }
  int dim() const { return D_; }
  int layers() const { return L_; }
  int text_dim() const { return TD_; }
  int audio_dim() const { return AD_; }
  size_t bytes() const { return bytes_; }
  std::string mode_desc() const;
  const std::vector<float>& timesteps() const { return ts_; }
  double expert_read_seconds() const { return io_wait_s_; }

  void reset();

  // ---- Editing (moe_backbone.py, task editing): as ViduMini ----
  void edit_prefill(const float* caption, int Lc, const std::vector<const float*>& refs,
                    const std::vector<std::pair<int, int>>& ref_grids, int gh, int gw);
  void edit_chunk(const float* source, const float* noise, float* out);

  // ---- Avatar: as ViduMini; references join the next pass ----
  void avatar_prompt(const float* caption, int Lc);
  void avatar_refs(const std::vector<const float*>& refs, const std::vector<std::pair<int, int>>& grids);
  void avatar_prefill(const float* head, int gh, int gw, const float* audio);
  // body chunk -> out fp32 [3 * gh * gw][48]
  void avatar_chunk(const float* audio, const float* noise, float* out);
  int chunk_index() const { return chunk_; }

 private:
  struct W4 {  // a W4A8 linear (or a bf16 one in `lin`)
    int N = 0, K = 0, Kp = 0;
    DBuf w, gs, cs, inv;
    Linear lin;
    size_t bytes() const { return w.size() + gs.size() + cs.size() + inv.size() + lin.bytes(); }
  };
  struct Mlp { W4 fc1, fc2; };
  struct Router { Linear proj; DBuf gate, bias; };
  struct Block {
    W4 xqkv, xproj, aqkv, aproj;
    Mlp amlp, dense;
    Router router;
    std::array<TInfo, 8> ex{};  // experts fc1 weight / group_scale / channel_scale / inv_smooth, fc2 the same
    bool moe = false, last = false;
    DBuf qn, kn, aqn, akn, remb;
    DBuf xmod, amod, cmod;
  };
  struct CStream { W4 qkv, proj; Mlp mlp; DBuf qn, kn; };
  using KV = vidu::KvRows;
  struct Chunk {
    std::vector<KV> v, a;  // per layer: video K / V (Editing: normalised or rotated; Avatar: raw), Avatar raw audio
    int frames = 0;
  };
  struct Slot;
  using Rope = vidu::Rope;

  W4 load_w4(const SafeTensors& st, const std::string& name);
  void load_c(const SafeTensors& st, int l, CStream& c);
  void precompute_mod(const SafeTensors& st);
  void w4(const W4& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  void small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  void mlp_dense(const Mlp& m, const bf16_t* x, int M, bf16_t* out);
  void x_mlp(int l, const bf16_t* x, int M, bf16_t* out);
  void moe(int l, const bf16_t* x, int M, bf16_t* out);
  void embed(const Linear& lin, const DBuf& nw, const float* in, int M, int K, DBuf& out);
  void head(DBuf& qkv, int r0, int M, const DBuf& nw, const Rope* r, int rt0, bool fused, const DBuf* seg, const bf16_t* add,
            int64_t add_ts, bf16_t* raw, int which, bool audio);
  void keys_from_raw(const bf16_t* src, int n, const DBuf& nw, const Rope& r, int r0, bool audio, const bf16_t* add, bf16_t* dst);
  void attend(const bf16_t* q, int64_t q_ts, int M, const bf16_t* ka, const bf16_t* va, int na, const bf16_t* kb, const bf16_t* vb,
              int64_t b_ts, int nb, bf16_t* o);
  void gather(const std::vector<std::pair<const bf16_t*, int>>& ks, const std::vector<const bf16_t*>& vs, int& n);
  void resid(DBuf& x, int r0, int M, const bf16_t* y, const bf16_t* g);
  void final_out(const DBuf& x, int M, int step, float* v);
  void caption_pass(const float* caption, int Lc, bool editing_refs);
  void push(Chunk&& c);
  // before a chunk of M rows: VRAM for its K / V and work buffers (cached chunks move to host memory if short)
  void room(int M);
  // experts: fetch(l) starts reading layer l into its slot (after the slot's last use), acquire(l) waits for it
  void fetch(int l);
  const uint8_t* acquire(int l);
  void release(int l);
  int next_moe(int l) const;
  // Avatar
  void audio_pass(const float* audio, int A, std::vector<KV>& akv, std::vector<KV>& hist, Chunk& cur);
  void avatar_eval(const float* video, int F, int step, const std::vector<KV>& akv, const std::vector<KV>& hist, Chunk* cur,
                   float* vel);

  bool loaded_ = false;
  std::string path_;
  Task task_ = Task::Editing;
  WConv conv_;
  WT act_ = WT::I8;
  int D_ = 0, H_ = 0, L_ = 0, TD_ = 0, AD_ = 0, E_ = 0, TOPK_ = 0, FX_ = 0;
  double interp_ = 1.0;
  std::vector<float> ts_;
  int sink_chunks_ = 1, window_chunks_ = 6;
  size_t bytes_ = 0;

  Linear patch_, a_embed_, c_embed_, fin_;
  DBuf patch_n_, a_embed_n_, fin_scale_;
  std::vector<Block> blocks_;
  size_t ex_off_[8] = {}, ex_bytes_ = 0;
  int ex_kp1_ = 0, ex_kp2_ = 0;
  std::unique_ptr<SafeTensors> st_;  // kept open for the expert reads
  std::unique_ptr<Slot> slot_[2];
  double io_wait_s_ = 0;

  int gh_ = 0, gw_ = 0, chunk_ = 0;
  std::vector<KV> cap_, ref_;
  datapath::Offload kvout_{"Vidu Pro K/V"};  // cached K / V that left VRAM (before cache_: outlives it)
  std::vector<Chunk> cache_;
  // Avatar references waiting for the next pass (tokens fp32 device, grids)
  DBuf ref_tokens_;
  std::vector<std::pair<int, int>> ref_grids_;
  bool refs_pending_ = false;

  DBuf qbuf_, sbuf_, t1_, t2_, t3_, t4_, t5_, ak_, av_, wk_, rbuf_;
};

}  // namespace korat
