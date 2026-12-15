// Vidu S3 Mini backbone (Shengshu, GensPI/Vidu-S3 avatar-mini / editing-mini): a dense 24-layer transformer
// (hidden 4096, 32 heads of 128, SwiGLU 10880) that generates Wan2.2 latents (48 channels, 16x) chunk by chunk with a
// rolling KV cache. Three token streams share each block's attention: video (x_*), audio (a_*, Avatar only) and
// caption (c_*, T5Gemma hidden states). Follows engine/transformer/models/dense_backbone.py and modules/dense.py:
// bf16 residual streams with sandwich RMSNorms (eps 1e-6), modulation tables per timestep precomputed at load,
// per-axis split-half RoPE (base 256; Avatar "exp2", Editing "pow" frequencies).
//
// Weights: the official INT8 export (`weight` int8 [N, K] + `weight_scale` fp32 [N, K / G], groupwise W8A8, run natively
// with activations A int8 or dequantised to bf16 for A bf16) or the bf16 export (engine conversions per WConv).
#pragma once
#include "runtime/datapath/stream.h"
#include <array>
#include <string>
#include <utility>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"
#include "models/vidu_common.h"

namespace korat {

class ViduMini {
 public:
  enum class Task { Avatar, Editing };
  static constexpr int HD = 128, CH = 48;

  // true for a Vidu S3 Mini backbone checkpoint (folder with config.json, index.json or safetensors file)
  static bool is_vidu_mini(const SafeTensors& st);
  // path: model.safetensors.index.json (or a single safetensors file); task from the checkpoint (a_* tensors)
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
  // Euler timesteps (ascending from 0 = clean to 1 = noise) the modulation tables were built for
  const std::vector<float>& timesteps() const { return ts_; }

  void reset();  // a new video: drops the KV cache and the conditions

  // ---- Editing (dense_backbone.py infer_editing) ----
  // caption: [Lc][text_dim] fp32 (the masked T5Gemma rows); refs: reference latent frames as tokens [h * w][48] fp32
  // (one or two), their grids; gh x gw: the video latent grid. Device pointers.
  void edit_prefill(const float* caption, int Lc, const std::vector<const float*>& refs,
                    const std::vector<std::pair<int, int>>& ref_grids, int gh, int gw);
  // one latent frame: source tokens [gh * gw][48], noise [gh * gw][48] -> out [gh * gw][48] (fp32, device)
  void edit_chunk(const float* source, const float* noise, float* out);

  // ---- Avatar (infer) ----
  // the caption for the next chunks (conditions cached until it changes)
  void avatar_prompt(const float* caption, int Lc);
  // identity references (up to 3 latent frames, tokens [h * w][48]); empty: none
  void avatar_refs(const std::vector<const float*>& refs, const std::vector<std::pair<int, int>>& grids);
  // head chunk: the portrait latent [gh * gw][48] and its 8 audio rows [8][audio_dim] (DAC 64 | wav2vec2 768)
  void avatar_prefill(const float* head, int gh, int gw, const float* audio);
  // body chunk: 25 audio rows, noise [3 * gh * gw][48] -> out (bf16-rounded latents as fp32) [3 * gh * gw][48]
  void avatar_chunk(const float* audio, const float* noise, float* out);
  int chunk_index() const { return chunk_; }

 private:
  // one linear: the official grouped int8 (G > 0) or an engine Linear
  using VLin = vidu::I8Lin;
  struct Stream {  // one token stream's weights in a block
    VLin qkv, proj, fc1, fc2;
    DBuf qn, kn;  // q / k RMSNorm weights fp32 [128]
    bool has_proj = true, has_mlp = true;
  };
  struct Block {
    Stream x, a, c;  // c loaded on demand (caption prefill)
    DBuf xmod;  // bf16 [nsteps][4][D]: scale (1 + s), tanh gate, mlp scale, tanh mlp gate
    DBuf amod, cmod;  // bf16 [4][D]
    DBuf remb;  // Avatar identity embeddings bf16 [RE][128]
  };
  using KV = vidu::KvRows;  // [n][H][D] bf16
  using Rope = vidu::Rope;

  void load_stream(const SafeTensors& st, const std::string& b, const char* p, Stream& s, bool proj, bool mlp, bool conv_ok);
  // device bytes of a block's x / a stream weight matrices as load_stream places them (an upper bound)
  size_t unit_bytes(const SafeTensors& st, const std::string& b, const char* p) const;
  struct UnitSrc;  // one stream kind's units for the data path's stack
  // around each block's use of its x (audio false) / a stream: the streamed units' weights in their slot
  void acquire(int l, bool audio);
  void release(int l, bool audio);
  VLin load_vlin(const SafeTensors& st, const std::string& name, bool conv_ok);
  void precompute_mod(const SafeTensors& st);
  void vlin(const VLin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  void small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  Rope video_rope(const std::vector<std::array<int, 3>>& grids, int start, bool pinned) const;
  Rope temporal_rope(int start, int len) const;  // audio: the first head_dim / 4 channels
  void seg_rope(int p, DBuf& out) const;         // bf16 [cos 64 | sin 64] of one full-width position (Editing)
  void embed(const Linear& lin, const DBuf& nw, const float* in, int M, int K, DBuf& out);
  void qkv_rows(const VLin& qkv, const DBuf& x, int M, const bf16_t* scale, DBuf& out);
  void norm_rope(DBuf& qkv, int r0, int M, const DBuf& qn, const DBuf& kn, const Rope* r, int rt0, const DBuf* seg,
                 const bf16_t* add, int64_t add_ts, bf16_t* k_raw, bool do_q, bool audio);
  void take_kv(const DBuf& qkv, int M, KV& out, bool k_too);
  void attend(const DBuf& qkv, int q0, int M, const bf16_t* ka, const bf16_t* va, int n_a, int b0, int nb, DBuf& o);
  void proj_resid(const VLin& proj, const DBuf& o, int r0, int M, DBuf& x, const bf16_t* gate);
  void mlp(const Stream& s, DBuf& x, int M, const bf16_t* scale, const bf16_t* gate);
  void final_out(const DBuf& x, int M, int step, float* v);
  void gather(const std::vector<std::pair<const bf16_t*, int>>& ks, const std::vector<const bf16_t*>& vs, int& n);
  void rotate_keys(const bf16_t* src, int n, const Rope& r, int r0, const bf16_t* add, bf16_t* dst);
  void caption_pass(const float* caption, int Lc);
  void audio_pass(const float* audio, int A, std::vector<KV>& aud, std::vector<KV>& raw);
  void avatar_forward(const float* video, int F, int step, const std::vector<KV>& aud, std::vector<KV>* cur, float* vel);
  // before a chunk of M rows: VRAM for its K / V and work buffers (cached chunks move to host memory if short)
  void room(int M);
  void push_chunk(std::vector<KV>&& video, std::vector<KV>&& audio, int frames);

  bool loaded_ = false;
  Task task_ = Task::Editing;
  std::string path_;
  WConv conv_;
  WT act_ = WT::I8;
  int D_ = 0, H_ = 0, L_ = 0, F_ = 0, TD_ = 0, AD_ = 0, RE_ = 0;
  double interp_ = 1.0;  // the official 1 / interpolation is taken in double, then rounded to fp32
  std::vector<float> ts_;
  int sink_chunks_ = 1, window_chunks_ = 6;
  size_t bytes_ = 0;
  std::vector<Block> blocks_;
  // x / a weights of each block, one unit per block: resident, or streamed from RAM / the spill file
  datapath::UnitStack sx_{"Vidu Mini x"}, sa_{"Vidu Mini a"};
  Linear patch_, a_embed_, c_embed_, fin_;
  DBuf patch_n_, a_embed_n_;  // RMSNorm weights fp32
  DBuf fin_scale_;            // bf16 [nsteps][D]
  DBuf r_embed_;              // bf16 [RE][128] (Avatar identity embeddings)

  // ---- per-video state ----
  int gh_ = 0, gw_ = 0, chunk_ = 0;
  std::vector<KV> cap_;                      // caption K / V per layer
  std::vector<KV> ref_;                      // reference K / V per layer (rotated)
  datapath::Offload kvout_{"Vidu Mini K/V"};  // cached K / V that left VRAM (before cache_: outlives it)
  std::vector<std::vector<KV>> cache_;       // per kept chunk: video K / V per layer (Editing: rotated for sinks)
  std::vector<std::vector<KV>> acache_;      // Avatar: per kept chunk: raw audio K / V per layer
  std::vector<int> cache_frames_;            // latent frames per kept chunk
  // scratch
  DBuf qbuf_, sbuf_, wbuf_, t1_, t2_, t3_, t4_, ak_, av_, wk_;
};

}  // namespace korat
