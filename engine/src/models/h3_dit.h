// MiniMax H3 DiT: the transformer of MiniMax-H3-Image (text-to-image / edits) and of the H3 audio-video model.
//
// Follows the official diffusers port (transformer_minimax_h3_image.py / transformer_minimax_h3.py):
//  * one packed sequence [text | references | (audio) | target], full self-attention, 50 blocks of hidden 5376,
//    56 heads of 128, SwiGLU FFN (fc1 = [gate; value]), RMSNorm eps 1e-5, per-head q/k RMSNorm;
//  * AdaLN per block from a (timestep, modality) table: rows t * 3 + tag (tag 0 video / image, 1 text, 2 audio),
//    [shift, scale, gate] x 2, y = RMSNorm(x) * w * (1 + scale) + shift. The modulation depends only on t, so it
//    is computed once per distinct timestep (outside the blocks) and cached: from the time embedder + full
//    projections of the official checkpoint, or from the rank-8 time curve of ComfyUI's "pruned" files
//    (adaln_t_table [1025, 8], no SiLU);
//  * 3-axis rotate-half RoPE over the first 96 of 128 head dims (t, h, w; 16 frequencies each, pairs (i, i + 48)).
//    The q / k rows of every head are permuted at load so that the pairs sit at (i, i + 64) as the fused QKV
//    epilogue expects, with the 32 un-rotated dims on identity pairs (attention is invariant to a permutation of
//    head dims shared by q and k; v is untouched);
//  * text: condition_proj (5120 -> 5376) + 2-block token refiner (no RoPE, no modulation) + RMSNorm, once per
//    conditioning;
//  * fp32 patch embedding (video 24*2*2 = 96, audio 32) and fp32 output heads after the modulated final norm.
//    MiniMax-H3-Image keeps one head per step of its fixed 6-step grid (PDD); ComfyUI stores heads 1.. as
//    offsets from head 0, the official file as full heads;
//  * output: data-ward velocity (x0 = x_t + sigma * v).
// Checkpoint formats: official (qkv rows interleaved per head [q k v], pdd_heads.*) and ComfyUI (stacked
// [q; k; v], final_layer.video_out), bf16 / int8 convrot / any format load_linear reads.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/step_cache.h"

namespace korat {

// a run of packed rows after the text: video / image latent rows or audio rows, all at one timestep
struct H3Seg {
  int kind = 0;                 // 0 video / image rows (tag 0), 1 audio rows (tag 2)
  const float* rows = nullptr;  // patchified latents, fp32 device [n, 96] (video) or [n, 32] (audio)
  int n = 0;
  float t = 0.f;                // H3 timestep 1 - sigma of these rows
  bool target = false;          // velocity wanted for these rows
};

struct H3Packed {
  const float* txt = nullptr;   // refined text rows [L, 5376] fp32 device (H3DiT::prepare_text)
  int L = 0;
  std::vector<int> txt_tags;    // per text row: 0 inside a vision block, 1 text (empty: all text)
  float t_text = 0.f;           // timestep of the text rows (= the target's)
  std::vector<H3Seg> segs;      // in packed order after the text
  const float* cs = nullptr;    // RoPE table [L + sum n][64] (cos, sin), see H3DiT::rope_table
  StepCache* cache = nullptr;   // the job's step cache (decides on the target video / image rows)
};

class H3DiT {
 public:
  static constexpr int D = 5376, H = 56, HD = 128, INNER = H * HD, TXT = 5120, VIN = 96, AIN = 32;
  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int layers() const { return L_; }
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  bool has_audio() const { return (bool)ain_w; }
  int pdd_steps() const { return P_; }                       // output heads; 1 = plain flow model
  const std::vector<double>& pdd_sigmas() const { return pdd_sigmas_; }  // the grid the heads were distilled on
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(WT a) { act_ = a; }
  WT act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;
  // condition_proj + token refiner + final norm of Qwen3-VL hidden states `txt` [L, 5120] fp32 device -> [L, 5376]
  void prepare_text(const float* txt, int L, DBuf& out);
  // RoPE table for (t, h, w) positions [M][3] (float64 as built by the pipeline) -> [M][64] (cos, sin)
  std::vector<float> rope_table(const std::vector<double>& pos3) const;
  // makes sure the modulation of these timesteps is available (cheap for curve checkpoints; full official
  // checkpoints only have the timesteps precomputed at load)
  void ensure_mods(const std::vector<float>& ts);
  // velocity of the target rows: video rows -> v_video [n, 96], audio rows -> v_audio [n, 32] (fp32 device), using
  // output head `head` (PDD step index; 0 for plain models)
  void forward(const H3Packed& p, int head, float* v_video, float* v_audio);

 private:
  struct Block {
    Linear qkv, out, gate_up, down;  // qkv rows stacked [q | k | v], q / k head dims permuted (see above)
    DBuf qn, kn;                     // per-head norm weights fp32 (permuted)
  };
  struct TBlock {
    Linear qkv, out, gate_up, down;
    DBuf n1, n2, qn, kn;
  };
  struct ModT {
    DBuf blk;  // [L][3 tags][6][D] fp32: a1 = n1 (1 + scale_msa), b1 = shift_msa, g1, a2 = n2 (1 + scale_mlp), b2, g2
    DBuf fin;  // [2][D]: final norm w (1 + scale), shift
  };
  struct Seg {
    int r0, n, tag;
    const ModT* m;
  };
  std::vector<int> qkv_perm(bool interleaved) const;
  void load_tblock(int i, TBlock& B);
  void compute_mods_curve(float t, ModT& m);
  void compute_mods_full(const std::vector<float>& ts);
  void fold_mods(const std::vector<float>& blk_raw, const std::vector<float>& fin_raw, ModT& m);  // raw [L][96768], [10752]
  void run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, int l0 = 0, int l1 = -1);
  void refine(DBuf& t, int L);
  // ---- block streaming from pinned host memory (as MossDiT) ----
  void acquire(int l);
  void release(int l);

  bool loaded_ = false;
  std::string path_, P_prefix_;
  std::shared_ptr<SafeTensors> st_;  // kept mapped: text refiner and full-AdaLN weights are read on demand
  bool official_ = false;            // official MiniMax layout (interleaved qkv, full PDD heads)
  size_t bytes_ = 0, reserve_ = 0;
  int L_ = 50, F_ = 14336, P_ = 1;
  std::vector<double> pdd_sigmas_;
  Linear cond_proj;          // loaded on demand (prepare_text)
  DBuf vin_w, vin_b, ain_w, ain_b;    // fp32 patch projections [D, 96] / [D, 32]
  DBuf vhead_w, vhead_b, ahead_w, ahead_b;  // fp32 heads [P][96][D] / [P][32][D] (full heads)
  std::vector<float> n1h_, n2h_, fwh_;  // block / final norm weights (host) for folding
  float inv_freq_[16];
  // AdaLN: curve form (host copies) or full form (precomputed timesteps only)
  bool curve_ = false;
  std::vector<float> table_;            // [G][R] time curve
  int G_ = 0, R_ = 0;
  std::vector<float> aw_, ab_, fw_, fb_;  // block adaln [L][96768][R] + [L][96768], final [10752][R] + [10752]
  std::map<float, ModT> mods_;
  std::vector<Block> blocks;
  WConv conv_;
  WT act_ = WT::I8;
  bool attn8_ = false;
  datapath::UnitStack stack_{"H3 DiT"};  // the blocks: placed and moved by the data path
};

// MiniMax H3 spatial RoPE axis: np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32 with
// ratio = dim / sqrt(latent area), left = (1 - ratio) / 2 (float64, as the official pipeline)
std::vector<double> h3_axis(int dim, int patch, double sqrt_area);
// (h, w) rotary coordinates of one latent frame's 2x2 patches, row-major: [n][2]
std::vector<double> h3_frame_grid(int lat_h, int lat_w);

}  // namespace korat
