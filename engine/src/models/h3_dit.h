// MiniMax H3 DiT: the transformer of MiniMax-H3-Image (text-to-image / edits) and of the H3 audio-video model.
//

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
// Few-step models that are told where a step ends as well (r, the next point of the schedule, for the rows they make; elsewhere r = t):
//    HyperFlow (its LoRA on a full file, or H3 Flash): te(t) + gate (ee(r) - te(t)), ee: a second time embedder; H3-Tiny's few-step students: te(t) + re(r - t).
// Checkpoint formats: official (qkv rows interleaved per head [q k v], pdd_heads.*) and ComfyUI (stacked
// [q; k; v], final_layer.video_out), bf16 / int8 convrot / any format load_linear reads.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/h3_lora.h"
#include "models/layers.h"
#include "models/step_cache.h"
#include "models/words.h"

namespace korat {

class H3Control;
// a control network of this pass (models/h3_control.h)
struct H3ControlRun {
  H3Control* net = nullptr;
  const float* rows = nullptr;  // what it is given for the target's video rows, in their order: fp32 device [n, in_dim x 4]
  float strength = 1.f;
};

// AdaLN of a stack of blocks: the two norms' weights folded into it and, for files with a time curve, its projection
struct H3Ada {
  int L = 0;
  std::vector<float> n1, n2;  // [L][D]
  std::vector<float> w, b;    // curve: [L][96768][R], [L][96768]
};

// a run of packed rows after the text: video / image latent rows or audio rows, all at one timestep
struct H3Seg {
  int kind = 0;                 // 0 video / image rows (tag 0), 1 audio rows (tag 2)
  const float* rows = nullptr;  // patchified latents, fp32 device [n, 96] (video) or [n, 32] (audio)
  int n = 0;
  float t = 0.f;                // H3 timestep 1 - sigma of these rows
  bool target = false;          // velocity wanted for these rows
  float r = -1.f;               // models with two times: where these rows are to arrive (below 0: they stay, r = t)
};

struct H3Packed {
  const float* txt = nullptr;   // refined text rows [L, 5376] fp32 device (H3DiT::prepare_text)
  int L = 0;
  std::vector<int> txt_tags;    // per text row: 0 inside a vision block, 1 text (empty: all text)
  float t_text = 0.f;           // timestep of the text rows (= the target's)
  std::vector<H3Seg> segs;      // in packed order after the text
  const float* cs = nullptr;    // RoPE table [L + sum n][64] (cos, sin), see H3DiT::rope_table
  StepCache* cache = nullptr;   // the job's step cache (decides on the target video / image rows)
  float r_text = -1.f;
  int pass = 0;                 // of the cache: 1 the one without the prompt
  std::vector<H3ControlRun> controls;
  WordRows words;               // of the text's rows (pictures alone)
};
using H3Time = std::pair<float, float>;  // t, r

class H3DiT {
 public:
  struct Block {
    Linear qkv, out, gate_up, down;  // qkv rows stacked [q | k | v], q / k head dims permuted (see above)
    DBuf qn, kn;                     // per-head norm weights fp32 (permuted)
    // H3 Flash: linears that are products of two. first[k] (k: qkv, out, gate_up, down) makes what the linear itself then reads
    std::array<bool, 4> two{};
    Linear first[4];
  };
  // rows [r0, r0 + n) of a pass that share their modulation: mod(k) of a block, [D] fp32 each: a1 = n1 (1 + scale_msa), b1 = shift_msa, g1, a2, b2, g2
  struct Mod {
    int r0, n;
    const float* m;  // [6][D] on the device
    const float* at(int k) const { return m + (size_t)k * D; }
  };
  static constexpr int D = 5376, H = 56, HD = 128, INNER = H * HD, TXT = 5120, VIN = 96, AIN = 32;
  static constexpr int ADA = 6 * D * 3;  // 96768 AdaLN outputs a block: [3 tags][6][D]
  // reserve: VRAM to leave free beside the LoRAs' tails
  void load(const std::string& path, const WConv& conv, size_t reserve, const std::vector<LoraSpec>& loras = {});
  // another set of LoRAs (or strengths) on the model as it is loaded. false: a block's weights hold some of the old or would hold some of the new: load it again
  bool set_loras(const std::vector<LoraSpec>& loras, size_t reserve = 0);
  const std::vector<LoraSpec>& loras() const { return loras_.specs(); }
  int pair_rank() const { return pair_rank_; }  // the most rows a fused QKV has between its two (H3 Flash; 0: none): rows x this x 2 bytes beside pass_bytes
  static int pair_rank_of(const SafeTensors& st);
  size_t lora_work(int M) const { return (size_t)M * loras_.tail_rank() * 2; }
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int layers() const { return L_; }
  int streamed_blocks() const { return stack_.n_streamed(); }
  int hops() const { return loras_.hops(); }                 // LoRAs of their own for so many steps (PTD); set_hop before step h, the text prepared anew then
  void set_hop(int h);
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  bool has_audio() const { return (bool)ain_w; }
  int pdd_steps() const { return P_; }                       // output heads; 1 = plain flow model
  const H3Loras::PddBank& pdd_lora() const { return loras_.bank(); }     // n > 0: P_ heads of a LoRA, for a uniform grid under each stream's shift
  // The heads of a job's steps (sigmas sv: one more than steps) where these are not the grid's own: a step takes the mean of the heads whose intervals it spans, by their length;
  // in_order: step i takes head i whatever its interval. shift_v, shift_a: of a LoRA's grid
  void plan_heads(const std::vector<float>& sv, float shift_v, float shift_a, bool in_order = false);
  int head_of(int step) const { return plan_n_ || P_ > 1 ? step : 0; }
  const std::vector<double>& pdd_sigmas() const { return pdd_sigmas_; }  // the grid the heads were distilled on
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;
  // condition_proj + token refiner + final norm of Qwen3-VL hidden states `txt` [L, 5120] fp32 device -> [L, 5376]
  void prepare_text(const float* txt, int L, DBuf& out);
  // RoPE table for (t, h, w) positions [M][3] (float64 as built by the pipeline) -> [M][64] (cos, sin)
  std::vector<float> rope_table(const std::vector<double>& pos3) const;
  // makes sure the modulation of these timesteps is available (cheap for curve checkpoints; full official
  // checkpoints only have the timesteps precomputed at load)
  void ensure_mods(const std::vector<H3Time>& ts);
  // the timesteps a job will ask for, in order: a thread makes their modulation ahead of the steps (curve checkpoints: 30 ms
  // of one core each, for which the GPU stood still at the start of every step)
  void plan_mods(const std::vector<H3Time>& ts, const std::vector<H3Control*>& nets = {});
  void plan_mods(const std::vector<float>& ts) {
    std::vector<H3Time> v;
    for (float t : ts) v.push_back({t, t});
    plan_mods(v);
  }
  void drop_nets() { ahead_.reset(), nets_.clear(), mods_.clear(), full_ahead_.clear(); }  // before a control network goes
  bool two_times() const { return two_ != One; }
  // the schedule a few-step file or LoRA was made for, places from 1 to 0 on the clock before the shifts (empty: none said)
  const std::vector<float>& own_schedule() const { return own_schedule_; }
  // velocity of the target rows: video rows -> v_video [n, 96], audio rows -> v_audio [n, 32] (fp32 device), using
  // output head `head` (PDD step index; 0 for plain models)
  void forward(const H3Packed& p, int head, float* v_video, float* v_audio);
  // working memory of a pass of M rows beside the weights, of a control network's more
  static WT act_of(const std::string& path, const WConv& conv);  // the activations a file's blocks run on unless told, by its header
  // the longest pass: the keys and values of its rows lie within the 4 GB the attention's kernels reach (148 000 rows, 198 000 with 8-bit attention)
  static int most_rows(bool attn8) { return (int)((int64_t(1) << 32) / ((int64_t)INNER * (attn8 ? 3 : 4))) - 1024; }
  static size_t pass_bytes(int M, WT act, bool attn8, int controls = 0);

  // ---- for the control networks, whose blocks are these ----
  // one block on x [M, D] fp32; w: buffers the blocks of a pass share
  struct Work;
  static void run_block(const Block& B, DBuf& x, int M, const std::vector<Mod>& mods, const float* cs, WT act, bool attn8, Work& w);
  static std::shared_ptr<Work> work(const Block& like, int M, bool attn8);
  bool curve() const { return curve_; }
  int curve_rank() const { return R_; }
  std::vector<LinearSpec> block_specs(const std::string& prefix, bool interleaved) const;
  static DBuf head_norm(const std::vector<float>& w);  // q / k norm weights in the kernels' order of the head dims

 private:
  friend struct H3Probe;  // tools/h3_lora_test.cpp
  struct TBlock {
    Linear qkv, out, gate_up, down;
    DBuf n1, n2, qn, kn;
  };
  struct ModT {
    DBuf blk;  // [L][3 tags][6][D] fp32: a1 = n1 (1 + scale_msa), b1 = shift_msa, g1, a2 = n2 (1 + scale_mlp), b2, g2
    DBuf fin;  // [2][D]: final norm w (1 + scale), shift
    std::map<const H3Control*, DBuf> net;  // the control networks' blocks
  };
  struct ModH {
    std::vector<float> blk, fin;  // ModT before its upload
    std::map<const H3Control*, std::vector<float>> net;
  };
  struct ModAhead;  // the thread of plan_mods and what it has made
  struct Seg {
    int r0, n, tag;
    const ModT* m;
  };
  void load_small();  // what lies on the host or is small: heads, patch projections, norms, AdaLN; with what the LoRAs change of them
  std::vector<float> host(const std::string& name, int N, int K) const;  // a tensor of the file (without the prefix) as fp32, changed
  void attach_tails();
  // tails too large to lie on the card beside a pass and a block or two (the 2K regeneration's LoRAs: 4 to 6 GB): in RAM, a block's at a time on the card
  struct Away { std::vector<uint8_t> a, b; };
  static void each_tail(Block& B, const std::function<void(LoraPart&)>& f);
  void tails_away(int l);
  void tails_in(int l);
  std::vector<std::array<int, 4>> find_pairs(const std::string& P) const;        // the ranks of what is a product of two (0: is not), a block
  size_t make_pairs(const std::vector<std::array<int, 4>>& rank, int ffn, int l);  // its matrices as they load; bytes more than the file's
  void grid_mods();
  std::vector<int> qkv_perm(bool interleaved) const;
  void load_tblock(int i, TBlock& B);
  ModH mods_curve(H3Time t) const;
  void compute_mods_full(const std::vector<H3Time>& ts, std::map<H3Time, ModH>* to = nullptr);  // to: kept on the host instead of mods_
  static void fold_block(const H3Ada& a, int l, const float* raw, float* y);  // one block's raw rows [96768] -> [3 tags][6][D]
  H3Time key(float t, float r) const { return {t, two_ == One || r < 0.f ? t : r}; }
  std::vector<float> embed_times(const std::vector<H3Time>& ts) const;  // full files: SiLU of the time embedding, fp32 [n][E]
  std::vector<float> fold_final(const std::vector<float>& raw) const;  // [10752] -> [2][D]
  void mods_up(const ModH& h, ModT& m) const;
  void put_mods(H3Time t, const ModH& h);
  struct Side;  // a control network's stream in a pass
  void run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, std::vector<Side>& sides, int l0 = 0, int l1 = -1);
  void refine(DBuf& t, int L);
  // ---- block streaming from pinned host memory (as MossDiT) ----
  void acquire(int l);
  void release(int l);

  bool loaded_ = false;
  std::string path_, P_prefix_;
  std::shared_ptr<SafeTensors> fused_;  // the makers' folder: MiniMax-H3-Image's heads
  std::shared_ptr<SafeTensors> st_;  // kept mapped: text refiner and full-AdaLN weights are read on demand
  bool official_ = false;            // official MiniMax layout (interleaved qkv, full PDD heads)
  size_t bytes_ = 0, reserve_ = 0;
  int L_ = 50, F_ = 14336, P_ = 1;
  std::vector<double> pdd_sigmas_;
  Linear cond_proj;          // loaded on demand (prepare_text)
  DBuf vin_w, vin_b, ain_w, ain_b;    // fp32 patch projections [D, 96] / [D, 32]
  DBuf vhead_w, vhead_b, ahead_w, ahead_b;  // fp32 heads [P][96][D] / [P][32][D] (full heads)
  H3Ada ada_;                           // the blocks'
  std::vector<float> fwh_;              // the final norm's weights
  float inv_freq_[16];
  // AdaLN: curve form (host copies) or full form (precomputed timesteps only)
  bool curve_ = false;
  std::vector<float> table_;            // [G][R] time curve
  int G_ = 0, R_ = 0;
  std::vector<float> fw_, fb_;          // final [10752][R] + [10752]
  std::map<H3Time, ModT> mods_;
  std::map<H3Time, ModH> full_ahead_;   // plan_mods of a full checkpoint: read in one go
  std::vector<H3Control*> nets_;        // the job's, whose modulation is made with the blocks'
  enum { One, Endpoint, Interval } two_ = One;
  float gate_ = 0.f;                    // Endpoint
  std::vector<float> own_schedule_;
  H3Loras loras_;
  bool inter_ = false;
  int hop_ = 0, pair_rank_ = 0;
  bool away_on_ = false;
  std::vector<std::vector<Away>> away_;  // a block; empty while its tails are on the card
  std::vector<float> vh_w_, vh_b_, ah_w_, ah_b_;  // full heads (host), where there are several
  int plan_n_ = 0;                                // plan_heads: vhead_w .. hold a head a step
  std::shared_ptr<ModAhead> ahead_;
  std::vector<Block> blocks;
  WConv conv_;
  BlockActs act_ = WT::I8;
  bool attn8_ = false;
  const WordRows* words_ = nullptr;  // of the pass that runs
  datapath::UnitStack stack_{"H3 DiT"};  // the blocks: placed and moved by the data path
};

// MiniMax H3 spatial RoPE axis: np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32 with
// ratio = dim / sqrt(latent area), left = (1 - ratio) / 2 (float64, as the official pipeline)
std::vector<double> h3_axis(int dim, int patch, double sqrt_area);
// (h, w) rotary coordinates of one latent frame's 2x2 patches, row-major: [n][2]
std::vector<double> h3_frame_grid(int lat_h, int lat_w);

}  // namespace korat
