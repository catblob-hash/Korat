// Kandinsky ImageSR 2.0 transformer (Kandinsky 5 visual DiT, 50 blocks, 2560 dim, 20 heads of 128, GELU FFN 10240)
// with its prompt-free conditioning baked into tables (kandinsky_image_sr KandinskyImageSRBakedTransformer3DModel):
//  * per supported timestep (26 values): the time embedding [512] fp32, every block's attention / FFN modulation
//    [6 x 2560] bf16 (shift, scale, gate each) and the zero-text cross-attention output [2560] fp32, added to the
//    residual after self-attention;
//  * blocks: LayerNorm (no affine, eps 1e-5) * (1 + scale) + shift, q / k / v / out linears with biases, per-head
//    q / k RMSNorm (weights, eps = fp32 epsilon), interleaved-pair 3D RoPE (head dims 32 / 48 / 48 on (0, h, w),
//    theta 1e4), gated residuals; FFN Linear -> GELU (erf) -> Linear without biases;
//  * output layer: SiLU(time) -> Linear(512 -> 2 x 2560) = shift, scale; LayerNorm * (1 + scale) + shift ->
//    Linear(2560 -> 64);
//  * input: 16-channel FLUX.1 latents (x 0.3611, no shift) in 2x2 patches. The baked bundle is defined for 128 x 128
//    latents (1024 px tiles); one step: x0 = lq - t * v.

// block 35, and attention over the 31 x 31 tokens around each (arch/nahood.h): one latent for the whole picture, of any size from 31 x 31 tokens on. Its rows are moved into that
// attention's order for the blocks. Pruned files (lvladikov's Prune-2.7B: 12 heads, FFN 5120) are the full model with narrower blocks.
// Weights: the official bf16 diffusers file or the ComfyUI-format INT8 / W4A8 ConvRot files (any engine format).
#pragma once
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

class KsrDiT {
 public:
  static constexpr int HD = 128, CIN = 16;

  // `reserve`: VRAM the job needs next to the weights (blocks past it are streamed from RAM)
  void load(const std::string& path, const WConv& conv, size_t reserve = 0);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int layers() const { return L_; }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].ff_in.wt; }
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  std::string mode_desc() const;
  static bool is_ksr(const SafeTensors& st);

  const std::vector<float>& timesteps() const { return ts_; }
  int latent_size() const { return lat_size_; }  // baked latent grid (128)
  bool flash() const { return flash_; }
  // working memory of one prediction for M tokens
  size_t work_bytes(int64_t M) const;
  // index of a baked timestep (|t - baked| <= 1e-6), -1 if absent
  int timestep_index(float t) const;

  // One prediction: latent [h*w, 16] fp32 device (h, w even; already scaled by 0.3611) -> velocity [h*w, 16] fp32
  // device in the same layout.
  void forward(const float* lat, int h, int w, int t_index, float* v_out);

 private:
  struct Block {
    Linear qkv, out, ff_in, ff_out;
    DBuf qn, kn;  // q / k RMSNorm weights fp32
    int H = 0, F = 0;
  };
  struct Mod {  // per block [L][D] fp32 device: 1 + scale, shift, gate for attention and FFN; baked x-attn bias
    DBuf a1, b1, g1, a2, b2, g2, xb;
    DBuf af, bf;  // output layer
  };
  const Mod& mod_for(int ti);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0;
  int D_ = 2560, L_ = 50, TDIM_ = 512, lat_size_ = 128;
  int axes_[3] = {32, 48, 48};
  std::vector<float> ts_;
  Linear emb_in, out_lin;
  bool flash_ = false;
  int bridge_at_ = 35;
  Linear bridge_;
  DBuf order_, back_;       // flash: token of every row (arch/nahood.h), row of every token
  std::vector<float> time_tab_;   // [nt][TDIM] fp32
  std::vector<float> outmod_w_, outmod_b_;  // [2D][TDIM], [2D]
  std::vector<std::vector<float>> mod_tab_;  // per block [nt][6D] (bf16 values)
  std::vector<std::vector<float>> xb_tab_;   // per block [nt][D]
  std::vector<Block> blocks;
  datapath::UnitStack stack_{"ImageSR DiT"};  // the blocks: placed and moved by the data path
  std::vector<Mod> mods_;  // per timestep index (lazily built)
  std::vector<bool> mod_ok_;
  DBuf rope_;               // RoPE (cos, sin) table of the last token grid (rope_gh_ x rope_gw_)
  int rope_gh_ = 0, rope_gw_ = 0;
  WConv conv_;
  BlockActs act_ = WT::BF16;
  bool attn8_ = false;
};

}  // namespace korat
