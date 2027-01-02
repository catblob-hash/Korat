// The latent upscalers of MiniMax H3 (LBH-123-AI/Minimax_h3_latent_Upscaler; Comfy-Org's latent_upscale_models/): a video's latent at another height and width, frames as they are,
// for a second pass of the sampler over it. Residual blocks at the size it comes in, a bilinear resize, as many at the size it leaves with; all of them told the scale.
//   3-D (v1, 512 wide): 3 x 3 x 3 convolutions, GroupNorm over the whole clip, a depthwise convolution of 5 frames behind every other block, each its own
//        TaoMate-RefVSR's (its LoRA's own): the same with a depthwise 3 x 3 convolution, SiLU and a pointwise one beside the resized values
//   2-D (v1, 640 wide): 3 x 3 convolutions, GroupNorm a frame, one 5-frame convolution for all places before the resize and one for those behind; six degrees of sharpness (tier)
// Takes and gives latents as the DiT has them (normalised), fp32 [24][T][h][w]; the networks were trained on such latents normalised once more. bf16 inside.
#pragma once
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class H3Upscaler {
 public:
  static constexpr int ZC = 24;
  static bool is(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  bool flat() const { return flat_; }       // the 2-D one
  bool tiers() const { return tiers_; }
  size_t bytes() const { return bytes_; }
  size_t work_bytes(int T, int h, int w, int ho, int wo) const;
  // tier: 1 (truest) .. 6 (sharpest), of files that have them
  std::vector<float> run(const std::vector<float>& z, int T, int h, int w, int ho, int wo, int tier = 1) const;

 private:
  struct Norm { DBuf w, b; std::vector<float> wh, bh; };
  struct Block {
    Conv c1, c2;
    Norm n1, n2;
    std::vector<float> ew, eb;   // [2 C][E], [2 C]: scale and shift from the embedding
  };
  struct Time { Norm n; DBuf dw, db; int taps = 0; Conv pw; };
  struct Vol { DBuf b; int T = 0, H = 0, W = 0, C = 0; int64_t px() const { return (int64_t)T * H * W; } bf16_t* f(int t) const { return b.as<bf16_t>() + (int64_t)t * H * W * C; } };
  Vol conv(const Conv& c, const Vol& x) const;
  void norm(const DBuf& w, const DBuf& b, const Vol& x, Vol& y) const;  // GroupNorm and SiLU
  Vol block(const Block& b, Vol x, const std::vector<float>& e) const;
  Vol time(const Time& t, Vol x) const;
  Vol beside(const Vol& x) const;             // x + pointwise(SiLU(depthwise(x))) of each frame: `side_`
  Vol half(const std::vector<Block>& blocks, const std::vector<Time>& times, Vol x, const std::vector<float>& e) const;

  bool loaded_ = false, flat_ = false, tiers_ = false;
  std::string path_;
  size_t bytes_ = 0;
  int C_ = 0;
  std::vector<float> e1w_, e1b_, e2w_, e2b_;  // the embedding's two layers
  Conv in_, out_;
  Norm n_;
  std::vector<Block> pre_, post_;
  Time side_;                                 // (dw: 3 x 3 taps; none: taps 0)
  std::vector<Time> tpre_, tpost_;            // behind blocks 0, 2, 4 .. (the 2-D one's: one for all)
};

}  // namespace korat
