// The latent upscalers of LTX-2 / 2.3 / 2.5: twice the height and width (1024 wide) or twice the frame rate (512 wide), 3 x 3 x 3 convolutions with zeros
// around the clip, GroupNorm over all of it, four residual blocks to each side of a convolution whose channels become pixels or frames.
// Takes and gives latents as the VAE has them (not normalised), bf16 inside.
#pragma once
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class LtxUpsampler {
 public:
  static constexpr int ZC = 128;
  static bool is_upsampler(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return loaded_; }
  bool temporal() const { return time_; }
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }
  // [f][h][w][128] -> [f][2 h][2 w][128], or [2 f - 1][h][w][128]
  std::vector<float> run(const std::vector<float>& z, int f, int h, int w) const;

 private:
  struct Norm { DBuf w, b; };
  struct Block { Conv c1, c2; Norm n1, n2; };
  struct Vol { DBuf b; int T = 0, H = 0, W = 0, C = 0; int64_t px() const { return (int64_t)T * H * W; } bf16_t* f(int t) const { return b.as<bf16_t>() + (int64_t)t * H * W * C; } };
  Vol conv(const Conv& c, const Vol& x) const;
  void norm(const Norm& n, Vol& x, bool silu) const;
  Vol block(const Block& b, Vol x) const;

  bool loaded_ = false, time_ = false;
  std::string path_;
  size_t bytes_ = 0;
  int C_ = 0;
  Conv in_, out_, up_;
  Norm n_;
  std::vector<Block> pre_, post_;
};

}  // namespace korat
