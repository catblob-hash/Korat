// The encoder of MiniMax H3's video VAE (diffusers AutoencoderKLMiniMaxH3.encode, the release's vae_cnn): what its pictures and videos of reference, first and last frames go through.
//   A causal 3-D CNN: 3 x 3 x 3 convolutions, space bordered by reflection, time by two frames of zeros in front; GroupNorm of 32 groups a frame; 16 x in space, 4 x in time;
//   clips of 17 frames each on its own (17 frames -> 5), the last three of a video's latent frames dropped: 17 n + 5 frames -> 5 n + 2, one -> one.
//   Tiles of 256 pixels as the decoder's (h3_split_tiles), their moments blended. The posterior is sampled under a seed of its own (42) and rounded to fp16, as the released
//   pipeline does it: that is what the model was trained to read.
// Weights and activations bf16, sums fp32; a pixel goes in as two bf16 parts (exact). Frames run through one at a time: 1 GB of working memory whatever the length.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/bands.h"

namespace korat {

class H3VideoEncoder {
 public:
  static constexpr size_t kWork = 1200ull << 20;
  void load(const std::string& path);  // the video VAE's file (its encoder.*, quant_conv; the release's names or diffusers')
  void unload();
  bool loaded() const { return !levels_.empty(); }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  // the posterior's moments [48][T][H / 16][W / 16], sides multiples of 16 (MiniMax-H3-Image, whose VAE has this encoder too, samples them its own way)
  std::vector<float> moments(const std::function<const uint8_t*(int)>& frame, int F, int H, int W);
  const std::vector<float>& mean() const { return mean_; }
  const std::vector<float>& std() const { return std_; }
  // frame(i): RGB8 [H][W][3], sides multiples of 32, F = 1 or 17 n + 5 -> normalised latents [24][T][H / 16][W / 16]
  std::vector<float> encode(const std::function<const uint8_t*(int)>& frame, int F, int H, int W);
  // ... the posterior's mean, as control networks were trained to read videos. holes(i): a byte a pixel, those that are not 0 are zeros behind the normalisation (mid grey)
  std::vector<float> mode(const std::function<const uint8_t*(int)>& frame, int F, int H, int W, const std::function<const uint8_t*(int)>& holes = nullptr);
  static int latents_for(int F) { return F == 1 ? 1 : (F - 5) / 17 * 5 + 2; }

  struct Conv3 { Conv c; int cin = 0, cin_p = 0; };
  struct Norm { DBuf w, b; int C = 0; };
  struct Res { Norm n1, n2; Conv3 c1, c2; Conv sc; bool has_sc = false, whole = true; };
  struct Level { std::vector<Res> res; Conv3 down; bool has_down = false; int st = 1; };

 private:
  Conv3 load3(const SafeTensors& st, const std::string& n, bool parts = false);
  Norm load_norm(const SafeTensors& st, const std::string& n);
  std::vector<float> tile(const std::function<const uint8_t*(int)>& frame, int F, int W, int y0, int x0, int h, int w);  // moments [48][T'][h / 16][w / 16]
  std::function<const uint8_t*(int)> holes_;
  std::string path_;
  size_t bytes_ = 0;
  Conv3 in_, out_;
  Norm nout_;
  std::vector<Level> levels_;
  std::vector<float> qw_, qb_, mean_, std_;
};

}  // namespace korat
