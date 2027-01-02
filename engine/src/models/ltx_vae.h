// The video VAE of LTX-2.3 and 2.5 (128 latent channels, 32 x 32 x 8, the first latent frame one picture): the causal encoder, which 2.0 shares, and
// the convolution decoder, which is not causal: a 3 x 3 x 3 convolution meets the frame before and the one after, the first and last frame
// standing in for what lies outside. (2.0's decoder pads space by reflection and has shortcuts around its upsampling: refused.)
// Both run a frame at a time through the whole network, every convolution keeping the two frames it still needs: the result of the
// whole clip at once, without the official tiles and their blended seams, in the memory of a few dozen frames.
// Norms divide a pixel's channels by their RMS: kern::vae_norm with ones for weights (the official 1e-8 inside the root is left out: below bf16's
// resolution unless a pixel's mean square is under 1e-5).
// Weights bf16. The original names (with or without "vae.") and diffusers' are both read.
#pragma once
#include "runtime/sched/common.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"
#include "runtime/datapath/pinned.h"

namespace korat {

class LtxVideoVAE {
 public:
  static constexpr int ZC = 128, SPACE = 32, TIME = 8;
  static bool is_ltx_vae(const SafeTensors& st);
  void load(const std::string& path, bool encoder, bool decoder);
  void unload();
  bool loaded() const { return loaded_; }
  // this file is loaded, with the weights its convolutions read as roundings are now: those of half the products (Conv::wz) stand in place of the plain ones, not beside them
  bool serves(const std::string& path) const { return loaded_ && path_ == path && free_ == sched::free_rounding(); }
  bool has_encoder() const { return enc_; }
  bool has_decoder() const { return dec_; }
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }
  const std::vector<float>& mean() const { return mean_; }  // of the latents, a channel each
  const std::vector<float>& std() const { return std_; }

  // T = 1 + 8 k frames of H x W (multiples of 32), frame(t): [H][W][3] in [-1, 1] -> normalised latents [1 + k][H / 32][W / 32][128]
  std::vector<float> encode(const std::function<const float*(int)>& frame, int T, int H, int W);
  // normalised latents [f][h][w][128] -> 1 + 8 (f - 1) frames as RGB8 (rint((v + 1) 127.5)), handed over in order while the card works on the
  // next ones; values: the frames in fp32 [-1, 1] as well
  std::function<void(const float*, int)> on_values;  // ... or handed over as they come
  void decode_rgb(const float* lat, int f, int h, int w, const std::function<void(const uint8_t*, int)>& on_frames, std::vector<float>* values = nullptr);
  static size_t decode_bytes(int h, int w);  // about what a decode keeps on the card beside the weights

  struct Img {  // a frame, NHWC bf16, channels padded to Cp
    std::shared_ptr<DBuf> b;
    int H = 0, W = 0, C = 0, Cp = 0;
    bf16_t* p() const { return b->as<bf16_t>(); }
    int64_t px() const { return (int64_t)H * W; }
    explicit operator bool() const { return b != nullptr; }
  };
  struct Conv3 {  // 3 x 3 x 3: the three frames' taps side by side as input channels
    Conv c;
    int cin = 0, cin_p = 0;
  };
  struct Res { Conv3 c1, c2; };
  struct Move {  // a change of size: stride (st, ss, ss)
    int st = 1, ss = 1, cin = 0, cout = 0;
    std::vector<Conv3> c;      // up: a convolution an output frame of a latent one; down: one
  };
  struct Level { std::vector<Res> res; std::unique_ptr<Move> move; };  // decoder: move, then res; encoder: res, then move

 public:
  struct Node;

 private:
  Conv3 load3(const SafeTensors& st, const std::string& name, const std::vector<int>& rows);
  std::string name(const std::string& flat) const;

  bool free_ = false;  // Conv::wz is there
  bool loaded_ = false, enc_ = false, dec_ = false, diffusers_ = false;
  std::string pre_, path_;
  int levels_ = 0;             // the encoder's changes of size
  size_t bytes_ = 0;
  std::vector<float> mean_, std_;
  Conv3 e_in_, e_out_, d_in_, d_out_;
  std::vector<Level> e_, d_;
  DBuf ones_;
  PinnedStage stage_{"LTX video frames"};
};

}  // namespace korat
