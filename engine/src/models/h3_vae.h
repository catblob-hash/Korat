// MiniMax H3 VAE decoders: a ViT over latent tokens (MiniMax-H3-Image: 24 blocks of 1024; the H3 video VAE: 36 blocks
// of 2048), decoded in overlapping tiles exactly as the official diffusers port (the tile blending is part of the
// released output, see ~/korat-ref/h3/spec_image_vae.md and spec_av_vae.md).
//  * block: RMSNorm -> qkv (+bias, per-head interleaved [q k v] in the checkpoint) -> q / k RMSNorm (no gain) ->
//    split-half RoPE on the first 8 * axes pairs of each 64-dim head (theta 100, x 2 pi, tile-local positions in
//    (-1, 1)) -> full attention within the tile -> out (+bias) * scale1; RMSNorm -> SwiGLU (w1 = [gate; value]) ->
//    w2 * scale2; LayerNorm -> proj_out. 4 register tokens + 1 zero token per tile at position 0.
//  * GEMM weights / inputs per the VAE stage precision (default fp16 / fp16: bf16 weights convert exactly), fp32
//    residual stream / norms / LayerScale.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

class H3VitDecoder {
 public:
  // `prefix` e.g. "decoder."; `axes` = 2 (image: y, x) or 3 (video: t, y, x)
  void load(const SafeTensors& st, const std::string& prefix, int axes, const StagePrec& prec);
  void unload();
  bool loaded() const { return !blocks_.empty(); }
  const StagePrec& prec() const { return prec_; }
  void set_prec(const StagePrec& p) { prec_ = p; }  // activation type (the weights stay as loaded)
  std::string mode_desc() const { return blocks_.empty() ? "" : prec_desc(blocks_[0].w1, prec_); }
  size_t bytes() const { return bytes_; }
  int out_dim() const { return proj_.N; }
  int in_dim() const { return in_; }
  // B tiles of N tokens each: lat [B][N][in] fp32 device (post_quant_conv already applied), pos [N][axes] (tile-local,
  // shared by all tiles) -> out [B][N][out_dim] fp32 device
  void run(const float* lat, int B, int N, const std::vector<float>& pos, float* out);

 private:
  struct Block {
    Linear qkv, out, w1, w2;  // qkv rows stacked [q | k | v] with head dims permuted for the (i, i + 32) RoPE kernel
    DBuf n1, n2, s1, s2;
  };
  int dim_ = 0, heads_ = 0, axes_ = 2, in_ = 24, ffn_ = 0;
  StagePrec prec_;
  DBuf emb_w, emb_b, reg_, nw_, nb_, ones_;
  Linear proj_;
  std::vector<Block> blocks_;
  size_t bytes_ = 0;
};

// tile plan along one axis (pixels): starts / lengths / overlaps, official _split_tiles(L, 256, 64, 16)
struct H3Tiles {
  std::vector<int> start, len, ov;
};
H3Tiles h3_split_tiles(int L, int T = 256, int min_ov = 64, int r = 16);

class H3ImageVAE {
 public:
  void load(const std::string& path, const StagePrec& prec);
  void unload();
  bool loaded() const { return dec_.loaded(); }
  const std::string& path() const { return path_; }
  const StagePrec& prec() const { return dec_.prec(); }
  std::string mode_desc() const { return dec_.mode_desc(); }
  size_t bytes() const { return dec_.bytes(); }
  // DiT latents (normalised) [24][h][w] fp32 host -> RGB8 [16h][16w][3] (official post-processing: x std + mean,
  // clamp, x 255 truncated)
  std::vector<uint8_t> decode(const std::vector<float>& zn, int h, int w);

 private:
  std::string path_;
  H3VitDecoder dec_;
  std::vector<float> pq_w_, pq_b_;  // post_quant_conv 24x24 (host, folded into the token rows)
};

// The H3 audio-video model's VAE decoder (36 x 2048 ViT, 3-axis RoPE): latent clips of 7 frames (stride 5) x 256 px
// tiles; latent k decodes to 1 frame when k % 5 == 0, else 4 (T = 5n + 2 latents -> 17n + 5 frames at 24 fps).
class H3VideoVAE {
 public:
  void load(const std::string& path, const StagePrec& prec);
  void unload();
  bool loaded() const { return dec_.loaded(); }
  const std::string& path() const { return path_; }
  const StagePrec& prec() const { return dec_.prec(); }
  std::string mode_desc() const { return dec_.mode_desc(); }
  size_t bytes() const { return dec_.bytes(); }
  static int frames_for(int T);  // pixel frames of T latent frames
  // DiT latents (normalised) [24][T][h][w] fp32 host -> on_frame(rgb8 [16h][16w][3]) for every frame in order
  int decode(const std::vector<float>& zn, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame);

 private:
  std::string path_;
  H3VitDecoder dec_;
  std::vector<float> pq_w_, pq_b_, mean_, std_;
};

extern const float kH3LatMean[24], kH3LatStd[24];

}  // namespace korat
