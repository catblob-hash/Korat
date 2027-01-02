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
#include "runtime/datapath/pinned.h"

namespace korat {

class H3VitDecoder {
 public:
  // `prefix` e.g. "decoder."; `axes` = 2 (image: y, x) or 3 (video: t, y, x); `reserve`: VRAM a decode needs next to the
  // weights (blocks past it are streamed from RAM)
  void load(std::shared_ptr<const SafeTensors> st, const std::string& prefix, int axes, const StagePrec& prec, size_t reserve);
  void unload();
  bool loaded() const { return !blocks_.empty(); }
  const StagePrec& prec() const { return prec_; }
  void set_prec(const StagePrec& p) { prec_ = p; }  // activation type (the weights stay as loaded)
  std::string mode_desc() const { return blocks_.empty() ? "" : prec_desc(blocks_[0].w1, prec_); }
  size_t bytes() const { return bytes_; }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement
  int out_dim() const { return proj_.empty() ? 0 : proj_[0].N; }
  // Decoders that make pictures twice as high and wide (speach1sdef178's MiniMax-H3-X2-Detail: 12 channels where the makers' has 3, then torch's pixel_shuffle): 4 pictures of the
  // makers' size, picture q = 2 dy + dx the pixels (2 y + dy, 2 x + dx) of the large one. 1: the makers'
  int phases() const { return (int)proj_.size(); }
  int in_dim() const { return in_; }
  // The tables of runs of up to B tiles of N tokens each: pos [N][axes] (tile-local, shared by all tiles). S = N + the
  // register / zero tokens every tile carries behind its own. Tile b starts at row(b): G tiles one behind the other, the next G from a
  // multiple of 32 rows on. (The attention sums a tile's keys 32 rows at a time, counted from the run's first: this way
  // every G-th tile has the same sums, however many tiles run together.)
  struct Layout {
    int B = 0, N = 0, S = 0, G = 1;
    DBuf cs, lo, hi;
    int row(int b) const { return b / G * ((G * S + 31) / 32 * 32) + b % G * S; }
    int rows(int b) const { return row(b - 1) + S; }  // of a run of b tiles
  };
  Layout layout(int B, int N, const std::vector<float>& pos, int G) const;
  // B tiles: token n of tile b is latent row idx[lay.row(b) + n] of z ([rows][in] fp32, post_quant_conv already applied; any
  // valid row for n >= N and between tiles) -> out [lay.rows(B)][out_dim] fp32 (such rows are no pixels). All on the device, queued on
  // the main stream.
  // step: values from one phase's out to the next one's
  void run(const Layout& lay, const float* z, const int* idx, int B, float* out, int64_t step = 0);
  // A decoder that takes the whole clip at once ("decoder.blocks.N": Sol-H3-VAE, models/h3_clip.cpp): z [T h w][in] rows -> its RGB8 frames in order; how many
  bool whole_clip() const { return clip_; }
  int clip(const float* z, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame);
  static size_t clip_bytes(int T, int h, int w);  // working memory beside the weights

 private:
  struct Block {
    // qkv rows stacked [q | k | v] with head dims permuted for the (i, i + 32) RoPE kernel; w1 for the fused GLU
    Linear qkv, out, w1, w2;
    DBuf n1, n2, s1, s2;
  };
  bool clip_ = false;
  int dim_ = 0, heads_ = 0, axes_ = 2, in_ = 24, ffn_ = 0;
  StagePrec prec_;
  DBuf emb_w, emb_b, reg_, nw_, nb_, ones_;
  std::vector<Linear> proj_;  // one a phase
  std::vector<Block> blocks_;
  datapath::UnitStack stack_{"H3 VAE"};  // the blocks: placed and moved by the data path
  size_t bytes_ = 0;
};

// tile plan along one axis (pixels): starts / lengths / overlaps, official _split_tiles(L, 256, 64, 16)
struct H3Tiles {
  std::vector<int> start, len, ov;
};
H3Tiles h3_split_tiles(int L, int T = 256, int min_ov = 64, int r = 16);

class H3ImageVAE {
 public:
  void load(const std::string& path, const StagePrec& prec, size_t reserve = 0);  // reserve: as H3VitDecoder::load
  void unload();
  bool loaded() const { return dec_.loaded(); }
  const std::string& path() const { return path_; }
  const StagePrec& prec() const { return dec_.prec(); }
  std::string mode_desc() const { return dec_.mode_desc(); }
  size_t bytes() const { return dec_.bytes(); }
  datapath::WeightStream& weights() { return dec_.weights(); }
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
  void load(const std::string& path, const StagePrec& prec, size_t reserve = 0);  // reserve: as H3VitDecoder::load
  void unload();
  bool loaded() const { return dec_.loaded(); }
  const std::string& path() const { return path_; }
  const StagePrec& prec() const { return dec_.prec(); }
  std::string mode_desc() const { return dec_.mode_desc(); }
  size_t bytes() const { return dec_.bytes(); }
  datapath::WeightStream& weights() { return dec_.weights(); }
  static int frames_for(int T);  // pixel frames of T latent frames
  bool whole_clip() const { return dec_.whole_clip(); }
  int up() const { return dec_.phases() == 4 ? 2 : 1; }  // of the pictures' sides: 2 for an X2 decoder, whose frames are [32h][32w][3]
  static bool is_x2(const SafeTensors& st);
  static size_t x2_bytes(int h, int w);  // what such a one takes beside the usual working memory
  // DiT latents (normalised) [24][T][h][w] fp32 host -> on_frame(rgb8 [16h][16w][3]) for every frame in order, on the
  // calling thread; the buffer is only valid during the call
  int decode(const std::vector<float>& zn, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame);

 private:
  std::string path_;
  H3VitDecoder dec_;
  std::vector<float> pq_w_, pq_b_, mean_, std_;
  PinnedStage stage_{"H3 video frames"};
};

extern const float kH3LatMean[24], kH3LatStd[24];

}  // namespace korat
