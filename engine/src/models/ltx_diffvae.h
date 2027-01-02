// The pixel decoder of LTX-2.5 (decoder.* of its "diffusion decoder" file): a transformer over the video's own grid with attention over a box of
// neighbours (arch/na3d.h). Four stages make a context of 256 channels a place of 1 x 4 x 4 pixels out of the latents (2048 / 1024 / 512 / 512
// wide, 4 / 6 / 4 / 2 blocks, linear + shuffle between them), then 8 blocks of 256 turn noise and that context into pixels in one step.
// Follows diffusers' LTX2VideoDiffusionDecoderModel, its tiles included (the last stage and the pixel blocks in overlapping tiles, blended).
// Weights and residual stream bf16.
// With keyframes (ltx-core's decode with keyframes; diffusers has none): single frames of their own latents go through the whole network beside the video, on the same weights and a tag
// added to their latents. The streams meet in the attention alone, one softmax: a video frame sees its box and the two nearest planes, a plane itself and the two nearest frames (arch/na3d.h
// na_joint). They lie in one volume, the planes as frames behind the video's.
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "arch/na3d.h"
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

// A video's keyframes: latents [at.size()][h][w][128], each a picture of its own, at these picture frames of the whole video, ascending; start: the picture frame the latents that are decoded begin at
struct LtxKeyframes {
  std::vector<int> at;
  std::vector<float> lat;
  int start = 0;
  explicit operator bool() const { return !at.empty(); }
};

class LtxDiffVAE {
 public:
  static constexpr int ZC = 128, SPACE = 32, TIME = 8;
  static bool is_diffusion_decoder(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }

  // a tile of the decoded video in pixels and frames, and how far apart two of them start (the official ones)
  struct Tiles { int h = 768, w = 768, t = 80, dh = 704, dw = 704, dt = 56; bool on = true; };
  // Normalised latents [f][h][w][128], f >= 2 -> 1 + 8 (f - 1) frames, RGB8 as LtxVideoVAE::decode_rgb hands them over. The noise is the card's
  // (kern::noise_bf16) from `seed`, or for tests noise(tile, places): patchified rows [places][48].
  // values, on_values: fp32 frames, clamped to [-1, 1], as well
  std::function<void(const float*, int)> on_values;
  // Fewer than three latent frames: the last one again behind them, for the boxes (a single frame is a clip of its own: ltx-core's decode_single_frames)
  using Noise = std::function<std::vector<float>(int, size_t)>;
  using Keys = LtxKeyframes;  // (for tests their noise is asked for behind the tile's)
  void decode_rgb(const float* lat, int f, int h, int w, uint64_t seed, const Tiles& tiles, const std::function<void(const uint8_t*, int)>& on_frames,
                  std::vector<float>* values = nullptr, const Noise& noise = {}, const Keys& keys = {});
  // bytes a decode takes on the card beside the weights, with so many keyframes
  size_t decode_bytes(int f, int h, int w, const Tiles& t, int planes = 0) const;
  // ... of them those a tile takes with its frames (the clip's features wait in RAM where both do not fit: the same bits); values: on_values is set
  size_t tile_bytes(int f, int h, int w, const Tiles& t, int planes, bool values) const;
  // the makers' tiles, or on a card that has not `room` for one the largest smaller ones that share as much (64 pixels, 24 frames)
  Tiles fitting(int f, int h, int w, int planes, bool values, size_t room) const;
  // the keyframes a decode of picture frames [lo, hi] goes by: those between, the last one before and the first one after (planes_for_tile)
  static std::vector<int> keys_near(const std::vector<int>& at, int lo, int hi);

 private:
  struct Block {
    DBuf n1, n2;            // norm gains [C]
    Linear qkv, out, up, down;  // up: [16 gate | 16 up] groups
    DBuf qw, kw;            // [64], the logits' factor in qw
    Linear ctx;             // pixel blocks: of the context
    std::vector<float> n1h, n2h, table;  // ... and what its scales and shifts are made of
    // pixel blocks of 256 columns: the weights as na_head and na_tail read them (fragments on either path), in place of the linears above
    DBuf wq, bq, wo, bo, wu, wd, wc, bc;
  };
  struct Stage { std::vector<Block> b; int C = 0, win[3] = {}; Linear up; int st = 1, ss = 1; };
  // [rows][C] bf16: T frames of the video, and behind them, from an even frame on, P planes (what is left to an even number: zeros)
  struct Vol {
    DBuf x;
    int T = 0, H = 0, W = 0, C = 0, P = 0;
    int first() const { return P ? (T + 1) / 2 * 2 : T; }           // the first plane
    int frames() const { return first() + (P + 1) / 2 * 2; }
    int64_t plane() const { return (int64_t)H * W; }
    int64_t rows() const { return frames() * plane(); }
    // the rows in use: the video's, the planes'
    std::vector<std::pair<int64_t, int64_t>> runs() const { std::vector<std::pair<int64_t, int64_t>> r{{0, T * plane()}}; if (P) r.push_back({first() * plane(), P * plane()}); return r; }
  };
  // The rotations' tables, and with planes who sees whom
  struct Rope {
    DBuf t[3];
    DBuf more, own;            // NaJoint::more of the video's frames, of the planes
    std::vector<int> twice;    // layers of cubes made once more, from an odd frame on, behind the volume's
    int layers = 0;
  };

  std::string nm(const std::string& diffusers) const;
  Block load_block(const SafeTensors& st, const std::string& p, bool pixel);
  Linear load_l(const SafeTensors& st, const std::string& name, const std::string& gate, const std::vector<int>* perm = nullptr);
  void block(const Block& b, Vol& v, const int* win, const Rope& r, const bf16_t* ctx, bool pixel) const;
  Rope rope(const Vol& v, const std::vector<float>& times = {}) const;  // times: where the planes are, in the volume's frames
  static std::vector<float> times(const Keys& k, int stride, float origin);
  Vol raise(const Stage& s, const Vol& v, bool drop) const;
  static DBuf volume(const Vol& v);
  template <class F>
  void attention(const Vol& v, const int* win, const Rope& r, const kern::NaEpi& e, int64_t most, bool planes, F&& f) const;
  void pixels(Vol& x, const Rope& r, const bf16_t* ctx) const;  // all pixel blocks

  bool loaded_ = false, orig_ = false;
  std::string pre_, path_;
  size_t bytes_ = 0;
  std::vector<float> mean_, std_, tag_;
  Linear in_, xt_, end_;
  std::vector<Stage> stages_;
  std::vector<Block> pix_;
  int pwin_[3] = {11, 11, 11};
  std::vector<float> endn_, tmod_;   // the last norm's gain; the shared scales and shifts [7][C] at time 1
};

}  // namespace korat
