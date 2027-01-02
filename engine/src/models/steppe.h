// Steppe (TensorForger, MIT): generative upscalers of latents, twice the height and width, and for Wan 2.1's latents twice the frame rate; one step (distilled) or some thirty (flow).
// A transformer on the grid of the larger latent, a token a pixel of it: attention inside windows of 8 x 8, every other block's moved by half of one, with learned biases; a feed
// forward with a depthwise 3 x 3 convolution; for clips a causal gated mixture of two frames. It makes what is missing (the "residual") over the latent enlarged bilinearly.
//   flux_2: FLUX.2's latents unpacked, 32 channels (MOSS-Image, Ideogram 4.6)      wan_2_1: 16 channels, pictures and clips (Anima, Krea 2, Wan 2.1's relatives)
//   h3_image -> flux_2: a "translator": MiniMax H3-Image's latents (24 channels, 16 pixels a place) as FLUX.2's (32 channels, 8 pixels a place)

#pragma once
#include <atomic>
#include <functional>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class Steppe {
 public:
  struct Settings {
    bool space = true, time = false;   // what doubles
    float sharpness = -1.f;            // "hff": fine detail, 0 .. 1; below 0: the model's own choice
    float guidance = 1.f;              // flow: positive over negative sharpness, two passes a step; one step: an input it was distilled with, 1 .. 2
    float negative = -1.f;             // the sharpness guided away from
    int steps = 0;                     // flow only; 0, shift 0: the makers' (30 / 2, Wan 20 / 4)
    float shift = 0.f;
    float noise = -1.f;                // the noise's size; below 0: 1, 0.8 for frames alone
    int window = 0, context = 2;       // clips: source frames made at a time (0: all), frames in front of each that are seen again
  };
  struct Out { std::vector<float> z; int T = 0, h = 0, w = 0; };

  static bool is(const SafeTensors& st);
  void load(const std::string& path, const StagePrec& prec);
  void unload() { *this = Steppe(); }
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  std::string mode_desc() const { return blocks_.empty() ? "" : prec_desc(blocks_[0].up, prec_); }
  const std::string& from() const { return from_; }   // latent spaces, as the file names them
  const std::string& to() const { return to_; }
  bool one_step() const { return guided_; }
  bool frames() const { return time_; }                // takes `time`
  int steps(const Settings& s) const { return guided_ ? 1 : s.steps > 0 ? s.steps : time_ ? 20 : 30; }
  int in_channels() const { return Cs_; }
  size_t work_bytes(int T, int h, int w, const Settings& s) const;

  // z [T][h][w][C], normalised as the networks take it -> the larger latent, likewise. randn: normal numbers (the makers': torch's generator on the CPU with the seed);
  // step(done, of): behind each step over a stretch of the clip
  Out run(const std::vector<float>& z, int T, int h, int w, const Settings& s, const std::function<void(float*, size_t)>& randn, const std::function<void(int, int)>& step,
          const std::atomic<bool>& cancel);
  // one evaluation (tests): x [T'][H][W][C] at sigma -> the velocity
  std::vector<float> velocity(const std::vector<float>& x, float sigma, const std::vector<float>& z, int T, int h, int w, int To, bool space, float sharpness, float guidance);
  // the embedding all blocks see (fp32)
  std::vector<float> condition(float sigma, float sharpness, float guidance) const;

 protected:  // (models/steppe_film.h: MiniMax H3's)
  struct Dense { std::vector<float> w, b; int n = 0, k = 0; };   // of the host: conditions; w [k][n]
  struct Block {
    Linear qkv, out, up, down, tin, tout;
    DBuf nw, table, dw, db, tw;                                  // the norms of q and k, the biases, the depthwise convolution, the frames' weights
    Dense mod;
  };
  struct Norm { DBuf w, b; };
  struct Res { Norm n1, n2; Conv c1, c2; };
  struct Mods { DBuf v; DBuf af, bf; };                          // [L][3 parts][scale + 1 | shift | gate][D]
  struct Source { DBuf z; std::vector<DBuf> f; std::vector<float> base; int To = 0, H = 0, W = 0; };  // f: a source frame's features at its own size
  static Dense dense(const SafeTensors& st, const std::string& p);
  static std::vector<float> apply(const Dense& d, const std::vector<float>& x);
  static std::vector<float> silu(std::vector<float> v);
  static std::vector<float> unit(std::vector<float> c);          // of mean square 1
  static Conv load_up(const SafeTensors& st, const std::string& n, int S);  // the convolution whose channels become pixels
  std::vector<float> embed(const Dense* mlp, float v, float scale) const;
  const Mods& mods(const std::vector<float>& cond);
  std::vector<float> larger(const std::vector<float>& z, int T, int h, int w, int To, bool space) const;
  Source source(const std::vector<float>& z, int T, int h, int w, int To, bool space) const;
  void enlarge(const bf16_t* x, int h, int w, bf16_t* y) const;  // ... on features of h x w places
  // the latent out to whole windows (its last row and column over again), and what that becomes; what comes out cut back to the size asked for
  struct Padded { std::vector<float> z; int h = 0, w = 0, H = 0, W = 0; };
  Padded padded(const std::vector<float>& z, int T, int h, int w, bool space) const;
  std::vector<float> drawn(const std::function<void(float*, size_t)>& randn, int To, int H, int W, float size) const;
  Out cut(const std::vector<float>& z, int To, const Padded& p, int h, int w) const;
  void norm(const Norm& n, const bf16_t* x, int64_t P, bf16_t* y) const;
  void conv(const Conv& c, const bf16_t* x, int H, int W, bf16_t* y, const float* bias = nullptr, const bf16_t* resid = nullptr) const;
  std::vector<float> pass(const std::vector<float>& x, const Mods& m, const Source& s, int T, int h, int w, bool space) const;
  void attention(const Block& b, float* x, int T, int H, int W, int sh, const float* m) const { attention(b, x, T, H, W, sh, sh, m); }
  void attention(const Block& b, float* x, int T, int H, int W, int sy, int sx, const float* m) const;  // the windows moved by sy rows, sx columns
  void frames(const Block& b, float* x, int T, int64_t P, const float* m, DBuf* prev, bool more) const;
  void feed_forward(const Block& b, float* x, int T, int H, int W, const float* m) const;
  void feed_rows(const Block& b, const float* x, float* y, int T, int H, int W, int above, int core, const float* m) const;
  Out stretch(const std::vector<float>& z, const std::vector<float>& noise, int T, int h, int w, int To, const Settings& s, const std::function<void()>& step, const std::atomic<bool>& cancel);

  bool loaded_ = false, guided_ = false, time_ = false;
  std::string path_, from_, to_;
  size_t bytes_ = 0;
  StagePrec prec_;
  int D_ = 0, C_ = 0, Cs_ = 0, H_ = 0, F_ = 0, E_ = 0, S_ = 0;   // width, channels out and in, heads, feed forward, condition, source encoder
  std::vector<float> std_, std_time_, mean_, base_w_, base_b_;
  Dense sigma_[2], hff_[2], guide_[2], frame_[2], outmod_;
  std::vector<float> null_;
  Conv in_, src_in_, src_up_;
  std::vector<Res> src_;
  Norm src_n_;
  Linear src_out_, src_ph_, last_;
  std::vector<Block> blocks_;
  DBuf mask_, rope_;                                             // rope_: the turns inside a window (kern::Window8Args::rope), in place of the biases
  Mods mods_;                                                    // of the last condition
  std::vector<float> mods_of_;
};

}  // namespace korat
