
// 2 2 4 4 5 6, no tanh), fp32, on the convolutions of models/codec1d.h. The decoders people use differ only in their weights (YuE2-Vae, -legacy, merges of the two) or
// have more residual units of the same kind (goldhub/YuE2-VAE-RS-x3: three at the frame rate, six a block); decoders without an encoder have m-a-p's Standard one.
// Two files of goldhub's decode by a wider latent: one makes 128 values 50 times a second of the 64 (U1, read whole), the other is a grown decoder of those (D256).
// All names they come under (m-a-p, ComfyUI's vae.*, yue2.cpp, HOT-Step, audio.cpp, llama.cpp's mmproj, the VAE-RS files) become diffusers' here.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/codec1d.h"
#include "models/codec1d_enc.h"

namespace korat {

class Yue2Vae {
 public:
  static constexpr int kLatent = 64, kSound = 2, kRate = 48000, kHop = 1920;
  struct Has { bool decoder = false, encoder = false, wide = false; };  // wide: the decoder reads the 128 values: `load` needs the file that makes them
  static Has has(const SafeTensors& st);
  static bool widens(const SafeTensors& st);                       // the file that makes them
  void load(const std::string& path, bool encoder, bool decoder, const std::string& widener = "");  // loads what is missing of the two
  void unload() { *this = Yue2Vae(); }
  void drop_encoder() { enc_ = DacEncoder1d(); }
  bool has_encoder() const { return enc_.loaded(); }
  bool has_decoder() const { return !blocks_.empty(); }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_ + enc_.bytes(); }
  // samples of so many frames: 1920 a frame, 64 fewer in all where the block of stride 5 gives one value less (m-a-p's; VAE-RS's gives them all)
  int64_t samples(int frames) const;
  size_t work(int frames) const;            // scratch of a piece of so many frames
  int piece_frames(size_t room) const;

  // z rows [frames][64] on the host; put(first sample, n, planes [2][n]) as each piece is there, false stops. The pieces have the bits of the whole
  bool decode(const float* z, int frames, int piece, const std::function<bool(int64_t, int64_t, const float*)>& put) const;
  // planes [2][n] on the host -> means and scales [n / 1920][128]; the mean is the latent
  std::vector<float> encode(const float* sound, int64_t n, int piece, const std::function<bool()>& go = {}) const;

 private:
  struct Unit { DBuf act1, act2; Conv1dLayer c7, c1; };
  struct Block { DBuf act; Conv1dLayer up; std::vector<Unit> units; };  // the first one of a grown decoder: no `up`, units alone
  DBuf range(const float* x, int L, int64_t n0, int64_t n1) const;
  struct Res { DBuf nw, nb; Conv1dLayer c1, c2; };
  struct Wide { Conv1dLayer in, up, out, skip; std::vector<Res> a, b; DBuf one; } wide_;
  DBuf widen(const float* z, int frames) const;  // planes [128][2 frames]
  Conv1dLayer in_, out_;
  DBuf act_out_;
  std::vector<Block> blocks_;
  DacEncoder1d enc_;
  size_t bytes_ = 0;
  std::string path_;
};

}  // namespace korat
