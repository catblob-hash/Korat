// MiniMax-H3 audio VAE decoder (diffusers AutoencoderKLMiniMaxH3Audio.decode): de-normalise -> dec_in_proj ->
// BigVGAN (conv_pre, 7 transposed-conv upsamplers x5 x5 x2 x2 x2 x2 x2, each followed by the mean of three AMP
// blocks with anti-aliased SnakeBeta activations) -> activation_post -> conv_post -> clamp. The VAE is mono; stereo
// is two batch items. 800 samples per latent at 32 kHz. Whole clip in one pass, no chunking (as official).
// Everything fp32 (the official code keeps this model in fp32 too). Weight norm is folded in the checkpoint.
#pragma once
#include <string>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "core/safetensors.h"
#include "arch/kernels.h"
#include "models/codec1d_enc.h"

namespace korat {

class H3AudioVAE {
 public:
  void load(const std::string& path);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  int hop() const { return hop_; }  // samples per latent (800)

  // normalised DiT audio latents [2 ch][32][Ta] fp32 host (ch0 = left) -> interleaved stereo float samples
  // [Ta*800][2] at 32 kHz, clamped to [-1, 1]
  std::vector<float> decode(const std::vector<float>& zn, int Ta);

  static bool is_h3_audio(const SafeTensors& st);

 private:
  struct C1d {
    Conv1dLayer f;
    int cin = 0, cout = 0, k = 1, dil = 1;
  };
  struct Up {
    Conv1dLayer f;
    int cin = 0, cout = 0, k = 0, r = 1, pad = 0, ntap = 0;
  };
  struct Act {  // SnakeBeta: [exp(alpha) | 1 / (exp(beta) + 1e-9)]
    DBuf ab;
    int c = 0;
  };
  struct AMP {
    C1d c1[3], c2[3];
    Act a[6];
  };
  struct Stage {
    Up up;
    std::vector<AMP> rb;
  };
  C1d load_c1d(const SafeTensors& st, const std::string& p, int dil, bool bias = true);
  Up load_up(const SafeTensors& st, const std::string& p, int rate);
  Act load_act(const SafeTensors& st, const std::string& p);
  void conv(const C1d& c, const float* x, int B, int L, float* y, const float* resid);
  void up(const Up& u, const float* x, int B, int L, float* y);
  void act(const Act& a, const float* x, int B, int L, float* y);

  bool loaded_ = false;
  size_t bytes_ = 0;
  std::string path_;
  int zc_ = 32, hop_ = 800;
  std::vector<float> mean_, std_;  // [zc]
  C1d in_proj_, pre_;
  std::vector<Stage> stages_;
  Act post_act_;
  DBuf post_w_;  // [C][k]
  int post_c_ = 0, post_k_ = 0;
  kern::H3AFilter filt_{};
};

// The same VAE's encoder (fp32, as the official code): DAC's strided convolutions down to 40 values a second, one block of causal attention over them, the posterior's mean.
// A sound longer than the VAE's 800-sample steps is filled up with zeros
class H3AudioEncoder {
 public:
  void load(const std::string& path);  // the audio VAE's file
  void unload() { *this = H3AudioEncoder(); }
  bool loaded() const { return enc_.loaded(); }
  const std::string& path() const { return path_; }
  size_t bytes() const { return enc_.bytes() + bytes_; }
  // planes [2][n] at 32 kHz -> normalised latents [2][32][Ta], Ta = ceil(n / 800)
  std::vector<float> encode(const std::vector<float>& stereo, int& Ta);

 private:
  struct Lin {  // the block but for its widest layer runs on the host: some 600 rows, once a sound
    std::vector<float> w, b;
    int in = 0, out = 0;
  };
  DacEncoder1d enc_;
  Conv1dLayer qkv_;
  DBuf n1w_, n1b_;
  Lin proj_, attn_, w0_, w1_, w2_, mean_proj_;
  std::vector<float> n3w_, n3b_, n2w_, n2b_, nmw_, nmb_;
  std::vector<float> mean_, std_;
  std::string path_;
  size_t bytes_ = 0;
};

}  // namespace korat
