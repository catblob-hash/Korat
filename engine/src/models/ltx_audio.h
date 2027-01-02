// The sound of LTX-2: latents (25 a second, 8 channels x 16 bins) -> log-mel pictures of both channels (a 2-D convolution decoder, causal in
// time, bf16) -> samples. Vocoder of 2.3 / 2.5: BigVGAN to 16 kHz, whose own log-mels go through a second one that adds what lies above to the same
// samples resampled to 48 kHz; of 2.0: a HiFi-GAN with leaky ReLUs to 24 kHz. The vocoders run in fp32 on the 1-D audio kernels (arch/audio1d.h, the
// anti-aliased SnakeBeta: h3a_act), the mel step between them and the resampler on the CPU.
// Original names (audio_vae.*, vocoder.*, in a file of their own or the whole checkpoint) and diffusers'.
#pragma once
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/codec1d.h"
#include "models/layers.h"

namespace korat {

// A stack of transposed convolutions, each followed by the mean of residual blocks (kernels 3, 7, 11, dilations 1, 3, 5)
class LtxVocoder {
 public:
  static bool has(const SafeTensors& st, const std::string& prefix);
  void load(const SafeTensors& st, const std::string& prefix, const std::vector<int>& rates, bool tanh_out);
  bool loaded() const { return !stages_.empty(); }
  int in_channels() const { return in_.cin; }
  int hop() const { return hop_; }
  size_t bytes() const { return bytes_; }
  // x [in][T] -> [2][T hop]
  std::vector<float> run(const float* x, int T) const;

 private:
  struct Act { DBuf ab; };
  struct Unit { Conv1dLayer c1[3], c2[3]; Act a[6]; };
  struct Stage { Conv1dLayer up; std::vector<Unit> u; };
  Act load_act(const SafeTensors& st, const std::string& p);
  void act(const Act& a, const float* x, int C, int L, float* y, float slope) const;
  std::string nm(const std::string& diffusers) const;

  Conv1dLayer in_, out_;
  std::vector<Stage> stages_;
  Act last_;
  bool snake_ = false, orig_ = false, tanh_ = false;
  std::string pre_;
  int hop_ = 1;
  size_t bytes_ = 0;
  kern::H3AFilter filt_{};
};

class LtxAudio {
 public:
  static constexpr int ZC = 128;            // a token: 8 channels x 16 bins
  static bool is_audio_vae(const SafeTensors& st);
  void load(const std::string& vae, const std::string& vocoder);  // files (the same one twice for a whole checkpoint)
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_ + v1_.bytes() + v2_.bytes(); }
  int rate() const { return rate_; }
  // normalised tokens [n][128] -> samples [m][2] in [-1, 1]
  std::vector<float> decode(const float* z, int n) const;
  std::vector<float> mels(const float* z, int n) const;            // [2][64][4 n - 3]: a channel's bins one after the other
  std::vector<float> samples(const std::vector<float>& mel, int T) const;

 private:
  struct Res { Conv c1, c2, sc; bool has_sc = false; };
  struct Level { std::vector<Res> r; Conv up; bool has_up = false; };
  struct Img { DBuf b; int H = 0, W = 0, C = 0, Cp = 0; };
  Img conv(const Conv& c, const Img& x, int pad_top, bool up, const Img* resid) const;
  Img normed(const Img& x) const;
  Img res(const Res& r, Img x) const;

  bool loaded_ = false;
  std::string vae_, voc_;
  size_t bytes_ = 0;
  int rate_ = 24000;
  std::vector<float> mean_, std_;
  Conv in_, out_;
  Res mid_[2];
  std::vector<Level> levels_;               // from the coarsest
  DBuf ones_;
  LtxVocoder v1_, v2_;
  DBuf stft_;                               // [514][512]: the windowed cosines, then the sines
  std::vector<float> melb_;                 // [64][257]
};

}  // namespace korat
