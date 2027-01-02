// The encoder of LTX-2's audio VAE (ltx-core model/audio_vae): stereo sound at 16 kHz -> log-mel pictures (64 bands, 100 a second, on the CPU) -> the DiT's sound
// tokens, 25 a second: 2-D convolutions causal in time, three sizes of two residual blocks, the decoder's norms (RMS over a place's channels). bf16.
// Original names, in the audio VAE's file or the whole checkpoint (audio_vae.encoder.*).
#pragma once
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class LtxAudioEncoder {
 public:
  static constexpr int ZC = 128, RATE = 16000, BANDS = 64;
  static bool has(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }

  static int tokens(size_t samples) { return (int)((samples / 160 + 1 + 3) / 4); }  // of so many samples a channel
  // samples [n][2] -> [2][T][64], T = 1 + n / 160: torchaudio's MelSpectrogram (1024 points, periodic Hann window, ends mirrored, magnitudes, Slaney's bands of equal
  // area up to 8 kHz), ln max(., 1e-5)
  static std::vector<float> mels(const float* x, size_t n);
  // -> normalised tokens [tokens(n)][128]
  std::vector<float> encode(const float* x, size_t n) const;
  std::vector<float> latents(const std::vector<float>& mel, int T) const;

 private:
  struct Res { Conv c1, c2, sc; bool has_sc = false; };
  struct Level { std::vector<Res> r; Conv down; bool has_down = false; };
  struct Img { DBuf b; int H = 0, W = 0, C = 0, Cp = 0; };
  Img conv(const Conv& c, const Img& x, int stride, const Img* resid) const;
  Img normed(const Img& x) const;
  Img res(const Res& r, Img x) const;

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0;
  std::vector<float> mean_, std_;
  Conv in_, out_;
  std::vector<Level> levels_;
  Res mid_[2];
  DBuf ones_;
};

}  // namespace korat
