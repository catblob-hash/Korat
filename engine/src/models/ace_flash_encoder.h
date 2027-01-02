// The MS2 latent encoder for ACE-Music V1 Flash (mcnameface's, another author's than the model): 48 kHz stereo -> the decoder's latents, 128 values at 25 frames a second. After

//   middle and side as spectra of 4096 every 480 samples; three views of them (values and turns of 4 neighbouring bins with what lies between the sides; the lowest 64 bins; magnitudes) go
//   through a pyramid of four strided convolutions with a residual unit each, joined to one row of 640 a frame; twelve gated blocks with a depthwise convolution over time; a head.
//   Then the bass: the latent's own sound below 375 Hz (the decoder on its lowest bins, AceFlashDecoder::low) against the input's, by a small network that moves 16 directions of the latent.
// The convolutions run on the card, everything with one row a frame and the transforms on the host, all in fp32. A song goes through in windows of 96 frames with 16 more to either side.
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "models/ace_flash_decoder.h"

namespace korat {

class AceFlashEncoder {
 public:
  void load(const std::string& path);
  void unload();
  bool loaded() const { return !path_.empty(); }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  static constexpr size_t work_bytes() { return (size_t)1200 << 20; }  // (and the decoder's own)
  // sound [n][2] -> [ceil(n / 1920)][128]. tell(frames done, of): false stops (an empty result)
  std::vector<float> encode(const std::vector<float>& sound, AceFlashDecoder& dec, const std::function<bool(int, int)>& tell) const;
  std::vector<float> window(const float* sound, int frames, AceFlashDecoder& dec) const;  // [frames * 1920][2] at once
  static constexpr int kWindow = 96, kContext = 16;

 private:
  struct Down {
    int cin = 0, cout = 0, kt = 0, kf = 0, st = 1, sf = 1;
    DBuf w, b, g1w, g1b, w3, b3, g2w, g2b, w1, b1;
  };
  struct Lin { std::vector<float> w, b; int N = 0, K = 0; };
  struct Norm { std::vector<float> w, b; };
  struct Step { Norm pre; Lin expand, out; std::vector<float> cw, cb; int dil = 1; };
  DBuf down(const Down& d, DBuf x, int& H, int& W) const;
  std::vector<float> trunk(const float* mid, const float* side, int T) const;
  std::vector<float> bass(const float* mid, const std::vector<float>& z, const std::vector<float>& low, int T) const;
  Down pyramid_[4];
  Norm n_proj_, n_wide_, n_head_;
  Lin proj_, low_, wide_, head_;
  std::vector<Step> steps_;
  Lin patch_[3];                       // convolutions over time: K = kernel x channels
  std::vector<float> mean_, std_, sub_;
  int dirs_ = 0;
  std::string path_;
  size_t bytes_ = 0;
};

}  // namespace korat
