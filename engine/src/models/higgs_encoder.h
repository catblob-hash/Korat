// Encoder half of the Higgs audio tokenizer v2 (transformers' HiggsAudioV2TokenizerModel; its decoder: models/omnivoice.h): mono sound at 24 kHz ->
// 25 frames a second of 8 codes. Two looks at the sound, both fp32 as officially: DAC's convolutions, and the mean of a HuBERT's hidden states
// (at 16 kHz) through a few more convolutions; a linear over both, then the residual quantiser.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "models/codec1d_enc.h"

namespace korat {

class HiggsAudioEncoder {
 public:
  static bool is_higgs(const SafeTensors& st);
  void load(const std::string& path);
  void unload() { *this = HiggsAudioEncoder(); }
  bool loaded() const { return dac_.loaded(); }
  size_t bytes() const { return bytes_; }
  int books() const { return rvq_.levels(); }
  // samples (a multiple of `hop`) -> codes [T][books]
  std::vector<int> encode(const std::vector<float>& x) const;
  static constexpr int kHop = 960, kRate = 24000;
  // checks: every stage's values as they are made (name, planes)
  mutable std::function<void(const char*, const float*, int, int)> tap;

 private:
  struct Unit { Conv1dLayer c1, c2; };
  struct Block { std::vector<Unit> units; Conv1dLayer conv; };
  DacEncoder1d dac_;
  HubertEncoder hub_;
  Conv1dLayer sem_, fc_, first_;
  std::vector<Block> blocks_;
  RvqSearch rvq_;
  size_t bytes_ = 0;
};

}  // namespace korat
