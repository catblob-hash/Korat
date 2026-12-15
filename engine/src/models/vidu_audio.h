// Vidu S3 Avatar audio conditioning (official engine/apps/media.py _build_avatar_audio): per 1/50 s token, the 48 kHz
// DAC audio VAE's normalised 64-channel latent (GensPI/Vidu-S3 audio_vae, fp32 as the official runs it) next to
// wav2vec2-base-960h's last hidden state (768, bf16 as the official runs it). A silent 1/6 s head comes first
// (8 tokens); the body is padded to 0.5 s steps; the DAC encodes 0.5 s chunks with 5 tokens of context on each side.
#pragma once
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class DacEncoder {
 public:
  void load(const std::string& path);  // audio_vae folder (config.json + model.safetensors) or the safetensors
  void unload();
  bool loaded() const { return !convs_.empty(); }
  size_t bytes() const { return bytes_; }
  // stereo 48 kHz host fp32, planar [2][L] -> normalised latents host fp32 [tokens][64]
  std::vector<float> encode(const float* wave, int64_t L, int64_t stride);

 private:
  struct C1 {
    DBuf w, b;
    int cin = 0, cout = 0, kw = 1, stride = 1, pad = 0, dil = 1;
  };
  struct Op {  // snake (alpha) then conv; `res`: the unit's input is added to its output
    DBuf alpha;
    int conv = -1;
    bool res_begin = false, res_end = false;
  };
  C1 load_conv(const SafeTensors& st, const std::string& p, int stride, int pad, int dil);
  void run(const C1& c, const float* x, int64_t L, float* y, int64_t& Lout, bool add = false);

  std::vector<C1> convs_;
  std::vector<Op> ops_;
  std::vector<float> mean_, std_;
  int latent_ = 64;
  size_t bytes_ = 0;
};

class Wav2Vec2 {
 public:
  void load(const std::string& path);  // wav2vec2-base-960h folder or model.safetensors
  void unload();
  bool loaded() const { return !layers_.empty(); }
  size_t bytes() const { return bytes_; }
  // the official Wav2Vec2Encoder.encode: stereo 48 kHz planar [2][L] -> [round(L / 960)][768] (bf16 values)
  std::vector<float> encode(const float* wave, int64_t L, int64_t stride);

 private:
  struct Layer {
    Linear q, k, v, o, ff1, ff2;
    DBuf ln1w, ln1b, ln2w, ln2b;
  };
  std::vector<DBuf> fw_;  // feature convs, packed [k * Cin + c][512]
  std::vector<int> fk_, fs_;
  DBuf gn_w_, gn_b_, fp_lnw_, fp_lnb_, enc_lnw_, enc_lnb_, pos_w_, pos_b_;
  Linear proj_;
  std::vector<Layer> layers_;
  int D_ = 768, H_ = 12, F_ = 3072;
  size_t bytes_ = 0;
};

// [8 + 50 duration][64 + 768] fp32 (duration in 0.5 s steps; the audio trimmed / padded to it)
std::vector<float> vidu_avatar_audio(DacEncoder& dac, Wav2Vec2& w2v, const float* wave, int64_t L, double duration);

}  // namespace korat
