

// 1-D kernels (arch/audio1d.h, arch/voice.h). All of it causal: a piece of a long sound, or the newest frames of one that is still being made, are the whole's
// values bit for bit, whatever is cut where; every layer makes what the ones behind it read of it.
// Names: encoder.* and decoder.* of audiovae.pth (or .safetensors), or those GGUF files stand for (core/gguf_speech.h).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "arch/voice.h"
#include "models/codec1d.h"

namespace korat {

class VoxVae {
 public:
  static bool is_vae(const SafeTensors& st);
  void load(const std::string& path, bool encoder, bool decoder);  // what is missing of the two
  void drop_encoder() { enc_ = Encoder(); }
  void unload() { *this = VoxVae(); }
  bool has_encoder() const { return !enc_.blocks.empty(); }
  bool has_decoder() const { return !dec_.blocks.empty(); }
  size_t bytes() const { return enc_.bytes + dec_.bytes; }
  int channels() const { return zc_; }
  int hop() const { return hop_; }            // samples out a frame
  int chunk() const { return chunk_; }        // samples in a frame
  static constexpr int kIn = 16000, kOut = 48000;  // VoxCPM2's
  int in() const { return 25 * chunk_; }      // samples a second it hears, makes
  int out() const { return 25 * hop_; }

  // the samples of the frames [f0, f1) of B sounds whose first f1 frames are z[b] [f1][channels()]
  std::vector<std::vector<float>> decode(const std::vector<const float*>& z, int f0, int f1) const;
  std::vector<float> decode(const std::vector<float>& z) const;  // a whole one, 10 s at a time
  size_t work(int frames, int B = 1) const { return (size_t)B * (size_t)(frames + 4) * hop_ * 32 * 4 * 6 + (64u << 20); }
  std::vector<float> encode(const std::vector<float>& x) const;  // 16 kHz, zeros behind it to a whole frame -> means [frames][channels()]
  mutable std::function<void(const char*, const float*, int, int)> tap;  // checks: planes

 private:
  struct Chan { DBuf k; int taps = 1, dil = 1; };             // a channel step's constants
  struct Unit { Chan c7; Conv1dLayer c1; DBuf act1; };        // act1 stands in front (it goes out with the step before), the one between them is in c7
  struct Decoder {
    struct Block { Chan cond; Conv1dLayer up; std::vector<Unit> units; };
    Chan in; Conv1dLayer in1, out; DBuf act_out;
    std::vector<Block> blocks;
    size_t bytes = 0;
  } dec_;
  struct Encoder {
    struct Block { std::vector<Unit> units; DBuf act; Conv1dLayer down; };
    Conv1dLayer in, mu;
    std::vector<Block> blocks;
    size_t bytes = 0;
  } enc_;
  Unit unit(const SafeTensors& st, const std::string& p, int dil, int C, size_t& bytes) const;
  void units(const std::vector<Unit>& u, DBuf& y, DBuf& sy, int B, int C, int N, const DBuf* act) const;  // act: of what comes behind; null: y stays, no sy
  DBuf decode_range(const float* z, int B, Span1d have, int64_t L, int64_t n0, int64_t n1) const;
  std::vector<Span1d> spans(int64_t L, int64_t n0, int64_t n1, Span1d& in) const;
  int zc_ = 64, hop_ = 1920, chunk_ = 640;
};

}  // namespace korat
