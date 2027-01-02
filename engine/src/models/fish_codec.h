// Fish Audio's codec (S2 and Drama 3 share it): 44.1 kHz <-> 21.5 frames a second of ten codes, the first of 4096, nine of 1024. DAC with every convolution causal, transformers with
// windows around the quantisers, fp32 on the 1-D kernels (arch/audio1d.h, arch/seq1d.h).
//   to sound: codebook sums, 8 layers (window 128), two doublings with ConvNeXt blocks, the DAC decoder (512 samples a value), tanh
//   to codes: the DAC encoder with 4 layers (window 512) behind its last block, two halvings with ConvNeXt blocks, 8 layers (window 128), the quantisers (nearest by angle)
// Files: codec.pth as published, or the same names in a safetensors or GGUF file (the community's single files); weights normalised or folded.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "models/qwen_tts_codec.h"

namespace korat {

class FishCodec {
 public:
  static constexpr int kBooks = 10, kRate = 44100, kHop = 2048;
  static bool is_codec(const SafeTensors& st, const std::string& prefix = "");
  static std::string prefix(SafeTensors& st);  // of its names in a file: none, or audio.cpp's (the model and the codec in one GGUF); no codec: fails
  static bool other_names(SafeTensors& st);    // llama.cpp's and speech.cpp's files: the makers' names beside theirs (fish_codec_files.cpp); false: neither
  static bool has_encoder(const SafeTensors& st, const std::string& prefix = "");
  // either half; a file without the encoder: recordings cannot be read
  void load_decoder(const SafeTensors& st, const std::string& prefix = "");
  void load_encoder(const SafeTensors& st, const std::string& prefix = "");
  void unload_encoder();
  void unload() { *this = FishCodec(); }
  bool loaded() const { return dac_.loaded(); }
  bool hears() const { return enc_.loaded(); }
  size_t bytes() const { return bytes_ + enc_bytes_; }
  // the samples of frames [a, b) of a sound of codes [T][10], bit for bit those of the whole sound whatever the piece: what a stream needs. Codes the codec has not count as its last
  std::vector<float> frames(const int* codes, int T, int a, int b) const;
  std::vector<float> decode(const std::vector<int>& codes) const;  // all of it, 64 frames at a time
  size_t work(int frames) const;                                   // VRAM such a piece takes
  // samples at 44.1 kHz -> codes [T][10], T = ceil(samples / 2048)
  std::vector<int> encode(const std::vector<float>& x, int& T) const;
  mutable std::function<void(const char*, const float*, int, int)> tap;  // checks: planes [C][L] of every stage

 private:
  struct Next { Conv1dLayer l1, l2; DBuf dw, dwb, nw, nb, g; };  // a ConvNeXt block
  Next load_next(const SafeTensors& st, const std::string& p, int C) const;
  static size_t next_bytes(const Next& n) { return n.l1.bytes() + n.l2.bytes() + n.dw.size(); }
  DBuf next(const Next& n, const DBuf& x, int C, int T) const;
  RvqTable first_, rest_;
  CausalSeq1d post_;
  DBuf post_norm_;
  std::vector<Conv1dLayer> up_;
  std::vector<Next> up_next_;
  DacDecoder dac_;
  size_t bytes_ = 0, enc_bytes_ = 0;
  // ---- the encoder
  DacEncoder1d enc_;
  CausalSeq1d enc_seq_, pre_;
  DBuf enc_norm_, enc_act_, pre_norm_;
  Conv1dLayer enc_out_, p1_, p2_;
  std::vector<Conv1dLayer> down_;
  std::vector<Next> down_next_;
  RvqTable sem_;
  RvqSearch find1_, find9_;
};

}  // namespace korat
