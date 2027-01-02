// The sound side of Qwen3-TTS (12.5 frames a second), fp32 on the 1-D kernels:
//   QwenTtsDecoder   Qwen3-TTS-Tokenizer-12Hz: 16 codes of 2048 a frame -> 24 kHz. Codebook sums, a causal transformer with a window of 72 frames, two
//                    doublings with ConvNeXt blocks, a causal DAC decoder with SnakeBeta
//   QwenTtsEncoder   its other half (Mimi's: a causal ELU encoder, a transformer with a window of 250, a halving, split residual quantisers):
//                    24 kHz -> codes, for a recording whose words are given
//   QwenTtsSpeaker   the ECAPA-TDNN in the Base models: a recording -> one vector as wide as the talker, and its mel front end
// Names: decoder.* and encoder.* of the tokenizer's model.safetensors, speaker_encoder.* of the model's.
// The language model between them (talker and code predictor): models/qwen_tts.h. What they exchange: QwenTtsVoice and rows of 16 codes.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "models/codec1d_enc.h"

namespace korat {

// Transformer layers over planes [D][T]: every query sees itself and the `window` - 1 rows before it. Rotate-half RoPE, layer scales on both
// branches; RMS norms with a SwiGLU, or LayerNorms with a GELU
class CausalSeq1d {
 public:
  struct Cfg { int D = 0, H = 0, d = 64, window = 0; float eps = 1e-5f, theta = 1e4f; bool rms = true; bool turn16 = false; };  // turn16: cos and sin as bf16 numbers
  // names: <prefix>layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn_layer_scale.scale, post_attention_layernorm,
  // mlp.{gate_proj, up_proj, down_proj | fc1, fc2}, mlp_layer_scale.scale}; or Fish Audio's, whose pairs that turn are neighbours: {attention_norm, attention.{wqkv, wo},
  // attention_layer_scale.gamma, ffn_norm, feed_forward.{w1, w3, w2}, ffn_layer_scale.gamma}
  void load(const SafeTensors& st, const std::string& prefix, const Cfg& c);
  bool loaded() const { return !layers_.empty(); }
  size_t bytes() const { return bytes_; }
  void run(DBuf& x, int T, int pos0 = 0) const;  // in place; pos0: the first time's number

 private:
  struct Layer { Conv1dLayer qkv, o, f1, f2; DBuf n1w, n1b, n2w, n2b, s1, s2; };
  Cfg c_;
  std::vector<Layer> layers_;
  size_t bytes_ = 0;
};

class QwenTtsDecoder {
 public:
  static bool is_decoder(const SafeTensors& st);
  void load(const std::string& path);
  void unload() { *this = QwenTtsDecoder(); }
  bool loaded() const { return dac_.loaded(); }
  int books() const { return rvq_.Q; }
  int hop() const { return hop_; }  // samples a frame: 1920
  size_t bytes() const { return bytes_; }
  // codes [T][books] -> T hop samples within -1 .. 1, made 300 frames at a time with 25 before them, as officially
  std::vector<float> decode(const std::vector<int>& codes, int T) const;
  // one such pass: what the talker's stream asks for: the last `T - skip` frames' samples
  std::vector<float> pass(const int* codes, int T, int skip) const;
  mutable std::function<void(const char*, const float*, int, int)> tap;  // checks

 private:
  struct Up { Conv1dLayer up, l1, l2; DBuf dw, dwb, nw, nb, g; };
  RvqTable rvq_;
  Conv1dLayer pre_, in_, out_;
  CausalSeq1d seq_;
  DBuf norm_;
  std::vector<Up> ups_;
  DacDecoder dac_;
  int hop_ = 0;
  size_t bytes_ = 0;
};

class QwenTtsEncoder {
 public:
  static bool is_encoder(const SafeTensors& st);
  void load(const std::string& path, int books = 16);  // (the file has 32 levels, the talker knows 16)
  void unload() { *this = QwenTtsEncoder(); }
  bool loaded() const { return !blocks_.empty(); }
  int books() const { return first_.levels() + rest_.levels(); }
  size_t bytes() const { return bytes_; }
  // samples at 24 kHz -> codes [T][books], T = ceil(samples / 1920)
  std::vector<int> encode(const std::vector<float>& x, int& T) const;
  mutable std::function<void(const char*, const float*, int, int)> tap;

 private:
  struct Block { Conv1dLayer c1, c2, down; };
  Conv1dLayer in_, out_, half_, p1_, p2_;
  std::vector<Block> blocks_;
  CausalSeq1d seq_;
  RvqSearch first_, rest_;
  size_t bytes_ = 0;
};

// log mel rows as Qwen3-TTS (and Matcha / HiFi-GAN before it) takes them: 24 kHz, 1024-point frames 256 apart under a Hann window, ends mirrored,
// 128 Slaney bands up to 12 kHz, ln max(|.|, 1e-5). -> planes [128][T]
std::vector<float> qwen_tts_mel(const std::vector<float>& x, int& T);

class QwenTtsSpeaker {
 public:
  static bool is_speaker(const SafeTensors& st);
  void load(const SafeTensors& st, const std::string& prefix = "speaker_encoder.");
  bool loaded() const { return !blocks_.empty(); }
  int width() const { return fc_n_; }
  size_t bytes() const { return bytes_; }
  std::vector<float> embed(const std::vector<float>& x) const;               // of samples at 24 kHz
  std::vector<float> embed_mel(const std::vector<float>& mel, int T) const;  // of planes [128][T]
  mutable std::function<void(const char*, const float*, int, int)> tap;

 private:
  struct Block { Conv1dLayer in, out; std::vector<Conv1dLayer> part; RvqTable::Mat se1, se2; };
  Conv1dLayer first_, mfa_, att1_, att2_;
  RvqTable::Mat stat_, fc_;
  std::vector<Block> blocks_;
  int C_ = 0, M_ = 0, fc_n_ = 0;
  size_t bytes_ = 0;
};

// What the talker is given of a voice: the vector alone ("x-vector only"), or with the codes of the recording, whose words the request has (in-context)
struct QwenTtsVoice {
  std::vector<float> speaker;  // [talker width]
  std::vector<int> codes;      // [T][16], may be empty
  int T = 0;
};

}  // namespace korat
