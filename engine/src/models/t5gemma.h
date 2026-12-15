// T5Gemma encoder (google/t5gemma-9b-9b-prefixlm-it, Vidu S3's text encoder): the encoder half of the checkpoint as
// transformers runs it in bf16 with sdpa attention (so without the config's attention logit soft-capping, which the
// sdpa path ignores). Gemma-2 layers: embeddings * bf16(sqrt(hidden)), sandwich RMSNorms scaling by (1 + w), GQA
// attention with rotate-half RoPE and scale query_pre_attn_scalar^-0.5, bidirectional (the sliding window of the
// alternate layers spans any prompt up to 4096 tokens), GELU-tanh gated MLP, bf16 residual stream, final norm.
// A checkpoint with only the encoder shards present loads (the decoder's shards are not needed).
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class T5GemmaEncoder {
 public:
  // `conv`: storage of the layer weights (bf16 as shipped, or converted at load); `act` the activation type for
  // quantised weights. `budget`: VRAM bytes the layers may occupy; the rest are read from the file on every pass.
  void load(const std::string& path, const WConv& conv, WT act, size_t budget = SIZE_MAX);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  int hidden() const { return D_; }
  size_t bytes() const { return bytes_; }
  std::string mode_desc() const;
  // last_hidden_state for one unpadded prompt (token ids without BOS / EOS: the tokenizer adds none): host [n][hidden]
  // fp32 holding bf16 values
  std::vector<float> encode(const std::vector<int>& ids);

 private:
  struct Layer {
    bool streamed = false;
    Linear qkv, o, gate_up, down;
    DBuf n1, n2, n3, n4;  // pre / post attention, pre / post feed-forward: 1 + w, fp32
  };
  void load_layer(int i, Layer& L);

  std::unique_ptr<SafeTensors> st_;
  std::string path_, pre_;
  WConv conv_{WT::BF16};
  WT act_ = WT::BF16;
  std::vector<Layer> layers_;
  DBuf final_norm_;
  int D_ = 3584, H_ = 16, KVH_ = 8, HD_ = 256, F_ = 14336, vocab_ = 256000;
  float eps_ = 1e-6f, theta_ = 10000.f, scale_ = 1.f / 16;
  int n_streamed_ = 0;
  size_t bytes_ = 0;
  bool loaded_ = false;
};

}  // namespace korat
