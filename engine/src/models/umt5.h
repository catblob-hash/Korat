// umT5-XXL encoder (google/umt5-xxl, the text encoder of Wan 2.1 / 2.2): 24 pre-norm layers of width 4096, 64 heads of 64
// without a scale in the attention, a relative position bias of its own in every layer (32 buckets, both directions, distances
// from 128 on alike), a GELU-tanh gated feed-forward, no biases, RMS norms, no positions in the embeddings.
// Names: Wan's own file (models_t5_umt5-xxl-enc-bf16.pth: blocks.N.attn.q ...), HF / ComfyUI (encoder.block.N.layer.0
// .SelfAttention.q ...); bf16 / fp16 / fp32, fp8 and int8 with scales, as every linear here.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/host_rows.h"
#include "models/layers.h"

namespace korat {

class Umt5Encoder {
 public:
  static bool is_umt5(const SafeTensors& st);
  // conv: storage of the layer weights; budget: VRAM bytes the layers may take, the rest streams (0: every layer)
  void load(const std::string& path, const WConv& conv, size_t budget = SIZE_MAX);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  void set_precision(const StagePrec& p) { p_ = p; }
  int hidden() const { return D_; }
  size_t bytes() const { return bytes_; }
  datapath::WeightStream& weights() { return stack_.ws(); }  // layer placement (engine VRAM governance)
  int streamed_layers() const { return stack_.n_streamed(); }
  void park();  // every layer to RAM, no VRAM kept
  std::string mode_desc() const;
  // the normed last hidden states of one prompt, its closing </s> included, nothing padded: [n, hidden] fp32 (device)
  DBuf encode(const std::vector<int>& ids);

 private:
  struct Layer {
    Linear qkv, o, gate_up, down;
    DBuf n1, n2;               // RMS norm weights
    std::vector<float> bias;   // [32 buckets][heads]
  };

  std::string path_;
  WConv conv_{WT::BF16};
  StagePrec p_;
  std::shared_ptr<const SafeTensors> st_;  // the embedding table stays in the file
  HostTable emb_;
  std::vector<Layer> layers_;
  DBuf final_norm_;
  datapath::UnitStack stack_{"umT5"};
  int D_ = 0, H_ = 0, F_ = 0;
  size_t bytes_ = 0;
  bool loaded_ = false;
};

}  // namespace korat
