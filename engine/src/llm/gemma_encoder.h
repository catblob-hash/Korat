// Gemma 4 as a text encoder (LTX-2.5: the 12B): the hidden states of all layers for a prompt. The layers are those of the
// language model (llm/gemma.cpp), without its head; they stream where the VRAM has no room for them.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "llm/model.h"

namespace korat::llm {

class GemmaEncoder {
 public:
  // p: storage and activations of the layers; budget: VRAM bytes the layers may take, the rest streams (0: every layer); max_tokens: the longest prompt;
  // config: the text of its config.json where no such file lies beside the weights (single files)
  void load(const std::string& path, const StagePrec& p, size_t budget = SIZE_MAX, int max_tokens = 1024, const std::string& config = "");
  void unload() { m_.reset(); }
  bool loaded() const { return m_ != nullptr; }
  int hidden() const { return m_->cfg().hidden; }
  int layers() const { return m_->cfg().layers + 1; }  // hidden states a token: the embeddings, then one behind each layer (the last one normed)
  datapath::WeightStream& weights() { return m_->weights(); }  // layer placement (engine VRAM governance)
  std::string mode_desc() const { return m_->desc(); }
  // One prompt, its padding left out; pos0: the padding's length where it stood on the left (LTX-2 pads to 1024). The states of `pick` (none: all), bf16 rows
  // [picked][n][hidden] on the device
  DBuf encode(const std::vector<int>& ids, int pos0 = 0, const std::vector<int>& pick = {});
  // ... or each layer's rows as they are made, fp32 [n][hidden] on the device (LTX-2 projects them all: 49 x 3840 columns a token, more than is worth keeping)
  void encode(const std::vector<int>& ids, int pos0, const Model::Tap& tap) { m_->hidden(ids, pos0, tap); }

 private:
  std::unique_ptr<Model> m_;
};

}  // namespace korat::llm
