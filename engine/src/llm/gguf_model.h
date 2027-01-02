// Language models from GGUF files: what differs from the published safetensors is undone here.
//   Weights of one to two bits (Bonsai: Q1_0, Q2_0, PQ2_0, PTQ1_0; models/low_linear.h), Qwen3 and Qwen3.5's graphs: GgufModel::linear packs them. Every other
//   type: load_lin (weights.cpp) reads them as any file's, by the turns of gguf_turns.
//   - the configuration is the file's metadata (gguf_config);
//   - RMSNorm weights have the 1 of Qwen3.5's (1 + w) in them; the recurrence's rates are -exp(A_log);
//   - where a key head of Gated DeltaNet has several value heads, llama.cpp stores the value heads "tiled": all first ones, all second ones, .. Rows of the
//     projections, convolution weights, rates go back; the output matrix's columns too, but where the file says it has them in the published order
//     (prism.hadamard.gdn_v_grouped: a rotation over them cannot be reordered);
//   - Qwen4 (qwen4exp): index_qk_proj cut in two, the n-gram table one tensor of any type (ngram.cpp), its constants metadata;
//   - matrices the file lists as rotated get their rows through the transform (Hadamard), the embedding's rows are turned back after the look-up.
#pragma once
#include <string>
#include <vector>
#include "llm/config.h"
#include "llm/weights.h"
#include "models/low_linear.h"

namespace korat::llm {

void gguf_turns(Source& s, const Config& c);
void gguf_lora_turns(Source& s, const Config& c, const std::string& arch);  // Source::lora_turns: for an adapter of this architecture beside a folder

// The parts stacked as load_lin does it, in the file's own block formats (load_blocks): a GGUF file's, or a folder's that has them (Source::nf4); false where a kernel does not take them.
// map: where row r of the stack goes (RowPlace::map; null: as they come, or as `swiglu` says)
bool file_blocks(const Source& s, const Config& c, const std::vector<std::string>& parts, bool swiglu, Linear& L, const std::vector<int>* map = nullptr);

class GgufModel {
 public:
  GgufModel(const Source& s, const Config& c);
  bool blocks(const std::vector<std::string>& parts, bool swiglu, Linear& L, const std::vector<int>* map = nullptr) const { return file_blocks(s_, c_, parts, swiglu, L, map); }
  // whether `part`.weight is a weight of one to two bits
  bool low(const std::string& part) const;
  // parts stacked as load_lin does it, gate and up interleaved with `swiglu`
  Linear linear(const std::vector<std::string>& parts, bool swiglu = false) const;
  // Gated DeltaNet's [in_proj_a; in_proj_b]
  Linear gates(const std::string& prefix, bool own = false) const;  // own: in the file's block formats where they are among those
  std::vector<float> a_log(const std::string& name) const;
  // row t of the embedding table, turned back
  void embed(int t, float* o) const;

 private:
  std::vector<int> heads(int unit) const;  // row i in the published order is row [i] of the file
  const Source& s_;
  const Config& c_;
  Hadamard h_;
  const TInfo* emb_ = nullptr;
  const uint8_t* emb_data_ = nullptr;
  size_t emb_row_ = 0;
  float emb_gain_ = 1.f;  // (NVFP4: the table's own scale)
};

}  // namespace korat::llm
