// Checkpoint access for the LLM engine: a Hugging Face directory (sharded safetensors + index) or a single
// safetensors file, with tensor names canonicalised (text-model prefix stripped: "layers.3.mlp.gate.weight",
// "embed_tokens.weight", "norm.weight", "lm_head.weight", "mtp...."). Vision tensors are ignored.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"

namespace korat::llm {

class Source {
 public:
  explicit Source(const std::string& path);
  const std::string& dir() const { return dir_; }
  bool has(const std::string& name) const { return map_.count(name) > 0; }
  const TInfo& info(const std::string& name) const;
  const SafeTensors& file(const std::string& name) const;
  std::string full(const std::string& name) const;  // name inside its file
  std::vector<std::string> names() const;
  // config.json next to the weights ("" if none)
  std::string config_path() const;
  // tensors stored as x16 (Korat store: x16.json): canonical name -> file path
  bool has_x16(const std::string& name) const { return x16_.count(name) > 0; }
  const std::string& x16_path(const std::string& name) const;
  std::vector<std::string> x16_names(const std::string& prefix) const;

 private:
  std::string dir_, single_;
  std::vector<std::unique_ptr<SafeTensors>> files_;
  std::map<std::string, std::pair<int, std::string>> map_;
  std::map<std::string, std::string> x16_;
};

// Rows of [gate; up] (F rows each) re-interleaved as [16 gate | 16 up] groups (fused SwiGLU epilogue).
std::shared_ptr<const std::vector<int>> swiglu_map(int F);

// A linear stacked from `parts` (canonical names without ".weight") along N, converted per `conv`, rows placed per
// `place`. Parts may live in different shards (then they must be 16-bit).
Linear load_lin(const Source& s, const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place = {});
// append zero rows (scale 1) until N is a multiple of `mult` (the WMMA GEMM needs N % 8 == 0)
void pad_rows(Linear& L, int mult);
// fp32 vector (norm weights get `add` = 1 for (1 + w) norms)
DBuf load_vec(const Source& s, const std::string& name, float add = 0.f);
std::vector<float> host_f32(const Source& s, const std::string& name);

}  // namespace korat::llm
