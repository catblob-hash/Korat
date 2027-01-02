// The pictures' encoder of a GGUF model: llama.cpp's `mmproj` file beside it (projectors qwen3vl_merger: Qwen3-VL, Qwen3.5 / 3.6 / 3.8, Qwen4; muse-glimmer, muse-glimmer-1.5), whose tensors
// core/gguf.cpp gives the names of the published folders.
#pragma once
#include <optional>
#include <string>

namespace korat::llm {

struct Mmproj {
  std::string file;
  std::string config;   // what the model's config.json would say of the encoder and its tokens, as text
};
// of a GGUF file or a folder with one; none: not a GGUF model, no such file, or one of another model
// given: this file and no other (--mmproj); one that does not fit is an error then
std::optional<Mmproj> find_mmproj(const std::string& model, const std::string& given = "");

}  // namespace korat::llm
