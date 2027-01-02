// See model_file.h.
#include "models/model_file.h"
#include <exception>
#include <set>
#include <utility>
#include "core/gguf.h"
#include "core/gguf_speech.h"
#include "models/chatter_files.h"
#include "models/kokoro.h"
#include "models/qwen_files.h"

namespace korat {

std::shared_ptr<SafeTensors> open_model_file(const std::string& path, const std::string& beside) {
  const auto st = std::make_shared<SafeTensors>(path);
  // (each leaves alone what is not its model's)
  qwen_names(*st, beside);
  kokoro_names(*st, beside);
  chatter_names(*st, beside);
  // (two files with nothing to put in order: the one has what the other lacks. Of a pair that was put together above only names the makers do not have are left)
  if (!beside.empty() && beside != path) st->overlay(beside, [&](const std::string& n) { return st->has(n) ? std::string() : n; });
  return st;
}

nlohmann::json model_file_config(const SafeTensors& st) {
  try {
    if (nlohmann::json j = gguf::qwen_tts_config(st); !j.is_null()) return j;
    return gguf::voxcpm_config(st);
  } catch (std::exception&) {
    return nullptr;  // (half of a model in two files: its shapes say half of it)
  }
}

size_t model_file_bytes(const SafeTensors& st) {
  size_t n = 0;
  std::set<std::pair<int, size_t>> seen;  // (a GGUF file's tensors have two names)
  for (auto& [name, t] : st.all())
    if (seen.insert({t.shard, t.offset}).second) n += t.gg >= 0 && gguf::quant_type(t.gg) ? (size_t)t.numel() * 2 : t.nbytes;
  return n;
}

}  // namespace korat
