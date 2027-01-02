#include "llm/mmproj.h"
#include "runtime/datapath/codec/pak/pak.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/safetensors.h"

namespace korat::llm {

namespace fs = std::filesystem;
using json = nlohmann::json;

static std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)tolower(c); });
  return s;
}

std::optional<Mmproj> find_mmproj(const std::string& model, const std::string& given) {
  std::error_code ec;
  const fs::path p(model);
  const bool folder = fs::is_directory(p, ec);
  if (folder ? fs::exists(p / "config.json", ec) : lower(p.extension().string()) != ".gguf") return std::nullopt;
  std::vector<std::string> own, enc;
  for (auto& e : fs::directory_iterator(folder ? p : p.parent_path().empty() ? fs::path(".") : p.parent_path(), ec)) {
    const fs::path q = pak::model_name(e.path().string());
    if (lower(q.extension().string()) != ".gguf") continue;
    (lower(q.filename().string()).find("mmproj") == std::string::npos ? own : enc).push_back(q.string());
  }
  std::sort(own.begin(), own.end());
  std::sort(enc.begin(), enc.end());  // (BF16 stands before F16 and F32)
  if (!given.empty()) enc = {given};
  if (enc.empty() || (folder && own.empty())) return std::nullopt;
  const SafeTensors m(folder ? own[0] : model);
  const std::string arch = m.meta("general.architecture"), width = m.meta(arch + ".embedding_length");
  // the tokens of the makers' config.json, which the file does not name
  struct Ids { int start, end, image, video; };
  static const std::map<std::string, Ids> known = {{"qwen35", {248053, 248054, 248056, 248057}}, {"qwen35moe", {248053, 248054, 248056, 248057}},
                                                   {"qwen4exp", {248053, 248054, 248056, 248057}}, {"qwen3vl", {151652, 151653, 151655, 151656}},
                                                   {"muse-glimmer", {200080, 200081, 200092, 200091}}};
  const auto at = known.find(arch);
  if (at == known.end()) return std::nullopt;
  Ids tk = at->second;
  if (const char* e = getenv("KORAT_MMPROJ_IDS")) sscanf(e, "%d,%d,%d,%d", &tk.start, &tk.end, &tk.image, &tk.video);  // debug: a constructed model's
  std::string why;
  for (const std::string& f : enc) {
    try {
      const SafeTensors v(f);
      const std::string proj = v.meta("clip.projector_type", v.meta("clip.vision.projector_type"));
      const bool muse = arch == "muse-glimmer";
      if (v.meta("general.type") != "mmproj" || (muse ? proj != "muse-glimmer" && proj != "muse-glimmer-1.5" : proj != "qwen3vl_merger")) { why = "projector " + (proj.empty() ? "?" : proj); continue; }
      if (v.meta("clip.vision.projection_dim") != width) { why = "made for a model of width " + v.meta("clip.vision.projection_dim", "?"); continue; }
      auto num = [&](const char* k) { return std::stoi(v.meta(std::string("clip.vision.") + k, "0")); };
      json c;
      if (muse) {  // (what the file does not say llama.cpp has in its code, by the projector's name: windows in all blocks but each fourth and the last, 1.5's positions and videos)
        const int64_t places = v.info("model.vision_tower.patch_embedder.position_embedding_table.weight").shape.at(0);
        const int side = (int)std::lround(std::sqrt((double)places));
        const bool later = proj == "muse-glimmer-1.5";
        c = {{"model_type", "muse_glimmer"}, {"image_token_id", tk.image}, {"video_token_id", tk.video}, {"image_start_token_id", tk.start}, {"image_end_token_id", tk.end},
             {"text_config", {{"hidden_size", std::stoi(width)}, {"rms_norm_eps", std::stod(m.meta(arch + ".attention.layer_norm_rms_epsilon", "1e-5"))}}},
             {"vision_config", {{"model_type", "muse_glimmer_vision"}, {"num_hidden_layers", num("block_count")}, {"hidden_size", num("embedding_length")}, {"intermediate_size", num("feed_forward_length")},
                                {"num_attention_heads", num("attention.head_count")}, {"patch_size", num("patch_size")}, {"merge_size", std::max(2, num("spatial_merge_size"))}, {"patch_temporal", 2},
                                {"pos_emb_height", side}, {"pos_emb_width", side}, {"layer_norm_eps", std::stod(v.meta("clip.vision.attention.layer_norm_epsilon", "1e-5"))}, {"rope_pairs", true},
                                {"use_ij_pos_encoding", later}, {"video_compression_ratio", later ? 4 : 1}}}};
        if (side * side != places) FAIL("%s: %lld positions are no square", f.c_str(), (long long)places);
        return Mmproj{f, c.dump()};
      }
      const TInfo& pos = v.info("model.visual.pos_embed.weight");
      std::vector<int> deep;  // DeepStack's blocks: those the file has a merger for, in order
      for (auto& [n, t] : v.all())
        if (n.find("deepstack_merger_list.") != std::string::npos && n.size() > 11 && n.compare(n.size() - 11, 11, "norm.weight") == 0) deep.push_back(0);
      if (!deep.empty()) {
        const std::string on = v.meta("clip.vision.is_deepstack_layers");  // "0,1,.." or "false,true,.."
        std::vector<int> at;
        int l = 0;
        for (size_t a = 0; a <= on.size() && !on.empty(); l++) {
          const size_t b = std::min(on.find(',', a), on.size());
          const std::string x = lower(on.substr(a, b - a));
          if (x == "1" || x == "true") at.push_back(l);
          a = b + 1;
        }
        if (at.size() != deep.size()) FAIL("%s: %zu mergers of DeepStack, %zu blocks named", f.c_str(), deep.size(), at.size());
        deep = at;
      }
      c["model_type"] = arch == "qwen3vl" ? "qwen3_vl" : "qwen3_5";
      c["image_token_id"] = tk.image; c["video_token_id"] = tk.video;
      c["vision_start_token_id"] = tk.start; c["vision_end_token_id"] = tk.end;
      c["text_config"] = {{"hidden_size", std::stoi(width)}};
      c["vision_config"] = {{"model_type", c["model_type"]}, {"depth", num("block_count")}, {"hidden_size", num("embedding_length")}, {"intermediate_size", num("feed_forward_length")},
                            {"num_heads", num("attention.head_count")}, {"patch_size", num("patch_size")}, {"spatial_merge_size", std::max(2, num("spatial_merge_size"))}, {"temporal_patch_size", 2},
                            {"num_position_embeddings", pos.shape.at(0)}, {"out_hidden_size", std::stoi(width)}, {"deepstack_visual_indexes", deep}, {"hidden_act", "gelu_pytorch_tanh"}};
      return Mmproj{f, c.dump()};
    } catch (const std::exception& e) {
      why = e.what();
    }
  }
  if (!given.empty()) FAIL("%s is no encoder for %s: %s", given.c_str(), model.c_str(), why.c_str());
  LOGW("%s: no encoder for this model beside it (%s)", model.c_str(), why.c_str());
  return std::nullopt;
}

}  // namespace korat::llm
