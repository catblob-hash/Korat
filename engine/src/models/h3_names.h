// MiniMax H3's tensors under the names of diffusers (transformer_blocks.N.attn.to_q ..: MiniMaxAI/MiniMax-H3 transformer/, transformer_ref/, alibaba-pai's control networks) read by
// the makers' own: aliases, whose rows need no other order than the stacked one (q, k and v are three parts, the FFN's pair [value; gate] is read half by half)
#pragma once
#include <cstring>
#include <string>
#include <vector>
#include "core/safetensors.h"

namespace korat {

// false: the file has the makers' names
inline bool h3_own_names(SafeTensors& st) {
  std::string P;
  std::string b;  // the blocks'
  for (const char* p : {"", "transformer.", "model.diffusion_model.", "diffusion_model."})
    for (const char* n : {"transformer_blocks.", "control_blocks."})
      if (st.has(std::string(p) + n + "0.attn.to_q.weight") || st.has(std::string(p) + n + "0.attn.to_q._weight_qdata")) P = p, b = n;
  if (b.empty()) return false;
  std::vector<std::pair<std::string, std::string>> names;  // own, the file's
  auto swap = [](std::string s, const std::string& a, const std::string& o) {
    const size_t i = s.find(a);
    return i == std::string::npos ? s : s.replace(i, a.size(), o);
  };
  const std::pair<const char*, const char*> parts[] = {
      {"transformer_blocks.", "blocks."}, {"refiner_blocks.", "blocks."}, {".attn.to_out.0.", ".attn.out_proj."}, {".attn.norm_q.", ".attn.q_norm."}, {".attn.norm_k.", ".attn.k_norm."},
      {".ff.net.2.", ".mlp.fc2."}, {"context_embedder.", "condition_proj."}, {"norm_out.linear.", "final_layer.adaln_proj.linear."}, {"norm_out.norm.", "final_layer.norm."},
      {"time_embedder.linear_1.", "time_embedder.proj_in."}, {"time_embedder.linear_2.", "time_embedder.proj_out."}, {"time_embedder.table", "adaln_t_table"}};
  std::vector<std::string> pairs;  // (torchao's codes and scales too: unsloth's files)
  for (auto& kv : st.all()) {
    if (kv.first.compare(0, P.size(), P)) continue;
    std::string n = kv.first.substr(P.size());
    if (const size_t f = n.find(".ff.net.0.proj."); f != std::string::npos) {
      if (n.compare(f, std::string::npos, ".ff.net.0.proj.weight") == 0 || n.compare(f, std::string::npos, ".ff.net.0.proj._weight_qdata") == 0) pairs.push_back(n.substr(0, f));
      continue;
    }
    for (auto& [a, o] : parts) n = swap(n, a, o);
    for (auto& [a, o] : {std::pair<const char*, const char*>{"audio_proj_in.", "audio_patch_proj."}, {"audio_proj_out.", "final_layer.audio_out."}, {"proj_in.", "video_patch_proj."}, {"proj_out.", "final_layer.video_out."}})
      if (n.rfind(a, 0) == 0) { n = o + n.substr(strlen(a)); break; }
    if (P + n != kv.first) names.push_back({P + n, kv.first});
  }
  for (auto& [o, n] : names)
    if (!st.has(o)) st.alias(o, n);
  for (const std::string& p : pairs) {  // [value; gate]: fc1's two halves the other way round
    const std::string f = P + p + ".ff.net.0.proj", o = P + swap(swap(p, "transformer_blocks.", "blocks."), "refiner_blocks.", "blocks.") + ".mlp.fc1";
    const TInfo* w = st.find(f + ".weight");
    if (!w) w = &st.info(f + "._weight_qdata");
    const int64_t F = w->shape[0] / 2;
    std::vector<std::string> all;  // the rows and whatever goes with them: scales (a row or all), codes' tables, the format's words
    for (auto it = st.all().lower_bound(f); it != st.all().end() && it->first.compare(0, f.size(), f) == 0; ++it) all.push_back(it->first.substr(f.size()));
    for (const std::string& e : all) {
      const TInfo& t = st.info(f + e);
      const bool rows = e != ".comfy_quant" && !t.shape.empty() && t.shape[0] == 2 * F;
      st.alias(o + "@gate" + e, f + e, rows ? F : 0, rows ? F : 0);
      st.alias(o + "@value" + e, f + e, 0, rows ? F : 0);
    }
  }
  int heads = 0;  // MiniMax-H3-Image's complete output heads, one after another
  while (st.has(P + "pdd_proj_out." + std::to_string(heads) + ".weight")) heads++;
  if (heads > 1)
    for (const char* e : {"weight", "bias"}) {
      std::vector<int64_t> s = st.info(P + "pdd_proj_out.0." + e).shape;
      s.insert(s.begin(), heads);
      st.make(P + "pdd_heads.video_out." + e, s, [&st, P, heads, e] {
        std::vector<float> all;
        for (int i = 0; i < heads; i++) {
          const std::vector<float> v = st.to_f32(P + "pdd_proj_out." + std::to_string(i) + "." + e);
          all.insert(all.end(), v.begin(), v.end());
        }
        return all;
      });
    }
  return true;
}
// WanGP's control networks: a branch under the block it is attached to, `blocks.<place>.control.`, q, k and v head by head: the released names. false: another file
inline bool h3_wangp_control(SafeTensors& st) {
  if (!st.has("control_patch_proj.weight") || !st.has("blocks.0.control.before_proj.weight")) return false;
  std::vector<int> at;
  for (int b = 0; b < 1000 && at.size() < 50; b++)
    if (st.has("blocks." + std::to_string(b) + ".control.norm1.weight")) at.push_back(b);
  std::vector<std::pair<std::string, std::string>> names = {{"control_proj_in.weight", "control_patch_proj.weight"}, {"control_proj_in.bias", "control_patch_proj.bias"}};
  for (size_t i = 0; i < at.size(); i++) {
    const std::string p = "blocks." + std::to_string(at[i]) + ".control.";
    for (auto& kv : st.all())
      if (kv.first.compare(0, p.size(), p) == 0) names.push_back({"control_blocks." + std::to_string(i) + "." + kv.first.substr(p.size()), kv.first});
  }
  for (auto& [o, n] : names) st.alias(o, n);
  return true;
}
// the prefix of the blocks in the file's own list (block_bytes goes through that)
inline std::string h3_file_blocks(const SafeTensors& st, const std::string& P) { return st.has(P + "transformer_blocks.0.norm1.weight") ? P + "transformer_blocks." : P + "blocks."; }
// a linear's parts, stacked: {name} where the file has it whole
inline std::vector<std::string> h3_parts(const SafeTensors& st, const std::string& name) {
  auto has = [&](const std::string& n) { return st.has(n + ".weight") || st.has(n + "._weight_qdata"); };
  if (has(name) || !(name.size() > 9)) return {name};
  auto cut = [&](const char* e) { return name.size() > strlen(e) && name.compare(name.size() - strlen(e), std::string::npos, e) == 0 ? name.substr(0, name.size() - strlen(e)) : std::string(); };
  if (const std::string a = cut("attn.qkv_proj"); !a.empty() && has(a + "attn.to_q")) return {a + "attn.to_q", a + "attn.to_k", a + "attn.to_v"};
  if (const std::string a = cut("attn.qkv_proj"); !a.empty() && has(a + "attn.q_proj")) return {a + "attn.q_proj", a + "attn.k_proj", a + "attn.v_proj"};  // (WanGP's NVFP4 files)
  if (cut("mlp.fc1").size() && has(name + "@gate")) return {name + "@gate", name + "@value"};
  return {name};
}

}  // namespace korat
