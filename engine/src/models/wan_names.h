// Wan's checkpoints under diffusers' names: the same tensors, listed under the original names as well, which are what the loaders ask for. The VAE
// (AutoencoderKLWan) and the transformers (WanTransformer3DModel, WanAnimate2Transformer3DModel).
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "core/safetensors.h"

namespace korat {

inline void wan21_names(SafeTensors& st) {
  if (!st.has("decoder.conv_in.weight") || !st.has("post_quant_conv.weight") || !st.has("decoder.up_blocks.0.resnets.0.norm1.gamma")) return;
  const auto part = [](std::string s) {  // a residual block's members
    static const std::pair<const char*, const char*> k[] = {{"norm1.", "residual.0."}, {"conv1.", "residual.2."}, {"norm2.", "residual.3."}, {"conv2.", "residual.6."},
                                                            {"conv_shortcut.", "shortcut."}};
    for (auto [a, b] : k)
      if (s.rfind(a, 0) == 0) return b + s.substr(strlen(a));
    return s;  // resample.1., time_conv., and an attention's norm., to_qkv., proj.
  };
  std::vector<std::pair<std::string, std::string>> names;
  for (auto& [n, t] : st.all()) {
    std::string o;
    const auto rest = [&](const std::string& p) { return n.rfind(p, 0) == 0 ? n.substr(p.size()) : std::string(); };
    if (std::string r = rest("quant_conv."); !r.empty()) o = "conv1." + r;
    else if (r = rest("post_quant_conv."); !r.empty()) o = "conv2." + r;
    for (const std::string e : {"encoder.", "decoder."}) {
      std::string r = rest(e), q;
      if (r.empty()) continue;
      const auto in = [&](const char* p) { return r.rfind(p, 0) == 0 && (q = r.substr(strlen(p)), true); };
      if (in("conv_in.")) o = "conv1." + q;
      else if (in("norm_out.")) o = "head.0." + q;
      else if (in("conv_out.")) o = "head.2." + q;
      else if (in("mid_block.resnets.0.")) o = "middle.0." + part(q);
      else if (in("mid_block.attentions.0.")) o = "middle.1." + q;
      else if (in("mid_block.resnets.1.")) o = "middle.2." + part(q);
      else if (in("down_blocks.")) o = "downsamples." + q.substr(0, q.find('.') + 1) + part(q.substr(q.find('.') + 1));
      else if (in("up_blocks.")) {  // three residual blocks and an upsampling step each, counted through
        const int b = atoi(q.c_str());
        q = q.substr(q.find('.') + 1);
        if (q.rfind("resnets.", 0) == 0) o = strf("upsamples.%d.", 4 * b + atoi(q.c_str() + 8)) + part(q.substr(10));
        else if (q.rfind("upsamplers.0.", 0) == 0) o = strf("upsamples.%d.", 4 * b + 3) + q.substr(13);
      }
      if (!o.empty()) o = e + o;
    }
    if (o.empty()) return;  // another model's
    names.push_back({o, n});
  }
  for (auto& [o, n] : names) st.alias(o, n);
}

// ---- the transformers ----
// a module's name in diffusers' classes (without .weight / .bias) -> Wan's own; any other name as it is. Also what trainers call a LoRA's modules
inline std::string wan_module(std::string n) {
  static const std::pair<const char*, const char*> whole[] = {
      {"condition_embedder.text_embedder.linear_1", "text_embedding.0"}, {"condition_embedder.text_embedder.linear_2", "text_embedding.2"},
      {"condition_embedder.time_embedder.linear_1", "time_embedding.0"}, {"condition_embedder.time_embedder.linear_2", "time_embedding.2"},
      {"condition_embedder.time_proj", "time_projection.1"}, {"condition_embedder.image_embedder.norm1", "img_emb.proj.0"},
      {"condition_embedder.image_embedder.ff.net.0.proj", "img_emb.proj.1"}, {"condition_embedder.image_embedder.ff.net.2", "img_emb.proj.3"},
      {"condition_embedder.image_embedder.norm2", "img_emb.proj.4"}, {"proj_out", "head.head"}};
  for (auto [a, b] : whole)
    if (n == a) return b;
  if (n.rfind("blocks.", 0) != 0) return n;
  static const std::pair<const char*, const char*> part[] = {
      {".attn1.", ".self_attn."}, {".attn2.", ".cross_attn."}, {".to_out.0", ".o"}, {".to_q", ".q"}, {".to_k", ".k"}, {".to_v", ".v"},
      {".add_k_proj", ".k_img"}, {".add_v_proj", ".v_img"}, {".norm_added_k", ".norm_k_img"}, {".ffn.net.0.proj", ".ffn.0"}, {".ffn.net.2", ".ffn.2"}};
  const bool d = n.find(".attn1.") != std::string::npos || n.find(".attn2.") != std::string::npos;
  for (auto [a, b] : part)
    if (const size_t p = n.find(a); p != std::string::npos) n.replace(p, strlen(a), b);
  // the affine LayerNorm in front of the cross-attention is norm2 there (Wan's own norm2 has no weights)
  if (!d && n.size() > 6 && n.compare(n.size() - 6, 6, ".norm2") == 0) n.back() = '3';
  return n;
}


// a module of such a file's transformer, without the names in front of it ("transformer.layers.3.attention.dense") -> Wan's own; "": not one. The stacked ones
// are told apart by `third`: 0, 1, 2 of [q; k; v], or 0, 1 of [k; v] (-1: whole)
inline std::string wan_sat_module(const std::string& n, int third = -1) {
  auto rest = [&](const char* p) { return n.rfind(p, 0) == 0 ? n.substr(strlen(p)) : std::string(); };
  static const char* const kv[] = {"k", "v"};
  if (std::string r = rest("transformer.layers."); !r.empty() || !(r = rest("layers.")).empty()) {
    const size_t d = r.find('.');
    if (d == std::string::npos) return "";
    const std::string b = "blocks." + r.substr(0, d) + ".";
    r = r.substr(d + 1);
    if (r == "attention.query_key_value") return third >= 0 && third < 3 ? b + "self_attn." + "qkv"[third] : "";
    if (r == "cross_attention.key_value") return third >= 0 && third < 2 ? b + "cross_attn." + kv[third] : "";
    static const std::pair<const char*, const char*> part[] = {{"attention.dense", "self_attn.o"}, {"cross_attention.query", "cross_attn.q"}, {"cross_attention.dense", "cross_attn.o"},
                                                               {"post_cross_attention_layernorm", "norm3"}, {"mlp.dense_h_to_4h", "ffn.0"}, {"mlp.dense_4h_to_h", "ffn.2"}};
    for (auto [a, w] : part)
      if (r == a) return b + w;
    return "";
  }
  if (std::string r = rest("mixins.adaln_layer."); !r.empty()) {
    const size_t d = r.rfind('.');
    if (d == std::string::npos) return "";
    const std::string b = "blocks." + r.substr(d + 1) + ".";
    r = r.substr(0, d);
    if (r == "clip_feature_key_value_list") return third >= 0 && third < 2 ? b + "cross_attn." + kv[third] + "_img" : "";
    static const std::pair<const char*, const char*> part[] = {{"adaLN_modulations", "modulation"}, {"query_layernorm_list", "self_attn.norm_q"}, {"key_layernorm_list", "self_attn.norm_k"},
                                                               {"cross_query_layernorm_list", "cross_attn.norm_q"}, {"cross_key_layernorm_list", "cross_attn.norm_k"},
                                                               {"clip_feature_key_layernorm_list", "cross_attn.norm_k_img"}};
    for (auto [a, w] : part)
      if (r == a) return b + w;
    return "";
  }
  static const std::pair<const char*, const char*> whole[] = {
      {"mixins.final_layer.adaLN_modulation", "head.modulation"}, {"mixins.final_layer.linear", "head.head"}, {"mixins.patch_embed.proj", "patch_embedding"},
      {"mixins.patch_embed.proj_pose", "patch_embedding_pose"}, {"mixins.patch_embed.proj_mask", "patch_embedding_mask"}, {"adaln_projection.1", "time_projection.1"}};
  for (auto [a, w] : whole)
    if (n == a) return w;
  for (auto [a, w] : {std::pair<const char*, const char*>{"time_embed.", "time_embedding."}, {"text_embedding.", "text_embedding."}, {"clip_proj.proj.", "img_emb.proj."}})
    if (std::string r = rest(a); !r.empty()) return w + r;
  return "";
}
// what stands in front of such a checkpoint's names; "?": it is none
inline std::string wan_sat_prefix(const SafeTensors& st) {
  for (const char* p : {"module.model.diffusion_model.", "model.diffusion_model.", "module.", ""})
    if (st.has(std::string(p) + "transformer.layers.0.attention.query_key_value.weight") && st.has(std::string(p) + "mixins.patch_embed.proj.weight")) return p;
  return "?";
}
inline bool wan_sat_names(SafeTensors& st) {
  const std::string P = wan_sat_prefix(st);
  if (P == "?") return false;
  std::vector<std::pair<std::string, std::string>> names;
  std::vector<std::pair<std::string, int>> stacks;  // (a stacked linear's file name, its parts)
  for (auto& [f, t] : st.all()) {
    if (f.rfind(P, 0) != 0) continue;
    const std::string n = f.substr(P.size());
    if (std::string w = wan_sat_module(n); !w.empty()) { names.push_back({w, f}); continue; }  // (modulations are tensors of their own)
    const size_t d = n.rfind('.');
    if (d == std::string::npos) continue;
    const std::string m = n.substr(0, d);
    if (std::string w = wan_sat_module(m); !w.empty()) names.push_back({w + n.substr(d), f});
    else if (!wan_sat_module(m, 0).empty() && n.substr(d) == ".weight") stacks.push_back({m, wan_sat_module(m, 2).empty() ? 2 : 3});
  }
  for (auto& [o, n] : names) st.alias(o, n);
  for (auto& [m, parts] : stacks) {
    const int64_t n = st.info(P + m + ".weight").shape[0] / parts;
    for (int i = 0; i < parts; i++) st.split_rows(wan_sat_module(m, i), P + m, i * n, n);
  }
  return true;
}
// a LoRA's module in their names ("transformer.layers.3.attention.query_key_value.lora_layer.1"; the loader takes "transformer." off) -> Wan's own; "": not one
inline std::string wan_sat_lora(const std::string& n) {
  const size_t p = n.rfind(".lora_layer");
  if (p == std::string::npos) return "";
  const std::string t = n.substr(p + 11);
  return wan_sat_module(n.substr(0, p), t.size() == 2 && t[0] == '.' ? t[1] - '0' : -1);
}

// lists the tensors of a transformer in diffusers' names under Wan's own; false: it has no such names
inline bool wan_dit_names(SafeTensors& st) {
  if (wan_sat_names(st)) return false;  // (nothing in its list is diffusers')
  const bool wan = st.has("blocks.0.attn1.to_q.weight") && st.has("condition_embedder.time_proj.weight"), animate = st.has("blocks.0.self_attn.to_q.weight") && st.has("time_projection.1.weight");
  if (!wan && !animate) return false;
  std::vector<std::pair<std::string, std::string>> names;
  for (auto& [n, t] : st.all()) {
    std::string o;
    if (n == "scale_shift_table") o = "head.modulation";
    else if (n == "condition_embedder.image_embedder.pos_embed") o = "img_emb.emb_pos";
    else if (n.size() > 18 && n.compare(n.size() - 18, 18, ".scale_shift_table") == 0) o = n.substr(0, n.size() - 17) + "modulation";
    else if (const size_t d = n.rfind('.'); d != std::string::npos) o = wan_module(n.substr(0, d)) + n.substr(d);
    if (!o.empty() && o != n) names.push_back({o, n});
  }
  for (auto& [o, n] : names) st.alias(o, n);
  return true;
}
// the names a block's module has in the file (`block_bytes` and the like go through the file's own list)
inline std::string wan_file_part(const SafeTensors& st, const std::string& prefix, const char* own, const char* diffusers) {
  return st.all().count(prefix + "blocks.0." + own + ".weight") ? own : diffusers;
}

}  // namespace korat
