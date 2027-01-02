// The files YuE2 comes in, under one set of names: those of m-a-p's checkpoint. One decoder of N layers with two weight sets a layer - `self_attn` / `mlp` write tokens
// (the score, then 25 codes a second), `nar_self_attn` / `nar_mlp` make the sound's latents out of noise - and what they share. Published are
//   m-a-p's own and the fine-tunes, merges and grown ones (38 layers) made from it: those names
//   ComfyUI's, all in one with the VAE: text_encoders.* the one half, model.diffusion_model.* the other under the first one's names, q / k / v and gate / up fused
//   GGUF: the checkpoint's names (yue2.cpp), with "model_weights/" in front (audio.cpp), llama.cpp's `blk.N.` (HOT-Step), or two files, the
//   first half as a Qwen3 and the second in an "mmproj" (ggml-org)
#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "core/safetensors.h"
#include "models/lora_files.h"

namespace korat {

struct Yue2Shape {
  int layers = 0, hidden = 0, heads = 0, kv_heads = 0, ffn = 0, vocab = 0;
};

// a tensor's name in m-a-p's checkpoint; "" for what is no part of the two halves. Fused projections: "...qkv_proj" / "...gate_up_proj" behind the half's name
std::string yue2_name(const std::string& in_file);
// which halves a file has
struct Yue2Halves { bool tokens = false, sound = false; };
Yue2Halves yue2_halves(const SafeTensors& st);
inline bool is_yue2(const SafeTensors& st) { return yue2_halves(st).sound; }
// Gives every tensor its name in m-a-p's checkpoint beside its own (fused projections as rows of the whole); returns those names with the ones the file knows
std::vector<std::pair<std::string, std::string>> yue2_names(SafeTensors& st);
// of a file whose names are given (the tokens' half, or the sound's: nar)
Yue2Shape yue2_shape(const SafeTensors& st, bool nar);

// ---- LoRA files ----
// A module of the model by any trainer's name: half "nar" or not, layer (-1: none), the projection ("q_proj", "qkv_proj", "gate_up_proj" .., "vae2llm", "llm2vae",
// "time_embedder.mlp.0"; "embed_tokens", "lm_head")
struct Yue2Module { bool nar = false; int layer = -1; std::string part; };
bool yue2_module(std::string key, Yue2Module& m);
struct Yue2Lora {
  std::shared_ptr<SafeTensors> st;
  struct Pair { Yue2Module m; std::string a, b; float scale; };  // W += scale b a (alpha / rank; the strength is not in it)
  std::vector<Pair> pairs;
  struct Whole { Yue2Module m; std::string key; bool bias, replace; };  // W += d, or W = d
  std::vector<Whole> whole;
  std::vector<std::pair<int, std::pair<std::string, std::string>>> hum;  // hum adapters: layer, weight, bias of a linear 64 -> width
  std::vector<std::string> unknown;
  bool tokens = false, sound = false;                                    // the halves it changes
};
Yue2Lora yue2_lora(const std::string& path);

}  // namespace korat
