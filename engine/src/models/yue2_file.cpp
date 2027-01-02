#include "models/yue2_file.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <nlohmann/json.hpp>
#include <set>

namespace korat {

namespace {
bool cut(std::string& s, const char* front) {
  const size_t n = strlen(front);
  if (s.compare(0, n, front) != 0) return false;
  s.erase(0, n);
  return true;
}
bool starts(const std::string& s, const char* p) { return s.compare(0, strlen(p), p) == 0; }

// "layers.N.rest" -> N, rest
bool layer_of(const std::string& s, const char* front, int& l, std::string& rest) {
  const size_t f = strlen(front);
  if (s.compare(0, f, front) != 0) return false;
  size_t p = f;
  l = 0;
  while (p < s.size() && s[p] >= '0' && s[p] <= '9') l = l * 10 + (s[p++] - '0');
  if (p == f || p >= s.size() || s[p] != '.') return false;
  rest = s.substr(p + 1);
  return true;
}
// a layer's part of the first half -> the second's
std::string to_nar(const std::string& r) {
  if (starts(r, "input_layernorm.") || starts(r, "self_attn.") || starts(r, "mlp.")) return "nar_" + r;
  if (starts(r, "post_attention_layernorm.")) return "nar_pre_mlp_layernorm." + r.substr(strlen("post_attention_layernorm."));
  return "";
}
// llama.cpp's names of a layer's parts
std::string from_blk(const std::string& r) {
  static const std::map<std::string, std::string> m = {
      {"attn_norm", "input_layernorm"}, {"ffn_norm", "post_attention_layernorm"}, {"attn_q", "self_attn.q_proj"}, {"attn_k", "self_attn.k_proj"},
      {"attn_v", "self_attn.v_proj"}, {"attn_output", "self_attn.o_proj"}, {"attn_q_norm", "self_attn.q_norm"}, {"attn_k_norm", "self_attn.k_norm"},
      {"ffn_gate", "mlp.gate_proj"}, {"ffn_up", "mlp.up_proj"}, {"ffn_down", "mlp.down_proj"}};
  const size_t dot = r.rfind('.');
  if (dot == std::string::npos) return "";
  const auto it = m.find(r.substr(0, dot));
  return it == m.end() ? "" : it->second + r.substr(dot);
}
}  // namespace

std::string yue2_name(const std::string& in_file) {
  std::string s = in_file, r;
  int l;
  cut(s, "model_weights/");
  if (cut(s, "model.diffusion_model.") || cut(s, "diffusion_model.")) {  // ComfyUI: the sound's half under the other one's names
    if (layer_of(s, "model.layers.", l, r)) {
      r = to_nar(r);
      return r.empty() ? "" : "model.layers." + std::to_string(l) + "." + r;
    }
    return s;  // model.norm, vae2llm, llm2vae, time_embedder, latent_pos_embed
  }
  if (cut(s, "text_encoders.")) {
    if (starts(s, "yue2_tokenizer")) return "";
    return starts(s, "model.lm_head.") ? s.substr(6) : s;
  }
  if (starts(s, "vae.") || starts(s, "a.gen.vae.")) return "";
  if (cut(s, "a.gen.nar.")) {
    if (layer_of(s, "blk.", l, r)) {
      r = to_nar(from_blk(r));
      return r.empty() ? "" : "model.layers." + std::to_string(l) + "." + r;
    }
    for (auto& [from, to] : {std::pair<const char*, const char*>{"out.", "llm2vae."}, {"inp.", "vae2llm."}, {"output_norm.", "model.norm."}})
      if (cut(s, from)) return to + s;
    return layer_of(s, "time.", l, r) ? "time_embedder.mlp." + std::to_string(l) + "." + r : "";  // (0 and 2 as in the checkpoint; 1 below)
  }
  if (layer_of(s, "blk.", l, r)) {
    const bool nar = cut(r, "nar_");
    r = from_blk(r);
    if (nar && !r.empty()) r = to_nar(r);
    return r.empty() ? "" : "model.layers." + std::to_string(l) + "." + r;
  }
  if (cut(s, "token_embd.")) return "model.embed_tokens." + s;
  if (cut(s, "output_norm.")) return "model.norm." + s;
  if (cut(s, "output.")) return "lm_head." + s;
  if (layer_of(s, "time_embd.", l, r)) return "time_embedder.mlp." + std::to_string(l == 1 ? 2 : l) + "." + r;
  if (s == "latent_pos_embed.weight") return "latent_pos_embed.pe";
  if (starts(s, "model.language_model.")) s = "model." + s.substr(strlen("model.language_model."));
  if (starts(s, "model.layers.") || starts(s, "model.norm.") || starts(s, "model.embed_tokens.") || starts(s, "lm_head.") || starts(s, "vae2llm.") || starts(s, "llm2vae.") ||
      starts(s, "time_embedder.") || starts(s, "latent_pos_embed."))
    return s;
  return "";
}

Yue2Halves yue2_halves(const SafeTensors& st) {
  Yue2Halves h;
  bool out = false, embed = false;
  for (auto& kv : st.all()) {
    const std::string n = yue2_name(kv.first);
    h.sound |= starts(n, "model.layers.0.nar_self_attn.");
    h.tokens |= starts(n, "model.layers.0.self_attn.");
    out |= n == "llm2vae.weight";
    embed |= n == "model.embed_tokens.weight";
  }
  h.sound &= out;
  h.tokens &= embed;
  return h;
}

std::vector<std::pair<std::string, std::string>> yue2_names(SafeTensors& st) {
  std::vector<std::pair<std::string, std::string>> out;
  std::vector<std::string> files;
  for (auto& kv : st.all()) files.push_back(kv.first);
  std::set<std::string> have;
  auto put = [&](const std::string& name, const std::string& own) {
    if (!have.insert(name).second) return;  // (a GGUF file of a known architecture lists its tensors under two names)
    if (name != own && !st.has(name)) st.alias(name, own);
    out.push_back({name, own});
  };
  for (const std::string& f : files) {
    std::string n = yue2_name(f);
    if (n.empty()) continue;
    if (starts(n, "time_embedder.mlp.1.")) n = "time_embedder.mlp.2." + n.substr(20);
    const size_t q = n.find("qkv_proj."), g = n.find("gate_up_proj.");
    if (q == std::string::npos && g == std::string::npos) {
      put(n, f);
      continue;
    }
    // a fused projection: each part's rows, under the part's name; its scales and its format go with it
    const size_t at = q != std::string::npos ? q : g, end = at + (q != std::string::npos ? 8 : 12);
    if (n.substr(end) != ".weight") continue;
    const std::string stem = f.substr(0, f.size() - 7), head = n.substr(0, at);
    const int64_t N = st.info(f).shape[0], K = st.info(f).shape[1];
    std::vector<std::pair<const char*, int64_t>> parts;
    if (q != std::string::npos) {
      const int64_t Q = st.info(stem.substr(0, stem.size() - 8) + "o_proj.weight").shape[1], V = (N - Q) / 2;
      if (V < 1 || Q + 2 * V != N) FAIL("%s: %lld rows of q, k and v for %lld columns", f.c_str(), (long long)N, (long long)K);
      parts = {{"q_proj", Q}, {"k_proj", V}, {"v_proj", V}};
    } else {
      parts = {{"gate_proj", N / 2}, {"up_proj", N / 2}};
    }
    int64_t r0 = 0;
    for (auto& [part, n1] : parts) {
      st.split_rows(head + part, stem, r0, n1);
      for (const char* e : {".weight", ".weight_scale", ".comfy_quant", ".bias"})
        if (st.has(head + part + e) && have.insert(head + part + e).second) out.push_back({head + part + e, head + part + e});
      r0 += n1;
    }
  }
  return out;
}

Yue2Shape yue2_shape(const SafeTensors& st, bool nar) {
  Yue2Shape s;
  const std::string a = nar ? "nar_self_attn." : "self_attn.", m = nar ? "nar_mlp." : "mlp.", L = "model.layers.";
  while (st.has(L + std::to_string(s.layers) + "." + a + "o_proj.weight")) s.layers++;
  if (!s.layers) FAIL("%s: no layers of YuE2's %s half", st.path().c_str(), nar ? "sound" : "token");
  const TInfo &o = st.info(L + "0." + a + "o_proj.weight"), &k = st.info(L + "0." + a + "k_proj.weight"), &d = st.info(L + "0." + m + "down_proj.weight");
  const int64_t hd = st.info(L + "0." + a + "k_norm.weight").shape[0];
  s.hidden = (int)o.shape[0];
  s.heads = (int)(o.shape[1] / hd);
  s.kv_heads = (int)(k.shape[0] / hd);
  s.ffn = (int)d.shape[1];
  if (st.has("model.embed_tokens.weight")) s.vocab = (int)st.info("model.embed_tokens.weight").shape[0];
  if (hd != 128 || s.heads % s.kv_heads) FAIL("%s: heads of %lld, %d of them over %d keys", st.path().c_str(), (long long)hd, s.heads, s.kv_heads);
  return s;
}

// ---------------- LoRA files ----------------
bool yue2_module(std::string k, Yue2Module& m) {
  m = Yue2Module();
  cut(k, "base_model.model.");
  cut(k, "default.");
  const bool comfy_nar = cut(k, "model.diffusion_model.") || cut(k, "diffusion_model.");
  for (const char* p : {"text_encoders.", "text_encoder.", "adapters.", "lora_unet_", "lora_te_", "lora_te1_", "companion.", "io."}) cut(k, p);  // (sliders: adapters.model-layers-N-self_attn-k_proj)
  for (char& c : k)
    if (c == '-') c = '.';
  if (starts(k, "model_layers_") || starts(k, "layers_")) {  // kohya: every dot an underscore
    cut(k, "model_");
    std::string r = k.substr(7);
    const size_t u = r.find('_');
    if (u == std::string::npos) return false;
    std::string rest = r.substr(u + 1);
    for (const char* b : {"nar_self_attn_", "self_attn_", "nar_mlp_", "mlp_"})
      if (starts(rest, b)) { rest = std::string(b, strlen(b) - 1) + "." + rest.substr(strlen(b)); break; }
    k = "layers." + r.substr(0, u) + "." + rest;
  }
  cut(k, "model.");
  std::string r;
  if (layer_of(k, "layers.", m.layer, r)) {
    if (cut(r, "nar_")) m.nar = true;
    if (comfy_nar) m.nar = true;
    if (!cut(r, "self_attn.") && !cut(r, "mlp.")) return false;
    static const std::set<std::string> parts = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"};
    m.part = r;
    return parts.count(r) > 0;
  }
  m.layer = -1;
  static const std::set<std::string> single = {"vae2llm", "llm2vae", "time_embedder.mlp.0", "time_embedder.mlp.2"};
  m.part = k;
  m.nar = single.count(k) > 0;
  return m.nar || k == "embed_tokens" || k == "lm_head";
}

Yue2Lora yue2_lora(const std::string& path) {
  Yue2Lora L;
  L.st = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *L.st;
  float all_alpha = -1.f;
  for (const char* key : {"alpha", "lora_alpha", "ss_network_alpha"})
    if (st.metadata().count(key)) { try { all_alpha = std::stof(st.metadata().at(key)); } catch (...) {} }
  {  // a trainer's adapter_config.json beside it
    const std::string p = path.substr(0, path.find_last_of("/\\") + 1) + "adapter_config.json";
    if (FILE* f = fopen(p.c_str(), "rb")) {
      std::string t(1 << 20, 0);
      t.resize(fread(&t[0], 1, t.size(), f));
      fclose(f);
      const auto j = nlohmann::json::parse(t, nullptr, false);
      if (j.is_object())
        for (const char* key : {"lora_alpha", "alpha"})
          if (j.contains(key) && j[key].is_number()) { all_alpha = j[key].get<float>(); break; }
    }
  }
  if (st.metadata().count("yue2_lora_meta")) {
    const auto j = nlohmann::json::parse(st.metadata().at("yue2_lora_meta"), nullptr, false);
    if (j.is_object() && j.contains("alpha") && j["alpha"].is_number()) all_alpha = j["alpha"].get<float>();
  }
  std::vector<int> hum_at;
  for (auto& kv : st.metadata())
    if (kv.first == "inject_layers") {
      const auto j = nlohmann::json::parse(kv.second, nullptr, false);
      if (j.is_array()) hum_at = j.get<std::vector<int>>();
    }
  struct M { std::string a, b, alpha; };
  std::map<std::string, M> mods;
  std::map<int, std::pair<std::string, std::string>> hum;
  for (auto& kv : st.all()) {
    const std::string& k = kv.first;
    std::string base, kind;
    for (const char* suf : {".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora_A", ".lora_B", ".lora_a", ".lora_b", ".alpha",
                            ".diff_b", ".diff", ".weight", ".bias"}) {
      const size_t n = strlen(suf);
      if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
    }
    if (const size_t h = base.find("hum_proj."); h != std::string::npos && (kind == ".weight" || kind == ".bias")) {
      auto& e = hum[atoi(base.c_str() + h + 9)];
      (kind == ".bias" ? e.second : e.first) = k;
      continue;
    }
    if (k.size() > 13 && k.compare(k.size() - 13, 13, "inject_layers") == 0) {
      const std::vector<float> v = kv.second.dt == DT::I32 ? std::vector<float>() : st.to_f32(k);
      if (kv.second.dt == DT::I32) {
        const int* p = (const int*)st.data(kv.second);
        hum_at.assign(p, p + kv.second.numel());
      } else {
        hum_at.assign(v.begin(), v.end());
      }
      continue;
    }
    Yue2Module m;
    if (base.empty() || !yue2_module(base, m)) {
      L.unknown.push_back(k);
      continue;
    }
    if (kind == ".diff" || kind == ".diff_b" || kind == ".weight" || kind == ".bias") {
      if (m.layer >= 0 && (kind == ".weight" || kind == ".bias")) { L.unknown.push_back(k); continue; }  // (whole layers: a checkpoint, no adapter)
      L.whole.push_back({m, k, kind == ".diff_b" || kind == ".bias", kind == ".weight" || kind == ".bias"});
      (m.nar ? L.sound : L.tokens) = true;
      continue;
    }
    M& e = mods[base];
    if (kind == ".alpha") e.alpha = k;
    else if (kind.compare(0, 7, ".lora_A") == 0 || kind == ".lora_a" || kind == ".lora_down.weight") e.a = k;
    else e.b = k;
  }
  for (auto& [base, e] : mods) {
    if (e.a.empty() || e.b.empty()) { L.unknown.push_back(base); continue; }
    Yue2Lora::Pair p;
    yue2_module(base, p.m);
    p.a = e.a;
    p.b = e.b;
    const float r = (float)st.info(e.a).shape[0];
    p.scale = (!e.alpha.empty() ? st.to_f32(e.alpha)[0] : all_alpha > 0.f ? all_alpha : r) / r;
    (p.m.nar ? L.sound : L.tokens) = true;
    L.pairs.push_back(std::move(p));
  }
  for (auto& [i, e] : hum) {
    static const int usual[] = {0, 7, 14, 21};
    const int at = i < (int)hum_at.size() ? hum_at[i] : i < 4 ? usual[i] : -1;
    if (at < 0 || e.first.empty()) FAIL("%s: a hum adapter without the layers it goes to", path.c_str());
    L.hum.push_back({at, e});
    L.sound = true;
  }
  return L;
}

}  // namespace korat
