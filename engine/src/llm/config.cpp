#include "llm/config.h"
#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "llm/network.h"

namespace korat::llm {

using json = nlohmann::json;

const char* arch_name(Arch a) {
  switch (a) {
    case Arch::Qwen35: return "qwen3_5";
    case Arch::Qwen35Moe: return "qwen3_5_moe";
    case Arch::Qwen4Moe: return "qwen4_moe";
    case Arch::Plain: return "plain";
    case Arch::Gemma: return "gemma";
    case Arch::Muse: return "muse";
  }
  return "?";
}

std::vector<uint8_t> MRope::axes(int half) const {
  std::vector<uint8_t> a(half, 0);
  for (int j = 0; j < half; j++) a[j] = j % 3 == 1 && j < 3 * part[1] ? 1 : j % 3 == 2 && j < 3 * part[2] ? 2 : 0;
  return a;
}

std::vector<int> Config::visits() const {
  std::vector<int> v;
  for (int l = 0; l < (int)linear.size(); l++) {
    v.push_back(l);
    if (loop.on() && l == loop.hi - 1)
      for (int t = 1; t < loop.times; t++)
        for (int k = loop.lo; k < loop.hi; k++) v.push_back(k);
  }
  return v;
}
int Config::n_attn() const {
  int n = 0;
  for (int l : visits()) n += has_attn(l);
  return n;
}
int Config::n_linear() const {
  int n = 0;
  for (int l : visits()) n += linear[l];
  return n;
}
int Config::n_windowed() const {
  int n = 0;
  for (int l = 0; l < layers; l++) n += is_windowed(l);
  return n;
}

std::string gemma_summary(const Config& c);  // gemma.cpp
void load_gemma(const nlohmann::json& t, const std::string& path, Config& c);
std::string muse_summary(const Config& c);  // muse.cpp
void load_muse(const nlohmann::json& t, const std::string& path, Config& c);

std::string Config::summary() const {
  if (chonk.on) return chonk_summary(*this);
  if (plain())
    return strf("%s: %d layers, hidden %d, vocab %d, attn %dx%d/%d kv%s, RoPE %s theta %g, ffn %d%s", model_type.c_str(), layers,
                hidden, vocab, heads, head_dim, kv_heads, qk_norm ? " q / k norm" : "", rope.type.c_str(),
                rope_theta, ffn, tie_embed ? ", tied head" : "");
  if (gemma()) return gemma_summary(*this);
  if (muse()) return muse_summary(*this);
  std::string s = strf("%s: %d layers (%d GDN + %d attn), hidden %d, vocab %d, attn %dx%d/%d kv rot %d, GDN qk %dx%d v %dx%d",
                       arch_name(arch), layers, n_linear(), n_attn(), hidden, vocab, heads, head_dim, kv_heads, rot_dim,
                       lin_nk, lin_dk, lin_nv, lin_dv);
  if (moe()) s += strf(", MoE %d experts top-%d ffn %d + shared %d", experts, topk, moe_ffn, shared_ffn);
  else s += strf(", ffn %d", ffn);
  if (loop.on()) s += strf(", layers %d to %d run %d times", loop.lo, loop.hi - 1, loop.times);
  if (hc) s += strf(", HC %d streams rank %d", hc, hc_rank);
  if (!ple_layers.empty()) s += strf(", PLE at layer %d (%d-gram x %d heads, dim %d)", ple_layers[0], ngram, heads_per_ngram, ple_dim);
  if (qsa()) s += strf(", QSA %d heads dim %d budget %d ratio %d", idx_heads, idx_dim, idx_budget, idx_ratio);
  return s;
}

template <class T>
static T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  if (it == j.end() || it->is_null()) return def;
  return it->get<T>();
}

static void load_mrope(const json& t, Config& c) {
  for (const char* k : {"rope_parameters", "rope_scaling"})
    if (t.contains(k) && t[k].is_object() && t[k].contains("mrope_section") && t[k]["mrope_section"].is_array()) {
      const std::vector<int> v = t[k]["mrope_section"].get<std::vector<int>>();
      if (v.size() != 3 || v[0] + v[1] + v[2] != c.rot_dim / 2) FAIL("mrope_section of %zu parts for %d frequencies", v.size(), c.rot_dim / 2);
      for (int i = 0; i < 3; i++) c.mrope.part[i] = v[i];
      return;
    }
}

static void load_ends(const json& t, const json& top, Config& c) {
  auto eos = t.contains("eos_token_id") ? t["eos_token_id"] : top.value("eos_token_id", json());
  if (eos.is_number()) c.eos.push_back(eos.get<int>());
  else if (eos.is_array()) for (auto& e : eos) c.eos.push_back(e.get<int>());
  c.tie_embed = get<bool>(t, "tie_word_embeddings", get<bool>(top, "tie_word_embeddings", false));
}

// a plain transformer's config.json, with the defaults of its transformers class where a key is missing
static void load_plain(const json& t, const std::string& path, Config& c) {
  c.arch = Arch::Plain;
  c.hidden = t.at("hidden_size");
  c.layers = t.at("num_hidden_layers");
  c.vocab = t.at("vocab_size");
  c.eps = get<double>(t, "rms_norm_eps", 1e-6);
  c.heads = t.at("num_attention_heads");
  c.kv_heads = get<int>(t, "num_key_value_heads", c.heads);
  c.head_dim = get<int>(t, "head_dim", 128);
  c.rot_dim = c.head_dim;
  c.linear.assign(c.layers, false);
  c.ffn = t.at("intermediate_size");
  const std::string act = get<std::string>(t, "hidden_act", "silu");
  if (act != "silu") FAIL("unsupported hidden_act %s", act.c_str());
  c.qk_norm = true;
  if (get<bool>(t, "attention_bias", false) || get<bool>(t, "use_sliding_window", false)) FAIL("%s: attention_bias, use_sliding_window", path.c_str());
  if (t.contains("layer_types") && t["layer_types"].is_array())
    for (auto& l : t["layer_types"])
      if (l != "full_attention") FAIL("%s: layer type %s", path.c_str(), l.dump().c_str());
  // RoPE: rope_parameters (transformers 5), or rope_theta and rope_scaling
  const json none = json::object();
  const json& rs = t.contains("rope_scaling") && t["rope_scaling"].is_object() ? t["rope_scaling"]
                   : t.contains("rope_parameters") && t["rope_parameters"].is_object() ? t["rope_parameters"] : none;
  for (auto& [k, v] : rs.items())
    if (v.is_object()) FAIL("%s: RoPE parameters by layer type (%s)", path.c_str(), k.c_str());
  c.rope_theta = get<double>(rs, "rope_theta", get<double>(t, "rope_theta", 10000.0));
  c.rope.type = get<std::string>(rs, "rope_type", get<std::string>(rs, "type", "default"));
  if (get<double>(rs, "partial_rotary_factor", get<double>(t, "partial_rotary_factor", 1.0)) != 1.0)
    FAIL("%s: partial_rotary_factor", path.c_str());
  const double ctx = get<double>(t, "max_position_embeddings", 32768);
  Rope& r = c.rope;
  r.orig_ctx = get<double>(t, "original_max_position_embeddings", get<double>(rs, "original_max_position_embeddings", ctx));
  r.factor = get<double>(rs, "factor", ctx / r.orig_ctx);
  r.low_freq_factor = get<double>(rs, "low_freq_factor", 1.0);
  r.high_freq_factor = get<double>(rs, "high_freq_factor", 4.0);
  r.beta_fast = get<double>(rs, "beta_fast", 32.0);
  r.beta_slow = get<double>(rs, "beta_slow", 1.0);
  r.attention_factor = get<double>(rs, "attention_factor", 0.0);
  r.mscale = get<double>(rs, "mscale", 0.0);
  r.mscale_all_dim = get<double>(rs, "mscale_all_dim", 0.0);
  r.truncate = get<bool>(rs, "truncate", true);
  if (r.type == "factors") r.by = rs.at("factors").get<std::vector<float>>();
}

static bool plain_type(const std::string& mt) { return mt == "qwen3"; }

// path: a config.json, or its text, or a network's (network.h)
Config load_config(const std::string& path) {
  json top;
  if (!path.empty() && path[0] == '{') {
    top = json::parse(path);
  } else {
    std::ifstream f(path);
    if (!f) FAIL("cannot open %s", path.c_str());
    top = json::parse(f);
  }
  if (is_network(top)) return config_of(top);
  if (chonk_params(top)) {
    Config c;
    load_chonk(top, path, c);
    return c;
  }
  const json& t = top.contains("text_config") ? top["text_config"] : top;
  Config c;
  c.model_type = get<std::string>(t, "model_type", get<std::string>(top, "model_type", ""));
  const std::string mt = c.model_type;
  if (plain_type(mt)) {
    load_plain(t, path, c);
    load_ends(t, top, c);
    return c;
  }
  if (gemma_type(mt)) {
    load_gemma(t, path, c);
    load_ends(t, top, c);
    return c;
  }
  if (muse_type(mt)) {
    load_muse(t, path, c);
    load_ends(t, top, c);
    return c;
  }
  if (mt.rfind("qwen4", 0) == 0) c.arch = Arch::Qwen4Moe;
  else if (mt.find("moe") != std::string::npos || mt == "fish_omni_text") c.arch = Arch::Qwen35Moe;
  else if (mt.rfind("qwen3_next", 0) == 0) c.arch = get<int>(t, "num_experts", 0) > 0 ? Arch::Qwen35Moe : Arch::Qwen35;
  else if (mt.rfind("qwen3_5", 0) == 0) c.arch = Arch::Qwen35;
  else FAIL("%s: unsupported model_type '%s'", path.c_str(), mt.c_str());
  c.hidden = t.at("hidden_size");
  c.layers = t.at("num_hidden_layers");
  c.vocab = t.at("vocab_size");
  c.eps = get<double>(t, "rms_norm_eps", 1e-6);
  c.heads = t.at("num_attention_heads");
  c.kv_heads = t.at("num_key_value_heads");
  c.head_dim = get<int>(t, "head_dim", c.hidden / c.heads);
  double prf = get<double>(t, "partial_rotary_factor", 1.0);
  if (t.contains("rope_parameters") && t["rope_parameters"].is_object()) {
    auto& rp = t["rope_parameters"];
    prf = get<double>(rp, "partial_rotary_factor", prf);
    c.rope_theta = get<double>(rp, "rope_theta", c.rope_theta);
    Rope& r = c.rope;
    r.type = get<std::string>(rp, "rope_type", get<std::string>(rp, "type", "default"));
    if (r.type != "default") {  // (YaRN to a million tokens, as Qwen's cards have it)
      r.orig_ctx = get<double>(rp, "original_max_position_embeddings", get<double>(t, "max_position_embeddings", 262144));
      r.factor = get<double>(rp, "factor", 1.0);
      r.beta_fast = get<double>(rp, "beta_fast", 32.0);
      r.beta_slow = get<double>(rp, "beta_slow", 1.0);
      r.attention_factor = get<double>(rp, "attention_factor", 0.0);
      r.mscale = get<double>(rp, "mscale", 0.0);
      r.mscale_all_dim = get<double>(rp, "mscale_all_dim", 0.0);
      r.truncate = get<bool>(rp, "truncate", true);
    }
  } else {
    c.rope_theta = get<double>(t, "rope_theta", c.rope_theta);
  }
  c.rot_dim = (int)(c.head_dim * prf);
  load_mrope(t, c);
  if (!c.mrope.on() && c.rot_dim == 64 && mt.compare(0, 7, "qwen3_5") == 0 && top.contains("vision_config"))  // (the official class's default)
    c.mrope.part[0] = c.mrope.part[1] = 11, c.mrope.part[2] = 10;
  int interval = get<int>(t, "full_attention_interval", 4);
  if (t.contains("layer_types") && t["layer_types"].is_array()) {
    for (auto& lt : t["layer_types"]) c.linear.push_back(lt.get<std::string>() == "linear_attention");
  } else {
    for (int i = 0; i < c.layers; i++) c.linear.push_back((i + 1) % interval != 0);
  }
  if ((int)c.linear.size() != c.layers) FAIL("layer_types has %zu entries for %d layers", c.linear.size(), c.layers);
  c.lin_nk = get<int>(t, "linear_num_key_heads", 16);
  c.lin_nv = get<int>(t, "linear_num_value_heads", 32);
  c.lin_dk = get<int>(t, "linear_key_head_dim", 128);
  c.lin_dv = get<int>(t, "linear_value_head_dim", 128);
  c.conv_k = get<int>(t, "linear_conv_kernel_dim", 4);
  std::string act = get<std::string>(t, "hidden_act", "silu");
  std::string gate = get<std::string>(t, "output_gate_type", act);
  if (gate == "sigmoid") c.gdn_gate_sigmoid = true;
  else if (gate != "silu" && gate != "swish") FAIL("unsupported output_gate_type %s", gate.c_str());
  if (act != "silu") FAIL("unsupported hidden_act %s", act.c_str());
  c.ffn = get<int>(t, "intermediate_size", 0);
  if (c.arch != Arch::Qwen35) {
    c.experts = t.at("num_experts");
    c.topk = t.at("num_experts_per_tok");
    c.moe_ffn = t.at("moe_intermediate_size");
    c.shared_ffn = get<int>(t, "shared_expert_intermediate_size", 0);
    c.norm_topk = get<bool>(t, "norm_topk_prob", true);
    if (t.contains("mlp_only_layers") && !t["mlp_only_layers"].empty()) FAIL("mlp_only_layers not supported");
  }
  if (c.arch == Arch::Qwen4Moe) {
    c.hc = get<int>(t, "hc_count", 4);
    c.hc_rank = get<int>(t, "hc_lowrank", 320);
    for (int id : get<std::vector<int>>(t, "ple_layer_ids", {})) c.ple_layers.push_back(id - 1);
    c.ple_dim = get<int>(t, "ple_embed_dim", c.hidden);
    c.ple_conv_k = get<int>(t, "ple_conv_kernel_size", 4);
    c.ngram = get<int>(t, "ngram_size", 3);
    c.heads_per_ngram = get<int>(t, "heads_per_ngram", 8);
    c.ngram_base = get<long long>(t, "ngram_vocab_size_base", 20000000);
    c.ngram_div = get<int>(t, "make_ngram_vocab_size_divisible_by", 128);
    c.seed = get<int>(t, "seed", 1234);
    c.ple_eos = get<int>(t, "ple_eos_token_id", -1);  // (a GGUF file's, whose `eos` is the tokenizer's)
    c.idx_heads = get<int>(t, "indexer_n_heads", 0);
    c.idx_dim = get<int>(t, "indexer_head_dim", 0);
    c.idx_budget = get<int>(t, "indexer_budget", 0);
    c.idx_ratio = get<int>(t, "indexer_compress_ratio", 0);
    if (c.qsa() && get<int>(t, "indexer_kv_heads", 1) != 1) FAIL("QSA needs indexer_kv_heads = 1");
  }
  load_ends(t, top, c);
  c.mtp_layers = get<int>(t, "mtp_num_hidden_layers", 0);
  if (get<std::string>(top, "model_type", "") == "fish_omni") load_frames(top, path, c);
  return c;
}

}  // namespace korat::llm
