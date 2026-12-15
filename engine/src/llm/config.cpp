#include "llm/config.h"
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"

namespace korat::llm {

using json = nlohmann::json;

const char* arch_name(Arch a) {
  switch (a) {
    case Arch::Qwen35: return "qwen3_5";
    case Arch::Qwen35Moe: return "qwen3_5_moe";
    case Arch::Qwen4Moe: return "qwen4_moe";
  }
  return "?";
}

int Config::n_attn() const {
  int n = 0;
  for (bool l : linear) n += !l;
  return n;
}
int Config::n_linear() const { return layers - n_attn(); }

std::string Config::summary() const {
  std::string s = strf("%s: %d layers (%d GDN + %d attn), hidden %d, vocab %d, attn %dx%d/%d kv rot %d, GDN qk %dx%d v %dx%d",
                       arch_name(arch), layers, n_linear(), n_attn(), hidden, vocab, heads, head_dim, kv_heads, rot_dim,
                       lin_nk, lin_dk, lin_nv, lin_dv);
  if (moe()) s += strf(", MoE %d experts top-%d ffn %d + shared %d", experts, topk, moe_ffn, shared_ffn);
  else s += strf(", ffn %d", ffn);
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

Config load_config(const std::string& path) {
  std::ifstream f(path);
  if (!f) FAIL("cannot open %s", path.c_str());
  json top = json::parse(f);
  const json& t = top.contains("text_config") ? top["text_config"] : top;
  Config c;
  c.model_type = get<std::string>(t, "model_type", get<std::string>(top, "model_type", ""));
  const std::string mt = c.model_type;
  if (mt.rfind("qwen4", 0) == 0) c.arch = Arch::Qwen4Moe;
  else if (mt.find("moe") != std::string::npos) c.arch = Arch::Qwen35Moe;
  else if (mt.rfind("qwen3_5", 0) == 0 || mt.rfind("qwen3_next", 0) == 0) c.arch = Arch::Qwen35;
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
    std::string rt = get<std::string>(rp, "rope_type", "default");
    if (rt != "default") FAIL("unsupported rope_type %s", rt.c_str());
  } else {
    c.rope_theta = get<double>(t, "rope_theta", c.rope_theta);
  }
  c.rot_dim = (int)(c.head_dim * prf);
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
    c.idx_heads = get<int>(t, "indexer_n_heads", 0);
    c.idx_dim = get<int>(t, "indexer_head_dim", 0);
    c.idx_budget = get<int>(t, "indexer_budget", 0);
    c.idx_ratio = get<int>(t, "indexer_compress_ratio", 0);
    if (c.qsa() && get<int>(t, "indexer_kv_heads", 1) != 1) FAIL("QSA needs indexer_kv_heads = 1");
  }
  auto eos = t.contains("eos_token_id") ? t["eos_token_id"] : top.value("eos_token_id", json());
  if (eos.is_number()) c.eos.push_back(eos.get<int>());
  else if (eos.is_array()) for (auto& e : eos) c.eos.push_back(e.get<int>());
  c.tie_embed = get<bool>(t, "tie_word_embeddings", get<bool>(top, "tie_word_embeddings", false));
  c.mtp_layers = get<int>(t, "mtp_num_hidden_layers", 0);
  return c;
}

}  // namespace korat::llm
