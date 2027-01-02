// NemoChonk's configuration (config.h ChonkCfg): Mistral's params.json as published, and what its tensors are called here. The file counts sublayers (`hybrid_layer_pattern`: M a Gated
// DeltaProduct, * sparse attention, E experts, - a dense feed-forward); a layer of the engine is a mixer with the feed-forward behind it, if one follows.
#include <algorithm>
#include <sstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/safetensors.h"
#include "llm/config.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {
template <class T>
T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  return it == j.end() || it->is_null() ? def : it->get<T>();
}
bool begins(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
}  // namespace

bool chonk_params(const json& top) { return top.contains("hybrid_layer_pattern") && top.contains("gdp") && top["gdp"].is_object(); }

void load_chonk(const json& top, const std::string& path, Config& c) {
  using S = SsmCfg;
  auto need = [&](bool ok, const char* what) {
    if (!ok) FAIL("%s: %s: not a NemoChonk this engine runs", path.size() < 400 ? path.c_str() : "configuration", what);
  };
  const json &g = top.at("gdp"), &m = top.at("moe"), &w = top.at("residual").at("wide_residual"), &d = top.at("dsa");
  ChonkCfg& k = c.chonk;
  S& s = c.ssm;
  c.model_type = "nemochonk";
  c.arch = Arch::Plain;
  k.on = s.on = c.wide.on = true;  // (experts and pages as those of the families with such parts; every other path asks for `chonk` first)
  c.hidden = top.at("dim");
  c.vocab = top.at("vocab_size");
  c.eps = get<float>(top, "norm_eps", 1e-5f);
  c.heads = c.wide.full_heads = top.at("n_heads");
  c.kv_heads = get<int>(top, "n_kv_heads", 1);
  c.head_dim = get<int>(top, "head_dim", 256);
  c.rot_dim = c.head_dim;
  c.ffn = top.at("hidden_dim");
  need(c.heads == 16 && c.kv_heads == 1 && c.head_dim == 256, "attention other than 16 heads of 256 on one of keys and values");
  need(get<std::string>(top, "nope", "nope") == "nope", "positions in the attention");
  need(c.hidden % 1024 == 0 && c.hidden <= 6144, "dim");
  need(get<std::string>(top, "ffn_type", "squared_relu") == "squared_relu", "ffn_type");
  need(get<std::string>(top, "layer_naming_convention", "megatron") == "megatron", "layer_naming_convention");
  k.cap = get<float>(top, "squared_relu_tanh_clamp_scale", 16.f);
  c.pattern = top.at("hybrid_layer_pattern");
  int n = 0;
  for (char ch : c.pattern) {
    if (ch == 'M' || ch == '*') s.parts.push_back(ch == 'M' ? S::Scan : S::Attn);
    else if ((ch == 'E' || ch == '-') && !s.parts.empty() && !(s.parts.back() & (S::Mlp | S::Moe))) s.parts.back() |= ch == 'E' ? S::Moe : S::Mlp;
    else need(false, "hybrid_layer_pattern");
    n++;
  }
  need(!s.parts.empty() && n == get<int>(top, "n_layers", n), "hybrid_layer_pattern");
  c.layers = (int)s.parts.size();
  // the delta product
  k.H = g.at("n_qk_heads");
  need(get<int>(g, "n_v_heads", k.H) == k.H && get<int>(g, "qk_head_dim", 128) == 128 && get<int>(g, "v_head_dim", 64) == 64 && get<int>(g, "conv_kernel_size", 4) == 4 && get<int>(g, "num_householder", 3) == 3,
       "gdp: heads other than keys of 128, values of 64, three updates");
  need(get<std::string>(g, "output_gate", "mamba2") == "mamba2", "gdp.output_gate");
  if (g.contains("decay") && g["decay"].is_object()) {
    need(get<std::string>(g["decay"], "activation", "softplus") == "softplus", "gdp.decay");
    k.floor = get<float>(g["decay"], "lower_bound", 0.f);
  }
  // the residual
  k.streams = get<int>(w, "num_residuals", 3);
  need(k.streams >= 1 && k.streams <= 4 && !get<bool>(w, "wide_embedding", false), "residual");
  k.forget = w.contains("retention") && w["retention"].is_object() ? get<float>(w["retention"], "max_forget", 0.1f) : 0.f;
  // the attention's choice of keys
  k.best = d.at("topk");
  k.idx_eps = get<float>(d, "norm_eps", 1e-6f);
  k.kv8 = get<bool>(d, "fp8_kv_cache", false);
  need(get<int>(d, "n_heads", 4) == 4 && get<int>(d, "head_dim", 128) == 128 && get<int>(d, "rope_head_dim", 0) == 0 && !get<bool>(d, "ssmax_scaling", false), "dsa");
  need(k.best >= 16 && k.best <= 2048 && k.best % 16 == 0, "dsa.topk");
  if (d.contains("sharing") && d["sharing"].is_string()) {  // (which sublayers have an indexer: every attention)
    const std::string t = d["sharing"];
    size_t at = 0;
    for (char ch : c.pattern) {
      const size_t e = std::min(t.find(',', at), t.size());
      need((t.substr(at, e - at) == "full") == (ch == '*'), "dsa.sharing: attention without an indexer of its own");
      at = std::min(e + 1, t.size());
    }
  }
  // the experts
  c.experts = m.at("num_experts");
  c.topk = m.at("num_experts_per_tok");
  c.moe_ffn = m.at("expert_hidden_dim");
  s.latent = get<int>(m, "expert_latent_dim", 0);
  s.relu2 = true;
  c.shared_ffn = get<int>(m, "num_shared_experts", 1) * c.moe_ffn;
  c.mla.shared = get<int>(m, "num_shared_experts", 1);
  c.mla.route_scale = get<float>(m, "routed_scale", 1.f);
  c.mla.dense = 0;
  k.shortcut = get<bool>(m, "shortcut_moe_pos1", false);
  need(get<int>(m, "num_expert_groups", 1) == 1 && s.latent > 0 && get<bool>(m, "expert_latent_rms_norm", true) && c.mla.shared >= 1, "moe");
  need(get<std::string>(m, "renorm_strategy", "") == "NORMALIZED_SIGMOID" && get<std::string>(m, "router_bias_space", "score") == "score", "moe: the router");
  need(k.shortcut, "moe without shortcut_moe_pos1");
  c.norm_topk = true;
  // the next-token layer: attention and experts, its residual a plain one
  if (top.contains("mtp") && top["mtp"].is_object() && !top["mtp"].empty()) {
    const json& t = top["mtp"];
    if (get<int>(t, "n_layers", 0) == 1 && get<bool>(t, "is_moe", false) && get<std::string>(t, "norm_strategy", "") == "megatron" && t.contains("dsa") && t["dsa"].is_object() &&
        get<int>(t["dsa"], "topk", 0) == k.best && (!t.contains("dspark") || t["dspark"].is_null())) {
      k.drafts = get<int>(t, "depth", 3);
      k.mtp_kv8 = get<bool>(t["dsa"], "fp8_kv_cache", false);
      k.mtp_shortcut = get<bool>(t, "shortcut_moe", false);
    } else {
      LOGW("a next-token head of another kind: left out");
    }
  }
  for (int l = 0; l < c.layers; l++) {
    c.linear.push_back(s.parts[l] & S::Scan);
    if (s.parts[l] & S::Moe) s.moe_at.push_back(l);
    c.wide.set.push_back(1);
  }
  if (k.drafts) s.moe_at.push_back(c.layers);
  if (s.moe_at.empty()) c.experts = 0;
  s.single = false;
  s.norm_eps = c.eps;
  c.lin_nk = k.H; c.lin_nv = k.H; c.lin_dk = 128; c.lin_dv = 64;
  c.tie_embed = get<bool>(top, "tied_embeddings", false);
  c.eos = {get<int>(top, "eos_id", 2)};
  c.mtp_layers = k.drafts ? 1 : 0;
}

std::string chonk_gguf(const SafeTensors& st) {
  const std::string a = "nemochonk.";
  auto text = [&](const std::string& k) {
    const std::string v = st.meta(a + k);
    if (v.empty()) FAIL("%s: no %s%s", st.path().c_str(), a.c_str(), k.c_str());
    return v;
  };
  auto num = [&](const std::string& k) { return std::stoi(text(k)); };
  auto real = [&](const std::string& k) { return std::stod(text(k)); };
  auto list = [&](const std::string& k) {
    std::vector<int> v;
    std::stringstream s(text(k));
    for (std::string x; std::getline(s, x, ',');) v.push_back(std::stoi(x));
    return v;
  };
  const int layers = num("block_count") - std::stoi(st.meta(a + "nextn_predict_layers", "0"));
  const std::vector<int> kv = list("attention.head_count_kv"), ffn = list("feed_forward_length"), ex = list("expert_feed_forward_length");
  if ((int)std::min({kv.size(), ffn.size(), ex.size()}) < layers) FAIL("%s: lists of %zu, %zu, %zu for %d layers", st.path().c_str(), kv.size(), ffn.size(), ex.size(), layers);
  std::string pattern;
  for (int l = 0; l < layers; l++) {
    pattern += kv[l] ? '*' : 'M';
    if (ex[l] || ffn[l]) pattern += ex[l] ? 'E' : '-';
  }
  if (st.meta(a + "expert_gating_func", "2") != "2" || st.meta(a + "expert_weights_norm", "true") != "true") FAIL("%s: another router than normalised sigmoids", st.path().c_str());
  const int hv = num("ssm.time_step_rank");
  // (what the metadata does not say is as published: the clamp, how much a stream may forget (stored worked out), K / V in fp8, three tokens guessed)
  const json dsa = {{"topk", num("attention.indexer.top_k")}, {"n_heads", num("attention.indexer.head_count")}, {"head_dim", num("attention.indexer.key_length")}, {"norm_eps", real("attention.layer_norm_epsilon")},
                    {"fp8_indexer", true}, {"fp8_kv_cache", true}};
  json mtp_dsa = dsa;
  mtp_dsa["fp8_kv_cache"] = false;
  json gdp = {{"n_qk_heads", num("ssm.group_count")}, {"n_v_heads", hv}, {"qk_head_dim", num("ssm.state_size")}, {"v_head_dim", num("ssm.inner_size") / std::max(hv, 1)}, {"conv_kernel_size", num("ssm.conv_kernel")}, {"num_householder", 3}};
  if (const std::string f = st.meta(a + "ssm.decay_min"); !f.empty()) gdp["decay"] = {{"activation", "softplus"}, {"lower_bound", std::stod(f)}};
  return json{{"dim", num("embedding_length")},
              {"n_layers", (int)pattern.size()},
              {"head_dim", num("attention.key_length")},
              {"hidden_dim", std::max(1, *std::max_element(ffn.begin(), ffn.end()))},
              {"n_heads", num("attention.head_count")},
              {"n_kv_heads", *std::max_element(kv.begin(), kv.end())},
              {"norm_eps", real("attention.layer_norm_rms_epsilon")},
              {"vocab_size", st.info("token_embd.weight").shape.at(0)},
              {"max_position_embeddings", num("context_length")},
              {"hybrid_layer_pattern", pattern},
              {"gdp", gdp},
              {"dsa", dsa},
              {"moe", {{"num_experts", num("expert_count")}, {"num_experts_per_tok", num("expert_used_count")}, {"expert_hidden_dim", *std::max_element(ex.begin(), ex.end())}, {"expert_latent_dim", num("moe_latent_size")},
                       {"num_shared_experts", num("expert_shared_count")}, {"routed_scale", real("expert_weights_scale")}, {"shortcut_moe_pos1", true}, {"renorm_strategy", "NORMALIZED_SIGMOID"},
                       {"router_bias_space", st.meta(a + "router_bias_space", "score")}}},
              {"residual", {{"wide_residual", {{"num_residuals", num("hyper_connection.count")}, {"retention", {{"max_forget", 0.1}}}}}}},
              {"tied_embeddings", !st.has("output.weight")},
              {"eos_id", std::stoi(st.meta("tokenizer.ggml.eos_token_id", "2"))},
              {"mtp", {{"n_layers", 1}, {"depth", 3}, {"is_moe", true}, {"norm_strategy", "megatron"}, {"shortcut_moe", true}, {"dsa", mtp_dsa}}}}
      .dump();
}

std::string chonk_name(const std::string& pattern, const std::string& name) {
  static const std::pair<const char*, const char*> kTop[] = {{"tok_embeddings.weight", "embed_tokens.weight"}, {"output.weight", "lm_head.weight"}, {"wide_residual_readout.read_logit", "readout.read"},
                                                             {"mtp_linear.", "mtp.linear."}, {"mtp_norm_e.", "mtp.norm_e."}, {"mtp_norm_h.", "mtp.norm_h."}, {"mtp_norm.", "mtp.norm."}};
  static const std::pair<const char*, const char*> kLayer[] = {
      {"attention_norm.", "input_layernorm."}, {"ffn_norm.", "post_attention_layernorm."}, {"shortcut_moe_pre_norm.", "shortcut_layernorm."},
      {"attention_connection.reader.read_logit", "mixer.read"}, {"attention_connection.writer.write_logit", "mixer.write"}, {"attention_connection.writer.discount.retention_logit", "mixer.keep"},
      {"ffn_connection.reader.read_logit", "ffn.read"}, {"ffn_connection.writer.write_logit", "ffn.write"}, {"ffn_connection.writer.discount.retention_logit", "ffn.keep"},
      {"shortcut_moe_reader.read_logit", "shortcut.read"},
      {"attention.decay.A_log", "linear_attn.A_log"}, {"attention.decay.dt_bias", "linear_attn.dt_bias"},
      {"attention.wq.", "self_attn.q_proj."}, {"attention.wk.", "self_attn.k_proj."}, {"attention.wv.", "self_attn.v_proj."}, {"attention.wo.", "self_attn.o_proj."}, {"attention.wo_gate.", "linear_attn.in_proj_z."},
      {"attention.w_decay.", "linear_attn.in_proj_a."}, {"attention.w_beta.", "linear_attn.in_proj_b."}, {"attention.o_norm.", "linear_attn.norm."},
      {"attention.q_conv1d.", "linear_attn.conv_q."}, {"attention.k_conv1d.", "linear_attn.conv_k."}, {"attention.v_conv1d.", "linear_attn.conv_v."},
      {"attention.indexer.", "self_attn.indexer."}, {"ffn.ffn.w1.", "mlp.up_proj."}, {"ffn.ffn.w2.", "mlp.down_proj."}, {"shared_experts.w1.", "mlp.shared_experts.up_proj."},
      {"shared_experts.w2.", "mlp.shared_experts.down_proj."}, {"gate.", "mlp.gate."}, {"router_biases", "mlp.gate.e_score_correction_bias"}, {"routed_expert_down_proj.", "mlp.fc1_latent_proj."},
      {"routed_expert_up_proj.", "mlp.fc2_latent_proj."}, {"routed_expert_norm.", "mlp.latent_norm."}};
  std::string n = name;
  if (begins(n, "mm_embeddings.")) n = n.substr(14);
  for (const char* p : {"vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_", "image_tokens_fake_quantizer"})
    if (begins(n, p)) return "vision." + n;  // (llm/tower.cpp reads them)
  const bool mtp = begins(n, "mtp_layers.0.");
  if (!mtp && !begins(n, "layers.")) {
    for (auto& [a, b] : kTop)
      if (begins(n, a)) return b + n.substr(strlen(a));
    return n;
  }
  int layer = -1;
  std::string r;
  if (mtp) {
    for (char ch : pattern) layer += ch == 'M' || ch == '*';
    layer++;
    r = n.substr(13);
  } else {
    const int sub = atoi(n.c_str() + 7);
    if (sub >= (int)pattern.size()) FAIL("%s: past the pattern's %zu sublayers", n.c_str(), pattern.size());
    for (int i = 0; i <= sub; i++) layer += pattern[i] == 'M' || pattern[i] == '*';
    r = n.substr(n.find('.', 7) + 1);
  }
  const std::string p = strf("layers.%d.", layer);
  if (begins(r, "experts.")) {
    const size_t dot = r.find('.', 8);
    const std::string e = r.substr(0, dot + 1), q = r.substr(dot + 1);
    return p + "mlp." + e + (begins(q, "w1.") ? "up_proj." : "down_proj.") + q.substr(3);
  }
  for (auto& [a, b] : kLayer)
    if (begins(r, a)) return p + b + r.substr(strlen(a));
  return p + r;
}

namespace {
bool ends_in(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() >= n && !s.compare(s.size() - n, n, e); }
// "layers.12.self_attn.q_proj" -> 12, "self_attn.q_proj"; -1: not of a layer
int layer_no(const std::string& n, std::string* rest) {
  if (!begins(n, "layers.")) return -1;
  const size_t dot = n.find('.', 7);
  if (dot == std::string::npos) return -1;
  *rest = n.substr(dot + 1);
  return atoi(n.c_str() + 7);
}
std::vector<int> nemo_layers(const Config& c) {  // the engine's layer of each of NeMo's
  std::vector<int> v;
  int l = -1;
  for (char ch : c.pattern) {
    l += ch == 'M' || ch == '*';
    if (ch != 'E') v.push_back(l);
  }
  return v;
}
}  // namespace

bool chonk_lora_nemo(const Config& c, const std::vector<std::string>& modules) {
  const std::vector<int> nl = nemo_layers(c);
  bool here = true, there = true;
  for (const std::string& n : modules) {
    std::string r;
    const int l = layer_no(n, &r);
    if (l < 0) continue;
    if (begins(r, "moe.") || r == "mixer.in_proj" || r == "mixer.out_proj") return true;
    const bool att = r == "self_attn.q_proj" || r == "self_attn.k_proj" || r == "self_attn.v_proj" || r == "self_attn.o_proj", mlp = r == "mlp.up_proj" || r == "mlp.down_proj";
    if (!att && !mlp) continue;
    const int part = att ? SsmCfg::Attn : SsmCfg::Mlp;
    here = here && l < c.layers && c.ssm.parts[l] & part;
    there = there && l < (int)nl.size() && c.ssm.parts[nl[l]] & part;
  }
  return !here && there;
}

std::string chonk_expert(const Config& c, const std::string& module, bool nemo) {
  std::string r;
  const bool mtp = begins(module, "mtp_layers.0.experts.");
  int l = mtp ? -1 : layer_no(module, &r);
  if (mtp || begins(r, "experts.")) {  // (as published)
    std::string n = chonk_name(c.pattern, module + ".weight");
    return n.substr(0, n.size() - 7);
  }
  const char* const at = begins(r, "moe.experts") ? "moe.experts" : begins(r, "ffn.experts") ? "ffn.experts" : begins(r, "mlp.experts") ? "mlp.experts" : nullptr;
  if (l < 0 || !at) return module;
  if (nemo) {
    const std::vector<int> nl = nemo_layers(c);
    if (l >= (int)nl.size()) return module;
    l = nl[l];
  }
  r = r.substr(strlen(at));
  if (ends_in(r, ".w1")) r.replace(r.size() - 2, 2, "up_proj");
  if (ends_in(r, ".w2")) r.replace(r.size() - 2, 2, "down_proj");
  return strf("layers.%d.mlp.experts", l) + r;
}

std::vector<ChonkLora> chonk_lora(const Config& c, const std::string& module, bool nemo, bool gguf, bool base_gguf) {
  static const std::pair<const char*, const char*> kOwn[] = {
      {"self_attn.in_proj_z", "linear_attn.in_proj_z"}, {"self_attn.in_proj_a", "linear_attn.in_proj_a"}, {"self_attn.in_proj_b", "linear_attn.in_proj_b"}, {"self_attn.out_proj", "self_attn.o_proj"},
      {"mixer.q_proj", "self_attn.q_proj"}, {"mixer.k_proj", "self_attn.k_proj"}, {"mixer.v_proj", "self_attn.v_proj"}, {"mixer.o_proj", "self_attn.o_proj"}, {"mixer.out_proj", "self_attn.o_proj"},
      {"mixer.o_gate_proj", "linear_attn.in_proj_z"}, {"mixer.decay_proj", "linear_attn.in_proj_a"}, {"mixer.beta_proj", "linear_attn.in_proj_b"},
      {"mixer.indexer_wq_b", "self_attn.indexer.wq_b"}, {"mixer.indexer_wk", "self_attn.indexer.wk"}, {"mixer.indexer_weights_proj", "self_attn.indexer.weights_proj"},
      {"ffn.w1", "mlp.up_proj"}, {"ffn.w2", "mlp.down_proj"}, {"ffn.gate", "mlp.gate"}, {"ffn.shared_w1", "mlp.shared_experts.up_proj"}, {"ffn.shared_w2", "mlp.shared_experts.down_proj"},
      {"ffn.routed_expert_down_proj", "mlp.fc1_latent_proj"}, {"ffn.routed_expert_up_proj", "mlp.fc2_latent_proj"},
      {"moe.gate", "mlp.gate"}, {"moe.fc1_latent_proj", "mlp.fc1_latent_proj"}, {"moe.fc2_latent_proj", "mlp.fc2_latent_proj"}, {"moe.shared_experts.up_proj", "mlp.shared_experts.up_proj"},
      {"moe.shared_experts.down_proj", "mlp.shared_experts.down_proj"}};
  std::string r;
  int l = layer_no(module, &r);
  if (l < 0 || begins(r, "attention.") || begins(r, "shared_experts.") || begins(r, "ffn.ffn.") || begins(r, "routed_expert_") || r == "gate") {  // as published
    std::string n = module == "lm_head" ? "lm_head.weight" : chonk_name(c.pattern, module + ".weight");
    n.resize(n.size() - 7);
    if ((l = layer_no(n, &r)) < 0) return {{n, {}, 0}};
  } else if (nemo) {
    const std::vector<int> nl = nemo_layers(c);
    if (l >= (int)nl.size()) return {};
    l = nl[l];
  }
  const std::string p = strf("layers.%d.", l);
  const int H = c.chonk.H;
  // rows [head][update][w], in some files [update][head][w]: where the row of the model's file stands in B
  auto rows = [&](int w, int updates, int from, bool turned) {
    std::vector<int> v;
    if (updates == 1 || turned == base_gguf) {
      for (int m = 0; from && m < H * updates * w; m++) v.push_back(from + m);
      return v;
    }
    const int a = base_gguf ? updates : H, b = base_gguf ? H : updates;  // (as the model's file has them: a outside b)
    for (int i = 0; i < a; i++)
      for (int k = 0; k < b; k++)
        for (int d = 0; d < w; d++) v.push_back(from + (k * a + i) * w + d);
    return v;
  };
  struct Part { const char* n; int w, updates; };
  static const Part q{"self_attn.q_proj", 128, 1}, k{"self_attn.k_proj", 128, 3}, v{"self_attn.v_proj", 64, 3}, z{"linear_attn.in_proj_z", 64, 1}, b{"linear_attn.in_proj_b", 1, 3}, a{"linear_attn.in_proj_a", 1, 1};
  auto parts = [&](const std::vector<Part>& ps, bool turned) {
    std::vector<ChonkLora> o;
    int at = 0;
    for (const Part& x : ps) {
      std::vector<int> m = rows(x.w, x.updates, at, turned);
      if (m.empty() && ps.size() > 1) for (int i = 0; i < H * x.updates * x.w; i++) m.push_back(at + i);
      o.push_back({p + x.n, std::move(m), 0});
      at += H * x.updates * x.w;
    }
    for (ChonkLora& x : o) x.total = at;
    return o;
  };
  if (r == "self_attn.in_proj_qkv") return parts({q, k, v}, false);
  if (r == "mixer.in_proj") return parts({z, v, k, q, b, a}, true);
  for (auto& [from, to] : kOwn)
    if (r == from) { r = to; break; }
  if (l < c.layers && c.ssm.parts[l] & SsmCfg::Scan)
    for (const Part& x : {k, v, b})
      if (r == x.n) return parts({x}, gguf);
  return {{p + r, {}, 0}};
}

std::string chonk_summary(const Config& c) {
  int n[4] = {0, 0, 0, 0};
  for (uint8_t p : c.ssm.parts)
    for (int k = 0; k < 4; k++) n[k] += p >> k & 1;
  std::string r = strf("nemochonk: %d layers (%d delta products of %d x 128 x 64, 3 updates; %d attention of %dx%d on one K / V head, the best %d keys, K / V %s; %d MLP of %d; %d with %d experts of %d on %d, top %d x %g, "
                       "shared %d), %d residual streams, hidden %d, vocab %d",
                       c.layers, n[1], c.chonk.H, n[0], c.heads, c.head_dim, c.chonk.best, c.chonk.kv8 ? "fp8" : "bf16", n[2], c.ffn, n[3], c.experts, c.moe_ffn, c.ssm.latent, c.topk, c.mla.route_scale, c.shared_ffn,
                       c.chonk.streams, c.hidden, c.vocab);
  if (c.chonk.drafts) r += strf(", a next-token layer for %d drafts", c.chonk.drafts);
  return r;
}

}  // namespace korat::llm
