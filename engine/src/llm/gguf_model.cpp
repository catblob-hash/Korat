#include "llm/gguf_model.h"
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <sstream>
#include <nlohmann/json.hpp>
#include "core/gguf.h"
#include "runtime/runtime.h"

namespace korat::llm {

using json = nlohmann::json;

std::string gguf_config(const SafeTensors& st) {
  if (const std::string c = st.meta("korat.config"); !c.empty()) return c;
  const std::string arch = st.meta("general.architecture");
  if (arch == "nemochonk") return chonk_gguf(st);
  if (arch == "audiocpp") {  // (audio.cpp keeps the published files in its own)
    if (st.meta("audiocpp.model_spec.family") != "fish_drama3") FAIL("%s: audio.cpp's %s", st.path().c_str(), st.meta("audiocpp.model_spec.family").c_str());
    const std::string c = st.meta("audiocpp.file.config.json");
    if (c.empty()) FAIL("%s: no config.json in it", st.path().c_str());
    return c;
  }
  if (arch == "drama3") {  // (speech.cpp's: the numbers under the published names, a part of them)
    auto num = [&](const std::string& k) { return std::stoll(st.meta("drama3." + k, "0")); };
    auto real = [&](const std::string& k) { return std::stod(st.meta("drama3." + k, "0")); };
    json t, a;
    for (const char* k : {"hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                          "linear_conv_kernel_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size", "vocab_size", "max_position_embeddings"}) t[k] = num(std::string("text.") + k);
    t["model_type"] = "fish_omni_text";
    json kinds = json::array();
    for (int l = 0; l < (int)num("text.num_hidden_layers"); l++) kinds.push_back(st.has(strf("blk.%d.ssm_in_qkv", l)) ? "linear_attention" : "full_attention");
    t["layer_types"] = kinds;
    t["norm_topk_prob"] = st.meta("drama3.text.norm_topk_prob", "true") == "true";
    t["rms_norm_eps"] = 1e-6;  // (kept there as fp32)
    t["tie_word_embeddings"] = false;
    const double part = (double)num("text.rotary_dim") / (double)num("text.head_dim"), apart = (double)num("audio_decoder.rotary_dim") / (double)num("audio_decoder.head_dim");
    t["rope_parameters"] = {{"rope_type", "default"}, {"rope_theta", real("text.rope_theta")}, {"partial_rotary_factor", part}};
    for (const char* k : {"dim", "n_head", "n_local_heads", "head_dim", "intermediate_size", "num_codebooks", "vocab_size", "shared_enrichment_layers", "vq_backbone_codebooks"}) a[k] = num(std::string("audio_decoder.") + k);
    a["decoder_type"] = "codebook_mtp_shared"; a["norm_eps"] = 1e-6; a["rope_base"] = real("audio_decoder.rope_base"); a["rotary_percent"] = apart;
    const json top = {{"model_type", "fish_omni"}, {"text_config", t}, {"audio_decoder_config", a}, {"semantic_start_token_id", num("semantic_start_token_id")}, {"semantic_end_token_id", num("semantic_end_token_id")},
                      {"eos_token_id", num("eos_token_id")}};
    if (std::fabs(real("text.rms_norm_eps") - 1e-6) > 1e-9 || std::fabs(real("audio_decoder.norm_eps") - 1e-6) > 1e-9) FAIL("%s: norms with an eps of %s", st.path().c_str(), st.meta("drama3.text.rms_norm_eps").c_str());
    return top.dump();
  }
  auto has = [&](const std::string& k) { return !st.meta(arch + "." + k).empty(); };
  auto text = [&](const std::string& k) {
    const std::string v = st.meta(arch + "." + k);
    if (v.empty()) FAIL("%s: no %s.%s", st.path().c_str(), arch.c_str(), k.c_str());
    return v;
  };
  auto num = [&](const std::string& k) { return std::stoi(text(k)); };  // (of a list the first)
  auto real = [&](const std::string& k) { return std::stod(text(k)); };
  auto list = [&](const std::string& k) {
    std::vector<int> v;
    std::stringstream s(st.meta(arch + "." + k));
    for (std::string x; std::getline(s, x, ',');) v.push_back(x == "true" ? 1 : x == "false" ? 0 : std::stoi(x));
    return v;
  };
  const int extra = has("loop.length") && has("loop.depth") ? num("loop.length") * (num("loop.depth") - 1) : 0;  // (a looped model counts visits: core/gguf.cpp loop_blocks)
  const int first_end = extra ? num("loop.start") + num("loop.length") : 1 << 30;  // (from there on a layer's block has the visits before it counted in)
  const int layers = num("block_count") - std::stoi(st.meta(arch + ".nextn_predict_layers", "0")) - extra;
  json j, rope;
  j["hidden_size"] = num("embedding_length");
  j["num_hidden_layers"] = layers;
  j["vocab_size"] = st.info("token_embd.weight").shape.at(0);
  j["rms_norm_eps"] = real("attention.layer_norm_rms_epsilon");
  j["num_attention_heads"] = num("attention.head_count");
  j["num_key_value_heads"] = has("attention.head_count_kv") ? num("attention.head_count_kv") : num("attention.head_count");
  j["head_dim"] = has("attention.key_length") ? num("attention.key_length") : num("embedding_length") / num("attention.head_count");
  if (has("feed_forward_length")) j["intermediate_size"] = num("feed_forward_length");
  j["max_position_embeddings"] = num("context_length");
  j["tie_word_embeddings"] = !st.has("output.weight");
  if (const std::string e = st.meta("tokenizer.ggml.eos_token_id"); !e.empty()) j["eos_token_id"] = std::stoi(e);
  rope["rope_theta"] = has("rope.freq_base") ? real("rope.freq_base") : 10000.0;
  // the scaling of a whole head's RoPE
  const std::string type = st.meta(arch + ".rope.scaling.type", "none");
  if (type == "yarn") {
    rope["rope_type"] = "yarn";
    rope["factor"] = real("rope.scaling.factor");
    rope["original_max_position_embeddings"] = num("rope.scaling.original_context_length");
    if (has("rope.scaling.yarn_beta_fast")) rope["beta_fast"] = real("rope.scaling.yarn_beta_fast");
    if (has("rope.scaling.yarn_beta_slow")) rope["beta_slow"] = real("rope.scaling.yarn_beta_slow");
    if (has("rope.scaling.yarn_attn_factor")) rope["attention_factor"] = real("rope.scaling.yarn_attn_factor");
    if (has("rope.scaling.yarn_log_multiplier")) {  // (mscale is taken for the same as mscale_all_dim, as llama.cpp does)
      const double m = real("rope.scaling.yarn_log_multiplier");
      if (m != 0) rope["mscale"] = rope["mscale_all_dim"] = m;
    }
  } else if (type == "linear") {
    rope["rope_type"] = "linear";
    rope["factor"] = real("rope.scaling.factor");
  } else if (type != "none") {
    FAIL("%s: RoPE scaling %s", st.path().c_str(), type.c_str());
  }
  if (arch == "qwen3") {
    j["model_type"] = "qwen3";
  } else if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next") {
    j["model_type"] = arch == "qwen35" ? "qwen3_5_text" : arch == "qwen35moe" ? "qwen3_5_moe_text" : "qwen3_next";
    rope["rope_type"] = "default";
    rope["partial_rotary_factor"] = (double)num("rope.dimension_count") / num("attention.key_length");
    if (int a, b, c; sscanf(st.meta(arch + ".rope.dimension_sections").c_str(), "%d,%d,%d", &a, &b, &c) == 3) rope["mrope_section"] = {a, b, c};
    j["full_attention_interval"] = num("full_attention_interval");
    json lt = json::array();
    for (int l = 0; l < layers; l++) lt.push_back(st.has(strf("blk.%d.ssm_out.weight", l < first_end ? l : l + extra)) ? "linear_attention" : "full_attention");
    j["layer_types"] = lt;
    j["linear_num_key_heads"] = num("ssm.group_count");
    j["linear_num_value_heads"] = num("ssm.time_step_rank");
    j["linear_key_head_dim"] = num("ssm.state_size");
    j["linear_value_head_dim"] = num("ssm.inner_size") / num("ssm.time_step_rank");
    j["linear_conv_kernel_dim"] = num("ssm.conv_kernel");
    if (arch != "qwen35") {
      j["num_experts"] = num("expert_count");
      j["num_experts_per_tok"] = num("expert_used_count");
      j["moe_intermediate_size"] = num("expert_feed_forward_length");
      if (has("expert_shared_feed_forward_length")) j["shared_expert_intermediate_size"] = num("expert_shared_feed_forward_length");
      j["norm_topk_prob"] = true;
    }
  } else if (arch == "qwen4exp") {  // Qwen4, Qwen3.8-Flash-Next (one class in transformers)
    j["model_type"] = "qwen4_moe_text";
    rope["rope_type"] = "default";
    rope["partial_rotary_factor"] = (double)num("rope.dimension_count") / num("attention.key_length");
    if (int a, b, c; sscanf(st.meta(arch + ".rope.dimension_sections").c_str(), "%d,%d,%d", &a, &b, &c) == 3) rope["mrope_section"] = {a, b, c};
    json lt = json::array();
    for (int l = 0; l < layers; l++) lt.push_back(st.has(strf("blk.%d.ssm_out.weight", l)) ? "linear_attention" : "full_attention");
    j["layer_types"] = lt;
    j["linear_num_key_heads"] = num("ssm.group_count");
    j["linear_num_value_heads"] = num("ssm.time_step_rank");
    j["linear_key_head_dim"] = num("ssm.state_size");
    j["linear_value_head_dim"] = num("ssm.inner_size") / num("ssm.time_step_rank");
    j["linear_conv_kernel_dim"] = num("ssm.conv_kernel");
    j["output_gate_type"] = "sigmoid";
    j["num_experts"] = num("expert_count");
    j["num_experts_per_tok"] = num("expert_used_count");
    j["moe_intermediate_size"] = num("expert_feed_forward_length");
    j["shared_expert_intermediate_size"] = num("expert_shared_feed_forward_length");
    j["norm_topk_prob"] = true;
    j["hc_count"] = num("hyper_connection.count");
    j["hc_lowrank"] = num("hyper_connection.low_rank");
    j["indexer_n_heads"] = num("attention.indexer.head_count");
    j["indexer_kv_heads"] = 1;
    j["indexer_head_dim"] = num("attention.indexer.key_length");
    j["indexer_budget"] = num("attention.indexer.top_k");
    int ratio = 0;
    const std::vector<int> cr = list("attention.compress_ratios");
    for (int l = 0; l < layers && l < (int)cr.size(); l++)
      if (cr[l]) {
        if (ratio && cr[l] != ratio) FAIL("%s: attention.compress_ratios %d and %d", st.path().c_str(), ratio, cr[l]);
        ratio = cr[l];
      }
    if (!ratio) FAIL("%s: attention.compress_ratios", st.path().c_str());
    j["indexer_compress_ratio"] = ratio;
    if (has("ple.layers")) {
      const std::vector<int> pl = list("ple.layers");
      if (pl.size() != 1) FAIL("%s: n-gram tables in %zu layers", st.path().c_str(), pl.size());
      j["ple_layer_ids"] = {pl[0] + 1};
      j["ngram_size"] = num("ple.ngram_size");
      j["heads_per_ngram"] = num("ple.heads_per_ngram");
      j["ple_conv_kernel_size"] = num("ple.conv_kernel");
      j["ple_embed_dim"] = num("embedding_length_per_layer_input") * (num("ple.ngram_size") - 1) * num("ple.heads_per_ngram");
      j["ple_eos_token_id"] = num("ple.eos_token_id");
    }
  } else if (arch == "muse-glimmer") {
    j["model_type"] = "muse_glimmer_text";
    const std::vector<int> win = list("attention.sliding_window_pattern");
    if ((int)win.size() < layers) FAIL("%s: attention.sliding_window_pattern of %zu layers", st.path().c_str(), win.size());
    json lt = json::array(), th = json::array();
    for (int l = 0; l < layers; l++) {
      lt.push_back(win[l] ? "sliding_attention" : "full_attention");
      th.push_back(!win[l] ? 0.0 : has("rope.freq_base_swa") ? real("rope.freq_base_swa") : real("rope.freq_base"));  // (no positions in the layers that see everything)
    }
    j["layer_types"] = lt;
    j["layer_rope_theta"] = th;
    j["sliding_window"] = num("attention.sliding_window");
    j["output_multiplier"] = real("logit_scale");
    if (has("final_logit_softcapping")) j["final_logit_softcapping"] = real("final_logit_softcapping");
  } else if (arch == "gemma4") {
    j["model_type"] = "gemma4_text";
    const std::vector<int> win = list("attention.sliding_window_pattern"), kv = list("attention.head_count_kv"), ffn = list("feed_forward_length");
    if ((int)win.size() < layers) FAIL("%s: attention.sliding_window_pattern of %zu layers", st.path().c_str(), win.size());
    json lt = json::array();
    int full = -1, slid = -1;
    for (int l = 0; l < layers; l++) {
      lt.push_back(win[l] ? "sliding_attention" : "full_attention");
      (win[l] ? slid : full) = (win[l] ? slid : full) < 0 ? l : (win[l] ? slid : full);
    }
    auto heads = [&](int l) { return l < 0 || kv.empty() ? 1 : kv.size() == 1 ? kv[0] : kv.at(l); };
    j["layer_types"] = lt;
    j["sliding_window"] = num("attention.sliding_window");
    j["global_head_dim"] = num("attention.key_length");
    j["head_dim"] = num("attention.key_length_swa");
    j["num_key_value_heads"] = heads(slid);
    j["num_global_key_value_heads"] = heads(full);
    j["attention_k_eq_v"] = full >= 0 && !st.has(strf("blk.%d.attn_v.weight", full));
    if (!j["attention_k_eq_v"].get<bool>() && heads(full) != heads(slid)) FAIL("%s: %d K / V heads in the layers without a window, %d in the others", st.path().c_str(), heads(full), heads(slid));
    const int shared = std::stoi(st.meta(arch + ".attention.shared_kv_layers", "0"));
    j["num_kv_shared_layers"] = shared;
    if (!ffn.empty()) j["intermediate_size"] = ffn[0];
    j["hidden_size_per_layer_input"] = std::stoi(st.meta(arch + ".embedding_length_per_layer_input", "0"));
    if (has("final_logit_softcapping")) j["final_logit_softcapping"] = real("final_logit_softcapping");
    if (std::stoi(st.meta(arch + ".expert_count", "0")) > 0) j["enable_moe_block"] = true;
    // (the full layers turn a quarter of their dims: rope_freqs has 1 for those and 1e30 for the others)
    double part = 0.25;
    if (st.has("rope_freqs.weight")) {
      const std::vector<float> f = st.to_f32("rope_freqs.weight");
      int n = 0;
      while (n < (int)f.size() && f[n] == 1.f) n++;
      for (int i = n; i < (int)f.size(); i++) if (f[i] < 1e29f) FAIL("%s: rope_freqs[%d] = %g", st.path().c_str(), i, f[i]);
      part = (double)n / f.size();
    }
    rope["rope_type"] = "proportional";
    rope["partial_rotary_factor"] = part;
    j["rope_parameters"] = {{"full_attention", rope}, {"sliding_attention", {{"rope_type", "default"}, {"rope_theta", has("rope.freq_base_swa") ? real("rope.freq_base_swa") : 10000.0}}}};
  } else {
    FAIL("%s: a language model of architecture %s is not read from GGUF", st.path().c_str(), arch.c_str());
  }
  if (!j.contains("rope_parameters")) j["rope_parameters"] = rope;
  return j.dump();
}

static void turns_of(Source& s, const Config& c, const std::string& arch, std::map<std::string, Source::Turn>& to) {
  auto put = [&](const std::string& n, std::vector<int> rows, std::vector<int> cols = {}, int unit = 0) {
    if (!s.has(n)) return;
    const std::vector<int64_t> t = s.shape(n);
    if ((!rows.empty() && (int64_t)rows.size() != t.at(0)) || (unit && (int64_t)cols.size() * unit != t.back())) FAIL("%s: %lld rows for %zu places", n.c_str(), (long long)t.at(0), rows.size());
    to[n] = {std::move(rows), std::move(cols), unit};
  };
  for (int l = 0; l < c.layers; l++) {
    const std::string p = strf("layers.%d.", l);
    if (c.muse()) {
      // row j of the cosine half and its partner in the sine half lie beside each other (convert: reshape(heads, 2, D / 2).swapaxes(1, 2))
      auto pairs = [&](int heads) {
        std::vector<int> r;
        for (int h = 0; h < heads; h++)
          for (int j = 0; j < 2; j++)
            for (int i = 0; i < c.head_dim / 2; i++) r.push_back(h * c.head_dim + 2 * i + j);
        return r;
      };
      put(p + "self_attn.q_proj.weight", pairs(c.heads));
      put(p + "self_attn.k_proj.weight", pairs(c.kv_heads));
      continue;
    }
    if (c.linear[l] && c.lin_nk && c.lin_nv != c.lin_nk && arch != "qwen3next") {  // (its value heads stay where they were)
      // value heads: all first ones of the key heads, all second ones, ..
      const int nk = c.lin_nk, rep = c.lin_nv / nk;
      auto heads = [&](int first, int unit) {
        std::vector<int> v;
        for (int i = 0; i < first; i++) v.push_back(i);
        for (int k = 0; k < nk; k++)
          for (int r = 0; r < rep; r++)
            for (int u = 0; u < unit; u++) v.push_back(first + (r * nk + k) * unit + u);
        return v;
      };
      const std::string q = p + "linear_attn.";
      put(q + "in_proj_qkv.weight", heads(2 * c.key_dim(), c.lin_dv));
      put(q + "in_proj_z.weight", heads(0, c.lin_dv));
      for (const char* n : {"in_proj_a.weight", "in_proj_b.weight", "A", "dt_bias"}) put(q + n, heads(0, 1));
      put(q + "conv1d.weight", heads(2 * c.key_dim(), c.lin_dv));
      put(q + "out_proj.weight", {}, heads(0, 1), c.lin_dv);
    }
  }
}

void gguf_turns(Source& s, const Config& c) {
  const SafeTensors& st = *s.gguf();
  const std::string arch = st.meta("general.architecture");
  if (arch == "audiocpp" || arch == "drama3" || arch == "acemusic-lm" || !st.meta("korat.as_published").empty()) return;  // (rows as published)
  turns_of(s, c, arch, s.turns);
}
void gguf_lora_turns(Source& s, const Config& c, const std::string& arch) { turns_of(s, c, arch, s.lora_turns); }

GgufModel::GgufModel(const Source& s, const Config& c) : s_(s), c_(c) {
  const SafeTensors& st = *s.gguf();
  h_ = read_hadamard(st);
  emb_ = &s.info("embed_tokens.weight");
  if (emb_->shape.size() != 2 || emb_->shape[1] != c.hidden || emb_->gg < 0) FAIL("%s: the embedding table", st.path().c_str());
  emb_data_ = st.data(*emb_);
  emb_row_ = gguf::row_bytes(emb_->gg, c.hidden);
  emb_gain_ = s.gain("embed_tokens.weight");
  LOGI("GGUF, table in %s%s", gguf::name(emb_->gg),
       h_ ? strf(", weights behind a Hadamard transform of %d (%zu matrices%s)", h_.block, h_.names.size(), h_.table ? ", the table" : "").c_str() : "");
}

void GgufModel::embed(int t, float* o) const {
  gguf::dequant_row(emb_->gg, emb_data_ + (size_t)t * emb_row_, o, c_.hidden);
  if (emb_gain_ != 1.f) for (int k = 0; k < c_.hidden; k++) o[k] *= emb_gain_;
  if (!h_.table) return;
  hadamard_rows(o, c_.hidden, h_.block);
  if (const std::vector<float>* s = h_.sign(c_.hidden))
    for (int k = 0; k < c_.hidden; k++) o[k] *= (*s)[k];
}

bool GgufModel::low(const std::string& part) const { return s_.has(part + ".weight") && low_type(s_.info(part + ".weight")); }

std::vector<int> GgufModel::heads(int unit) const {
  const int nk = c_.lin_nk, rep = c_.lin_nv / nk;
  std::vector<int> v;
  for (int k = 0; k < nk; k++)
    for (int r = 0; r < rep; r++)
      for (int u = 0; u < unit; u++) v.push_back((r * nk + k) * unit + u);
  return v;
}

// the llama.cpp name of a tensor given by the published one
static std::string file_name(const SafeTensors& st, const TInfo& t) {
  for (auto& [n, i] : st.all())
    if (i.offset == t.offset && i.nbytes == t.nbytes && (n.rfind("blk.", 0) == 0 || n == "output.weight" || n == "token_embd.weight")) return n;
  return t.name;
}

Linear GgufModel::linear(const std::vector<std::string>& parts, bool swiglu) const {
  const SafeTensors& st = *s_.gguf();
  std::vector<LowPart> ps;
  int turned = 0, N = 0;
  std::vector<int> row;  // published order of the stack
  for (const std::string& p : parts) {
    const TInfo& t = s_.info(p + ".weight");
    ps.push_back({&st, &t});
    turned += h_ && h_.has(file_name(st, t));
    const int n = (int)t.shape.at(0), VD = c_.value_dim();
    const bool qkv = p.size() > 11 && p.compare(p.size() - 11, 11, "in_proj_qkv") == 0, z = p.size() > 9 && p.compare(p.size() - 9, 9, "in_proj_z") == 0;
    const bool ab = p.size() > 9 && (p.compare(p.size() - 9, 9, "in_proj_a") == 0 || p.compare(p.size() - 9, 9, "in_proj_b") == 0);
    if (qkv || z || ab) {
      const int first = qkv ? n - VD : 0;
      if (n - first != (ab ? c_.lin_nv : VD)) FAIL("%s: %d rows", p.c_str(), n);
      for (int i = 0; i < first; i++) row.push_back(N + i);
      for (int i : heads(ab ? 1 : c_.lin_dv)) row.push_back(N + first + i);
    } else {
      for (int i = 0; i < n; i++) row.push_back(N + i);
    }
    N += n;
  }
  if (turned && turned != (int)parts.size()) FAIL("%s: stacked weights of which some are rotated", parts[0].c_str());
  if (swiglu) {
    if (parts.size() != 2 || N % 64) FAIL("%s: gate and up of %d rows", parts[0].c_str(), N);
    const auto m = swiglu_map(N / 2);
    std::vector<int> r(N);
    for (int i = 0; i < N; i++) r[(*m)[i]] = row[i];
    row = std::move(r);
  }
  std::vector<int> col;
  if (parts[0].size() > 20 && parts[0].compare(parts[0].size() - 20, 20, "linear_attn.out_proj") == 0 && c_.lin_nv != c_.lin_nk) {
    if (turned && !h_.heads_grouped) FAIL("%s: rotated over value heads in llama.cpp's order", parts[0].c_str());
    if (!turned || !h_.heads_grouped) {
      if (c_.lin_dv % kern::lb::kGrp) FAIL("%s: value heads of %d", parts[0].c_str(), c_.lin_dv);
      col = heads(c_.lin_dv / kern::lb::kGrp);
    }
  }
  return load_low(ps, &row, col.empty() ? nullptr : &col, turned ? &h_ : nullptr);
}

bool file_blocks(const Source& s_, const Config& c_, const std::vector<std::string>& parts, bool swiglu, Linear& L, const std::vector<int>* map) {
  std::vector<LowPart> ps;
  std::vector<int> row;
  int nk = 0, rep = 1, N = 0;
  for (const std::string& p : parts) {
    const TInfo* const nf = s_.nf4(p + ".weight");
    const TInfo& t = nf ? *nf : s_.info(p + ".weight");
    if (t.shape.size() != 2 || s_.coded(p + ".weight") || s_.changed(p)) return false;  // (what a LoRA changes is kept in 16 bits)
    ps.push_back({&s_.file(p + ".weight"), &t, s_.block_gain(p + ".weight")});
    if (nf && nf->gg == gguf::NF4) ps.back().scales = std::make_shared<std::vector<float>>(s_.nf4_scales(p + ".weight"));
    const Source::Turn* const u = s_.turn(p + ".weight");
    for (int i = 0; i < (int)t.shape[0]; i++) row.push_back(N + (u && !u->rows.empty() ? u->rows[i] : i));
    N += (int)t.shape[0];
    if (u && u->unit) {  // (Gated DeltaNet's output matrix: the row's value heads go to where the file has them)
      if (parts.size() != 1 || u->unit != kern::bq::kGrp || t.shape[1] % kern::bq::kStep) return false;
      nk = c_.lin_nk; rep = c_.lin_nv / c_.lin_nk;
    }
  }
  if (auto it = s_.stacks.find(parts[0]); it != s_.stacks.end()) {
    if (it->second.size() != row.size() || nk) return false;
    row = it->second;
  }
  if (swiglu) {
    if (parts.size() != 2 || N % 64 || (c_.gemma() && ps[0].t->gg != ps[1].t->gg)) return false;  // (a gelu gate's sums and up's are one product's)
    const auto m = swiglu_map(N / 2);
    std::vector<int> r(N);
    for (int i = 0; i < N; i++) r[(*m)[i]] = row[i];
    row = std::move(r);
  } else if (map) {
    if ((int)map->size() != N) FAIL("%s: %d rows, a map of %zu", parts[0].c_str(), N, map->size());
    std::vector<int> r(N);
    for (int i = 0; i < N; i++) r[(*map)[i]] = row[i];
    row = std::move(r);
  }
  std::string why;
  if (load_blocks(ps, &row, swiglu, nk, rep, L, &why)) {
    if (const StoredForm* const f = s_.form(parts[0] + ".weight")) L.low->from = f->name();
    return true;
  }
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> l(mu);
  if (ps[0].t->dt == DT::OTHER && said.insert(why).second) LOGW("%s.weight: %s: as 16-bit values (more like it not said)", parts[0].c_str(), why.c_str());
  return false;
}

std::vector<float> GgufModel::a_log(const std::string& name) const {
  std::vector<float> v = host_f32(s_, name);
  for (float& x : v) {
    if (!(x < 0.f)) FAIL("%s: %g", name.c_str(), x);
    x = std::log(-x);
  }
  return v;
}

Linear GgufModel::gates(const std::string& p, bool own) const {
  if (low(p + "in_proj_a")) return linear({p + "in_proj_a", p + "in_proj_b"});
  if (Linear L; own && 2 * c_.lin_nv % 16 == 0 && c_.lin_nv % 16 == 0 && blocks({p + "in_proj_a", p + "in_proj_b"}, false, L)) return L;
  for (const char* n : {"in_proj_a", "in_proj_b"})
    if (h_ && h_.has(file_name(*s_.gguf(), s_.info(p + n + ".weight")))) FAIL("%s%s: rotated", p.c_str(), n);
  RowPlace q;
  q.use = sched::WeightUse::Llm;
  return load_lin(s_, {p + "in_proj_a", p + "in_proj_b"}, WConv{WT::BF16}, q);
}

}  // namespace korat::llm
