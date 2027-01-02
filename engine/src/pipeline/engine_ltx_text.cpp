// LTX-2.5: a prompt's tokens -> the hidden states of Gemma 4 12B (llm/gemma_encoder.h) -> the
// projection and the two connectors (models/ltx_text.h) -> the rows the DiT attends to. After Lightricks' own encoder path (github.com/Lightricks/LTX-2,
// ltx-core text_encoders/gemma). Fields of a job and of the "text" command (family "ltx"):
//   "tokens"  the prompt's ids, <bos> first, nothing padded, at most 1024 (Lightricks pads to 1024 on the left: the padding reaches nothing but the
//             positions, which count from it, and the connectors, which put their registers in its place)
//   "models": {"te" (the Gemma: a file or a folder), "te_proj" (a file with the projection, the connectors or both, where the others lack
//             them), "dit"}: each part is taken from the first of te_proj, te, dit that has it; the "text" command has "te", "te_proj" and "dit" itself
#include <algorithm>
#include <filesystem>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

namespace {
// where a Gemma's config comes from and what is loaded: a folder with a config.json as it is; a single file: its own metadata (LTX-2.5's text encoder has
// it), or what its tensors say, the other numbers from the metadata of LTX-2.5's
struct GemmaFile { std::string path, config; };
GemmaFile gemma_file(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::is_directory(path, ec)) return {path, ""};
  if (path.size() > 16 && path.compare(path.size() - 16, 16, "ors.index.json") == 0) return {fs::path(path).parent_path().string(), ""};
  SafeTensors st(path);
  const std::string own = st.meta("gemma_config");
  if (!own.empty()) return {path, own};
  if (st.is_gguf() && st.meta("general.architecture") == "gemma4" && !st.meta("gemma4.attention.sliding_window_pattern").empty()) return {path, ""};  // (llama.cpp's: the metadata say all)
  std::string p;
  for (const char* q : {"model.", "model.language_model.", "language_model.model.", ""})
    if (st.has(std::string(q) + "layers.0.self_attn.q_norm.weight")) { p = q; break; }
  if (!st.has(p + "layers.0.pre_feedforward_layernorm.weight") || !st.has(p + "embed_tokens.weight")) FAIL("%s is not a Gemma text encoder", path.c_str());
  auto at = [&](int l) { return p + "layers." + std::to_string(l) + "."; };
  int n = 0;
  while (st.has(at(n) + "self_attn.q_norm.weight")) n++;
  const auto [q, D] = linear_nk(st, at(0) + "self_attn.q_proj");
  json c{{"hidden_size", D}, {"num_hidden_layers", n}, {"vocab_size", st.info(p + "embed_tokens.weight").shape[0]}, {"num_attention_heads", q / 256},
         {"num_key_value_heads", linear_nk(st, at(0) + "self_attn.k_proj").first / 256}, {"head_dim", 256}, {"intermediate_size", linear_nk(st, at(0) + "mlp.up_proj").first},
         {"rms_norm_eps", 1e-6}, {"sliding_window", 1024}, {"eos_token_id", {1, 106}}};
  if (!st.has(at(0) + "layer_scalar")) FAIL("%s is a Gemma 3: LTX-2.5 reads Gemma 4 12B", path.c_str());
  json types = json::array();
  int full = 0;
  for (int l = 0; l < n; l++) {
    const bool wide = st.info(at(l) + "self_attn.q_norm.weight").shape[0] == 512;
    types.push_back(wide ? "full_attention" : "sliding_attention");
    if (wide) full = linear_nk(st, at(l) + "self_attn.k_proj").first / 512;
  }
  c.update({{"model_type", "gemma4_unified_text"}, {"layer_types", types}, {"global_head_dim", 512}, {"num_global_key_value_heads", full}, {"attention_k_eq_v", true},
            {"hidden_size_per_layer_input", 0}, {"final_logit_softcapping", 30.0},
            {"rope_parameters", {{"full_attention", {{"rope_type", "proportional"}, {"partial_rotary_factor", 0.25}, {"rope_theta", 1e6}}},
                                 {"sliding_attention", {{"rope_type", "default"}, {"rope_theta", 1e4}}}}}});
  return {path, c.dump()};
}
std::string first_with(const std::vector<std::string>& files, bool (*has)(const SafeTensors&)) {
  for (auto& f : files)
    if (!f.empty() && has(SafeTensors(f))) return f;
  return "";
}
}  // namespace

// `tail`: the VRAM left free beside the layers for what follows them in the same stage (the projection and the connectors)
void Engine::ensure_gemma(const std::string& path, const StagePrec& p, size_t tail) {
  llm::GemmaEncoder& te = ltx_.te;
  const std::string key = path + "|" + stage_key(p);
  if (te.loaded() && ltx_.te_key == key) {
    if (te.weights().n_streamed() > 0) vram_.promote_once("gemma", std::max<size_t>((1536ull << 20) + tail, dit_reserve_));
    return;
  }
  te.unload();
  const GemmaFile f = gemma_file(path);
  const WConv conv = p.conv(WT::I8);  // 16-bit weights: int8 unless the stage asks otherwise, as every text encoder
  size_t need = 0;
  {
    SafeTensors probe(f.path);
    for (auto& [name, t] : probe.all()) {
      if (t.shape.size() != 2 || name.find("layers.") == std::string::npos || name.find("vision") != std::string::npos || name.find("audio") != std::string::npos) continue;
      need += t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32 ? (size_t)t.numel() * conv.bits() / 8 : stored_gpu_bytes(probe, name, t);
    }
  }
  StagePrec q;
  q.w = conv.to, q.a = p.a;
  constexpr size_t kState = 640ull << 20;  // a pass of 1024 tokens, the cache of a layer
  size_t budget = SIZE_MAX;
  if (ltx_.dit.loaded() && device_free_mem() < need + tail + kState + (1024ull << 20)) {
    make_room(kState + tail, "ltx");  // next to the loaded DiT: every layer streams, the DiT stays
    budget = 0;
  } else {
    make_room(need + tail + kState, "gemma");
    const size_t fr = device_free_mem(), keep = datapath::VramGov::kMargin + tail + kState;
    if (fr < need + keep) budget = fr > keep ? fr - keep : 0;
  }
  te.load(f.path, q, budget, LtxConnectors::kRows, f.config);
  ltx_.te_key = key;
}

// The rows of a prompt, cached: Cond::emb = the picture's [1024][w], then the sound's [1024][w']; (its cache key, it)
std::pair<std::string, Engine::Cond> Engine::ltx_cond(const json& models, const StagePrec& te_p, std::vector<int> ids, const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  if (ids.empty()) FAIL("empty token list");
  if (ids.size() > (size_t)LtxConnectors::kRows) {
    LOGW("prompt of %zu tokens cut to the %d LTX reads", ids.size(), LtxConnectors::kRows);
    ids.resize(LtxConnectors::kRows);
  }
  const std::string te = models.value("te", std::string()), extra = models.value("te_proj", std::string()), dit = models.value("dit", std::string());
  if (te.empty()) FAIL("LTX needs its text encoder, a Gemma 12B (\"te\")");
  const std::string ck = "ltx|" + te + "|" + extra + "|" + dit + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4)) + strf("|%zu", ids.size());
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    Timer t;
    LtxConnectors& net = ltx_.text;
    const std::string proj = first_with({extra, te, dit}, LtxConnectors::has_projection), conn = first_with({extra, dit, te}, LtxConnectors::has_connectors);
    if (proj.empty()) FAIL("neither %s nor %s has LTX's text projection (text_embedding_projection.*): name the file that has it (\"te_proj\")", te.c_str(), dit.c_str());
    if (conn.empty()) FAIL("neither %s nor %s has LTX's text connectors (video_embeddings_connector.*): name the file that has them (\"te_proj\")", dit.c_str(), te.c_str());
    net.load(proj, conn);
    ensure_gemma(te, te_p, net.rows_bytes(LtxConnectors::kRows) + net.work_bytes());
    const int n = (int)ids.size();
    with_room("text encoder", &ltx_.te.weights(), [&] {
      net.begin(n, ltx_.te.hidden(), ltx_.te.layers());
      ltx_.te.encode(ids, LtxConnectors::kRows - n, [&](int l, const float* x, int) { net.state(l, x); });
      sync();
    });
    const double enc = t.ms();
    // (its room was left beside the encoder; what another program took since comes from the encoder's layers)
    vram_.phase_room(net.work_bytes(), "ltxtext", "LTX connectors");
    std::vector<float> v, a;
    with_room("text connectors", &ltx_.te.weights(), [&] { net.run(v, a); });
    net.release_slots();
    if (const char* dir = getenv("KORAT_DUMP_DIR"))
      for (int k = 0; k < 2; k++) std::ofstream(strf("%s/ltx_text_%s.f32", dir, k ? "a" : "v"), std::ios::binary).write((const char*)(k ? a : v).data(), (std::streamsize)((k ? a : v).size() * 4));
    Cond c;
    c.L = LtxConnectors::kRows;
    c.emb = std::move(v);
    c.emb.insert(c.emb.end(), a.begin(), a.end());
    cond_cache_[ck] = std::move(c);
    timings["te_mode"] = ltx_.te.mode_desc();
    timings["te_encode_ms"] = timings.value("te_encode_ms", 0.0) + enc;
    timings["te_connect_ms"] = timings.value("te_connect_ms", 0.0) + t.ms() - enc;
  }
  return {ck, cond_cache_.at(ck)};
}

// A job's "cond" / "uncond" as rows of dv and da columns: {"value": id} (a text node's), {"tokens": [...]}, or {"rows": file} (raw fp32, the picture's then the sound's)
LtxRows Engine::ltx_text(const json& c, const json& models, const StagePrec& te_p, int dv, int da, const std::function<void(json)>& ev, json& timings) {
  LtxRows r;
  if (c.is_object() && c.contains("rows")) {
    const std::string path = c.at("rows").get<std::string>();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) FAIL("cannot read %s", path.c_str());
    const size_t n = (size_t)f.tellg() / 4, w = (size_t)dv + da;
    r.L = (int)(n / w);
    if (!r.L || n % w || r.L > 4096) FAIL("%s: %zu values are no rows of %d + %d", path.c_str(), n, dv, da);
    std::vector<float> all(n);
    f.seekg(0);
    f.read((char*)all.data(), (std::streamsize)(n * 4));
    if (!f) FAIL("%s: short read", path.c_str());
    r.key = hex(fnv(all.data(), n * 4));
    r.video.assign(all.begin(), all.begin() + (size_t)r.L * dv);
    r.audio.assign(all.begin() + (size_t)r.L * dv, all.end());
    return r;
  }
  if (c.is_object() && c.contains("embeddings")) {
    SafeTensors st(c.at("embeddings").get<std::string>());
    const char* n = st.has("video_context") ? "video_context" : "video_prompt_embeds";
    if (!st.has(n)) FAIL("%s holds no text rows (video_context)", st.path().c_str());
    r.video = st.to_f32(n);
    if (r.video.empty() || r.video.size() % dv) FAIL("%s: %zu values are no rows of %d", st.path().c_str(), r.video.size(), dv);
    r.L = (int)(r.video.size() / dv);
    r.audio.assign((size_t)r.L * da, 0.f);
    r.key = hex(fnv(r.video.data(), r.video.size() * 4));
    return r;
  }
  std::pair<std::string, Cond> k;
  if (is_value(c)) {
    auto v = cond_value(c, "ltx");
    k = {v->key, v->c};
  } else {
    if (!c.is_object() || !c.contains("tokens")) FAIL("LTX: a prompt is {\"tokens\"}, {\"value\"} or {\"rows\"}");
    k = ltx_cond(models, te_p, c.at("tokens").get<std::vector<int>>(), ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  }
  const Cond& e = k.second;
  if (e.L < 1 || e.emb.size() != (size_t)e.L * ((size_t)dv + da)) FAIL("these text rows are for another LTX model (this one reads %d + %d columns)", dv, da);
  r.key = k.first;
  r.L = e.L;
  r.video.assign(e.emb.begin(), e.emb.begin() + (size_t)e.L * dv);
  r.audio.assign(e.emb.begin() + (size_t)e.L * dv, e.emb.end());
  return r;
}

}  // namespace korat
