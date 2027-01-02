// Drama 3 in the forms people keep it in, each as if it had the makers' names and shapes (drama.h, drama_forms):

//   fish_drama3           one GGUF file with the published names a little shortened, the published config.json and tokenizer.json in it (0xE2E's Windows build)

//                         them): the same codes and scales as Q4_0 or Q8_0 blocks, value for value, so the kernels of those formats run them as they are

// audio.cpp's and speech.cpp's files need names alone: core/gguf.cpp. The codec's names: models/fish_codec_files.cpp
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/gguf.h"
#include "llm/drama.h"
#include "llm/gguf_model.h"
#include "models/speech_lora.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {
constexpr const char* kLm = "model.language_model.";
const std::string kSharedOf = "audio_decoder_mtp_shared.layers.", kOwnOf = "audio_decoder_mtp.layers.", kBooksOf = "audio_decoder.codebook_embeddings.weight";

bool begins(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }
// "<head><number>.<rest>": the number, or -1
int numbered(const std::string& n, const std::string& head, std::string& rest) {
  if (!begins(n, head)) return -1;
  size_t p = head.size();
  if (p >= n.size() || !isdigit((unsigned char)n[p])) return -1;
  const int k = std::stoi(n.substr(p));
  while (p < n.size() && isdigit((unsigned char)n[p])) p++;
  rest = p < n.size() ? n.substr(p + 1) : "";
  return k;
}
void rename(SafeTensors& st, const std::function<std::string(const std::string&)>& to) {  // ("": as it is)
  std::vector<std::pair<std::string, std::string>> m;
  for (auto& kv : st.all())
    if (const std::string t = to(kv.first); !t.empty() && t != kv.first) m.push_back({kv.first, t});
  for (auto& [a, b] : m) st.piece(b, a, 0, st.info(a).shape);
  for (auto& [a, b] : m) st.drop(a);
}

// ---------------- llama.cpp's pair ----------------
std::string pair_name(const std::string& n, int shared) {
  static const std::map<std::string, std::string> layer = {
      {"enorm.weight", "enorm.weight"}, {"hnorm.weight", "hnorm.weight"}, {"eh_proj.weight", "eh_proj.weight"}, {"out_norm.weight", "final_layernorm.weight"},
      {"ln1.weight", "transformer_layer.attention_norm.weight"}, {"ln2.weight", "transformer_layer.ffn_norm.weight"},
      {"attn_q.weight", "transformer_layer.attention.wq.weight"}, {"attn_gate.weight", "transformer_layer.attention.wg.weight"}, {"attn_k.weight", "transformer_layer.attention.wk.weight"},
      {"attn_v.weight", "transformer_layer.attention.wv.weight"}, {"attn_q_norm.weight", "transformer_layer.attention.q_norm.weight"}, {"attn_k_norm.weight", "transformer_layer.attention.k_norm.weight"},
      {"attn_out.weight", "transformer_layer.attention.wo.weight"}, {"ffn_gate.weight", "transformer_layer.feed_forward.w1.weight"}, {"ffn_up.weight", "transformer_layer.feed_forward.w3.weight"},
      {"ffn_down.weight", "transformer_layer.feed_forward.w2.weight"}};
  std::string r;
  const int l = numbered(n, "a.gen.code.blk.", r);
  if (l < 0) return n == "a.gen.code.embd.weight" || n == "a.gen.code.head.weight" ? n : "";  // (out_embd: rows of the language model's own table)
  const std::string p = l < shared ? kSharedOf + std::to_string(l) : kOwnOf + std::to_string(l - shared);
  if (r == "embd.weight") return p + (l < shared ? ".semantic_embedding.weight" : ".codebook_embedding.weight");
  auto it = layer.find(r);
  if (it == layer.end()) FAIL("%s: no part of Drama 3's audio decoder that is known", n.c_str());
  return p + "." + it->second;
}

void pair_forms(SafeTensors& st, const std::string& with) {
  if (with.empty()) FAIL("%s is Drama 3's language model alone: its other half, the mmproj file, is missing", st.path().c_str());
  const SafeTensors mm(with);
  auto num = [&](const char* k) { return std::stoi(mm.meta(std::string("clip.gen.audio.") + k, "0")); };
  if (mm.meta("clip.gen.audio.projector_type") != "drama3_gen") FAIL("%s is not the mmproj file of Drama 3", with.c_str());
  const std::vector<int64_t> books = mm.info("a.gen.code.embd.weight").shape;  // [books][codes][H]
  if (books.size() != 3) FAIL("%s: a.gen.code.embd", with.c_str());
  const int shared = num("block_count") - (int)books[0] + 1, V = (int)books[1], H = (int)books[2], heads = num("attention.head_count");
  st.overlay(with, [&](const std::string& n) { return pair_name(n, shared); });
  st.piece(kBooksOf, "a.gen.code.embd.weight", 0, {books[0] * V, H});
  for (int k = 0; k + 1 < books[0]; k++) st.piece(strf("audio_decoder_mtp.heads.%d.weight", k), "a.gen.code.head.weight", (int64_t)k * V, {V, H});
  st.drop("a.gen.code.embd.weight");
  st.drop("a.gen.code.head.weight");
  json t = json::parse(gguf_config(st));
  t["model_type"] = "fish_omni_text";
  const int first = std::stoi(st.meta("tokenizer.ggml.semantic_0", "-1"));
  json a = {{"decoder_type", "codebook_mtp_shared"}, {"dim", H}, {"n_head", heads}, {"n_local_heads", num("attention.head_count_kv")}, {"intermediate_size", num("feed_forward_length")}, {"num_codebooks", books[0]}, {"vocab_size", V},
            {"shared_enrichment_layers", shared}, {"vq_backbone_codebooks", 1}, {"norm_eps", 1e-6}, {"rope_base", 1e7}, {"rotary_percent", 0.25}};  // (the last ones stand in llama.cpp's code)
  a["head_dim"] = heads ? mm.info("a.gen.code.blk.0.attn_q.weight").shape[0] / heads : 0;
  if (const double e = std::stod(mm.meta("clip.gen.audio.attention.layer_norm_epsilon", "1e-6")); std::fabs(e - 1e-6) > 1e-9) FAIL("%s: norms with an eps of %g", with.c_str(), e);
  st.put_meta("korat.config", json({{"model_type", "fish_omni"}, {"text_config", t}, {"audio_decoder_config", a}, {"semantic_start_token_id", first}, {"semantic_end_token_id", first + V - 1}, {"eos_token_id", t.at("eos_token_id")}}).dump());
}

// ---------------- one GGUF file under the published names, shortened ----------------
void short_forms(SafeTensors& st) {
  rename(st, [](const std::string& n) -> std::string {
    std::string r;
    if (int l; (l = numbered(n, "model.layers.", r)) >= 0 && begins(r, "mlp.experts_bank.")) return strf("%slayers.%d.mlp.experts.%s", kLm, l, r.substr(17, r.size() - 17 - 7).c_str());
    if (int k; (k = numbered(n, "codebook_heads.", r)) >= 0) return strf("audio_decoder_mtp.heads.%d.weight", k);
    if (begins(n, "shared_layers.")) return kSharedOf + n.substr(14);
    if (begins(n, "residual_layers.")) return kOwnOf + n.substr(16);
    return n == "codebook_embeddings.weight" ? "audio_decoder." + n : "";
  });
  st.put_meta("korat.config", st.meta("fish_drama3.resource.config.json"));
  st.put_meta("korat.as_published", "1");
}

// ---------------- GPTQ: whole numbers with a scale per 128 inputs ----------------
struct Whole { TInfo q, s; int bits, group; };  // qweight [K bits / 32][N] uint32, input k in bits (k mod 32 / bits) bits; scales [K / group][N] fp16; what a code stands for: (code - 2^(bits - 1)) scale
void whole_rows(const SafeTensors& st, const Whole& w, uint8_t* out) {
  const int64_t N = w.q.shape[1], K = w.q.shape[0] * 32 / w.bits;
  std::vector<uint8_t> qb(w.q.nbytes), sb(w.s.nbytes);
  st.read_at(w.q, 0, qb.size(), qb.data());
  st.read_at(w.s, 0, sb.size(), sb.data());
  const uint32_t* const q = (const uint32_t*)qb.data();
  const uint16_t* const s = (const uint16_t*)sb.data();
  const int step = w.bits == 4 ? 18 : 34, words = 32 * w.bits / 32;  // a block of 32 inputs: an fp16 scale and its codes; as many words of the file
  const size_t row = (size_t)(K / 32 * step);
  for (int64_t b = 0; b < K / 32; b++) {
    const uint16_t* const d = s + b * 32 / w.group * N;
    for (int64_t n = 0; n < N; n++) {
      uint8_t* const o = out + (size_t)n * row + b * step;
      memcpy(o, d + n, 2);
      if (w.bits == 4) {  // Q4_0: inputs j and 16 + j in one byte, codes less 8
        const uint64_t lo = q[(b * words) * N + n] | (uint64_t)q[(b * words + 1) * N + n] << 32, hi = q[(b * words + 2) * N + n] | (uint64_t)q[(b * words + 3) * N + n] << 32;
        for (int j = 0; j < 16; j++) o[2 + j] = (uint8_t)((lo >> (4 * j) & 15) | (hi >> (4 * j) & 15) << 4);
      } else {  // Q8_0: signed bytes
        for (int i = 0; i < words; i++) {
          const uint32_t v = q[(b * words + i) * N + n] ^ 0x80808080u;
          memcpy(o + 2 + 4 * i, &v, 4);
        }
      }
    }
  }
}
Whole whole_of(const SafeTensors& st, const std::string& p, int64_t group) {
  Whole w{st.info(p + ".qweight"), st.info(p + ".scales"), 0, 0};
  if (w.q.dt != DT::I32 || w.s.dt != DT::F16 || w.q.shape.size() != 2 || w.s.shape.size() != 2 || w.q.shape[1] != w.s.shape[1]) FAIL("%s: no GPTQ weights that are known", p.c_str());
  w.bits = (int)(w.q.shape[0] * 32 / (w.s.shape[0] * group));
  w.group = (int)group;
  if ((w.bits != 4 && w.bits != 8) || group % 32 || w.q.shape[0] * 32 != w.s.shape[0] * group * w.bits) FAIL("%s: %lld words for %lld scales", p.c_str(), (long long)w.q.shape[0], (long long)w.s.shape[0]);
  auto all = [&](const char* what, const std::function<bool(size_t, uint32_t)>& ok) {
    if (!st.has(p + what)) return;
    const TInfo& t = st.info(p + what);
    std::vector<uint8_t> b(t.nbytes);
    st.read_at(t, 0, b.size(), b.data());
    for (size_t i = 0; i < b.size() / 4; i++)
      if (!ok(i, ((const uint32_t*)b.data())[i])) FAIL("%s%s: a kind of GPTQ this engine does not read (it knows zero points in the middle and groups in their order)", p.c_str(), what);
  };
  all(".qzeros", [&](size_t, uint32_t v) { return v == (w.bits == 4 ? 0x88888888u : 0x80808080u); });
  all(".g_idx", [&](size_t i, uint32_t v) { return v == i / (size_t)group; });
  return w;
}
void gptq_forms(SafeTensors& st, const json& config) {
  const json q = config.value("quantization_config", json::object());
  const int64_t group = q.value("group_size", 128);
  if (!q.value("sym", true) || q.value("desc_act", false)) FAIL("%s: a kind of GPTQ this engine does not read (not symmetric, or columns in another order)", st.path().c_str());
  std::vector<std::string> dense, gone;
  std::map<std::string, std::vector<std::string>> stacks;  // "..mlp.experts.gate_proj" -> the experts in order
  for (auto& kv : st.all()) {
    if (ends(kv.first, ".qweight") || ends(kv.first, ".scales") || ends(kv.first, ".qzeros") || ends(kv.first, ".g_idx")) gone.push_back(kv.first);
    if (!ends(kv.first, ".qweight")) continue;
    const std::string p = kv.first.substr(0, kv.first.size() - 8);
    const size_t at = p.find(".mlp.experts.");
    if (at == std::string::npos) { dense.push_back(p); continue; }
    std::string part;
    const int e = numbered(p.substr(at), ".mlp.experts.", part);
    std::vector<std::string>& v = stacks[p.substr(0, at) + ".mlp.experts." + part];
    if (e >= (int)v.size()) v.resize(e + 1);
    if (e >= 0) v[e] = p;
  }
  auto blocks = [](const std::string& name, const Whole& w, int64_t E) {
    TInfo t;
    t.name = name;
    t.gg = w.bits == 4 ? gguf::Q4_0 : gguf::Q8_0;
    t.shape = {w.q.shape[1], w.q.shape[0] * 32 / w.bits};
    t.nbytes = (size_t)(E ? E : 1) * t.shape[0] * gguf::row_bytes(t.gg, t.shape[1]);
    if (E) t.shape.insert(t.shape.begin(), E);
    return t;
  };
  const SafeTensors* const file = &st;
  for (const std::string& p : dense) {
    const Whole w = whole_of(st, p, group);
    const TInfo t = blocks(p + ".weight", w, 0);
    st.make(t, [file, w, all = t.nbytes](size_t off, size_t n, uint8_t* dst) {
      if (!off && n == all) return whole_rows(*file, w, dst);
      std::vector<uint8_t> b(all);
      whole_rows(*file, w, b.data());
      memcpy(dst, b.data() + off, n);
    });
  }
  for (auto& [name, v] : stacks) {
    std::vector<Whole> ws;
    for (const std::string& p : v) ws.push_back(whole_of(st, p, group));
    const TInfo t = blocks(name, ws[0], (int64_t)ws.size());
    for (const Whole& w : ws)
      if (w.q.shape != ws[0].q.shape || w.bits != ws[0].bits) FAIL("%s: experts of several shapes", name.c_str());
    st.make(t, [file, ws, one = t.nbytes / ws.size()](size_t off, size_t n, uint8_t* dst) {
      std::vector<uint8_t> b;
      for (size_t e = off / one; e * one < off + n; e++) {
        const size_t a = std::max(off, e * one), z = std::min(off + n, (e + 1) * one);
        if (z - a == one) { whole_rows(*file, ws[e], dst + (a - off)); continue; }
        b.resize(one);
        whole_rows(*file, ws[e], b.data());
        memcpy(dst + (a - off), b.data() + (a - e * one), z - a);
      }
    });
  }
  for (const std::string& n : gone) st.drop(n);
    st.as_gguf();
  st.put_meta("korat.config", config.dump());
  st.put_meta("korat.as_published", "1");
}

// ---------------- ComfyUI's single file ----------------
void comfy_forms(SafeTensors& st) {
  const json config = json::parse(st.meta("drama3_config"));
  if (st.meta("drama3_format", "fp8") != "fp8") FAIL("%s: experts as %s: of this kind of file the fp8 one is read", st.path().c_str(), st.meta("drama3_format").c_str());
  std::vector<std::string> names;
  for (auto& kv : st.all()) names.push_back(kv.first);
  for (const std::string& n : names) {
    const std::vector<int64_t> s = st.info(n).shape;
    std::string r;
    auto halves = [&](const std::string& a, const std::string& b) { st.piece(a, n, 0, {s[0] / 2, s[1]}); st.piece(b, n, s[0] / 2, {s[0] / 2, s[1]}); };
    if (int l; (l = numbered(n, "model.layers.", r)) >= 0) {
      const std::string p = strf("%slayers.%d.", kLm, l);
      const bool gu = begins(r, "mlp.experts.gate_up_"), dn = begins(r, "mlp.experts.down_");
      if (gu || dn) {  // [experts][rows][inputs], or their scales [experts][rows / 128][inputs / 128]
        const std::string tail = ends(r, "_scale") ? ".weight_scale_inv" : ".weight";
        const int64_t rows = s.at(1) / (gu ? 2 : 1);
        for (int64_t e = 0; e < s[0]; e++)
          for (int k = 0; k < (gu ? 2 : 1); k++) st.piece(strf("%smlp.experts.%lld.%s_proj%s", p.c_str(), (long long)e, dn ? "down" : k ? "up" : "gate", tail.c_str()), n, e * s[1] + k * rows, {rows, s[2]});
      } else if (r == "mlp.shared_expert.gate_up_proj.weight") {
        halves(p + "mlp.shared_expert.gate_proj.weight", p + "mlp.shared_expert.up_proj.weight");
      } else {
        st.piece(p + r, n, 0, s);
      }
    } else if (begins(n, "model.")) {
      st.piece(kLm + n.substr(6), n, 0, s);
    } else if (n == "audio_head.weight") {
      st.piece("lm_head.weight", n, 0, s);
    } else if (n == "tower.codebook_embeddings.weight") {
      st.piece(kBooksOf, n, 0, s);
    } else if (int k; (k = numbered(n, "tower.heads.", r)) >= 0) {
      st.piece(strf("audio_decoder_mtp.heads.%d.weight", k), n, 0, s);
    } else {
      const bool sh = (k = numbered(n, "tower.shared_layers.", r)) >= 0;
      if (!sh && (k = numbered(n, "tower.residual_layers.", r)) < 0) FAIL("%s: %s", st.path().c_str(), n.c_str());
      const std::string p = (sh ? kSharedOf : kOwnOf) + std::to_string(k) + ".", t = p + "transformer_layer.";
      if (r == "feed_forward.w13.weight") halves(t + "feed_forward.w1.weight", t + "feed_forward.w3.weight");
      else if (r == "embedding.weight") st.piece(p + (sh ? "semantic_embedding.weight" : "codebook_embedding.weight"), n, 0, s);
      else st.piece((begins(r, "attention") || begins(r, "ff") || begins(r, "feed_forward") ? t : p) + r, n, 0, s);
    }
  }
  for (const std::string& n : names) st.drop(n);
  st.put_meta("korat.config", config.dump());
}
}  // namespace

// LoRAs by the places of their modules in fish-speech's FishOmniModel (backbone.model.layers.N.., audio_decoder.shared_layers.N..), or by the makers' names of the weights
void drama_loras(SafeTensors& st, const std::vector<LoraSpec>& loras) {
  auto named = [](const std::string& m) {
    static const std::pair<const char*, std::string> k[] = {{"backbone.model.", kLm}, {"backbone.", ""}, {"audio_decoder.shared_layers.", kSharedOf}, {"audio_decoder.residual_layers.", kOwnOf}, {"audio_decoder.codebook_heads.", "audio_decoder_mtp.heads."}};
    for (auto& [a, b] : k)
      if (begins(m, a)) return b + m.substr(strlen(a));
    return m;
  };
  const int n = add_speech_loras(st, loras, {"", kLm, "model."}, [&](const std::string& module) {
    std::vector<LoraAt> v;
    const std::string m = named(module);
    auto cut = [&](const std::string& p, const std::function<int(int)>& row) {  // the rows of p's as rows of the module's
      const int N = (int)st.info(p + ".weight").shape.at(0);
      auto r = std::make_shared<std::vector<int>>(N);
      for (int i = 0; i < N; i++) (*r)[i] = row(i);
      v.push_back({p, r});
    };
    if (st.has(m + ".weight") && !(ends(m, "self_attn.q_proj") && st.has(m.substr(0, m.size() - 6) + "gate_proj.weight"))) {
      v.push_back({m, nullptr});
    } else if (ends(m, "attention.wqkv") && st.has(m.substr(0, m.size() - 4) + "wq.weight")) {  // (files that hold query, gate, keys and values apart)
      int at = 0;
      for (const char* k : {"wq", "wg", "wk", "wv"}) {
        const std::string p = m.substr(0, m.size() - 4) + k;
        cut(p, [at](int i) { return at + i; });
        at += (int)st.info(p + ".weight").shape[0];
      }
    } else if (ends(m, "self_attn.q_proj") && st.has(m + ".weight")) {  // (speech.cpp's: a head's 256 rows of queries, then its gates)
      cut(m, [](int i) { return i / 256 * 512 + i % 256; });
      cut(m.substr(0, m.size() - 6) + "gate_proj", [](int i) { return i / 256 * 512 + 256 + i % 256; });
    }
    return v;
  });
  LOGI("%d linears changed by LoRAs", n);
}

bool drama_pair(const SafeTensors& st) { return st.meta("general.architecture") == "qwen35moe" && !st.meta("tokenizer.ggml.semantic_0").empty(); }

void drama_forms(SafeTensors& st, const std::string& with, const std::string& config_path) {
  if (st.is_gguf()) {
    if (drama_pair(st)) pair_forms(st, with);
    else if (st.meta("general.architecture") == "fish_drama3") short_forms(st);
    return;
  }
  if (!st.meta("drama3_config").empty()) return comfy_forms(st);
  if (config_path.empty()) return;
  for (auto& kv : st.all())
    if (ends(kv.first, ".qweight")) {
      std::ifstream f(config_path);
      const json c = json::parse(f, nullptr, false);
      if (c.is_object() && c.value("model_type", "") == "fish_omni") gptq_forms(st, c);
      return;
    }
}

}  // namespace korat::llm
