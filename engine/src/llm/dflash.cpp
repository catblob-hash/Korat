
//
//   context   c_p = rms(fc [f_1 | f_2 | ..]) of every token read, at its position p: f_i the model's residual behind layer at[i] (Qwen3.5 / 3.6 / 3.8), or for Qwen4 the input of the
//             next layer's attention, for Flash-Next the mean of the four streams there. fc is kept as a matrix a layer and multiplied where the model passes that layer: a pass
//             leaves one row of sums a token (Model::draft_tap), whatever the number of layers
//   keys      of each of the drafter's layers: k = rms(k_proj c_p) turned by p, v = v_proj c_p, no norm of the layer's in front. A window of 2048: a ring of pages a slot
//   block     [the token sampled last (not read yet) | mask x (B - 1)] at positions len .. len + B - 1, the rows of the model's table as they are (Muse: without the norm the model
//             has behind them; its logits come here without their factor and cap either, unless the drafter's own files name some). A layer: z = rms(x); filters = P z;
//             x += conv'(attention(conv(z))), the same around the MLP; the queries see the context and the block, its own rows both ways (or only what is before them: `causal`)
//   choice    the model's head behind the last norm: the 16 likeliest tokens a place; from the first place on the one with the largest logit + sum_r pred[token before][r] gate[r]
//             succ[candidate][r], gate = G (the place's row). On the host: 16 x 256 products a place, and the two tables of 64 M numbers each stay in RAM
//
// A guess's worth to SpecPlan is its share among the 16. Which guesses hold is the model's affair as ever (spec.cpp): the tokens are those without guesses.
// The pass is one run of stages of the decode kernel (builds llm_dstep_j*). Its K / V rows of a block are overwritten by the tokens that come there.
#include "llm/dflash.h"
#include "runtime/datapath/codec/pak/pak.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "arch/dflash.h"
#include "arch/llm_win.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "llm/gguf_model.h"
#include "llm/model.h"
#include "llm/moe.h"
#include "llm/rows.h"
#include "models/low_linear.h"
#include "runtime/datapath/shape.h"
#include "runtime/llm_ops.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn_win.h"
#include "runtime/seg.h"

namespace korat::llm {

namespace fs = std::filesystem;
using json = nlohmann::json;

// ---------------------------------------------------------------------------------------------- files

bool draft_config(const Source& s, const Config& c, DraftCfg& d, std::string* why) {
  auto no = [&](const std::string& t) {
    if (why) *why = t;
    return false;
  };
  std::string tap, type = "default";
  std::vector<bool> slides;
  if (const SafeTensors* g = s.gguf()) {
    if (g->meta("general.architecture") != "dflash") return no("no block drafter");
    auto text = [&](const char* k) { return g->meta(std::string("dflash.") + k); };
    auto num = [&](const char* k, double other) { const std::string v = text(k); return v.empty() ? other : v == "true" ? 1. : v == "false" ? 0. : std::stod(v); };
    auto list = [&](const char* k) {
      std::vector<int> v;
      std::stringstream t(text(k));
      for (std::string x; std::getline(t, x, ',');) v.push_back(x == "true" ? 1 : x == "false" ? 0 : std::stoi(x));
      return v;
    };
    d.hidden = (int)num("embedding_length", 0); d.layers = (int)num("block_count", 0); d.heads = (int)num("attention.head_count", 0);
    d.kv_heads = (int)num("attention.head_count_kv", d.heads); d.D = (int)num("attention.key_length", 0); d.ffn = (int)num("feed_forward_length", 0);
    d.block = (int)num("block_size", 0); d.taps = (int)num("conv_kernel_size", 0); d.group = (int)num("conv_group_size", 0);
    d.rank = (int)num("selector_rank", 0); d.topk = (int)num("selector_top_k", 0); d.window = (int)num("attention.sliding_window", 0);
    d.eps = (float)num("attention.layer_norm_rms_epsilon", 1e-6); d.theta = (float)num("rope.freq_base", 1e7);
    d.mult = (float)num("logit_scale", 1); d.cap = (float)num("final_logit_softcapping", 0); d.emb = (float)num("embedding_scale", 1);
    if (text("selector_softcap_after_correction") == "true") return no("a cap on the scores behind the choice's correction");
    const std::vector<int> ca = list("attention.causal");
    for (int x : ca)
      if (x != ca[0]) return no("layers that see both ways beside others that do not");
    d.causal = !ca.empty() && ca[0];
    for (int l : list("target_layers")) d.at.push_back(l - 1);  // (counted from the embeddings on)
    for (int x : list("attention.sliding_window_pattern")) slides.push_back(x != 0);
    const std::string m = g->meta("tokenizer.ggml.mask_token_id");
    d.mask = m.empty() ? -1 : std::stoi(m);
    tap = text("target_feature_tap");
    if (tap.empty()) tap = text("target_feature");
  } else {
    const std::string cp = s.config_path();
    if (cp.empty()) return no("no config.json");
    std::ifstream f(cp);
    const json j = json::parse(f, nullptr, false);
    if (!j.is_object() || !j.contains("dflash_config")) return no("no block drafter");
    const json q = j["dflash_config"];
    auto get = [&](const char* k, double other) {
      for (const json* o : {&q, &j})
        if (o->contains(k) && !(*o)[k].is_null()) return (*o)[k].is_boolean() ? (double)(*o)[k].get<bool>() : (*o)[k].get<double>();
      return other;
    };
    d.hidden = (int)get("hidden_size", 0); d.layers = (int)get("num_hidden_layers", 0); d.heads = (int)get("num_attention_heads", 0);
    d.kv_heads = (int)get("num_key_value_heads", d.heads); d.D = (int)get("head_dim", d.heads ? d.hidden / d.heads : 0); d.ffn = (int)get("intermediate_size", 0);
    d.block = (int)get("block_size", 16); d.taps = (int)get("conv_kernel_size", 0); d.group = (int)get("conv_group_size", 0);
    d.rank = (int)get("selector_rank", 0); d.topk = (int)get("selector_top_k", 0); d.window = (int)get("sliding_window", 0);
    d.eps = (float)get("rms_norm_eps", 1e-6); d.mult = (float)get("output_multiplier", 1); d.cap = (float)get("final_logit_softcapping", 0); d.emb = (float)get("input_embedding_scale", 1);
    d.mask = (int)get("mask_token_id", -1);
    d.causal = get("is_causal", 1) != 0;  // (windowed layers without a word are: the class's default)
    if (q.value("selector_softcap_mode", std::string("before_correction")) != "before_correction") return no("a cap on the scores behind the choice's correction");
    if (get("attention_bias", 0) != 0) return no("biases in its attention");
    json r = json::object();
    for (const char* k : {"rope_scaling", "rope_parameters"})
      if (j.contains(k) && j[k].is_object()) r = j[k];
    d.theta = (float)(r.contains("rope_theta") ? r["rope_theta"].get<double>() : get("rope_theta", 1e7));
    type = r.value("rope_type", std::string("default"));
    for (const json& t : j.value("layer_types", json::array())) slides.push_back(t == "sliding_attention");
    d.at = q.value("target_layer_ids", std::vector<int>());
    tap = q.value("feature_tap_mode", std::string());
  }
  d.vocab = c.vocab;
  if (!d.taps || !d.rank) return no("the first DFlash (no convolution, no choice among candidates): only DFlash 2 runs");
  if (type != "default") return no("RoPE of the kind " + type);
  if (!d.window || (int)slides.size() < d.layers || std::any_of(slides.begin(), slides.begin() + d.layers, [](bool b) { return !b; })) return no("layers without a window");
  if (d.hidden != c.hidden) return no(strf("made for a model %d wide, this one is %d", d.hidden, c.hidden));
  if (d.at.empty() || d.layers < 1 || d.block < 2 || d.mask < 0 || d.mask >= c.vocab) return no("an incomplete configuration");
  for (int l : d.at)
    if (l < 0 || l >= c.layers || std::find(c.ple_layers.begin(), c.ple_layers.end(), l + 1) != c.ple_layers.end()) return no(strf("it reads layer %d of a model of %d", l, c.layers));
  if ((d.D != 64 && d.D != 128) || d.kv_heads < 1 || d.heads % d.kv_heads || d.taps > kern::kDflashTaps || d.group % 8 || d.hidden % d.group || d.ffn % 16 || d.topk > 64)
    return no(strf("heads %d / %d of %d, filters of %d in groups of %d", d.heads, d.kv_heads, d.D, d.taps, d.group));
  // Which rows a Qwen4 drafter was made with is in few files. The published ones: those of Qwen4-35B-A3B read the mixed streams, those of Qwen3.8-Flash-Next (2560 wide) their mean
  // (as llama.cpp's converter and SGLang have it)
  const bool mean = tap == "hc_mean" || tap == "layer_input", mix = tap == "attn_mix" || tap == "attn_input" || tap == "hc_mixed";
  if (!tap.empty() && !mean && !mix) return no("it reads \"" + tap + "\" of the model");
  d.mixed = c.qwen4() && (tap.empty() ? c.hidden != 2560 : mix);
  if (mix && !c.qwen4()) return no("made for a model with hyper-connections");
  return true;
}

bool is_draft_file(const std::string& path) {
  std::error_code ec;
  try {
    if (fs::is_directory(path, ec) || (path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0)) {
      std::ifstream f((fs::is_directory(path, ec) ? fs::path(path) : fs::path(path).parent_path()) / "config.json");
      const json j = json::parse(f, nullptr, false);
      return j.is_object() && j.contains("dflash_config");
    }
    return SafeTensors(path).meta("general.architecture") == "dflash";
  } catch (const std::exception&) {
    return false;
  }
}

std::string draft_beside(const Source& m, const Config& c) {
  std::error_code ec;
  std::vector<std::string> all;
  auto low = [](std::string s) { for (char& x : s) x = (char)tolower(x); return s; };
  auto ends = [](const std::string& s, const std::string& e) { return s.size() >= e.size() && !s.compare(s.size() - e.size(), e.size(), e); };
  const std::string more = "-assistant";
  const fs::path at = m.dir().empty() ? fs::path(".") : fs::path(m.dir());
  for (const fs::path& d : {at, at / "MTP"})
    for (auto& e : fs::directory_iterator(d, ec)) {
      const fs::path p = pak::model_name(e.path().string());
      const std::string f = low(p.filename().string());
      const bool dir = e.is_directory(ec);
      if (p.empty() || (f.find("dflash") == std::string::npos && !(dir && ends(f, more)))) continue;
      if (dir ? fs::exists(p / "config.json", ec) : p.extension() == ".gguf") all.push_back(p.string());
    }
  std::sort(all.begin(), all.end());
  // next to the model's folder, as the makers name them (NAME, NAME-assistant): the one of the same name first, then those of the model in other formats. Another model's fits by its numbers too, so the name has to
  fs::path own = fs::absolute(at, ec).lexically_normal();
  if (own.filename().empty()) own = own.parent_path();  // (a path that ends in a slash)
  const std::string name = low(own.filename().string());
  std::string stem = name;
  for (const char* t : {"-int4", "-nvfp4", "-gguf", "-bf16"})
    if (ends(stem, t)) { stem.resize(stem.size() - strlen(t)); break; }
  std::vector<std::string> near;
  for (auto& e : fs::directory_iterator(own.parent_path(), ec)) {
    const std::string f = low(e.path().filename().string());
    if (name.empty() || !ends(f, more) || !fs::exists(e.path() / "config.json", ec)) continue;
    if (f == name + more) near.insert(near.begin(), e.path().string());
    else if (f == stem + more || f == stem + "-int4" + more || f == stem + "-nvfp4" + more) near.push_back(e.path().string());
  }
  if (near.size() > 1) std::sort(near.begin() + (low(fs::path(near[0]).filename().string()) == name + more), near.end(), [](const std::string& a, const std::string& b) { return a.size() != b.size() ? a.size() > b.size() : a < b; });  // (those in 4 bits before the one in 16)
  all.insert(all.end(), near.begin(), near.end());
  for (const std::string& f : all) {
    try {
      DraftCfg d;
      std::string why;
      if (is_draft_file(f) && draft_config(Source(f), c, d, &why)) return f;
      LOGI("%s: %s", f.c_str(), why.c_str());
    } catch (const std::exception& e) {
      LOGW("%s", e.what());
    }
  }
  return "";
}

void HostTable::open(const Source& src, const std::string& t) {
  s = &src;
  name = t;
  const TInfo& i = src.info(t);
  if (i.shape.size() != 2) FAIL("%s: %zu dimensions", t.c_str(), i.shape.size());
  n = i.shape[0];
  K = (int)i.shape[1];
  gg = i.gg;
  dt = i.dt;
  if (gg < 0 && dt != DT::BF16 && dt != DT::F16 && dt != DT::F32) FAIL("%s: a table of this type", t.c_str());
  at = (const uint8_t*)src.file(t).data(i);
}
void HostTable::row(int64_t r, float* o) const {
  if (r < 0 || r >= n) FAIL("%s: row %lld of %lld", name.c_str(), (long long)r, (long long)n);
  if (gg >= 0) return gguf::dequant_row(gg, at + (size_t)r * gguf::row_bytes(gg, K), o, K);
  for (int k = 0; k < K; k++)
    o[k] = dt == DT::BF16 ? bf2f(((const uint16_t*)at)[r * K + k]) : dt == DT::F16 ? (float)((const _Float16*)at)[r * K + k] : ((const float*)at)[r * K + k];
}

// ---------------------------------------------------------------------------------------------- load

// Whether the drafter that lies beside the model is to be used where nobody asked for it: does it bring more tokens a second than the next-token layer would, with what its memory takes
// away from the model? A round is a pass of the model and the guesses in front of it. A pass's time: the bytes it reads on the card, and those that come over the bus, since what the
// drafter takes makes layers stream (UnitStack's own plan says which) or experts miss. Tokens a round: the makers' measurements over five kinds of text, seven guesses each for Qwen3.8-27B
// (4.28 by the layer, 4.80 by the drafter), fifteen for Muse Glimmer (5.70). SpecPlan measures from there on: rounds that do not pay get fewer guesses, or none
// a matrix of the drafter's in blocks, as its file has it: a GGUF file's, or a folder's of 4 bits that Source has as such ones; null: neither
static const TInfo* blocks_of(const Source& s, const std::string& name) {
  const TInfo* const t = s.gguf() ? &s.info(name) : s.nf4(name);
  return t && t->shape.size() == 2 && t->gg != gguf::NF4 && block_bytes(*t) ? t : nullptr;
}
double draft_bytes(const Source& s, const DraftCfg& d, const LoadOpts& o) {
  double D = 0;
  for (const std::string& n : s.names())
    if (n == "fc.weight" || (n.compare(0, 7, "layers.") == 0 && s.info(n).shape.size() == 2)) {  // (a GGUF file's tensors have their own names as well)
      const TInfo* const b = blocks_of(s, n);  // (draft_load)
      D += b ? (double)block_bytes(*b) : (double)matrix_bytes(s, n, o.dense.conv(WT::BF16), false);
    }
  return D + (double)o.max_seqs * d.layers * 2 * d.kv_heads * d.D * 2 * (d.window + 2 * kern::KV_PAGE);
}
bool Model::draft_worth(const Draft& T) const {
  constexpr double kCard = 560e9, kBus = 50e9, kByLayer = 4.28;  // (bytes / s as this card reads weights in a step; pinned RAM to it)
  const double kByBlock = c_.muse() ? 5.70 : 4.80;
  const DraftCfg& d = T.c;
  const double head = (double)matrix_bytes(*src_, src_->has("lm_head.weight") && !c_.tie_embed ? "lm_head.weight" : "embed_tokens.weight", o_.head.conv(WT::BF16), true);
  const double D = draft_bytes(*T.src, d, o_);
  const std::vector<size_t> per = dense_bytes(false);
  double dense = 0, state = 0;
  for (size_t b : per) dense += (double)b;
  for (int l = 0; l < c_.layers; l++) state += c_.linear[l] ? (double)o_.max_seqs * (c_.conv_bytes() + c_.rec_bytes()) : 0;
  // (layers with a window: theirs and the pages of a pass, win_min_bytes)
  const double kv = o_.kv_ram ? 0 : (double)(o_.kv_tokens > 0 ? o_.kv_tokens : o_.max_ctx) * (c_.n_attn() - c_.n_windowed()) * 2 * full_page_bytes() / kern::KV_PAGE + (double)c_.n_windowed() * (c_.window + 640) * 4 * c_.kv_heads * c_.head_dim;
  const double room = (double)device_free_mem() - head - state - kv - (double)o_.vram_reserve;
  double pass0, pass1, layer = dense / std::max(1, c_.layers);
  if (c_.moe()) {  // the experts' cache is that much smaller; which are used: as if all were alike (they are not: the cache loses its least used ones, so this is the most it can cost)
    const double E = 3.0 * c_.hidden * c_.moe_ffn * kern::dt_bits(o_.experts.conv(WT::BF16).to) / 8, all = E * c_.experts * c_.layers;
    const double used = std::min(all, 8.0 * c_.topk * c_.layers * E);  // (a round's rows, no two of them alike)
    auto t = [&](double left) { const double hit = std::clamp(left / all, 0.0, 1.0); return dense / kCard + used * (hit / kCard + (1 - hit) / kBus); };
    pass0 = t(room - dense);
    pass1 = t(room - dense - D);
    layer += used / c_.layers / 8;
  } else {
    auto t = [&](double left) {
      datapath::UnitStack::Fit f;
      f.free = left > 0 ? (size_t)left : 0;
      f.exact = f.least = true;
      double s = 0;
      for (int u : datapath::UnitStack::plan(per, f)) s += (double)per[u];
      return std::max(dense / kCard, s / kBus) + s / kCard;  // (layers come while others run, at the cost of the memory's rate: worth.cpp stack_claim)
    };
    pass0 = t(room);
    pass1 = t(room - D);
  }
  const bool own = c_.mtp_layers > 0 || src_->has("mtp.fc.weight") || src_->has("mtp.fc_hidden.weight");
  const double near = head * std::min(1.0, 65536.0 / c_.vocab);  // (among the first 64 k tokens)
  const double r0 = own ? kByLayer / (pass0 + 7 * (layer + near) / kCard) : 1 / pass0, r1 = kByBlock / (pass1 + (D + near) / kCard);
  LOGI("a DFlash 2 drafter of %.2f GB: about %.0f tokens a second, %.0f without it%s: %s", D / 1e9, r1, r0, own ? " (by the next-token layer)" : "", r1 > r0 ? "taken" : "left out");
  return r1 > r0;
}

// before the layers are counted: finds the drafter, reads what it is
void Model::draft_open() {
  std::string f = o_.draft_file;
  if (c_.plain() || c_.gemma() || c_.wide.on || c_.ssm.on || c_.chonk.on) {
    if (!f.empty()) FAIL("%s: no block drafter for %s", f.c_str(), c_.model_type.c_str());
    return;
  }
  const bool said = o_.draft == 2;
  if (f.empty()) f = draft_beside(*src_, c_);
  if (f.empty()) {
    if (said) FAIL("no DFlash 2 drafter beside the model (--spec-file FILE)");
    return;
  }
  auto T = std::make_unique<Draft>();
  T->src = std::make_unique<Source>(f);
  std::string why;
  if (!draft_config(*T->src, c_, T->c, &why)) FAIL("%s: %s", f.c_str(), why.c_str());
  if (!said && !draft_worth(*T)) return;
  LOGI("drafter: %s", f.c_str());
  draft_ = std::move(T);
}

static bool draft_blocks(const Source& s, const std::vector<std::string>& parts, bool swiglu, Linear& L) {
  std::vector<LowPart> ps;
  int N = 0;
  for (const std::string& p : parts) {
    const TInfo* const t = blocks_of(s, p + ".weight");
    if (!t) return false;
    ps.push_back({&s.file(p + ".weight"), t, s.block_gain(p + ".weight")});
    N += (int)t->shape[0];
  }
  std::vector<int> row(N);
  if (swiglu) {
    const auto m = swiglu_map(N / 2);
    for (int i = 0; i < N; i++) row[(*m)[i]] = i;
  } else {
    for (int i = 0; i < N; i++) row[i] = i;
  }
  return load_blocks(ps, &row, swiglu, 0, 1, L);
}

void Model::draft_load() {
  Draft& T = *draft_;
  const DraftCfg& d = T.c;
  const Source& s = *T.src;
  const WConv dc = o_.dense.conv(WT::BF16);
  const int H = d.hidden, G = H / d.group;
  RowPlace place;
  place.use = sched::WeightUse::Llm;
  auto lin_ = [&](const std::vector<std::string>& parts, bool glu, int N, int K) {
    Linear L;
    RowPlace p = place;
    if (glu) p.kind = RowPlace::Swiglu;
    if (!draft_blocks(s, parts, glu, L)) {  // (a file's blocks stay, whatever type the model's weights are to have: nothing is won by numbers of 4 bits in 8)
      L = load_lin(s, parts, dc, p);
      pack(L, glu);
    }
    if (L.N != N || L.K != K) FAIL("%s: %d x %d, not %d x %d", parts[0].c_str(), L.N, L.K, N, K);
    return L;
  };
  auto vec = [&](const std::string& n, size_t want) {
    const std::vector<float> v = host_f32(s, n);
    if (v.size() != want) FAIL("%s: %zu values, not %zu", n.c_str(), v.size(), want);
    return upload(v, false);
  };
  {  // the columns of each layer it reads apart
    const TInfo& t = s.info("fc.weight");
    const int A = (int)d.at.size();
    if (t.shape.size() != 2 || t.shape[0] != H || t.shape[1] != (int64_t)A * H) FAIL("fc.weight does not fit %d layers of %d", A, H);
    WConv w = dc;
    w.file = false;
    std::vector<uint16_t> all;
    const TInfo* const b = blocks_of(s, "fc.weight");
    std::vector<uint8_t> made;  // (blocks no file has: a folder's codes and scales, put together when they are read)
    if (b && b->made >= 0) made.resize(b->nbytes), s.file("fc.weight").read(*b, made.data());
    for (int i = 0; i < A; i++) {
      Linear L;
      if (b) {
        TInfo one = *b;
        one.shape = {H, H};
        one.nbytes = gguf::row_bytes(b->gg, H) * H;
        const uint8_t* const at = made.empty() ? (const uint8_t*)s.file("fc.weight").data(*b) : made.data();
        if (H % gguf::info(b->gg).blck == 0 && load_blocks({{&s.file("fc.weight"), &one, s.block_gain("fc.weight"), at + gguf::row_bytes(b->gg, (int64_t)i * H), gguf::row_bytes(b->gg, (int64_t)A * H)}}, nullptr, false, 0, 1, L)) {
          T.fc.push_back(std::move(L));
          continue;
        }
      }
      if (all.empty()) {
        all.resize((size_t)H * A * H);
        if (s.gguf()) gguf_rows16(s, "fc.weight", 0, H, false, all.data());
        else if (t.dt == DT::BF16) s.file("fc.weight").read(s.file("fc.weight").info(s.full("fc.weight")), all.data());
        else {
          const std::vector<float> v = host_f32(s, "fc.weight");
          for (size_t k = 0; k < v.size(); k++) all[k] = f2bf(v[k]);
        }
      }
      std::vector<uint16_t> r((size_t)H * H);
      for (int n = 0; n < H; n++) memcpy(&r[(size_t)n * H], &all[((size_t)n * A + i) * H], (size_t)H * 2);
      Linear x = linear_of_rows(r.data(), false, H, H, w);
      // (as the others lie: the prefill's assembled products read fragments)
      const size_t rb = (size_t)H * kern::dt_bits(x.wt) / 8;
      const kern::Layout wl = kern::dt_bits(x.wt) == 16 && !sched::llm_w16_frag_rows(H) ? kern::Layout::Rows : sched::weight_layout(sched::WeightUse::Llm, x.wt, (int64_t)rb, act(o_.dense, x));
      if (wl != kern::Layout::Rows) {
        DBuf g((size_t)kern::lay_bytes(wl, H, (int64_t)rb), false);
        datapath::shape_device(g.get(), wl, x.wp(), H, rb, nullptr, st_main());
        sync();
        x.w = std::move(g), x.wl = wl;
      }
      T.fc.push_back(std::move(x));
    }
  }
  T.nc = vec("hidden_norm.weight", H);
  T.norm = vec("norm.weight", H);
  for (int i = 0; i < d.layers; i++) {
    const std::string p = strf("layers.%d.", i), a = p + "self_attn.", m = p + "mlp.";
    DraftLayer L;
    L.q = lin_({a + "q_proj"}, false, d.heads * d.D, H);
    L.kv = lin_({a + "k_proj", a + "v_proj"}, false, 2 * d.kv_heads * d.D, H);
    L.o = lin_({a + "o_proj"}, false, H, d.heads * d.D);
    L.gate_up = lin_({m + "gate_proj", m + "up_proj"}, true, 2 * d.ffn, H);
    L.down = lin_({m + "down_proj"}, false, H, d.ffn);
    L.ac = lin_({p + "attention_conv.kernel_projection"}, false, 2 * d.taps * G, H);
    L.mc = lin_({p + "mlp_conv.kernel_projection"}, false, 2 * d.taps * G, H);
    L.ab = vec(p + "attention_conv.base_kernel", (size_t)2 * d.taps * H);
    L.mb = vec(p + "mlp_conv.base_kernel", (size_t)2 * d.taps * H);
    L.ln1 = vec(p + "input_layernorm.weight", H);
    L.ln2 = vec(p + "post_attention_layernorm.weight", H);
    L.qn = vec(a + "q_norm.weight", d.D);
    L.kn = vec(a + "k_norm.weight", d.D);
    T.l.push_back(std::move(L));
  }
  T.gate = load_lin(s, {"candidate_selector.hidden_projection"}, WConv{WT::BF16}, place);
  T.pred.open(s, s.has("candidate_selector.predecessor_codebook") ? "candidate_selector.predecessor_codebook" : "candidate_selector.predecessor_codebook.weight");
  T.succ.open(s, s.has("candidate_selector.successor_codebook") ? "candidate_selector.successor_codebook" : "candidate_selector.successor_codebook.weight");
  if (T.gate.N != d.rank || T.gate.K != H || T.pred.K != d.rank || T.succ.K != d.rank || T.pred.n < c_.vocab || T.succ.n < c_.vocab) FAIL("the drafter's candidate selector does not fit");
  T.inv_freq.resize(d.D / 2);
  for (int i = 0; i < d.D / 2; i++) T.inv_freq[i] = 1.f / std::pow(d.theta, (float)(2 * i) / (float)d.D);
  size_t used = 0;
  for (const DraftLayer& L : T.l)
    for (const Linear* p : {&L.q, &L.kv, &L.o, &L.gate_up, &L.down, &L.ac, &L.mc}) used += p->w.size();
  for (const Linear& L : T.fc) used += L.w.size();
  LOGI("DFlash 2 drafter: %d layers behind layers %d .. %d of the model%s, blocks of %d, %.2f GB", d.layers, d.at.front(), d.at.back(), d.causal ? ", causal" : "", d.block, used / 1e9);
}

// its K / V, once the slots are known: what a block sees lies on consecutive pages, so a ring of that many holds it
void Model::draft_state() {
  Draft& T = *draft_;
  const int S = (int)slots_.size(), P = kern::KV_PAGE;
  T.ring = std::min(maxp_ + 1, (T.c.window + T.c.block + P - 1) / P + 1);
  const size_t b = (size_t)T.c.layers * S * T.ring * T.page_bytes();
  T.k = DBuf(b, false);
  T.v = DBuf(b, false);
  T.k.zero();
  T.v.zero();
  std::vector<int> pt((size_t)S * (maxp_ + 1));
  for (int s = 0; s < S; s++)
    for (int p = 0; p <= maxp_; p++) pt[(size_t)s * (maxp_ + 1) + p] = s * T.ring + p % T.ring;
  T.ptab = upload(pt, false);
  LOGI("... its keys and values: %.0f MB (%d sequences of %d tokens)", 2 * b / 1e6, S, T.c.window);
}

// ---------------------------------------------------------------------------------------------- a pass's rows

void Model::draft_mean(const float* x, int M, float* out) {
  Draft& T = *draft_;
  const int S = c_.hc, H = c_.hidden;
  const int cap = M <= kern::kSegMaxRows ? kern::kSegMaxRows : 256;
  // (the gated residual's own mixing step with gates that are open: 1/4 sum of factor x value x weight x sigmoid(u))
  if (T.mean_u.size() < (size_t)cap * S * H * 4) T.mean_u = upload(std::vector<float>((size_t)cap * S * H, 1e4f), false);
  if (T.mean_1.size() < (size_t)std::max(S * H, 256 * S) * 4) T.mean_1 = upload(std::vector<float>((size_t)std::max(S * H, 256 * S), 1.f), false);
  for (int m = 0; m < M; m += cap) {
    const int n = std::min(cap, M - m);
    const float* const xm = x + (int64_t)m * S * H;
    float* const o = out + (int64_t)m * H;
    if (!rt::seg_hc_mix(xm, T.mean_u.as<float>(), T.mean_1.as<float>(), T.mean_1.as<float>(), n, S, H, o))
      kern::hc_mix(xm, T.mean_u.as<float>(), T.mean_1.as<float>(), T.mean_1.as<float>(), n, S, H, o, st_main());
  }
}

// behind layer l - 1 of the model (Qwen4: once its layer l has mixed the streams): x the residual, mixed that layer's input
bool Model::draft_reads(int l) const { return std::find(draft_->c.at.begin(), draft_->c.at.end(), l - 1) != draft_->c.at.end(); }

void Model::draft_tap(int l, const float* x, const float* mixed, int M, DBuf& sum) {
  Draft& T = *draft_;
  const int H = c_.hidden;
  for (size_t i = 0; i < T.c.at.size(); i++) {
    if (T.c.at[i] + 1 != l) continue;
    const bool was = as_steps_;
    as_steps(false);
    const bool first = !sum;
    if (first) sum = DBuf((size_t)M * H * 4);
    DBuf mean;
    const float* f = x;
    if (c_.qwen4()) {
      f = mixed;
      if (!T.c.mixed) mean = DBuf((size_t)M * H * 4), draft_mean(x, M, mean.as<float>()), f = mean.as<float>();
    }
    QAct qa;
    quant_act(qa, f, H, M, H, kern::Pro::F32, nullptr, 0.f, T.fc[i], act(o_.dense, T.fc[i]));
    lin(T.fc[i], qa, M, sum.get(), H, first ? kern::OutMode::StoreF32 : kern::OutMode::AddF32);
    as_steps(was);
  }
}

// (their matrices may share the rows that are prepared for one of them)
static bool alike(const Linear& a, const Linear& b) { return !a.low && !b.low && a.wt == b.wt && a.group == b.group && a.wl == b.wl && a.K == b.K && a.xpad == b.xpad && a.packed() == b.packed(); }

void Model::draft_turns(Rows& R, const std::vector<int>& pos) {
  const int half = draft_->c.D / 2;
  float* cs = R.room<float>(R.cs, pos.size() * half * 2);
  for (size_t m = 0; m < pos.size(); m++)
    for (int i = 0; i < half; i++) {
      const float ang = (float)pos[m] * draft_->inv_freq[i];
      cs[(m * half + i) * 2] = (float)std::cos((double)ang);
      cs[(m * half + i) * 2 + 1] = (float)std::sin((double)ang);
    }
  R.put(R.d_pos, pos);
}

// rows [q | k | v] of layer l: q (heads: how many; one that nobody reads where there are none to be had) to `q`, k and v to their places
void Model::draft_cache(int l, const bf16_t* rows, int ld, int heads, int M, bf16_t* q, const Rows& R) {
  Draft& T = *draft_;
  const DraftLayer& L = T.l[l];
  kern::QkvW c;
  c.x = rows; c.ld = ld; c.M = M; c.heads = heads; c.kv_heads = T.c.kv_heads; c.D = T.c.D; c.rot = T.c.D;
  c.qw = L.qn.as<float>(); c.kw = L.kn.as<float>(); c.eps = T.c.eps; c.cs = R.cs.as<float>();
  c.slot = R.d_slot.as<int>(); c.pos = R.d_pos.as<int>();
  c.q_out = q; c.ldq = heads * T.c.D; c.kv = draft_kv(l);
  if (!rt::seg_qkv_cache_w(c)) kern::qkv_cache_w(c, st_main());
}
kern::KvPages Model::draft_kv(int l) const {
  const Draft& T = *draft_;
  const size_t lb = (size_t)l * slots_.size() * T.ring * T.page_bytes();
  kern::KvPages k;
  k.k = (bf16_t*)((uint8_t*)T.k.get() + lb);
  k.v = (bf16_t*)((uint8_t*)T.v.get() + lb);
  k.ptab = T.ptab.as<int>();
  k.maxp = maxp_ + 1;
  k.kv_heads = T.c.kv_heads;
  return k;
}

// keys and values of n >= 2 tokens (R: their slots, positions, turns) from the sums their pass left
void Model::draft_context(const float* sum, int n, const Rows& R) {
  Draft& T = *draft_;
  const int H = c_.hidden, D = T.c.D, nk = 2 * T.c.kv_heads * D, ld = D + nk;
  QAct qa;
  std::vector<DBuf> rows;
  for (int l = 0; l < T.c.layers; l++) {
    const Linear& W = T.l[l].kv;
    if (!l || !alike(W, T.l[l - 1].kv)) quant_act(qa, sum, H, n, H, kern::Pro::RMSNormW, T.nc.as<float>(), T.c.eps, W, act(o_.dense, W));
    rows.emplace_back((size_t)n * ld * 2);
    lin(W, qa, n, rows.back().as<bf16_t>() + D, ld, kern::OutMode::StoreBF16);
  }
  DBuf q((size_t)n * D * 2);
  for (int l = 0; l < T.c.layers; l++) draft_cache(l, rows[l].as<bf16_t>(), ld, 1, n, q.as<bf16_t>(), R);
}

// the rows of `slots` that wait, into their keys and values
void Model::draft_flush(const std::vector<int>& slots) {
  struct At { const Wait* w; int slot, pos; };
  std::vector<At> all;
  for (int s : slots) {
    const Slot& sl = slots_[s];
    for (size_t i = 0; i < sl.dwait.size(); i++) all.push_back({&sl.dwait[i], s, sl.len - (int)sl.dwait.size() + (int)i});
  }
  const size_t rb = (size_t)c_.hidden * 4;
  for (size_t a = 0; a < all.size(); a += kern::kSegMaxRows) {
    std::vector<At> v(all.begin() + a, all.begin() + std::min(all.size(), a + kern::kSegMaxRows));
    if (v.size() == 1) v.push_back(v[0]);  // (the stages here are those of two rows and more)
    Rows R;
    std::vector<int> pos;
    bool row = true;  // they lie one behind the other already
    for (size_t i = 0; i < v.size(); i++) R.slot.push_back(v[i].slot), pos.push_back(v[i].pos), row &= v[i].w->x == v[0].w->x && v[i].w->row == v[0].w->row + (int)i;
    R.put(R.d_slot, R.slot);
    draft_turns(R, pos);
    R.send();
    DBuf g;
    const float* sum = v[0].w->x->as<float>() + (int64_t)v[0].w->row * c_.hidden;
    if (!row) {
      g = DBuf(v.size() * rb);
      for (size_t i = 0; i < v.size(); i++) HIP_CHECK(hipMemcpyAsync(g.as<uint8_t>() + i * rb, v[i].w->x->as<uint8_t>() + v[i].w->row * rb, rb, hipMemcpyDeviceToDevice, st_main()));
      sum = g.as<float>();
    }
    std::optional<rt::SegScope> seg;
    if (!rt::seg_scope_open()) seg.emplace(true, false);
    draft_context(sum, (int)v.size(), R);
  }
  for (int s : slots) slots_[s].dwait.clear();
}

// in front of a pass: what waits must not grow without end where nobody guesses
void Model::draft_begin(const std::vector<Item>& items) {
  std::vector<int> now;
  for (const Item& it : items)
    if (it.slot >= 0 && it.slot < (int)slots_.size() && !slots_[it.slot].dwait.empty() && ((it.tokens.size() > 1 && !it.run) || slots_[it.slot].dwait.size() + it.tokens.size() > (size_t)kern::kSegMaxRows))
      now.push_back(it.slot);
  if (now.empty()) return;
  as_steps(false);
  draft_flush(now);
}

// behind a pass (the slots' lengths are the new ones): a prompt's rows at once, the last ones a block can see; the others wait for the next guess
void Model::draft_after(const std::vector<Item>& items, const std::vector<int>& item_r0, DBuf sum) {
  auto keep = std::make_shared<DBuf>(std::move(sum));
  for (size_t i = 0; i < items.size(); i++) {
    const Item& it = items[i];
    Slot& sl = slots_[it.slot];
    const int n = (int)it.tokens.size(), r0 = item_r0[i];
    if (n == 1 || it.run) {
      for (int k = 0; k < n; k++) sl.dwait.push_back({keep, r0 + k, kNoToken});
      continue;
    }
    const int m = std::min(n, draft_->c.window), first = n - m;
    Rows R;
    std::vector<int> pos(m);
    for (int k = 0; k < m; k++) pos[k] = sl.len - m + k;
    R.slot.assign(m, it.slot);
    R.put(R.d_slot, R.slot);
    draft_turns(R, pos);
    R.send();
    as_steps(false);
    std::optional<rt::SegScope> seg;
    if (m <= kern::kSegMaxRows) seg.emplace(true, false);
    draft_context(keep->as<float>() + (int64_t)(r0 + first) * c_.hidden, m, R);
  }
}

// ---------------------------------------------------------------------------------------------- a block

void Model::embed_row(int t, float* o) const {
  std::vector<bf16_t> e(gg_ ? 0 : c_.hidden);
  if (t < 0 || t >= c_.vocab) FAIL("token %d out of range", t);
  if (gg_) return gg_->embed(t, o);
  token_row(t, e.data());
  for (int k = 0; k < c_.hidden; k++) o[k] = bf2f(e[k]);
}

static void rms_rows(const float* x, int M, int K, const float* w, float eps, bf16_t* y) {
  kern::QuantArgs q;
  q.x = x; q.ldx = K; q.M = M; q.K = K; q.pro = kern::Pro::RMSNormW; q.vec = w; q.eps = eps; q.group = 0;
  q.xr = y; q.ldxr = K;
  if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
}

// the block's rows x [M][hidden] through the layers. R: slots, positions, turns, how far each row sees (d_len)
void Model::draft_layers(float* x, int M, int B, int far, const Rows& R) {
  Draft& T = *draft_;
  const DraftCfg& d = T.c;
  const int H = d.hidden, D = d.D, nq = d.heads * D, ld = nq + 2 * d.kv_heads * D, F = d.taps * (H / d.group);
  auto conv = [&](const bf16_t* in, const DBuf& dyn, const DBuf& base, int side, void* out, bool add) {
    kern::DflashConvA a;
    a.x = in; a.dyn = dyn.as<float>() + (int64_t)side * F; a.ldd = 2 * F; a.base = base.as<float>() + (int64_t)side * d.taps * H;
    a.M = M; a.H = H; a.T = d.taps; a.G = d.group; a.B = B; a.add = add; a.y = out;
    if (!rt::seg_dflash_conv(a)) kern::hip::dflash_conv(a, st_main());
  };
  auto mul = [&](const Linear& W, const bf16_t* in, void* out, int64_t ldo, kern::OutMode mode) {
    QAct qa;
    quant_act(qa, in, W.K, M, W.K, kern::Pro::BF16, nullptr, 0.f, W, act(o_.dense, W));
    lin(W, qa, M, out, ldo, mode);
  };
  for (int l = 0; l < d.layers; l++) {
    const DraftLayer& L = T.l[l];
    {
      DBuf z((size_t)M * H * 2), f((size_t)M * 2 * F * 4), y((size_t)M * H * 2), rows((size_t)M * ld * 2), q((size_t)M * nq * 2), o((size_t)M * nq * 2), a((size_t)M * H * 2);
      rms_rows(x, M, H, L.ln1.as<float>(), d.eps, z.as<bf16_t>());
      mul(L.ac, z.as<bf16_t>(), f.get(), 2 * F, kern::OutMode::StoreF32);
      conv(z.as<bf16_t>(), f, L.ab, 0, y.get(), false);
      {
        QAct qa;
        quant_act(qa, y.get(), H, M, H, kern::Pro::BF16, nullptr, 0.f, L.q, act(o_.dense, L.q));
        lin(L.q, qa, M, rows.get(), ld, kern::OutMode::StoreBF16);
        if (alike(L.q, L.kv)) lin(L.kv, qa, M, rows.as<bf16_t>() + nq, ld, kern::OutMode::StoreBF16);
        else mul(L.kv, y.as<bf16_t>(), rows.as<bf16_t>() + nq, ld, kern::OutMode::StoreBF16);
      }
      draft_cache(l, rows.as<bf16_t>(), ld, d.heads, M, q.as<bf16_t>(), R);
      kern::AttnDecW w;
      w.q = q.as<bf16_t>(); w.ldq = nq; w.kv = draft_kv(l);
      w.slot = R.d_slot.as<int>(); w.len = R.d_len.as<int>();
      w.items = M; w.heads = d.heads; w.D = D; w.max_len = far; w.scale = 1.f / std::sqrt((float)D);
      w.out = o.as<bf16_t>(); w.ldo = nq;
      w.window = d.window + (d.causal ? 0 : B - 1);  // (the pages a row may touch)
      sched::attn_dec_w_plan(w);
      w.window = d.window;
      w.back = !d.causal;
      DBuf scr(kern::attn_dec_d_scratch(w.items, w.heads, D, w.ns));
      w.scratch = scr.as<float>();
      if (!rt::seg_attn_decode_w(w)) kern::attn_decode_w(w, st_main());
      mul(L.o, o.as<bf16_t>(), a.get(), H, kern::OutMode::StoreBF16);
      conv(a.as<bf16_t>(), f, L.ab, 1, x, true);
    }
    DBuf z((size_t)M * H * 2), f((size_t)M * 2 * F * 4), y((size_t)M * H * 2), a((size_t)M * H * 2);
    const GluRows h(L.gate_up, M, (size_t)M * d.ffn * 2);
    rms_rows(x, M, H, L.ln2.as<float>(), d.eps, z.as<bf16_t>());
    mul(L.mc, z.as<bf16_t>(), f.get(), 2 * F, kern::OutMode::StoreF32);
    conv(z.as<bf16_t>(), f, L.mb, 0, y.get(), false);
    QAct qg;
    quant_act(qg, y.get(), H, M, H, kern::Pro::BF16, nullptr, 0.f, L.gate_up, act(o_.dense, L.gate_up));
    lin_swiglu(L.gate_up, qg, M, h.as<bf16_t>(), d.ffn);
    mul(L.down, h.as<bf16_t>(), a.get(), H, kern::OutMode::StoreBF16);
    conv(a.as<bf16_t>(), f, L.mb, 1, x, true);
  }
}

std::vector<std::vector<int>> Model::draft_guess(const std::vector<Guess>& g, int k, int reach, const More& more, std::vector<Lattice>* all) {
  Draft& T = *draft_;
  const DraftCfg& d = T.c;
  const int H = c_.hidden, C = d.topk, V = reach > 0 && reach < c_.vocab && can_first_rows(lm_head_) ? reach : c_.vocab;
  k = std::min(k, d.block - 1);
  const int B = d.causal ? k + 1 : d.block, n = k;  // (rows that do not see those behind them need none there; the others need them, but not their logits)
  std::vector<int> wait;
  for (const Guess& q : g) {
    if (slots_.at(q.slot).len + B > (int)(maxp_ + 1) * kern::KV_PAGE) return std::vector<std::vector<int>>(g.size());
    wait.push_back(q.slot);
  }
  as_steps(false);
  std::vector<Lattice> lat(g.size());
  if (T.mask_row.empty()) {
    T.mask_row.resize(H);
    embed_row(d.mask, T.mask_row.data());
    for (float& v : T.mask_row) v *= d.emb;
  }
  // Blocks of several sequences in one pass, up to 64 rows: its weights are read once. (More than 16 rows: the units of row tiles, in builds without the convolution: some launches more)
  static const int many = getenv("KORAT_DRAFT_ROWS") ? atoi(getenv("KORAT_DRAFT_ROWS")) : kern::kSegSkinnyMaxRows;  // (A/B)
  const int per = std::max(1, many / B);
  for (size_t s0 = 0; s0 < g.size(); s0 += per) {
    const int S = (int)std::min<size_t>(per, g.size() - s0), M = S * B, Q = S * n;
    // (the inputs of both parts go up before the first stage is queued)
    Rows R;
    std::vector<int> pos, len, lrows;
    float* e = R.room<float>(R.d_emb, (size_t)M * H);
    int far = 0;
    for (int s = 0; s < S; s++) {
      const int slot = g[s0 + s].slot, L = slots_[slot].len;
      far = std::max(far, L + B);
      for (int b = 0; b < B; b++) {
        float* const o = e + (size_t)(s * B + b) * H;
        if (b) memcpy(o, T.mask_row.data(), (size_t)H * 4);
        else {
          embed_row(g[s0 + s].token, o);
          for (int i = 0; i < H; i++) o[i] *= d.emb;
        }
        R.slot.push_back(slot);
        pos.push_back(L + b);
        len.push_back(d.causal ? L + b + 1 : (L + B) | (B - 1 - b) << 24);
        if (b && b <= n) lrows.push_back(s * B + b);
      }
    }
    R.put(R.d_slot, R.slot);
    R.put(R.d_len, len);
    R.put(R.d_lrows, lrows);
    draft_turns(R, pos);
    R.send();
    DBuf x((size_t)M * H * 4), xl((size_t)Q * H * 4), lg, tv((size_t)Q * C * 4), ti((size_t)Q * C * 4), gt((size_t)Q * d.rank * 4);
    HIP_CHECK(hipMemcpyAsync(x.get(), R.d_emb.as<float>(), (size_t)M * H * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      rt::SegScope seg(true, false);
      draft_flush(std::vector<int>(wait.begin() + s0, wait.begin() + s0 + S));
      draft_layers(x.as<float>(), M, B, far, R);
      if (!rt::seg_gather_rows(x.get(), M, xl.get(), R.d_lrows.as<int>(), Q, (int64_t)H * 4)) kern::gather_rows_d(x.get(), xl.get(), R.d_lrows.as<int>(), Q, (int64_t)H * 4, st_main());
      QAct qa;
      quant_act(qa, xl.get(), H, Q, H, kern::Pro::RMSNormW, T.norm.as<float>(), d.eps, lm_head_, act(o_.head, lm_head_), true);
      const int64_t ldl = V < c_.vocab ? V : lm_head_.N;
      lg = DBuf((size_t)Q * ldl * 4);
      if (V == c_.vocab) lin(lm_head_, qa, Q, lg.get(), ldl, kern::OutMode::StoreF32);
      else
        for (int m0 = 0, some = lm_head_.low ? Q : 8; m0 < Q; m0 += some) {
          QAct v;
          if (some < Q) act_rows(v, qa, m0, std::min(some, Q - m0));
          const QAct& r = some < Q ? v : qa;
          if (!first_rows(lm_head_, r, r.M, V, lg.as<float>() + (int64_t)m0 * ldl, ldl)) FAIL("internal: the first %d tokens of the head", V);
        }
      best_rows(lg.as<float>(), ldl, Q, V, C, tv.as<float>(), ti.as<int>(), Q);
      lin_bf16(T.gate, qa.xbp, qa.ldb, Q, gt.get(), d.rank, kern::OutMode::StoreF32);
    }
    const std::vector<float> hv = download<float>(tv.get(), (size_t)Q * C), hg = download<float>(gt.get(), (size_t)Q * d.rank);
    const std::vector<int> hi = download<int>(ti.get(), (size_t)Q * C);
    for (int s = 0; s < S; s++) {
      Lattice& L = lat[s0 + s];
      const size_t a = (size_t)s * n;
      L.val.assign(hv.begin() + a * C, hv.begin() + (a + n) * C);
      L.idx.assign(hi.begin() + a * C, hi.begin() + (a + n) * C);
      L.gate.assign(hg.begin() + a * d.rank, hg.begin() + (a + n) * d.rank);
      for (float& v : L.val) {
        v *= d.mult;
        if (d.cap > 0.f) v = d.cap * std::tanh(v / d.cap);
      }
    }
  }
  T.passes++;
  std::vector<std::vector<int>> out(g.size());
  std::vector<int> before;
  for (const Guess& q : g) before.push_back(q.token);
  std::vector<float> p(d.rank), u(d.rank), sure(g.size()), sc(C);
  for (int j = 0; j < k; j++) {
    for (size_t i = 0; i < g.size(); i++) {
      Lattice& L = lat[i];
      T.pred.row(before[i], p.data());
      for (int r = 0; r < d.rank; r++) p[r] *= L.gate[(size_t)j * d.rank + r];
      int best = 0;
      for (int c = 0; c < C; c++) {
        T.succ.row(L.idx[(size_t)j * C + c], u.data());
        float t = 0.f;
        for (int r = 0; r < d.rank; r++) t += p[r] * u[r];
        sc[c] = L.val[(size_t)j * C + c] + t;
        if (sc[c] > sc[best] || (sc[c] == sc[best] && L.idx[(size_t)j * C + c] < L.idx[(size_t)j * C + best])) best = c;  // (of equal ones the lower token)
      }
      L.score.insert(L.score.end(), sc.begin(), sc.end());
      double s = 0;
      for (float x : sc) s += std::exp((double)x - sc[best]);
      sure[i] = (float)(1 / s);
      out[i].push_back(before[i] = L.idx[(size_t)j * C + best]);
    }
    if (more && j + 1 < k && !more(sure)) break;
  }
  if (all) *all = std::move(lat);
  return out;
}

}  // namespace korat::llm
