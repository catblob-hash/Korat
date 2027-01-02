#include "llm/lora.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <regex>
#include "core/common.h"
#include "core/gguf.h"
#include "llm/expert_lora.h"
#include "llm/gguf_model.h"
#include "llm/weights.h"
#include "arch/gemma.h"
#include "models/low_linear.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::llm {

// where a tensor's name begins that is of the picture encoder (Qwen's; Muse Glimmer's, with the linears behind it); npos: it is not
static size_t eye_at(const std::string& n) {
  for (const char* k : {"visual.", "vision_tower.", "vision_adapter.", "vision_projection."})
    if (const size_t at = n.find(k); at != std::string::npos) return at;
  return std::string::npos;
}

using json = nlohmann::json;

LoraFile parse_lora(const std::string& s) {
  LoraFile f;
  const size_t eq = s.find('=');
  f.path = eq == std::string::npos ? s : s.substr(eq + 1);
  if (eq != std::string::npos) {
    f.name = s.substr(0, eq);
    if (f.name.empty()) FAIL("--lora %s: NAME=PATH[@strength], or PATH[@strength]", s.c_str());
    f.scale = 0.f;
  }
  const size_t at = f.path.rfind('@');
  if (at != std::string::npos && at + 1 < f.path.size()) {
    char* e = nullptr;
    const float x = strtof(f.path.c_str() + at + 1, &e);
    if (!*e) f.scale = x, f.path.resize(at);
  }
  return f;
}

static bool ends(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() > n && !s.compare(s.size() - n, n, e); }

// A module of an adapter by the name the model's tensors have here ("layers.3.self_attn.q_proj"); what it is of goes
static std::string module_of(std::string n) {
  for (const char* p : {"base_model.model.", "model.language_model.", "language_model.model.", "language_model.", "model."})
    if (!n.compare(0, strlen(p), p)) n = n.substr(strlen(p));
  return n;
}

// of a tensor's name `n` what stands in front of `end` (PEFT writes the adapter's name between: lora_A.default.weight)
static bool before(const std::string& n, const char* key, const char* end, std::string* mod) {
  for (const char* k : {"", ".default"})
    if (const std::string e = std::string(".") + key + k + end; ends(n, e.c_str())) return *mod = n.substr(0, n.size() - e.size()), true;
  return false;
}

// A part of a linear that is one matrix here: DeltaNet's q, k and v apart (Tinker's files) -> the matrix, the part's first row
static std::string whole_of(const std::string& mod, int64_t rows, const Source& s, int64_t* r0) {
  *r0 = 0;
  if (s.has(mod + ".weight")) return mod;
  for (const char* k : {"in_proj_q", "in_proj_k", "in_proj_v"})
    if (const std::string e = std::string("linear_attn.") + k; ends(mod, e.c_str())) {
      const std::string w = mod.substr(0, mod.size() - 9) + "in_proj_qkv";
      if (!s.has(w + ".weight")) return "";
      *r0 = k[8] == 'q' ? 0 : k[8] == 'k' ? rows : s.shape(w + ".weight").at(0) - rows;
      return w;
    }
  return "";
}

// "layers.3.mlp.experts" (its parts nested or by number behind it) -> the layer; -1: no routed experts
static int expert_layer(const std::string& mod, const Config& c, std::string* rest) {
  const size_t at = mod.find(".mlp.experts");
  if (at == std::string::npos || (at + 12 < mod.size() && mod[at + 12] != '.')) return -1;
  *rest = at + 13 < mod.size() ? mod.substr(at + 13) : "";
  if (!mod.compare(0, 13, "mtp.layers.0.")) return c.mtp ? c.layers - 1 : -2;  // (behind the model's: Model::mtp_names)
  return mod.compare(0, 7, "layers.") ? -1 : atoi(mod.c_str() + 7);
}

Adapters::Adapters(const std::vector<LoraFile>& files, Source& s, const Config& c) : src_(s) {
  for (const LoraFile& l : files) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p = fs::u8path(l.path), dir = fs::is_directory(p, ec) ? p : p.parent_path();
    if (fs::is_directory(p, ec)) {
      p = dir / "adapter_model.safetensors";
      if (!fs::exists(p, ec) && fs::exists(dir / "lora_adapter.safetensors", ec)) p = dir / "lora_adapter.safetensors";  // (NeMo AutoModel's scripts)
      if (!fs::exists(p, ec))
        for (auto& e : fs::directory_iterator(dir, ec))
          if (e.path().extension() == ".gguf") p = e.path();
    }
    if (!fs::exists(p, ec)) FAIL("%s: no adapter_model.safetensors and no GGUF adapter", l.path.c_str());
    File f;
    f.path = l.path;
    f.st = std::make_shared<SafeTensors>(p.string());
    const bool gg = f.st->is_gguf();
    json cf = json::object();
    double alpha = 0, r0 = 0;
    if (gg) {
      if (f.st->meta("general.type") != "adapter" || f.st->meta("adapter.type") != "lora") FAIL("%s: a GGUF file, but no LoRA adapter", l.path.c_str());
      alpha = atof(f.st->meta("adapter.lora.alpha", "0").c_str());
    } else {
      cf = json::parse(std::ifstream(dir / "adapter_config.json"), nullptr, false);
      if (!cf.is_object())
        if (const json q = json::parse(std::ifstream(dir / "lora_config.json"), nullptr, false); q.is_object() && q.contains("r") && q.contains("alpha"))
          cf = {{"peft_type", "LORA"}, {"r", q["r"]}, {"lora_alpha", q["alpha"]}};
      if (!cf.is_object())  // (or in the file's own words)
        if (const json q = json::parse(f.st->meta("meta", "-"), nullptr, false); q.is_object() && q.contains("rank") && q.contains("alpha"))
          cf = {{"peft_type", "LORA"}, {"r", q["rank"]}, {"lora_alpha", q["alpha"]}};
      if (!cf.is_object() || cf.value("peft_type", "") != "LORA") FAIL("%s: no adapter_config.json of a LoRA beside the weights", l.path.c_str());
      auto on = [&](const char* k) { return cf.contains(k) && cf[k].is_boolean() && cf[k].get<bool>(); };
      if (on("fan_in_fan_out")) FAIL("%s: fan_in_fan_out: not this model's layout", l.path.c_str());
      alpha = cf.value("lora_alpha", 0.0), r0 = cf.value("r", 0.0);
    }
    // (patterns: a rank or an alpha of their own for modules whose name ends so)
    auto of = [&](const char* k, const std::string& m, double def) {
      if (!cf.contains(k) || !cf[k].is_object()) return def;
      for (auto& [pat, v] : cf[k].items())
        if (std::regex_match(m, std::regex("(.*\\.)?(" + pat + ")"))) return v.get<double>();
      return def;
    };
    const auto& all = f.st->all();
    // a GGUF adapter's tensors, by the names the model's own have (core/gguf.h hf_names): blk.3.attn_q.weight.lora_a
    std::map<std::string, std::string> hf;
    if (gg) {
      std::vector<gguf::Tensor> plain;
      for (auto& [n, t] : all)
        if (ends(n, ".lora_a")) plain.emplace_back().name = n.substr(0, n.size() - 7);
      hf = gguf::hf_names(f.st->metadata(), plain);
      if (!s.gguf()) gguf_lora_turns(s, c, f.st->meta("general.architecture"));
    }
    bool nemo = false;
    if (c.chonk.on && !gg) {
      std::vector<std::string> mods;
      for (auto& [n, t] : all)
        if (const size_t at = n.rfind(".lora_A"); at != std::string::npos) mods.push_back(module_of(n.substr(0, at)));
      nemo = chonk_lora_nemo(c, mods);
    }
    const bool merged = l.name.empty(), dora = cf.contains("use_dora") && cf["use_dora"].is_boolean() && cf["use_dora"].get<bool>();
    const bool rs = cf.contains("use_rslora") && cf["use_rslora"].is_boolean() && cf["use_rslora"].get<bool>();
    // what changes more than a linear's sums has no strength a request could choose
    auto only_merged = [&](const std::string& n, const char* what) {
      if (s.gguf()) FAIL("%s: %s: %s: a GGUF file cannot take it, the model's published folder can (merged while it loads)", l.path.c_str(), n.c_str(), what);
      if (!merged) FAIL("%s: %s: %s, which is only merged while the model loads: --lora PATH[@strength]", l.path.c_str(), n.c_str(), what);
    };
    auto another = [&](const std::string& n, const TInfo& x, const TInfo& y, const std::vector<int64_t>& w) {
      FAIL("%s: %s is of a model of another size (%lld x %lld, %lld x %lld onto %lld x %lld)", l.path.c_str(), n.c_str(), (long long)y.shape[0], (long long)y.shape[1], (long long)x.shape[0], (long long)x.shape[1],
           (long long)w[w.size() - 2], (long long)w[w.size() - 1]);
    };
    size_t seen = 0, experts = 0, whole = 0, eyes = 0, left = 0;
    for (auto& [n, t] : all) {
      std::string mod, b;
      if (gg && ends(n, ".lora_a")) {
        const std::string w = n.substr(0, n.size() - 7);
        b = w + ".lora_b";
        for (auto& [from, to] : hf)
          if (from == w || to == w) mod = module_of(from == w ? to : from);
        if (ends(mod, ".weight")) mod.resize(mod.size() - 7);
      } else if (before(n, "lora_A", ".weight", &mod)) {
        b = n;
        b[mod.size() + 6] = 'B';
        mod = module_of(mod);
      } else if (before(n, "lora_embedding_A", "", &mod)) {
        b = n;
        b[mod.size() + 16] = 'B';
        only_merged(n, "a change of the embeddings");
        const TInfo& e = s.info("embed_tokens.weight");
        if (module_of(mod) != "embed_tokens" || !all.count(b) || c.tie_embed) FAIL("%s: %s: nothing this model has", l.path.c_str(), n.c_str());
        const TInfo& u = all.at(b);
        if (t.shape.size() != 2 || u.shape.size() != 2 || t.shape[1] != e.shape[0] || u.shape[0] != e.shape[1] || t.shape[0] != u.shape[1]) another(n, t, u, {e.shape[1], e.shape[0]});
        const double r = of("rank_pattern", "embed_tokens", r0), a = of("alpha_pattern", "embed_tokens", alpha);
        s.embed_changes.push_back({f.st, n, b, (float)(a / (rs ? std::sqrt(r) : r)) * l.scale});
        seen += 2;
        continue;
      } else if (ends(n, ".lora_A")) {  // (a module's name, or its weight's)
        mod = module_of(n.substr(0, n.size() - 7));
        if (ends(mod, ".weight")) mod.resize(mod.size() - 7);
        b = n;
        b.back() = 'B';
      } else {
        continue;
      }
      if (mod.empty() || !all.count(b)) FAIL("%s: %s: nothing this model has", l.path.c_str(), n.c_str());
      const auto &x = t.shape, &y = all.at(b).shape;
      if (x.size() != 2 || y.size() != 2 || x[0] != y[1]) FAIL("%s: %s and %s do not belong together", l.path.c_str(), n.c_str(), b.c_str());
      auto scale_of = [&](const std::string& m, int64_t rank) {
        const double r = gg ? (double)rank : of("rank_pattern", m, r0), a = gg ? alpha : of("alpha_pattern", m, alpha);
        if (!gg && (int64_t)r != rank) LOGW("%s: %s has rank %lld, its configuration says %g: the scale is by the configuration", l.path.c_str(), n.c_str(), (long long)rank, r);
        // (a GGUF adapter without an alpha: 1)
        return gg && alpha == 0 ? 1.f : (float)(a / (rs ? std::sqrt(r) : r));
      };
      // (a DoRA's lengths of the changed rows)
      auto lengths = [&] {
        std::string mag;
        if (!dora) return mag;
        only_merged(n, "a DoRA change");
        const std::string at = n.substr(0, n.size() - (ends(n, ".default.weight") ? 22 : ends(n, ".weight") ? 14 : 7));
        for (const char* e : {".lora_magnitude_vector", ".lora_magnitude_vector.weight", ".lora_magnitude_vector.default.weight", ".lora_magnitude_vector.default"})
          if (all.count(at + e)) mag = at + e;
        if (mag.empty() || all.at(mag).numel() != y[0]) FAIL("%s: %s: DoRA without its row lengths", l.path.c_str(), n.c_str());
        seen++;
        return mag;
      };
      if (c.chonk.on) mod = chonk_expert(c, mod, nemo);
      if (c.chonk.on && mod.find(".mlp.experts") == std::string::npos) {  // (NemoChonk's modules have the names, and the order of rows, of the code that trained them)
        const std::vector<ChonkLora> what = chonk_lora(c, mod, nemo, gg, s.gguf() != nullptr);
        if (what.empty()) FAIL("%s: %s: nothing this model has", l.path.c_str(), n.c_str());
        const std::string mag = lengths();
        for (const ChonkLora& e : what) {
          if (!s.has(e.module + ".weight")) FAIL("%s: %s: this model has no %s", l.path.c_str(), n.c_str(), e.module.c_str());
          auto w = s.shape(e.module + ".weight");
          if (w.size() == 1) w.insert(w.begin(), 1);
          if (w.size() != 2 || x[1] != w[1] || y[0] != (e.total ? e.total : w[0]) || (!e.rows.empty() && (int64_t)e.rows.size() != w[0])) another(n, t, all.at(b), w);
          if (f.of.count(e.module)) FAIL("%s: %s: a second change of %s", l.path.c_str(), n.c_str(), e.module.c_str());
          f.of.insert({e.module, {n, b, scale_of(mod, x[0]), false, 0, mag, e.rows}});
        }
        seen += 2;
        continue;
      }
      if (eye_at(mod) != std::string::npos) {  // (tower_loras)
        only_merged(n, "a change of the picture encoder");
        seen += 2, eyes++;
        continue;
      }
      std::string rest;
      if (const int at = expert_layer(mod, c, &rest); at != -1) {
        only_merged(n, "a change of the routed experts");
        seen += 2;
        if (at < 0) { left++; continue; }  // (the next-token layer's, which is not loaded)
        ExpertChange q;
        q.from = f.st; q.a = n; q.b = b;
        if (dora) FAIL("%s: %s: DoRA on routed experts: merge it into the model first", l.path.c_str(), n.c_str());
        // (an expert's first matrix: gate and up, or up alone)
        const int64_t H = c.ssm.latent ? c.ssm.latent : c.hidden, I = c.moe_ffn, E = c.experts, U = c.ssm.on && c.ssm.relu2 ? I : 2 * I;
        auto fits = [&](int64_t N, int64_t K) { return x[1] == K && y[0] == N; };
        while (!rest.compare(0, 10, "base_layer")) rest = rest.size() > 11 ? rest.substr(11) : "";  // (PEFT wraps an expert parameter around the other)
        if (rest.empty()) {
          // (up alone is as large as down the other way round: PEFT of now, with the inputs in lora_A)
          if (fits(U, H) || fits(H, I)) q.down = !fits(U, H);
          else if (fits(H, U) || fits(I, H)) q.swapped = true, q.down = !fits(H, U);
          else another(n, t, all.at(b), {q.down ? H : U, q.down ? I : H});
          if (x[0] % E) FAIL("%s: %s: %lld rows for %lld experts", l.path.c_str(), n.c_str(), (long long)x[0], (long long)E);
          q.r = (int)(x[0] / E);
          q.rows = (int)(q.down ? H : U);
          rest = q.down ? "down_proj" : "gate_up_proj";
        } else {
          q.one = atoi(rest.c_str());
          const std::string part = rest.substr(std::min(rest.size(), rest.find('.') + 1));
          q.down = part == "down_proj";
          if (q.one < 0 || q.one >= E || !(q.down || (part == "gate_proj" && U > I) || part == "up_proj")) FAIL("%s: %s: nothing this model has", l.path.c_str(), n.c_str());
          q.r = (int)x[0];
          q.rows = (int)(q.down ? H : I);
          q.row0 = part == "up_proj" ? (int)(U - I) : 0;
          if (!fits(q.rows, q.down ? I : H)) another(n, t, all.at(b), {q.rows, q.down ? I : H});
        }
        q.scale = scale_of(strf("layers.%d.mlp.experts.%s", at, rest.c_str()), q.r) * l.scale;
        if ((int)s.expert_changes.size() <= at) s.expert_changes.resize(at + 1);
        s.expert_changes[at].push_back(std::move(q));
        experts++;
        continue;
      }
      if (!mod.compare(0, 13, "mtp.layers.0.") && c.mtp) mod = strf("layers.%d.", c.layers - 1) + mod.substr(13);
      if (!mod.compare(0, 4, "mtp.") && !c.mtp) { seen += 2, left++; continue; }
      int64_t row0 = 0;
      const std::string own = whole_of(mod, y[0], s, &row0);
      if (own.empty()) FAIL("%s: %s: this model has no %s", l.path.c_str(), n.c_str(), mod.c_str());
      auto w = s.shape(own + ".weight");
      if (w.size() == 1) w.insert(w.begin(), 1);
      if (w.size() != 2 || x[1] != w[1] || (own == mod ? y[0] != w[0] : row0 < 0 || row0 + y[0] > w[0])) another(n, t, all.at(b), w);
      const std::string mag = lengths();
      seen += 2;
      f.of.insert({own, {n, b, scale_of(mod, x[0]), gg, (int)row0, mag}});
    }
    // whole tensors (modules_to_save: a router, norms, a head trained along), biases among them
    for (auto& [n, t] : all) {
      if (n.find("lora_") != std::string::npos && n.find("lora_B") == std::string::npos) continue;
      if (n.find(".lora_B") != std::string::npos) {
        if (ends(n, ".bias")) FAIL("%s: %s: a bias on the adapter's branch: merge it into the model first", l.path.c_str(), n.c_str());
        continue;
      }
      if (n.find("trainable_tokens") != std::string::npos) FAIL("%s: %s: single tokens trained along: merge it into the model first", l.path.c_str(), n.c_str());
      std::string own = module_of(n);
      if (const size_t k = own.find(".modules_to_save."); k != std::string::npos) {
        const size_t e = !own.compare(k, 25, ".modules_to_save.default.") ? k + 25 : k + 17;
        own = own.substr(0, k + 1) + own.substr(e);
      }
      only_merged(n, "a whole tensor");
      if (c.chonk.on) {
        const bool w = ends(own, ".weight");
        const std::vector<ChonkLora> to = w ? chonk_lora(c, own.substr(0, own.size() - 7), nemo, gg, s.gguf() != nullptr) : std::vector<ChonkLora>{};
        // (published names; other codes' where they stand for one tensor with its rows in the same order)
        if (const std::string q = chonk_name(c.pattern, own); s.has(q)) own = q;
        else if (to.size() == 1 && to[0].rows.empty()) own = to[0].module + ".weight";
        else if (to.size() > 1 || (to.size() == 1 && !to[0].rows.empty())) FAIL("%s: %s: a whole tensor whose rows lie otherwise than the model's: merge it into the model first", l.path.c_str(), n.c_str());
      }
      if (l.scale != 1.f) FAIL("%s: %s: a whole tensor has no strength but 1", l.path.c_str(), n.c_str());
      if (!s.has(own)) FAIL("%s: %s: this model has no %s", l.path.c_str(), n.c_str(), own.c_str());
      if (s.info(own).numel() != t.numel()) FAIL("%s: %s: %lld numbers for %lld", l.path.c_str(), n.c_str(), (long long)t.numel(), (long long)s.info(own).numel());
      if (t.dt != DT::BF16 && t.dt != DT::F16 && t.dt != DT::F32) FAIL("%s: %s: its type", l.path.c_str(), n.c_str());
      s.over(own, f.st->path(), n);
      seen++, whole++;
    }
    if (!seen) FAIL("%s: no LoRA in it", l.path.c_str());
    if (seen != all.size()) FAIL("%s: %zu of its %zu tensors are of no kind that is known here", l.path.c_str(), all.size() - seen, all.size());
    if (left) LOGI("%s: %zu matrices of the next-token layer, which is not loaded", l.path.c_str(), left);
    if (experts + whole + eyes) LOGI("%s: %zu matrices of routed experts, %zu whole tensors, %zu matrices of the picture encoder", l.path.c_str(), experts, whole, eyes);
    LOGI("adapter %s: %zu linears, %s", l.path.c_str(), f.of.size(), l.name.empty() ? strf("merged at %g", l.scale).c_str() : ("as " + l.name).c_str());
    if (!l.name.empty()) {
      for (auto& n : names_)
        if (n == l.name) FAIL("two adapters are called %s", n.c_str());
      files_.push_back(std::move(f));
      names_.push_back(l.name);
      usual_.push_back(l.scale);
      continue;
    }
    if (s.gguf()) FAIL("%s: an adapter is merged into a safetensors model; for a GGUF file it goes beside it: --lora NAME=PATH", l.path.c_str());
    if (gg) FAIL("%s: a GGUF adapter goes beside the model: --lora NAME=PATH", l.path.c_str());
    if (const auto n = std::count_if(f.of.begin(), f.of.end(), [&](auto& x) { return s.nf4(x.first + ".weight") != nullptr; }))
      LOGW("%s: merged into %lld matrices of 4 bits, which are kept in 16 bits for it (beside the model, --lora NAME=PATH, they stay as they are)", l.path.c_str(), (long long)n);
    for (auto& [m, q] : f.of) {
      const std::string full = s.full(m + ".weight");
      SafeTensors::Adapter a{f.st, q.a, q.b, q.mag.empty() ? q.scale * l.scale : q.scale};
      if (!q.mag.empty()) a.mag = q.mag, a.strength = l.scale;
      const int64_t N = s.shape(m + ".weight").size() == 1 ? 1 : s.shape(m + ".weight")[0], n = f.st->info(q.b).shape[0];
      if (!q.rows.empty()) a.rows = std::make_shared<std::vector<int>>(q.rows);
      else if (n != N) {
        auto rows = std::make_shared<std::vector<int>>(N, -1);
        for (int64_t i = 0; i < n; i++) (*rows)[q.r0 + i] = (int)i;
        a.rows = rows;
      }
      const_cast<SafeTensors&>(s.file(m + ".weight")).change(full.substr(0, full.size() - 7), std::move(a));
    }
  }
}

// One branch a linear, the adapters' ranks side by side in it, each adapter's filled up to 16 (one product then takes all of them, and a few rows can take each by itself: lora_tail)
void Adapters::attach(Linear& L, const std::vector<std::string>& parts, const std::vector<int>& n, const RowPlace& place) {
  std::vector<int> slots;
  for (int slot = 0; slot < (int)files_.size(); slot++) {
    int r = 0;
    std::map<std::string, int> as;  // (parts of one fused projection have one A)
    for (auto& p : parts)
      for (auto [it, e] = files_[slot].of.equal_range(p); it != e; ++it)
        if (as.emplace(it->second.a, r).second) r += (int)files_[slot].st->info(it->second.a).shape[0];
    if (!r) continue;
    const std::string& path = files_[slot].path;
    if (L.low && L.low->parts.empty()) FAIL("%s: %s has weights of one or two bits, which take no adapter", path.c_str(), parts[0].c_str());
    if (place.fills() || L.bias) FAIL("%s: a LoRA on %s, whose rows are filled up", path.c_str(), parts[0].c_str());
    slots.insert(slots.end(), r, slot);
    slots.resize((slots.size() + 15) / 16 * 16, -1);
  }
  if (slots.empty()) return;
  const int N = L.N, K = L.K, R = (int)slots.size();
  std::vector<float> A((size_t)R * K, 0.f), B((size_t)N * R, 0.f);
  for (int slot = 0; slot < (int)files_.size(); slot++) {
    File& f = files_[slot];
    const int first = (int)(std::find(slots.begin(), slots.end(), slot) - slots.begin());
    int next = first, n0 = 0;
    std::map<std::string, int> as;
    for (size_t i = 0; i < parts.size(); n0 += n[i++])
     for (auto [it, e] = f.of.equal_range(parts[i]); it != e; ++it) {
      Pair& q = it->second;
      q.used = true;
      const int r = (int)f.st->info(q.a).shape[0], r0 = as.emplace(q.a, next).first->second;
      if (r0 == next) next += r;
      const std::vector<float> a = f.st->to_f32(q.a), b = f.st->to_f32(q.b);
      // (a GGUF adapter's rows and columns lie as the GGUF model's)
      const auto own_turn = src_.lora_turns.find(parts[i] + ".weight");
      const Source::Turn* const u = !q.turned ? nullptr : own_turn != src_.lora_turns.end() ? &own_turn->second : src_.turn(parts[i] + ".weight");
      for (int c = 0; c < r; c++) {
        float* const to = &A[(size_t)(r0 + c) * K];
        const float* const from = &a[(size_t)c * K];
        if (u && u->unit) for (size_t k = 0; k < u->cols.size(); k++) memcpy(to + k * u->unit, from + (size_t)u->cols[k] * u->unit, (size_t)u->unit * 4);
        else memcpy(to, from, (size_t)K * 4);
      }
      const int rows = q.rows.empty() ? (int)f.st->info(q.b).shape[0] : (int)q.rows.size();  // (of a part: fewer than n[i])
      for (int m = 0; m < rows; m++) {
        const int own = u && !u->rows.empty() ? u->rows[m] : m, from = q.rows.empty() ? own : q.rows[own], at = n0 + q.r0 + m, to = place.kind != RowPlace::Keep ? glu_row(L, place.kind, at) : place.map ? (*place.map)[at] : at;
        for (int c = 0; c < r; c++) B[(size_t)to * R + r0 + c] = b[(size_t)from * r + c] * q.scale;
      }
    }
  }
  L.loras.push_back(make_lora_part(A, B, R, N, K, slots, true, nullptr, nullptr, true));
}

void Adapters::done() const {
  for (auto& f : files_)
    for (auto& [m, q] : f.of)
      if (!q.used) FAIL("%s: %s is a linear no adapter can go on here", f.path.c_str(), m.c_str());
}

// ---- a pass of few rows: the adapters' products as stages of the decode kernel ----

static thread_local const LoraPass* t_pass = nullptr;

// two buffers of 16 rows of W numbers whose places from r on are 0: only products of rank r write them
std::pair<bf16_t*, bf16_t*> LoraPass::low(int r, int W) const {
  static thread_local auto* const kept = new std::map<int, DBuf>;  // (to the end of the program: the runtime may be gone before a static)
  DBuf& b = (*kept)[r];
  if (!b) b = DBuf((size_t)2 * kern::kSegMaxRows * W * 2, false), b.zero();
  return {b.as<bf16_t>(), b.as<bf16_t>() + (size_t)kern::kSegMaxRows * W};
}

LoraPass::~LoraPass() { if (use_) t_pass = nullptr; }

void LoraPass::of(int r0, int n, const std::vector<float>& s) {
  if (!slots_) return;
  std::vector<float> v = s;
  v.resize(slots_, 0.f);
  run_.add(r0, n, v);
}

void LoraPass::on(int M) {
  M_ = M;
  if (!slots_ || std::all_of(run_.scale.begin(), run_.scale.end(), [](float x) { return x == 0.f; })) return;
  run_.upload_all();
  std::vector<float> v((size_t)slots_ * M);
  for (int s = 0; s < slots_; s++)
    for (int m = 0; m < M; m++) v[(size_t)s * M + m] = run_.scale[(size_t)run_.row_seg[m] * slots_ + s];
  d_ = upload(v);
  use_ = std::make_unique<LoraRun::Use>(&run_);
  t_pass = this;
}

// y (fp32 rows) += each adapter's B (s A x); x: bf16 rows
void lora_tail(const Linear& L, const bf16_t* x, int64_t ldx, int M, float* y, int64_t ldy) {
  const LoraRun* run = lora_run();
  if (!run || !t_pass) return;
  if (M > kern::kSegMaxRows) {
    kern::GemmOut o;
    o.out = y; o.ldo = ldy; o.mode = kern::OutMode::AddF32;
    return linear_lora(L, x, ldx, M, o);
  }
  const LoraPart& p = L.loras.at(0);
  for (int c0 = 0, r; c0 < p.r; c0 += r) {
    const int slot = p.slot[c0];
    for (r = 16; c0 + r < p.r && p.slot[c0 + r] == slot;) r += 16;
    auto strength = [&](int m) { return run->scale[(size_t)run->row_seg[m] * run->nslots + slot]; };
    bool any = false;
    for (int m = 0; m < M; m++) any |= strength(m) != 0.f;
    if (!any) continue;
    // The decode kernel reads rows in steps of 256 numbers: s A x lies in rows of 256, 0 behind its r numbers, and B's rows, which lie closer together, are read on into the next ones (times 0)
    const int W = (r + 255) / 256 * 256;
    const auto [t, u] = t_pass->low(r, W);
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int n = std::min(8, M - m0);
      auto product = [&](const bf16_t* in, int64_t ldi, const bf16_t* w, int64_t ldw, int N, int K, void* out, int64_t ldo, kern::OutMode mode) {
        kern::GemvA g;
        g.x = in; g.ldx = ldi; g.xt = WT::BF16;
        g.w = w; g.ldw = ldw; g.wt = WT::BF16;
        g.M = n; g.N = N; g.K = K;
        g.out = out; g.ldo = ldo; g.mode = mode;
        if (!rt::seg_gemv(g)) kern::gemv(g, st_main());
      };
      bf16_t* to = t + (size_t)m0 * W;
      product(x + (size_t)m0 * ldx, ldx, p.a.as<bf16_t>() + (size_t)c0 * L.K, L.K, r, L.K, to, W, kern::OutMode::StoreBF16);
      bool ones = true;
      for (int m = m0; m < m0 + n; m++) ones &= strength(m) == 1.f;
      if (!ones) {  // (rows of other requests: 0)
        DBuf f((size_t)n * W * 4);
        const float* s = t_pass->rows(slot) + m0;
        if (!rt::seg_rows_scaled(to, s, n, W, f.as<float>())) kern::rows_scaled(to, s, n, W, f.as<float>(), st_main());
        to = u + (size_t)m0 * W;
        round_rows(f.as<float>(), W, n, W, to, W);
      }
      product(to, W, p.b.as<bf16_t>() + c0, p.rb, L.N, W, y + (size_t)m0 * ldy, ldy, kern::OutMode::AddF32);
    }
  }
}

void round_rows(const float* x, int64_t ldx, int M, int N, bf16_t* out, int64_t ldo) {
  for (int n0 = 0; n0 < N; n0 += 4096) {
    kern::QuantArgs a;
    a.x = x + n0; a.ldx = ldx; a.M = M; a.K = std::min(4096, N - n0); a.pro = kern::Pro::F32; a.group = 0;  // (not rotated)
    a.xr = out + n0; a.ldxr = ldo;
    sched::quant_plan(a);
    if (!rt::seg_norm_rows(a)) kern::quant_rows(a, st_main());
  }
}

// The picture encoder's part of the merged ones: its linears are read from a file of their own
void tower_loras(const std::vector<LoraFile>& files, SafeTensors& st) {
  namespace fs = std::filesystem;
  for (const LoraFile& l : files) {
    if (!l.name.empty()) continue;
    std::error_code ec;
    const fs::path p = fs::u8path(l.path), dir = fs::is_directory(p, ec) ? p : p.parent_path(), file = fs::is_directory(p, ec) ? dir / "adapter_model.safetensors" : p;
    if (!fs::exists(file, ec) || file.extension() == ".gguf") continue;  // (Adapters says what is wrong)
    auto f = std::make_shared<SafeTensors>(file.string());
    const json cf = json::parse(std::ifstream(dir / "adapter_config.json"), nullptr, false);
    if (!cf.is_object()) continue;
    const bool rs = cf.value("use_rslora", false), dora = cf.value("use_dora", false);
    auto of = [&](const char* k, const std::string& m, double def) {
      if (cf.contains(k) && cf[k].is_object())
        for (auto& [pat, v] : cf[k].items())
          if (std::regex_match(m, std::regex("(.*\\.)?(" + pat + ")"))) return v.get<double>();
      return def;
    };
    size_t count = 0;
    for (auto& [n, t] : f->all()) {
      std::string mod;
      const size_t at = eye_at(n);
      if (at == std::string::npos || !before(n, "lora_A", ".weight", &mod)) continue;
      std::string b = n, own;
      b[mod.size() + 6] = 'B';
      const std::string m = mod.substr(at);
      for (const char* pre : {"model.", ""})
        if (own.empty() && st.has(pre + m + ".weight")) own = pre + m;
      if (own.empty() || !f->has(b)) FAIL("%s: %s: the picture encoder has no such linear", l.path.c_str(), n.c_str());
      const auto &x = t.shape, &y = f->info(b).shape;
      std::vector<int64_t> w = st.info(own + ".weight").shape;
      if (st.has(own + ".weight.absmax")) {
        const auto [N, K] = linear_nk(st, own);
        w = {N, K};
      }
      if (w.size() != 2 || x.size() != 2 || y.size() != 2 || x[0] != y[1] || x[1] != w[1] || y[0] != w[0]) FAIL("%s: %s is of a model of another size", l.path.c_str(), n.c_str());
      const double r = of("rank_pattern", m, cf.value("r", 0.0)), a = of("alpha_pattern", m, cf.value("lora_alpha", 0.0));
      SafeTensors::Adapter c{f, n, b, (float)(a / (rs ? std::sqrt(r) : r)) * (dora ? 1.f : l.scale)};
      if (dora) c.mag = mod + ".lora_magnitude_vector", c.strength = l.scale;
      if (dora && !f->has(c.mag)) FAIL("%s: %s: DoRA without its row lengths", l.path.c_str(), n.c_str());
      st.change(own, std::move(c));
      count++;
    }
    if (count) LOGI("adapter %s: %zu linears of the picture encoder, merged at %g", l.path.c_str(), count, l.scale);
  }
}

}  // namespace korat::llm
