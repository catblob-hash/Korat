#include "models/speech_lora.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>

namespace korat {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
fs::path weights_of(const std::string& path) {
  const fs::path p = fs::u8path(path);
  std::error_code ec;
  if (!fs::is_directory(p, ec)) return p;
  for (const char* n : {"adapter_model.safetensors", "lora_weights.safetensors", "lora_weights.ckpt", "adapter.safetensors"})
    if (fs::exists(p / n, ec)) return p / n;
  FAIL("%s: no LoRA in this folder (adapter_model.safetensors, lora_weights.safetensors)", path.c_str());
}
json read(const fs::path& p) {
  std::ifstream f(p);
  return f ? json::parse(f, nullptr, false) : json();
}
// a pattern of PEFT's rank_pattern / alpha_pattern: the end of a module's name
double by_module(const json& c, const char* key, const std::string& module, double def) {
  if (c.contains(key) && c[key].is_object())
    for (auto& [k, v] : c[key].items())
      if (module == k || (module.size() > k.size() && module.compare(module.size() - k.size(), k.size(), k) == 0 && module[module.size() - k.size() - 1] == '.')) return v.get<double>();
  return def;
}
std::string cut(std::string s, const char* front) {
  const size_t n = strlen(front);
  return s.compare(0, n, front) == 0 ? s.substr(n) : s;
}
}  // namespace

std::string speech_lora_key(const std::vector<LoraSpec>& loras) {
  std::string k;
  for (auto& l : loras) k += strf("|%s*%g", l.path.c_str(), l.strength);
  return k;
}

int add_speech_loras(SafeTensors& st, const std::vector<LoraSpec>& loras, const std::vector<std::string>& under, const std::function<std::vector<LoraAt>(const std::string&)>& at, const std::function<bool(const std::string&)>& across) {
  auto own = [&](const std::string& module, const char* end) {
    for (const std::string& u : under)
      if (st.has(u + module + end)) return u + module;
    return std::string();
  };
  int all = 0;
  for (const LoraSpec& spec : loras) {
    if (spec.strength == 0.f) continue;
    const fs::path file = weights_of(spec.path), dir = file.parent_path();
    const std::u8string u8 = file.u8string();
    const std::string name((const char*)u8.data(), u8.size());
    auto from = std::make_shared<SafeTensors>(name);
    const json peft = read(dir / "adapter_config.json"), vox = read(dir / "lora_config.json"), plain = read(dir / "adapter.json");
    const bool is_peft = peft.is_object() && peft.contains("r");
    if (is_peft && (peft.value("use_dora", false) || (peft.value("fan_in_fan_out", false) && !across) || peft.value("lora_bias", false)))
      FAIL("%s: a LoRA of a kind this engine does not add (DoRA, transposed or with biases)", name.c_str());
    // (a layer trained anew keeps its name with or without PEFT's word in front)
    std::vector<LoraPair> pairs = lora_pairs(*from, [](std::string m) { return m; }, nullptr);
    if (pairs.empty())  // (HoppouAI's audio tokenizer of ACE-Music: "<layer>/linear_attn/in_proj_qkv/A", its alpha among the file's words)
      for (auto& [n, t] : from->all()) {
        const std::string m = n.size() > 2 && n.compare(n.size() - 2, 2, "/A") == 0 ? n.substr(0, n.size() - 2) : "";
        if (m.empty() || t.shape.size() != 2 || !from->has(m + "/B")) continue;
        LoraPair p{"layers." + m, n, m + "/B", from->metadata().count("alpha") ? std::stof(from->metadata().at("alpha")) : (float)t.shape[0]};
        std::replace(p.module.begin(), p.module.end(), '/', '.');
        pairs.push_back(std::move(p));
      }
    std::set<std::string> used;
    int n = 0;
    for (const LoraPair& p : pairs) {
      if (p.a.empty() || p.b.empty()) FAIL("%s: %s has one half only", name.c_str(), p.module.c_str());
      std::vector<LoraAt> places = at ? at(p.module) : std::vector<LoraAt>();
      const std::string lin = places.empty() ? own(p.module, ".weight") : places[0].linear;
      if (lin.empty() || !st.has(lin + ".weight")) FAIL("%s: %s is no part of %s", name.c_str(), p.module.c_str(), st.path().c_str());
      std::vector<int64_t> w = st.info(lin + ".weight").shape;
      const std::vector<int64_t>&a = from->info(p.a).shape, &b = from->info(p.b).shape;
      const bool turned = across && across(lin);
      if (turned && w.size() == 2) std::swap(w[0], w[1]);
      if (w.size() != 2 || a.size() != 2 || b.size() != 2 || a[0] != b[1] || a[1] != w[1] || (places.empty() && b[0] != w[0]))
        FAIL("%s: %s is of a model of another size than %s", name.c_str(), p.module.c_str(), st.path().c_str());
      const double r = (double)a[0];
      double scale = p.alpha / r;
      if (is_peft) {
        const double al = by_module(peft, "alpha_pattern", p.module, peft.value("lora_alpha", peft.value("alpha", r)));
        scale = al / (peft.value("use_rslora", false) ? std::sqrt(r) : r);
      } else if (vox.is_object() && vox.contains("lora_config")) {
        scale = vox["lora_config"].value("alpha", 16.0) / vox["lora_config"].value("r", r);
      } else if (plain.is_object() && plain.contains("alpha")) {
        scale = plain["alpha"].get<double>() / plain.value("r", r);
      } else if (p.alpha == r && r == 8 && lin.rfind("base_lm.", 0) == 0) {
        scale = 2;
      }
      if (places.empty()) places.push_back({lin, nullptr});
      for (const LoraAt& q : places) {
        SafeTensors::Adapter change{from, p.a, p.b, spec.strength * (float)scale};
        change.rows = q.rows;
        const int64_t N = st.info(q.linear + ".weight").shape.at(turned ? 1 : 0);
        if (q.rows ? (int64_t)q.rows->size() != N || *std::max_element(q.rows->begin(), q.rows->end()) >= b[0] : b[0] != N) FAIL("%s: %s has %lld rows for %s", name.c_str(), p.module.c_str(), (long long)b[0], q.linear.c_str());
        st.change(q.linear, std::move(change));
      }
      used.insert(p.a);
      used.insert(p.b);
      n++;
    }
    // whole tensors
    int whole = 0;
    std::string lost;
    st.overlay(name, [&](const std::string& k) -> std::string {
      if (used.count(k) || k.find("lora_") != std::string::npos || k.find(".alpha") != std::string::npos) return "";
      std::string m = cut(k, "base_model.model.");
      if (const size_t at = m.find(".modules_to_save.default."); at != std::string::npos) m = m.substr(0, at) + m.substr(at + strlen(".modules_to_save.default"));
      if (m.find(".original_module.") != std::string::npos) return "";
      const std::string to = own(m, "");
      if (to.empty()) {
        lost = k;
        return "";
      }
      if (st.info(to).numel() != from->info(k).numel()) FAIL("%s: %s is of a model of another size than %s", name.c_str(), k.c_str(), st.path().c_str());
      whole++;
      return to;
    });
    if (!lost.empty()) FAIL("%s: %s is no part of %s", name.c_str(), lost.c_str(), st.path().c_str());
    if (!n && !whole) FAIL("%s: no LoRA in it", name.c_str());
    LOGI("LoRA %s (x%.2f): %d linears%s", name.c_str(), spec.strength, n, whole ? strf(" and %d whole tensors", whole).c_str() : "");
    all += n + whole;
  }
  return all;
}

}  // namespace korat
