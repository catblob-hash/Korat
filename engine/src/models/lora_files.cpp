#include "models/lora_files.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>

namespace korat {

std::vector<LoraSpec> active_loras(const std::vector<LoraSpec>& in) {
  std::vector<LoraSpec> out;
  for (auto& l : in)
    if (l.strength != 0.f || l.sound.value_or(0.f) != 0.f) out.push_back(l);
  return out;
}

LoraSpec with_config(LoraSpec l) {
  std::ifstream f(std::filesystem::u8path(l.path).parent_path() / "adapter_config.json");
  if (!f) return l;
  const SafeTensors st(l.path);
  for (const char* k : {"alpha", "lora_alpha", "ss_network_alpha"}) if (st.metadata().count(k)) return l;
  const nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
  if (!j.is_object() || !j.contains("lora_alpha") || !j.contains("r") || !j["lora_alpha"].is_number() || !j["r"].is_number()) return l;
  const double r = j["r"].get<double>(), a = j["lora_alpha"].get<double>();
  if (r > 0 && a > 0) l.strength *= (float)(a / (j.value("use_rslora", false) ? std::sqrt(r) : r));
  return l;
}

std::string lora_key(const LoraSpec& l) {
  std::string k = strf("|%s@%g", l.path.c_str(), l.strength);
  for (auto& b : l.blocks) k += strf(",%d-%d:%g", b.first, b.last, b.weight);
  if (!l.part.empty()) k += "#" + l.part + (l.ranks ? strf(":%d", l.ranks) : "");
  return k;
}
int lora_block(const std::string& module) {
  for (const char* p : {"blocks.", "layers.", "transformer_blocks.", "single_transformer_blocks."})
    if (module.rfind(p, 0) == 0) return isdigit((unsigned char)module[strlen(p)]) ? atoi(module.c_str() + strlen(p)) : -1;
  return -1;
}

// a trainer's prefixes off a module's name
static std::string bare_module(std::string base) {
  for (bool cut = true; cut;) {
    cut = false;
    for (const char* p : {"base_model.model.", "module.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet.", "default.", "lora___lorahyphen___"})
      if (base.rfind(p, 0) == 0) base = base.substr(strlen(p)), cut = true;
  }
  for (const char* p : {"lora_unet_", "lora_transformer_", "lycoris_"})
    if (base.rfind(p, 0) == 0) { base = base.substr(strlen(p)); break; }
  if (base.rfind("_", 0) == 0) base = base.substr(1);  // (alibaba's kohya names have two underscores)
  return base;
}

float lora_config_scale(const SafeTensors& st, const std::string& module, int r) {
  if (const auto a = st.metadata().find("adapter_config"); a != st.metadata().end() && r > 0) {  // (Moss-Image-Edit: {"modules": {name: {"alpha"}}})
    const nlohmann::json c = nlohmann::json::parse(a->second, nullptr, false);
    if (c.is_object() && c.contains("modules") && c["modules"].is_object() && c["modules"].contains(module) && c["modules"][module].contains("alpha"))
      return c["modules"][module]["alpha"].get<float>() / r;
  }
  const auto it = st.metadata().find("lora_adapter_metadata");
  if (it == st.metadata().end() || r < 1) return -1.f;
  const nlohmann::json c = nlohmann::json::parse(it->second, nullptr, false);
  if (!c.is_object()) return -1.f;
  // (diffusers puts the component's name in front of every key)
  auto get = [&](const std::string& k) { return c.contains(k) ? c[k] : c.contains("transformer." + k) ? c["transformer." + k] : nlohmann::json(); };
  nlohmann::json alpha = get("lora_alpha");
  if (const nlohmann::json p = get("alpha_pattern"); p.is_object())
    for (auto& [k, v] : p.items())  // (a module's name or the end of it)
      if (module == k || (module.size() > k.size() && module.compare(module.size() - k.size() - 1, std::string::npos, "." + k) == 0)) alpha = v;
  if (!alpha.is_number()) return -1.f;
  const nlohmann::json rs = get("use_rslora");
  return alpha.get<float>() / (rs.is_boolean() && rs.get<bool>() ? std::sqrt((float)r) : (float)r);
}

std::vector<LoraKron> lora_krons(const SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<std::string>& rest) {
  std::map<std::string, std::map<std::string, std::string>> mods;  // module -> its tensors by their last name
  std::vector<std::string> left;
  for (const std::string& k : rest) {
    const size_t p = k.find(".lokr_");
    if (p != std::string::npos) mods[k.substr(0, p)][k.substr(p + 1)] = k;
    else left.push_back(k);
  }
  std::vector<LoraKron> out;
  for (auto& [name, t] : mods) {
    if (t.count("lokr_t2")) FAIL("%s: %s is a LoKr of a convolution", st.path().c_str(), name.c_str());
    auto k = std::make_shared<SafeTensors::Adapter::Kron>();
    int rank = 0;
    auto factor = [&](const std::string& f, int& N, int& K) {
      auto shape = [&](const std::string& n) {
        if (!t.count(n) || st.info(t.at(n)).shape.size() != 2) FAIL("%s: %s has no whole %s", st.path().c_str(), name.c_str(), f.c_str());
        return st.info(t.at(n)).shape;
      };
      if (t.count(f)) {
        N = (int)shape(f)[0], K = (int)shape(f)[1];
        return st.to_f32(t.at(f));
      }
      const std::vector<float> a = st.to_f32((shape(f + "_a"), t.at(f + "_a"))), b = st.to_f32((shape(f + "_b"), t.at(f + "_b")));
      const int r = (int)shape(f + "_b")[0];
      N = (int)shape(f + "_a")[0], K = (int)shape(f + "_b")[1];
      if (shape(f + "_a")[1] != r) FAIL("%s: %s: factors of two ranks", st.path().c_str(), name.c_str());
      rank = r;
      if (f == "lokr_w2") k->rank = r, k->a2 = a, k->b2 = b;
      std::vector<float> w((size_t)N * K, 0.f);
      for (int n = 0; n < N; n++)
        for (int i = 0; i < r; i++)
          for (int c = 0; c < K; c++) w[(size_t)n * K + c] += a[(size_t)n * r + i] * b[(size_t)i * K + c];
      return w;
    };
    k->w1 = factor("lokr_w1", k->N1, k->K1);
    k->w2 = factor("lokr_w2", k->N2, k->K2);
    LoraKron o{module(bare_module(name)), 1.f, k};
    const std::string alpha = name + ".alpha";
    if (auto it = std::find(left.begin(), left.end(), alpha); it != left.end()) {
      if (rank) o.scale = st.to_f32(alpha)[0] / rank;
      left.erase(it);
    }
    out.push_back(std::move(o));
  }
  rest = left;
  return out;
}

std::vector<LoraPair> lora_pairs(SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<LoraChange>* whole, std::vector<std::string>* rest, const std::string& part) {
  std::vector<std::string> names;
  {
    std::map<std::string, std::vector<std::pair<std::string, int>>> parts;  // a module -> its lora_up.blocks and their ranks
    for (auto& kv : st.all()) {
      const size_t p = kv.first.find(".lora_up.blocks.");
      if (p != std::string::npos && kv.second.shape.size() == 2) parts[kv.first.substr(0, p)].push_back({kv.first, (int)kv.second.shape[1]});
    }
    for (auto& kv : st.all())
      if (!parts.count(kv.first.substr(0, kv.first.find(".lora_"))) && !(kv.first.size() > 12 && kv.first.compare(kv.first.size() - 12, 12, ".alpha_scale") == 0 && parts.count(kv.first.substr(0, kv.first.size() - 12))))
        names.push_back(kv.first);
    for (auto& [m, up] : parts)
      for (auto& [key, r] : up) {
        const int i = atoi(key.c_str() + m.size() + strlen(".lora_up.blocks."));
        const std::string own = m + "@" + std::to_string(i);
        st.alias(own + ".lora_up.weight", key);
        st.alias(own + ".lora_down.weight", m + ".lora_down.weight", (int64_t)i * r, r);
        names.push_back(own + ".lora_up.weight");
        names.push_back(own + ".lora_down.weight");
        if (st.has(m + ".alpha_scale")) st.alias(own + ".alpha_scale", m + ".alpha_scale"), names.push_back(own + ".alpha_scale");
      }
  }
  struct M { std::string a, b, alpha, scale; };
  std::map<std::string, M> mods;
  // peft's adapter under a name of its own, the same all over the file: `X.lora_A.turbo.weight` ("default" and none are below)
  std::string own_a = "-", own_b = "-";
  for (const std::string& k : names)
    if (const size_t p = k.find(".lora_A."); p != std::string::npos && k.size() > p + 15 && k.compare(k.size() - 7, 7, ".weight") == 0) {
      const std::string who = k.substr(p + 8, k.size() - 7 - (p + 8));
      if (who.find('.') != std::string::npos || isdigit((unsigned char)who[0]) || (own_a != "-" && own_a != ".lora_A." + who + ".weight")) { own_a = own_b = "-"; break; }
      own_a = ".lora_A." + who + ".weight", own_b = ".lora_B." + who + ".weight";
    }
  for (const std::string& k : names) {
    std::string base, kind;
    if (!part.empty()) {  // (one LoRA of a file: its .lora_down / .down, rows of an fp8 factor with scales `<name>_scale`: values())
      if (k.rfind(part, 0) != 0) continue;
      const size_t dot = k.rfind('.');
      const std::string end = k.substr(dot + 1);
      M& m = mods[module(bare_module(k.substr(part.size(), dot - part.size())))];
      if (end == "lora_down" || end == "down" || end == "A") m.a = k;
      else if (end == "lora_up" || end == "up" || end == "B") m.b = k;
      else if (end == "alpha") m.alpha = k;
      continue;
    }
    // (a file of `.lora.down.weight` is diffusers' old form; `.A` `.B` some trainers' own)
    for (const char* suf : {".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora.down.weight", ".lora.up.weight",
                            "_lora.down.weight", "_lora.up.weight", ".lora_A", ".lora_B", ".lora_down", ".lora_up", ".down.weight", ".up.weight", ".A", ".B", ".alpha", ".alpha_scale", ".bias.diff",
                            ".diff", ".diff_b", ".lora_a", ".lora_b", ".lora_a.weight", ".lora_b.weight", own_a.c_str(), own_b.c_str()}) {
      const size_t n = strlen(suf);
      if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
    }
    if (base.empty()) {
      if (rest) rest->push_back(k);
      continue;
    }
    base = bare_module(base);
    if (kind == ".diff" || kind == ".diff_b" || kind == ".bias.diff") { if (whole) whole->push_back({module(base), k, kind != ".diff"}); continue; }
    M& m = mods[module(base)];
    if (kind.rfind(".lora_A", 0) == 0 || kind.rfind(".lora_a", 0) == 0 || kind.find("down") != std::string::npos || kind == ".A") m.a = k;
    else if (kind == ".alpha") m.alpha = k;
    else if (kind == ".alpha_scale") m.scale = k;
    else m.b = k;
  }
  float meta_alpha = -1.f;
  {
    const auto& md = st.metadata();
    for (const char* key : {"alpha", "lora_alpha", "ss_network_alpha"})
      if (md.count(key)) { try { meta_alpha = std::stof(md.at(key)); } catch (...) {} }
  }
  std::vector<LoraPair> out;
  for (auto& [name, m] : mods) {
    if (rest && m.a.empty() && m.b.empty()) {  // a LoKr's
      for (const std::string& k : {m.alpha, m.scale})
        if (!k.empty()) rest->push_back(k);
      continue;
    }
    LoraPair p{name, m.a, m.b, 0.f};
    if (!m.a.empty()) {
      const int r = (int)st.info(m.a).shape[0];
      p.alpha = meta_alpha > 0.f ? meta_alpha : (float)r;
      if (const float s = lora_config_scale(st, name, r); s >= 0.f) p.alpha = s * r;
      if (!m.alpha.empty()) p.alpha = st.to_f32(m.alpha)[0];
      if (!m.scale.empty()) p.alpha = r * st.to_f32(m.scale)[0];
    }
    out.push_back(p);
  }
  return out;
}

std::vector<LoraWide> lora_wides(const SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<LoraPair>& pairs, std::vector<std::string>& rest) {
  std::vector<LoraWide> out;
  auto of = [&](const std::string& name) -> LoraWide& {
    for (auto& w : out)
      if (w.module == name) return w;
    out.push_back({name, {}, 0});
    return out.back();
  };
  for (LoraKron& k : lora_krons(st, module, rest)) {
    LoraWide& w = of(k.module);
    w.a.kron = k.kron;
    w.a.scale = k.scale;
  }
  // LoHa: (w1_a w1_b) o (w2_a w2_b), alpha / rank
  std::map<std::string, std::map<std::string, std::string>> hada;
  std::vector<std::string> left;
  std::map<std::string, std::string> mags;
  for (const std::string& k : rest) {
    const size_t p = k.find(".hada_");
    bool mag = false;
    for (const char* suf : {".dora_scale", ".lora_magnitude_vector.default.weight", ".lora_magnitude_vector.weight", ".lora_magnitude_vector.default", ".lora_magnitude_vector"}) {
      const size_t n = strlen(suf);
      if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) {
        mags[module(bare_module(k.substr(0, k.size() - n)))] = k;
        mag = true;
        break;
      }
    }
    if (mag) continue;
    if (p != std::string::npos) hada[k.substr(0, p)][k.substr(p + 1)] = k;
    else left.push_back(k);
  }
  for (auto& [name, t] : hada) {
    if (t.count("hada_t1") || t.count("hada_t2")) FAIL("%s: %s is a LoHa of a convolution", st.path().c_str(), name.c_str());
    for (const char* f : {"hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"})
      if (!t.count(f) || st.info(t[f]).shape.size() != 2) FAIL("%s: %s has no whole %s", st.path().c_str(), name.c_str(), f);
    LoraWide& w = of(module(bare_module(name)));
    w.a.b = t["hada_w1_a"], w.a.a = t["hada_w1_b"], w.a.b2 = t["hada_w2_a"], w.a.a2 = t["hada_w2_b"];
    const int r = (int)st.info(w.a.a).shape[0];
    const std::string alpha = name + ".alpha";
    if (auto it = std::find(left.begin(), left.end(), alpha); it != left.end()) {
      w.a.scale = st.to_f32(alpha)[0] / r;
      left.erase(it);
    }
  }
  for (auto& [name, key] : mags) {
    auto it = std::find_if(pairs.begin(), pairs.end(), [&](auto& p) { return p.module == name && !p.a.empty() && !p.b.empty(); });
    if (it != pairs.end()) {
      LoraWide& w = of(name);
      w.a.a = it->a, w.a.b = it->b;
      w.a.scale = it->alpha / (float)st.info(it->a).shape[0];
      pairs.erase(it);
    } else if (std::none_of(out.begin(), out.end(), [&](auto& w) { return w.module == name; })) {
      left.push_back(key);
      continue;
    }
    of(name).a.mag = key;
  }
  rest = left;
  for (auto& w : out) {
    if (!w.a.mag.empty()) continue;
    if (!w.a.a2.empty()) w.rank = (int)(st.info(w.a.a).shape[0] * st.info(w.a.a2).shape[0]);
    else if (w.a.kron) w.rank = w.a.kron->rank ? w.a.kron->rank * std::min(w.a.kron->N1, w.a.kron->K1) : 0;
  }
  return out;
}

// a LoHa or LoKr as the low-rank pair it is: B [N, R], A [R, K]
static void as_pair(const SafeTensors& st, const LoraWide& w, int& R, std::vector<float>& A, std::vector<float>& B) {
  if (w.a.kron) {  // w1 x (a b) = (w1 x a)(1 x b), or (1 x a)(w1 x b) where w1 has fewer rows
    const auto& k = *w.a.kron;
    const int r = k.rank, N = k.N1 * k.N2, K = k.K1 * k.K2;
    const bool rows = k.N1 < k.K1;  // the unit matrix on w1's row side
    const int m = rows ? k.N1 : k.K1;
    R = m * r;
    A.assign((size_t)R * K, 0.f), B.assign((size_t)N * R, 0.f);
    for (int j = 0; j < m; j++)
      for (int i = 0; i < r; i++) {
        const int c = j * r + i;
        for (int k1 = 0; k1 < k.K1; k1++) {
          const float f = rows ? k.w1[(size_t)j * k.K1 + k1] : (k1 == j ? 1.f : 0.f);
          for (int q = 0; q < k.K2; q++) A[(size_t)c * K + k1 * k.K2 + q] = f * k.b2[(size_t)i * k.K2 + q];
        }
        for (int n1 = 0; n1 < k.N1; n1++) {
          const float f = rows ? (n1 == j ? 1.f : 0.f) : k.w1[(size_t)n1 * k.K1 + j];
          for (int p = 0; p < k.N2; p++) B[(size_t)(n1 * k.N2 + p) * R + c] = f * k.a2[(size_t)p * r + i];
        }
      }
    return;
  }
  const TInfo &a = st.info(w.a.a), &b = st.info(w.a.b), &a2 = st.info(w.a.a2), &b2 = st.info(w.a.b2);
  const int r = (int)a.shape[0], r2 = (int)a2.shape[0], K = (int)a.shape[1], N = (int)b.shape[0];
  if (a2.shape[1] != K || b2.shape[0] != N || b.shape[1] != r || b2.shape[1] != r2) FAIL("%s: %s: factors of two sizes", st.path().c_str(), w.module.c_str());
  const std::vector<float> fa = st.to_f32(w.a.a), fb = st.to_f32(w.a.b), ga = st.to_f32(w.a.a2), gb = st.to_f32(w.a.b2);
  R = r * r2;
  A.resize((size_t)R * K), B.resize((size_t)N * R);
  for (int i = 0; i < r; i++)
    for (int j = 0; j < r2; j++) {
      for (int k = 0; k < K; k++) A[(size_t)(i * r2 + j) * K + k] = fa[(size_t)i * K + k] * ga[(size_t)j * K + k];
      for (int n = 0; n < N; n++) B[(size_t)n * R + i * r2 + j] = fb[(size_t)n * r + i] * gb[(size_t)n * r2 + j];
    }
}

bool LoraSet::fixed(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, bool> known;  // (by file and its time)
  std::error_code e;
  const std::string key = path + "|" + std::to_string(std::filesystem::last_write_time(path, e).time_since_epoch().count());
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = known.find(key); it != known.end()) return it->second;
  bool& yes = known[key];
  const SafeTensors st(path);
  for (auto& kv : st.all())
    for (const char* f : {".lokr_", ".hada_", ".dora_scale", ".lora_magnitude_vector", ".diff"})
      if (kv.first.find(f) != std::string::npos) return yes = true;
  return yes = false;
}

void LoraSet::open(const std::vector<LoraSpec>& loras, const LoraNames& names, const SafeTensors& ckpt, bool all) {
  const auto at = [&](const std::string& m) { return names.at(ckpt, m); };
  constexpr int kTail = 256;  // ranks a branch may have before the change goes into 8-bit weights instead
  files_.clear();
  changes_.clear();
  values_.clear();
  key_.clear();
  small_key_.clear();
  for (const LoraSpec& spec : loras) {
    File f;
    f.spec = spec;
    f.st = std::make_shared<SafeTensors>(spec.path);
    std::vector<LoraChange> whole;
    const std::function<std::string(std::string)> module = names.module(*f.st);
    f.pairs = lora_pairs(*f.st, module, &whole, &f.left, spec.part);
    if (names.own) f.left.erase(std::remove_if(f.left.begin(), f.left.end(), names.own), f.left.end());
    std::vector<LoraWide> wide;
    if (spec.part.empty()) wide = lora_wides(*f.st, module, f.pairs, f.left);
    bool changes = false, smalls = false;
    // one matrix' change onto the linears that hold its rows
    auto put = [&](const std::string& name, SafeTensors::Adapter a) {
      const std::vector<LoraRows> to = at(name);
      if (to.empty()) {
        f.left.push_back(name);
        return;
      }
      for (const LoraRows& r : to) {
        SafeTensors::Adapter b = a;
        b.from = f.st;
        const int N = linear_nk(ckpt, r.linear).first;
        if (r.row0 || r.from || r.rows >= 0) {
          auto rows = std::make_shared<std::vector<int>>(N, -1);
          for (int i = 0; i < (r.rows < 0 ? N : r.rows); i++) (*rows)[r.row0 + i] = r.from + i;
          b.rows = rows;
        }
        changes_.push_back({r.linear, b});
        changes = true;
      }
    };
    for (LoraWide& w : wide) {
      const float strength = spec.at(lora_block(w.module));
      if (strength == 0.f) continue;
      const std::vector<LoraRows> to = at(w.module);
      bool bytes = !to.empty();  // 8 bits or fewer: a value is a step of its row's scale
      for (auto& r : to) {
        const TInfo* t = ckpt.find(r.linear + ".weight");
        bytes = bytes && !(t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32));
      }
      if (bytes && w.rank && w.rank <= kTail && !all) {
        int R = 0;
        std::vector<float> A, B;
        as_pair(*f.st, w, R, A, B);
        const std::string a = w.module + ".made_a", b = w.module + ".made_b";
        f.made[a] = {R, std::move(A)};
        f.made[b] = {(int)(B.size() / R), std::move(B)};
        f.pairs.push_back({w.module, a, b, w.a.scale * R});
        continue;
      }
      SafeTensors::Adapter a = w.a;
      if (a.mag.empty()) a.scale *= strength;
      else a.strength = strength;
      put(w.module, a);
    }
    if (all) {
      for (const LoraPair& m : f.pairs) {
        const float strength = spec.at(lora_block(m.module));
        if (m.a.empty() || m.b.empty()) {
          f.left.push_back(m.module);
          continue;
        }
        if (strength == 0.f) continue;
        SafeTensors::Adapter a;
        a.a = m.a, a.b = m.b;
        a.scale = strength * m.alpha / (float)f.st->info(m.a).shape[0];
        put(m.module, a);
      }
      f.pairs.clear();
    }
    for (const LoraChange& c : whole) {
      const float strength = spec.at(lora_block(c.module));
      if (strength == 0.f) continue;
      const TInfo& t = f.st->info(c.key);
      if (!c.bias && t.shape.size() == 2 && !at(c.module).empty()) {
        SafeTensors::Adapter a;
        a.diff = c.key;
        a.scale = strength;
        put(c.module, a);
        continue;
      }
      // a bias, or a small tensor of the checkpoint's own name
      const std::vector<LoraRows> to = at(c.module);
      std::vector<float> d = f.st->to_f32(c.key);
      for (float& x : d) x *= strength;
      std::vector<std::pair<std::string, LoraRows>> where;
      for (auto& r : to) where.push_back({r.linear + (c.bias ? ".bias" : ".weight"), r});
      if (to.empty())
        for (const char* pre : {"", "net.", "model.diffusion_model.", "diffusion_model."})
          for (const char* end : {c.bias ? ".bias" : ".weight", ""})  // (ComfyUI: what is called neither goes by its whole name, "blocks.0.prenorm.scale.diff")
            if (const std::string n = pre + c.module + end; where.empty() && ckpt.has(n)) where.push_back({n, {}});
      bool placed = false;
      for (auto& [name, r] : where) {
        if (!ckpt.has(name)) continue;
        std::vector<float> v((size_t)ckpt.info(name).numel(), 0.f);
        const size_t n = r.rows < 0 ? v.size() : (size_t)r.rows;
        if ((size_t)r.from + n > d.size() || (size_t)r.row0 + n > v.size() || (to.empty() && n != d.size())) continue;  // (a patch embedding of more channels is another tensor)
        std::copy(d.begin() + r.from, d.begin() + r.from + n, v.begin() + r.row0);
        const bool small = names.small && !c.bias && to.empty() && v.size() <= 1 << 18;
        values_.push_back({name, std::move(v)});
        placed = true;
        (small ? smalls : changes) = true;
      }
      if (!placed) f.left.push_back(c.key);
    }
    if (changes) key_ += lora_key(spec);
    if (smalls) small_key_ += lora_key(spec);
    files_.push_back(std::move(f));
  }
}

void LoraSet::change(SafeTensors& ckpt) const {
  for (auto& [linear, a] : changes_) ckpt.change(linear, a);
  for (auto& [name, v] : values_) ckpt.add_values(name, v);
}

static LoraDone apply_files(const std::vector<LoraSet::File>& files, const std::vector<std::vector<LoraChange>>& wholes, bool dynamic, const LoraHooks& on, bool tails) {
  const char* me = getenv("KORAT_LORA_MERGE");
  const bool merge_ok = !dynamic && !(me && !strcmp(me, "0"));
  LoraDone done;
  struct Piece {
    const LoraSet::File* f;
    std::string a, b;
    LoraPlace t;
    int r;
    float scale;
    int slot;
  };
  std::vector<std::pair<Linear*, std::vector<Piece>>> per;  // by linear, in the order of its first piece
  auto shape = [](const LoraSet::File& f, const std::string& key, bool second = false) -> std::vector<int64_t> {
    const auto m = f.made.find(key);
    if (m == f.made.end()) {
      std::vector<int64_t> s = f.st->info(key).shape;
      if (f.spec.ranks && s.size() == 2) s[second ? 1 : 0] = std::min<int64_t>(s[second ? 1 : 0], f.spec.ranks);
      return s;
    }
    return {m->second.first, (int64_t)m->second.second.size() / m->second.first};
  };
  auto values = [](const LoraSet::File& f, const std::string& key, bool second = false) {
    const auto m = f.made.find(key);
    if (m != f.made.end()) return m->second.second;
    std::vector<float> v = f.st->to_f32(key);
    if (!f.spec.part.empty() && f.st->has(key + "_scale")) {
      const std::vector<float> s = f.st->to_f32(key + "_scale");
      const size_t K = v.size() / s.size();
      for (size_t i = 0; i < v.size(); i++) v[i] *= s[i / K];
    }
    if (const std::vector<int64_t> t = f.st->info(key).shape; f.spec.ranks && t.size() == 2 && t[second ? 1 : 0] > f.spec.ranks) {
      if (!second) v.resize((size_t)f.spec.ranks * t[1]);
      else {
        std::vector<float> c((size_t)t[0] * f.spec.ranks);
        for (int64_t n = 0; n < t[0]; n++) std::copy_n(&v[n * t[1]], f.spec.ranks, &c[n * f.spec.ranks]);
        v = std::move(c);
      }
    }
    return v;
  };
  for (size_t si = 0; si < files.size(); si++) {
    const LoraSet::File& f = files[si];
    const LoraSpec& spec = f.spec;
    SafeTensors& st = *f.st;
    const std::vector<LoraPair>& mods = f.pairs;
    static const std::vector<LoraChange> none;
    const std::vector<LoraChange>& whole = si < wholes.size() ? wholes[si] : none;
    int used = 0, skipped = 0;
    for (auto& k : f.left) {
      if (skipped < 8) LOGW("lora %s: %s not applied", spec.path.c_str(), k.c_str());
      skipped++;
    }
    for (auto& m : mods) {
      if (on.done && on.done(si, m.module)) { used++; done.merged++; continue; }
      LoraPlace t;
      if (m.a.empty() || m.b.empty() || !on.place(m.module, t)) {
        if (skipped < 8) LOGW("lora %s: module %s not applied", spec.path.c_str(), m.module.c_str());
        skipped++;
        continue;
      }
      const std::vector<int64_t> ia = shape(f, m.a), ib = shape(f, m.b, true);
      if (t.rows < 0) t.rows = t.head_n ? t.lin->N / kHeadDim * t.head_n : t.lin->N;
      const int r = ia.empty() ? 0 : (int)ia[0], k_in = t.cols ? t.cols : t.head_k ? t.lin->K / kHeadDim * t.head_k : t.lin->K;
      if (ia.size() != 2 || ib.size() != 2 || (int)ia[1] != k_in || (int)ib[0] != t.rows || (int)ib[1] != r) {
        LOGW("lora %s: shape mismatch for %s", spec.path.c_str(), m.module.c_str());
        skipped++;
        continue;
      }
      // (dynamic: a spec's strength is 1, the request's comes on top; else a file whose kinds need a fixed one)
      const float strength = spec.at(lora_block(m.module));
      if (strength == 0.f) continue;
      // (a file's first ranks keep the scale of the whole pair)
      const Piece pc{&f, m.a, m.b, t, r, t.scale * strength * m.alpha / (f.spec.ranks ? (float)f.st->info(m.a).shape[0] : (float)r), (int)si};
      auto it = std::find_if(per.begin(), per.end(), [&](auto& e) { return e.first == t.lin; });
      if (it == per.end()) per.push_back({t.lin, {pc}});
      else it->second.push_back(pc);
      used++;
    }
    int added = 0;
    for (auto& w : whole) {
      std::vector<float> d = st.to_f32(w.key);
      for (float& x : d) x *= spec.at(lora_block(w.module));
      if (on.add && on.add(w.module, w.bias, d)) { added++; continue; }
      if (skipped < 8) LOGW("lora %s: %s not applied", spec.path.c_str(), w.key.c_str());
      skipped++;
    }
    done.added += added;
    LOGI("LoRA %s (x%.2f): %d modules%s, %d skipped", spec.path.c_str(), spec.strength, used, added ? strf(" and %d whole tensors", added).c_str() : "", skipped);
  }
  std::vector<datapath::UnitStack*> edited;
  for (auto& [lp, pieces] : per) {
    Linear& lin = *lp;
    int R = 0;
    for (auto& p : pieces) R += p.r;
    R = (R + 7) / 8 * 8;
    const int K = lin.K, N = lin.N;
    std::vector<float> A((size_t)R * K, 0.f), B((size_t)N * R, 0.f);
    int r0 = 0;
    for (auto& p : pieces) {
      const std::vector<float> a = values(*p.f, p.a), b = values(*p.f, p.b, true);
      const int hk = p.t.head_k ? p.t.head_k : K, hn = p.t.head_n;
      for (int i = 0; i < p.r; i++)
        for (int k = 0; k < std::min((int)(a.size() / p.r), p.t.head_k ? INT_MAX : K); k++) A[(size_t)(r0 + i) * K + (p.t.head_k ? k / hk * kHeadDim + k % hk : k)] = a[(size_t)i * (a.size() / p.r) + k];
      for (int row = 0; row < p.t.rows; row++) {
        int dst = p.t.row0 + (hn ? row / hn * kHeadDim + row % hn : row);
        if (p.t.map) dst = (*p.t.map)[dst];
        if (p.t.glu) dst = glu_row(lin, p.t.up_first ? RowPlace::SwigluUpFirst : RowPlace::Swiglu, dst);
        for (int c = 0; c < p.r; c++) B[(size_t)dst * R + r0 + c] = b[(size_t)row * p.r + c] * p.scale;
      }
      r0 += p.r;
    }
    const LoraPlace& t = pieces[0].t;
    const bool streamed = t.stack && t.stack->ws().streamed(t.unit);
    // (a layer of 12-bit weights keeps the branch: nothing merges into them)
    if (merge_ok && !tails && (lin.wt == WT::BF16 || lin.wt == WT::F16) && lin.group == 0 && !lin.packed()) {
      void* w = lin.w.get();
      if (streamed) {  // in a device copy of the block's image, written back by edit_end
        w = t.stack->edit(t.unit, t.part);
        if (std::find(edited.begin(), edited.end(), t.stack) == edited.end()) edited.push_back(t.stack);
      } else if (t.stack) {
        t.stack->ws().touch(t.unit);  // merged in place: what is written of it elsewhere holds the old bytes
      }
      if (!w) FAIL("lora merge: weights not resident");
      DBuf dA = upload(A), dB = upload(B);
      kern::lora_merge(w, lin.wt, lin.wld(), N, K, dB.as<float>(), dA.as<float>(), R, st_main(), lin.wl);
      sync();
      done.merged += (int)pieces.size();
    } else {
      std::vector<int> slot;  // the LoRA each rank column belongs to
      if (dynamic) {
        slot.assign(R, -1);
        int c0 = 0;
        for (auto& p : pieces) {
          std::fill_n(slot.begin() + c0, p.r, p.slot);
          c0 += p.r;
        }
      }
      lin.loras.push_back(make_lora_part(A, B, R, N, K, slot, lin.glu_split));
      if (on.keep) lin.loras.back().host = std::make_shared<LoraPart::Host>(LoraPart::Host{R, std::move(A), std::move(B), std::move(slot)});
      done.branches += (int)pieces.size();
    }
  }
  for (auto* s : edited) s->edit_end();
  return done;
}

LoraDone apply_loras(const std::vector<LoraSpec>& loras, bool dynamic, const LoraHooks& on, bool tails) {
  std::vector<LoraSet::File> files;
  std::vector<std::vector<LoraChange>> wholes;
  for (const LoraSpec& spec : loras) {
    LoraSet::File f;
    f.spec = spec;
    f.st = std::make_shared<SafeTensors>(spec.path);
    wholes.emplace_back();
    f.pairs = on.pairs ? on.pairs(*f.st) : lora_pairs(*f.st, on.module, &wholes.back());
    files.push_back(std::move(f));
  }
  return apply_files(files, wholes, dynamic, on, tails);
}
LoraDone apply_loras(const LoraSet& set, bool dynamic, const LoraHooks& on, bool tails) { return apply_files(set.files(), {}, dynamic, on, tails); }

void LoraState::load(SafeTensors& st, const LoraNames& names) {
  set_ = LoraSet();
  if (!expected_.empty()) set_.open(expected_, names, st);
  set_.change(st);
  load_key_ = set_.load_key();
  small_key_ = set_.small_key();
}
std::unique_ptr<SafeTensors> LoraState::small_change(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic) {
  if (small_key_.empty() && active_loras(loras).empty()) return nullptr;
  const LoraSet& s = of(path, names, loras, dynamic);
  if (s.small_key() == small_key_) return nullptr;
  auto st = std::make_unique<SafeTensors>(path);
  s.change(*st);
  small_key_ = s.small_key();
  return st;
}
const LoraSet& LoraState::of(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic) {
  const std::vector<LoraSpec> a = dynamic ? loras : active_loras(loras);  // (dynamic: a request's strengths go by the number of its LoRA)
  if (a != next_specs_ || path != next_path_) {
    next_ = LoraSet();
    if (!a.empty()) next_.open(a, names, SafeTensors(path));
    next_specs_ = a;
    next_path_ = path;
  }
  return next_;
}
bool LoraState::needs_reload(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic) {
  if (is(loras, dynamic)) return false;
  if (merged_) return true;
  if (load_key_.empty() && active_loras(loras).empty()) return false;
  return of(path, names, loras, dynamic).load_key() != load_key_;
}
LoraDone LoraState::apply(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic, const LoraHooks& on) {
  specs_ = dynamic ? loras : active_loras(loras);
  dynamic_ = dynamic;
  kept_ = on.keep;
  merged_ = false;
  LoraDone done;
  if (specs_.empty()) return done;
  LoraSet s = of(path, names, loras, dynamic);
  next_specs_.clear();
  next_ = LoraSet();
  next_path_.clear();
  done = apply_loras(s, dynamic, on);
  set_ = std::move(s);
  merged_ = done.merged > 0;
  return done;
}
std::vector<float> LoraState::strengths_of(const std::vector<float>* s) const {
  if (!dynamic_) return {};
  if (s && !s->empty() && s->size() != specs_.size()) FAIL("%zu LoRA strengths for %zu loaded LoRAs", s->size(), specs_.size());
  std::vector<float> d;
  if (s && !s->empty()) d = *s;
  else
    for (auto& l : specs_) d.push_back(l.strength);
  d.push_back(1.f);
  return d;
}

}  // namespace korat
