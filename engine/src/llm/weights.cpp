#include "core/os.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "llm/drama.h"
#include "llm/weights.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "arch/kernels.h"
#include "core/parallel.h"
#include "core/gguf.h"
#include "models/lora_files.h"
#include "core/parallel.h"
#include "runtime/seg.h"
#include "device/gpu.h"
#include "runtime/datapath/shape.h"

namespace korat::llm {

using json = nlohmann::json;

static bool is_dir(const std::string& p) {
  std::error_code ec;
  return std::filesystem::is_directory(p, ec);
}
static bool exists(const std::string& p) {
  return pak::there(p);
}

static const char* const kTorchao = "._weight_qdata";  // (a matrix as torchao writes it, unsloth's fp8 files: its scales are ._weight_scale)

static std::string canon(const std::string& n) {
  static const char* pre[] = {"model.language_model.", "language_model.model.", "language_model.", "model.text_model.",
                              "text_encoders.lm.",  // (ACE-Music V1 Flash's planner, all parts in one file)
                              "model."};
  if (n.rfind("model.visual.", 0) == 0 || n.rfind("visual.", 0) == 0) return "";
  if (const size_t l = strlen(kTorchao); n.size() > l && n.compare(n.size() - l, l, kTorchao) == 0) return canon(n.substr(0, n.size() - l) + ".weight");
  for (const char* p : pre) {
    const size_t l = strlen(p);
    if (n.compare(0, l, p) == 0) {
      const std::string r = n.substr(l);
      return r == "embedding.weight" || r == "word_embeddings.weight" ? "embed_tokens.weight" : r;  // (Spark, Sarvam)
    }
  }
  return n;  // lm_head.weight, mtp.*
}

const std::vector<float>& fp8_values() {
  static const std::vector<float> table = [] {
    std::vector<float> v(256);
    for (int i = 0; i < 256; i++) {
      const int e = i >> 3 & 15, m = i & 7;
      const float a = (i & 127) == 127 ? NAN : e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
      v[i] = i & 128 ? -a : a;
    }
    return v;
  }();
  return table;
}

// The weights of a folder that have another name than the usual: the one list of files there, else the one safetensors file ("": none, or several)
static std::string only_weights(const std::string& dir) {
  std::vector<std::string> lists, files;
  for (auto& e : std::filesystem::directory_iterator(dir)) {
    const std::string p = pak::model_name(e.path().string()), n = std::filesystem::path(p).filename().string();
    auto ends = [&](const char* x) { const size_t l = strlen(x); return n.size() > l && n.compare(n.size() - l, l, x) == 0; };
    if (n.empty() || n[0] == '.') continue;
    if (ends(".safetensors.index.json")) lists.push_back(p);
    if (ends(".safetensors")) files.push_back(p);
  }
  return lists.size() == 1 ? lists[0] : lists.empty() && files.size() == 1 ? files[0] : "";
}

static const char* const kDrama = "audio_decoder.codebook_embeddings.weight";

Source::Source(const std::string& path, const std::string& with, const std::vector<LoraSpec>& loras) {
  std::vector<std::string> files;
  if (is_dir(path)) {
    dir_ = path;
    std::string ix = path + "/model.safetensors.index.json";
    if (!exists(ix) && !exists(path + "/model.safetensors")) ix = path + "/consolidated.safetensors.index.json";  // (Mistral's)
    std::string other;
    if (!exists(ix) && !exists(path + "/model.safetensors") && !exists(path + "/consolidated.safetensors")) {
      other = only_weights(path);
      if (other.size() > 5 && other.compare(other.size() - 5, 5, ".json") == 0) ix = other;
    }
    if (exists(ix)) {
      std::ifstream f(ix);
      json j = json::parse(f);
      std::map<std::string, int> seen;
      for (auto& [k, v] : j["weight_map"].items())
        if (k.size() > 8 && k.compare(k.size() - 8, 8, ".qweight") == 0) { files.push_back(ix); break; }  // (GPTQ: a weight's parts lie in several files, drama_files.cpp puts them together)
      if (!loras.empty() && j["weight_map"].contains(kDrama)) files.assign(1, ix);  // (one table of the linears and what changes them)
      if (!files.empty()) j["weight_map"].clear();
      for (auto& [k, v] : j["weight_map"].items()) {
        const std::string fn = v.get<std::string>();
        if (!seen.count(fn)) {
          seen[fn] = (int)files.size();
          files.push_back(path + "/" + fn);
        }
      }
    } else if (exists(path + "/model.safetensors")) {
      files.push_back(path + "/model.safetensors");
    } else if (exists(path + "/consolidated.safetensors")) {
      files.push_back(path + "/consolidated.safetensors");
    } else if (!other.empty()) {
      files.push_back(other);
    } else {
      for (auto& e : std::filesystem::directory_iterator(path))  // one GGUF file (its pictures' encoder apart)
        if (const std::filesystem::path p = pak::model_name(e.path().string()); p.extension() == ".gguf" && p.filename().string().find("mmproj") == std::string::npos && p.filename().string().rfind("mtp-", 0)) files.push_back(p.string());
      if (files.size() != 1) FAIL("%s: no model.safetensors(.index.json), and %zu GGUF files", path.c_str(), files.size());
    }
  } else {
    single_ = path;
    dir_ = path.substr(0, os::last_sep(path));
    files.push_back(path);
  }
  for (auto& fn : files) {
    if (!exists(fn)) FAIL("missing shard %s", fn.c_str());
    files_.push_back(std::make_unique<SafeTensors>(fn));
    if (files.size() == 1) drama_forms(*files_.back(), with, config_path());
    if (!loras.empty() && files.size() == 1 && files_.back()->has(kDrama)) drama_loras(*files_.back(), loras), merged_ = true;
    const int fi = (int)files_.size() - 1;
    for (auto& [name, ti] : files_.back()->all()) {
      std::string c = canon(name);
      if (c.empty()) continue;
      map_[c] = {fi, name};
    }
  }
  if (gguf() && gguf()->meta("general.architecture") == "nemochonk") add_mtp();
  if (gguf())
    for (auto it = map_.begin(); it != map_.end();) {
      const std::string n = it->first;
      const bool w = n.size() > 12 && n.compare(n.size() - 12, 12, ".weight_gain") == 0, e = n.size() > 10 && n.compare(n.size() - 10, 10, "_proj_gain") == 0;
      if (!w && !e) { ++it; continue; }
      const std::vector<float> v = host_f32(*this, n);
      const std::string of = n.substr(0, n.size() - 5);
      if (v.size() != 1 && !(e && map_.count(of) && info(of).shape.size() == 3 && (int64_t)v.size() == info(of).shape[0])) FAIL("%s: %zu scales", n.c_str(), v.size());
      gains_[of] = v;
      it = map_.erase(it);
    }
  if (!dir_.empty() && exists(dir_ + "/x16.json")) {
    std::ifstream f(dir_ + "/x16.json");
    json j = json::parse(f);
    for (auto& [k, v] : j.items()) {
      std::string c = canon(k);
      if (!c.empty()) x16_[c] = dir_ + "/" + v.get<std::string>();
    }
  }
  if (!gguf()) find_forms();
  find_coded();
  LOGI("llm source %s: %zu files, %zu tensors, %zu x16 tensors", path.c_str(), files_.size(), map_.size(), x16_.size());
}

// A next-token layer in a file of its own beside a GGUF file, as people publish it (mtp-*.gguf, there or in a folder mtp): what the model's file does not have itself
void Source::add_mtp() {
  if (map_.count("mtp.linear.weight")) return;
  std::vector<std::string> v;
  std::error_code ec;
  const std::string at = dir_.empty() ? "." : dir_;
  for (const std::string& d : {at, at + "/mtp", at + "/../mtp", at + "/.."})  // (a file in parts lies in a folder below the others)
    for (auto& e : std::filesystem::directory_iterator(d, ec)) {
      const std::filesystem::path p = pak::model_name(e.path().string());
      if (p.filename().string().rfind("mtp-", 0) == 0 && p.extension() == ".gguf") v.push_back(p.string());
    }
  std::sort(v.begin(), v.end());
  for (const std::string& f : v) {
    auto st = std::make_unique<SafeTensors>(f);
    auto of = [](const SafeTensors& m) {  // (the shape of the model it is for: folders hold more than one)
      auto num = [&](const char* k) { return std::stoi(m.meta(std::string("nemochonk.") + k, "0")); };
      return std::vector<int>{num("embedding_length"), num("block_count") - num("nextn_predict_layers"), num("expert_count"), num("vocab_size")};
    };
    if (st->meta("general.architecture") != "nemochonk" || of(*st) != of(*gguf())) continue;
    const int fi = (int)files_.size();
    for (auto& [name, ti] : st->all())
      if (const std::string c = canon(name); !c.empty()) map_.emplace(c, std::pair<int, std::string>{fi, name});
    files_.push_back(std::move(st));
    LOGI("next-token layer: %s", f.c_str());
    return;
  }
}

std::shared_ptr<const StoredForm> Source::expert_form(const std::string& name) const {
  return StoredForm::of(name, [&](const std::string& x, const SafeTensors** in) -> const TInfo* {
    auto it = map_.find(x);
    if (it == map_.end()) return nullptr;
    return *in = files_[it->second.first].get(), (*in)->find(it->second.second);
  }, told_);
}

// (experts have loaders of their own, which read those parts by their names: expert_form)
void Source::find_forms() {
  if (const std::string cp = config_path(); !cp.empty() && exists(cp)) {
    const json j = json::parse(std::ifstream(cp), nullptr, false);
    const json* q = j.is_object() && j.contains("quantization_config") ? &j["quantization_config"] : nullptr;
    if (!q && j.is_object() && j.contains("text_config") && j["text_config"].is_object() && j["text_config"].contains("quantization_config")) q = &j["text_config"]["quantization_config"];
    if (q && q->is_object()) {
      auto yes = [&](const char* k, bool def) { return q->contains(k) && (*q)[k].is_boolean() ? (*q)[k].get<bool>() : def; };
      auto text = [&](const char* k) { return q->contains(k) && (*q)[k].is_string() ? (*q)[k].get<std::string>() : std::string(); };
      told_ = {yes("sym", true), text("quant_method") == "gptq" && text("checkpoint_format") != "gptq_v2"};
    }
  }
  const auto ends = [](const std::string& n, const char* e) { const size_t k = strlen(e); return n.size() > k && n.compare(n.size() - k, k, e) == 0; };
  std::vector<std::string> names;
  for (auto& [n, at] : map_) {
    if (n.find(".experts.") != std::string::npos) continue;
    if (ends(n, ".qweight")) names.push_back(n.substr(0, n.size() - 7) + "weight");
    else if (ends(n, ".weight") || ends(n, ".weight_packed")) names.push_back(ends(n, ".weight") ? n : n.substr(0, n.size() - 7));
  }
  for (const std::string& n : names) {
    std::string codes;
    const auto f = StoredForm::of(n, [&](const std::string& x, const SafeTensors** in) -> const TInfo* {
      auto it = map_.find(x);
      if (it == map_.end()) return nullptr;
      if (codes.empty()) codes = x;
      return *in = files_[it->second.first].get(), (*in)->find(it->second.second);
    }, told_);
    if (!f || (f->kind == StoredForm::Words4 && has(kDrama))) continue;  // (Drama 3's keep the way they have: find_coded)
    const auto [file, own] = map_.at(codes);
    const std::string as = codes == n ? own : own.substr(0, own.size() - 7) + (f->turned() ? "weight" : "");  // (its name in the file, "_packed" off, "qweight" as "weight")
    if (f->turned()) for (const char* e : {"qweight", "qzeros", "scales", "g_idx"}) map_.erase(n.substr(0, n.size() - 6) + e);
    SafeTensors& st = *files_[file];
    f->put16(st, as);
    for (const std::string& e : f->parts()) map_.erase(n + e);
    map_[n] = {file, as};
    if (f->blocks() >= 0 && f->K % gguf::info(f->blocks()).blck == 0) nf4_[n] = f->put_blocks(st, as + " (blocks)");
    forms_[n] = f;
  }
}

void Source::find_coded() {
  std::vector<std::string> packed, mx;
  const auto ends = [](const std::string& n, const char* e) { const size_t k = strlen(e); return n.size() > k && n.compare(n.size() - k, k, e) == 0; };
  for (auto& [n, at] : map_) {
    if (n.compare(0, 13, "vision_tower.") == 0) continue;  // (Muse Glimmer's encoder reads its own: tower.cpp)
    if (ends(n, ".weight_packed")) {
      if (n.find(".experts.") != std::string::npos && !has(kDrama) && expert_form(n.substr(0, n.size() - 7))) continue;  // (Moe::find_forms)
      packed.push_back(n.substr(0, n.size() - 7));
    }
    if (ends(n, ".weight") && info(n).dt == DT::F8E4M3 && has(n + "_scale") && info(n + "_scale").dt == DT::U8) mx.push_back(n);
  }
  for (const std::string& n : packed) {
    if (!has(n + "_scale") || info(n + "_scale").shape.size() != 2) FAIL("%s: packed weights without scales of columns", n.c_str());
    const TInfo &p = info(n + "_packed"), &c = info(n + "_scale");
    const std::vector<int64_t> shape{c.shape[0], c.shape[1] * 32};
    if (p.shape.size() != 2 || p.dt != DT::I32 || p.shape[0] != shape[0] || (p.shape[1] * 4 != shape[1] && p.shape[1] * 8 != shape[1]))
      FAIL("%s: packed weights with scales of another form than one to 32 columns", n.c_str());
    if (has(n + "_zero_point") && info(n + "_zero_point").shape != std::vector<int64_t>{(shape[0] + 7) / 8, shape[1] / 32}) FAIL("%s: zero points of another form than packed ones", n.c_str());
    map_[n] = map_.at(n + "_packed");
    coded_[n] = p;
    coded_[n].shape = shape;
  }
  for (const std::string& n : mx) {
    const TInfo &w = info(n), &c = info(n + "_scale");
    if (w.shape.size() != 2 || w.shape[1] % 32 || c.shape != std::vector<int64_t>{w.shape[0], w.shape[1] / 32}) FAIL("%s: fp8 weights with scales of another form than one to 32 columns", n.c_str());
    coded_[n] = w;
  }
  for (auto& [n, t] : coded_) t.dt = DT::BF16, t.nbytes = (size_t)(t.shape[0] * t.shape[1]) * 2;
}

// matrices of a few rows whose outputs decide about whole vectors (the gates of a linear attention, a router): the kernels take them in 16 bits
static bool gates(const std::string& part) {
  for (const char* e : {".in_proj_a", ".in_proj_b", ".in_proj_ba", ".mlp.gate", ".shared_expert_gate"})
    if (const size_t l = strlen(e); part.size() > l && part.compare(part.size() - l, l, e) == 0) return true;
  return false;
}

void Source::decode_nf4(bool all) {
  const std::string end = ".weight.absmax";
  std::vector<std::string> v;
  for (auto& [n, at] : map_)
    if (n.size() > end.size() && n.compare(n.size() - end.size(), end.size(), end) == 0) v.push_back(n.substr(0, n.size() - end.size()));
  for (const std::string& p : v) {
    const std::string n = p + ".weight", at = full(n);
    if (coded(n)) continue;
    const auto [N, K] = linear_nk(file(n), at.substr(0, at.size() - 7));
    TInfo t = info(n);
    if (!all && !gates(p)) {
      if (K % 64 || info(n + ".absmax").numel() != (int64_t)N * (K / 64)) continue;  // (another block size: decoded where it is used, models/layers.cpp)
      t.dt = DT::OTHER;
      t.gg = gguf::NF4;
      t.shape = {N, K};
      nf4_[n] = std::move(t);
      continue;
    }
    t.dt = DT::BF16;
    t.shape = {N, K};
    t.nbytes = (size_t)N * K * 2;
    coded_[n] = std::move(t);
  }
}

std::vector<float> Source::nf4_scales(const std::string& name) const {
  const std::string at = full(name);
  return nf4_absmax(file(name), at.substr(0, at.size() - 7));
}

void Source::adapt(const LoraSpec& l) {
  const std::string& path = l.path;
  const LoraSpec spec = with_config(l);
  const auto from = std::make_shared<SafeTensors>(path);  // (kept as long as the model reads its weights)
  SafeTensors& st = *from;
  std::vector<LoraPair> pairs;
  const auto end = [](const std::string& n, const char* e) { return n.size() > 2 && n.compare(n.size() - 2, 2, e) == 0; };
  float alpha = -1.f;
  if (st.metadata().count("alpha")) alpha = std::stof(st.metadata().at("alpha"));
  for (auto& [n, t] : st.all()) {
    if (!end(n, "/A")) continue;
    if (n.rfind("lora.", 0) == 0 && st.has(n.substr(5))) continue;  // (a GGUF file's tensor, under its other name too)
    LoraPair p{n.substr(0, n.size() - 2), n, n.substr(0, n.size() - 2) + "/B", alpha > 0.f ? alpha : (float)t.shape.at(0)};
    std::replace(p.module.begin(), p.module.end(), '/', '.');
    if (p.module.rfind("layers.", 0) != 0) p.module = "layers." + p.module;
    pairs.push_back(std::move(p));
  }
  if (pairs.empty())
    pairs = lora_pairs(st, [](std::string m) {
      for (const char* p : {"model.language_model.", "language_model.model.", "model."}) if (m.rfind(p, 0) == 0) return m.substr(strlen(p));
      return m;
    }, nullptr);
  int n = 0;
  for (const LoraPair& p : pairs) {
    const std::string to = p.module + ".weight";
    if (p.a.empty() || p.b.empty() || !has(to) || !st.has(p.a) || !st.has(p.b)) FAIL("%s: %s goes with no matrix of the model", path.c_str(), p.module.c_str());
    const TInfo &w = info(to), &a = st.info(p.a), &b = st.info(p.b);
    if (a.shape.size() != 2 || b.shape != std::vector<int64_t>{w.shape.at(0), a.shape[0]} || a.shape[1] != w.shape.at(1)) FAIL("%s: %s has another shape than the model's", path.c_str(), p.module.c_str());
    if (!coded(to) && w.dt != DT::BF16 && w.dt != DT::F32 && (w.gg < 0 || turn(to))) FAIL("%s: its changes are for weights in 16 bits, not for this file's", path.c_str());
    const std::string f = full(to);
    const_cast<SafeTensors&>(file(to)).change(f.substr(0, f.size() - 7), {from, p.a, p.b, spec.strength * p.alpha / (float)a.shape[0]});  // (changed() finds it by the same name)
    n++;
    if (!coded(to)) {  // (added where such matrices are decoded, coded_rows16, whatever file it is in: a GGUF file's sums are a safetensors file's, bit for bit)
      TInfo c = w;
      c.dt = DT::BF16;
      c.gg = -1;
      c.nbytes = (size_t)(w.shape[0] * w.shape[1]) * 2;
      coded_[to] = std::move(c);
    }
  }
  if (!n) FAIL("%s: nothing to change a model by", path.c_str());
  LOGI("%s (x%.2f): changes %d matrices", path.c_str(), spec.strength, n);
}

namespace {
// s += f x, every product and sum rounded once, as the card has it
#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) void fused_avx2(float* s, float f, const float* x, int64_t n) {
  for (int64_t k = 0; k < n; k++) s[k] = __builtin_fmaf(f, x[k], s[k]);
}
#endif
void add_times(float* s, float f, const float* x, int64_t n) {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2")) return fused_avx2(s, f, x, n);
#endif
  for (int64_t k = 0; k < n; k++) s[k] = std::fma(f, x[k], s[k]);
}
// What LoRAs add to a matrix that is decoded here: v (row n, fp32) += B (s A), summed by itself in fp32 (as kern::lora_merge does it for matrices that are there in bf16: load_linear_placed)
class Lows {
 public:
  Lows(const std::vector<SafeTensors::Adapter>* all, const std::string& what, int64_t K) : K_(K) {
    if (all)
      for (const SafeTensors::Adapter& a : *all) {
        if (!a.plain()) FAIL("%s: a LoRA of a kind that is not added to such a file (low-rank pairs are)", what.c_str());
        l_.push_back({a.from->to_f32(a.a), a.from->to_f32(a.b), a.scale, a.rows});
      }
  }
  void add(int64_t n, float* v) const {
    if (l_.empty()) return;
    std::vector<float> sum((size_t)K_, 0.f);
    for (const Low& l : l_) {
      const int64_t r = (int64_t)l.a.size() / K_, at = l.rows ? (*l.rows)[(size_t)n] : n;
      if (at < 0) continue;
      const float* const b = &l.b[(size_t)(at * r)];
      for (int64_t i = 0; i < r; i++) {
        const float f = l.scale * b[i];
        const float* const x = &l.a[(size_t)(i * K_)];
        if (f != 0.f) add_times(sum.data(), f, x, K_);
      }
    }
    for (int64_t k = 0; k < K_; k++) v[k] += sum[(size_t)k];
  }

 private:
  struct Low { std::vector<float> a, b; float scale; std::shared_ptr<const std::vector<int>> rows; };
  std::vector<Low> l_;
  int64_t K_;
};
}  // namespace

void Source::coded_rows16(const std::string& name, bool f16, uint16_t* out) const {
  const TInfo& t = coded_.at(name);
  const int64_t N = t.shape[0], K = t.shape[1], G = K / 32;
  const SafeTensors& f = file(name);
  const TInfo& raw = f.info(full(name));
  std::vector<uint8_t> w(raw.nbytes);
  f.read(raw, w.data());
  if (const std::string at = full(name); f.has(at + ".absmax")) {
    const std::vector<float> by = nf4_absmax(f, at.substr(0, at.size() - 7));
    const int64_t bs = N * K / (int64_t)by.size();
    const Lows lows(changed(name.substr(0, name.size() - 7)), name, K);
    return parallel_for(N, 8, [&](int64_t r) {
      std::vector<float> v((size_t)K);
      for (int64_t c = 0; c < K; c++) {
        const size_t i = (size_t)(r * K + c);
        v[c] = kNf4[w[i / 2] >> (i % 2 ? 0 : 4) & 15] * by[i / bs];  // (the first of two in the high half)
      }
      lows.add(r, v.data());
      for (int64_t c = 0; c < K; c++) out[(size_t)(r * K + c)] = f16 ? f2half(v[c]) : f2bf(v[c]);
    });
  }
  const bool blocks = raw.gg >= 0, plain = blocks || raw.dt == DT::BF16 || raw.dt == DT::F32, fp8 = raw.dt == DT::F8E4M3, four = !plain && !fp8 && raw.nbytes == (size_t)(N * K / 2);
  std::vector<float> scale;
  std::vector<uint8_t> zero;
  if (fp8) {
    const TInfo& c = info(name + "_scale");
    std::vector<uint8_t> e(c.nbytes);
    file(name + "_scale").read(file(name + "_scale").info(full(name + "_scale")), e.data());
    for (uint8_t x : e) scale.push_back(std::ldexp(1.f, (int)x - 127));
  } else if (!plain) {
    scale = file(name + "_scale").to_f32(full(name + "_scale"));
    if (has(name + "_zero_point")) {  // (four bits as well, eight rows of a group to a word)
      const TInfo& z = file(name + "_zero_point").info(full(name + "_zero_point"));
      zero.resize(z.nbytes);
      file(name + "_zero_point").read(z, zero.data());
      if (!four) FAIL("%s: zero points of 8-bit weights", name.c_str());
    }
  }
  const std::vector<float>& table = fp8_values();
  const Lows lows(changed(name.substr(0, name.size() - 7)), name, K);
  parallel_for(N, 8, [&](int64_t r) {
    std::vector<float> v((size_t)K);
    if (blocks) gguf::dequant_row(raw.gg, w.data() + (size_t)r * gguf::row_bytes(raw.gg, K), v.data(), K);
    for (int64_t c = 0; c < K && !blocks; c++) {
      const size_t i = (size_t)(r * K + c);
      if (plain) {
        v[c] = raw.dt == DT::BF16 ? bf2f(((const uint16_t*)w.data())[i]) : ((const float*)w.data())[i];
        continue;
      }
      if (fp8) v[c] = table[w[i]];
      else if (!four) v[c] = (float)((int)w[i] - 128);
      else {
        const int z = zero.empty() ? 8 : zero[(size_t)((r / 8 * G + c / 32) * 4 + r % 8 / 2)] >> (r % 2 * 4) & 15;
        v[c] = (float)((w[i / 2] >> (i % 2 * 4) & 15) - z);
      }
      v[c] *= scale[(size_t)(r * G + c / 32)];
    }
    lows.add(r, v.data());
    for (int64_t c = 0; c < K; c++) out[(size_t)(r * K + c)] = f16 ? f2half(v[c]) : f2bf(v[c]);
  });
}

const std::string& Source::x16_path(const std::string& name) const {
  auto it = x16_.find(name);
  if (it == x16_.end()) FAIL("x16 tensor %s not found", name.c_str());
  return it->second;
}
std::vector<std::string> Source::x16_names(const std::string& prefix) const {
  std::vector<std::string> v;
  for (auto it = x16_.lower_bound(prefix); it != x16_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it)
    v.push_back(it->first);
  return v;
}

const TInfo& Source::info(const std::string& name) const {
  if (auto c = coded_.find(name); c != coded_.end()) return c->second;
  auto it = map_.find(name);
  if (it == map_.end()) FAIL("tensor %s not found", name.c_str());
  return files_[it->second.first]->info(it->second.second);
}
const SafeTensors& Source::file(const std::string& name) const {
  auto it = map_.find(name);
  if (it == map_.end()) FAIL("tensor %s not found", name.c_str());
  return *files_[it->second.first];
}
std::string Source::full(const std::string& name) const {
  auto it = map_.find(name);
  if (it == map_.end()) FAIL("tensor %s not found", name.c_str());
  return it->second.second;
}
std::string Source::part_of(const std::string& n) {
  for (const char* q : {".weight_scale_2", ".weight_scale", ".weight_scale_inv", ".weight_offset", ".weight_min", ".weight_packed", ".weight_gain", ".scale_weight", ".input_scale", ".comfy_quant",
                        ".weight_s_rel", ".weight_s_channel", ".weight_codebook", "._weight_scale", "._weight_zero_point"}) {
    const size_t k = strlen(q);
    if (n.size() > k && n.compare(n.size() - k, k, q) == 0) return n.substr(0, n.size() - k) + ".weight";
  }
  if (const size_t at = n.find(".weight."); at != std::string::npos) return n.substr(0, at + 7);  // (bitsandbytes' absmax, quant_map ..)
  return n;
}

std::vector<std::string> Source::names() const {
  std::vector<std::string> v;
  for (auto& [k, _] : map_) {
    if (const size_t at = k.find(".weight."); at != std::string::npos && has(k.substr(0, at + 7) + ".absmax")) continue;  // (what bitsandbytes keeps beside a matrix is that matrix's)
    v.push_back(k);
  }
  return v;
}
void Source::rename(const std::function<std::string(const std::string&)>& to) {
  std::map<std::string, std::pair<int, std::string>> m;
  for (auto& [k, v] : map_)
    if (!m.emplace(to(k), v).second) FAIL("%s: two tensors of one name", k.c_str());
  map_ = std::move(m);
  for (auto* c : {&coded_, &nf4_}) {
    std::map<std::string, TInfo> o;
    for (auto& [k, v] : *c) o[to(k)] = v;
    *c = std::move(o);
  }
  decltype(forms_) f;
  for (auto& [k, v] : forms_) f[to(k)] = v;
  forms_ = std::move(f);
  std::map<std::string, std::string> x;
  for (auto& [k, v] : x16_) x[to(k)] = v;
  x16_ = std::move(x);
}

int Source::add(const std::string& path, const std::string& prefix) {
  if (!exists(path)) FAIL("%s: no such file", path.c_str());
  auto st = std::make_unique<SafeTensors>(path);
  if (st->is_gguf() != files_[0]->is_gguf()) FAIL("%s: a file of another kind than the model", path.c_str());
  int n = 0;
  for (auto& [name, ti] : st->all()) {
    const std::string c = canon(name);
    if (c.compare(0, prefix.size(), prefix) != 0) continue;
    map_[c] = {(int)files_.size(), name};
    n++;
  }
  files_.push_back(std::move(st));
  return n;
}
void Source::view(const View& of) {
  map_.clear();
  for (size_t f = 0; f < files_.size(); f++)
    for (auto& [name, own] : of(*files_[f])) map_[name] = {(int)f, own};
}
void Source::over(const std::string& name, const std::string& path, const std::string& its) {
  auto it = std::find_if(files_.begin(), files_.end(), [&](auto& f) { return f->path() == path; });
  if (it == files_.end()) files_.push_back(std::make_unique<SafeTensors>(path)), it = files_.end() - 1;
  map_[name] = {(int)(it - files_.begin()), its};
  coded_.erase(name), nf4_.erase(name), forms_.erase(name);
}
std::string Source::config_path() const {
  if (files_.size() == 1 && !files_[0]->meta("korat.config").empty()) return files_[0]->meta("korat.config");  // (the text itself: load_config takes either)
  const std::string p = dir_ + "/config.json", q = dir_ + "/params.json";
  return exists(p) ? p : exists(q) ? q : "";
}

std::shared_ptr<const std::vector<int>> swiglu_map(int F) {
  auto m = std::make_shared<std::vector<int>>(2 * F);
  for (int f = 0; f < F; f++) {
    (*m)[f] = (f / 16) * 32 + f % 16;
    (*m)[F + f] = (f / 16) * 32 + 16 + f % 16;
  }
  return m;
}

static std::string strip_weight(const std::string& n) {
  if (const size_t l = strlen(kTorchao); n.size() > l && n.compare(n.size() - l, l, kTorchao) == 0) return n.substr(0, n.size() - l);
  return n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0 ? n.substr(0, n.size() - 7) : n;
}

std::vector<int64_t> Source::shape(const std::string& name) const {
  if (const TInfo* const q = nf4(name)) return q->shape;
  const TInfo& t = info(name);
  if (t.dt != DT::I8 || t.shape.size() != 2) return t.shape;
  const auto [N, K] = linear_nk(file(name), strip_weight(full(name)));
  return {N, K};
}

// NVFP4 of ModelOpt (models/layers.cpp nvfp4_plain) whose scales lie in another shard than the weight: no single file tells what it is
static bool nvfp4_apart(const Source& s, const std::string& name) {
  if (s.info(name).dt != DT::U8 || !s.has(name + "_scale") || !s.has(name + "_scale_2")) return false;
  const SafeTensors* f = &s.file(name);
  return &s.file(name + "_scale") != f || &s.file(name + "_scale_2") != f;
}
static void decode_nvfp4(const Source& s, const std::string& name, std::vector<uint16_t>& to) {
  const TInfo& t = s.info(name);
  const std::vector<float> scale = host_f32(s, name + "_scale"), top = host_f32(s, name + "_scale_2");
  const int64_t R = t.shape.at(0), C = t.shape.at(1) * 2;
  if (C % 16 || (int64_t)scale.size() != R * (C / 16) || top.size() != 1) FAIL("%s: %zu scales", name.c_str(), scale.size());
  static const float e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  std::vector<uint8_t> raw(t.nbytes);
  s.file(name).read(s.file(name).info(s.full(name)), raw.data());
  to.resize((size_t)(R * C));
  parallel_for(R, 8, [&](int64_t r) {
    for (int64_t c = 0; c < C; c++) {  // (the scales multiplied first, as k_decode_weight does)
      const uint8_t b = raw[(size_t)((r * C + c) / 2)];
      to[(size_t)(r * C + c)] = f2bf(e2m1[c & 1 ? b >> 4 : b & 15] * (top[0] * scale[(size_t)(r * (C / 16) + c / 16)]));
    }
  });
}

// fp8 with a scale for each block of 128 x 128 (`weight_scale_inv`), for each row, or one (ComfyUI's, torchao's), as bf16 rows. to: [rows][cols]
static void decode_fp8(const Source& s, const std::string& name, std::vector<uint16_t>& to) {
  if (s.info(name).dt == DT::U8) return decode_nvfp4(s, name, to);
  const TInfo& t = s.info(name);
  const int64_t R = t.shape.at(0), C = t.shape.at(1), sb = (C + 127) / 128;
  std::vector<float> scale;
  const bool blocks = s.has(name + "_scale_inv");
  if (blocks) scale = host_f32(s, name + "_scale_inv");
  const std::string of = strip_weight(name);
  for (const char* k : {".weight_scale", ".scale_weight", "._weight_scale"})
    if (!blocks && s.has(of + k)) scale = host_f32(s, of + k);
  if (!blocks && scale.size() <= 1) scale.assign((size_t)R, scale.empty() ? 1.f : scale[0]);
  if ((int64_t)scale.size() != (blocks ? (R + 127) / 128 * sb : R)) FAIL("%s: %zu scales", name.c_str(), scale.size());
  const std::vector<float>& table = fp8_values();
  std::vector<uint8_t> raw(t.nbytes);
  s.file(name).read(s.file(name).info(s.full(name)), raw.data());
  to.resize((size_t)(R * C));
  parallel_for(R, 8, [&](int64_t r) {
    for (int64_t c = 0; c < C; c++) to[(size_t)(r * C + c)] = f2bf(table[raw[(size_t)(r * C + c)]] * scale[(size_t)(blocks ? r / 128 * sb + c / 128 : r)]);
  });
}

// bitsandbytes' NF4 (Source::nf4) as bf16 rows, and what lies beside such a matrix in a stack
static void decode_any(const Source& s, const std::string& name, std::vector<uint16_t>& to) {
  const TInfo* const q = s.nf4(name);
  if (q && q->gg == gguf::NF4) {
    const std::vector<float> by = s.nf4_scales(name);
    const int64_t N = q->shape[0], K = q->shape[1];
    std::vector<uint8_t> w((size_t)(N * K / 2));
    s.file(name).read(s.file(name).info(s.full(name)), w.data());
    to.resize((size_t)(N * K));
    return parallel_for(N, 8, [&](int64_t r) {
      for (size_t i = (size_t)(r * K), e = i + (size_t)K; i < e; i++) to[i] = f2bf(kNf4[w[i / 2] >> (i % 2 ? 0 : 4) & 15] * by[i / 64]);  // (the first of two in the high half)
    });
  }
  const DT dt = s.info(name).dt;
  if (dt == DT::F8E4M3 || dt == DT::U8) return decode_fp8(s, name, to);
  const std::vector<float> v = host_f32(s, name);
  to.resize(v.size());
  for (size_t i = 0; i < v.size(); i++) to[i] = f2bf(v[i]);
}

// matrices the loader of all others does not read, or not with what merged adapters change of them: as bf16 ones in a file of nothing else
static Linear load_decoded(const Source& s, const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place) {
  static std::atomic<int> count{0};
  const std::string path = (std::filesystem::temp_directory_path() / strf("korat-%lld-%d.safetensors", (long long)std::chrono::steady_clock::now().time_since_epoch().count(), count++)).string();
  {
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = 8;
    f.write((const char*)&n, 8).write("{}      ", 8);
    if (!f.good()) FAIL("cannot write %s", path.c_str());
  }
  Linear L;
  {
    SafeTensors st(path);
    std::vector<std::string> names;
    for (size_t i = 0; i < parts.size(); i++) {
      auto v = std::make_shared<std::vector<uint16_t>>();
      decode_any(s, parts[i] + ".weight", *v);
      TInfo t;
      names.push_back(strf("p%zu", i));
      t.name = names.back() + ".weight";
      t.gg = gguf::BF16;
      t.shape = {s.shape(parts[i] + ".weight")[0], 0};
      t.shape[1] = (int64_t)v->size() / t.shape[0];
      t.nbytes = v->size() * 2;
      st.make(t, [v](size_t off, size_t n, uint8_t* dst) { memcpy(dst, (const uint8_t*)v->data() + off, n); });
      if (const auto* const ad = s.changed(parts[i])) for (const SafeTensors::Adapter& a : *ad) st.change(names.back(), a);
    }
    L = load_linear_placed(st, names, conv, false, place);
    sync();
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return L;
}

// a whole matrix of a GGUF file as published, fp32
static void gguf_rows32(const Source& s, const std::string& name, float* out) {
  const std::vector<float> x = s.file(name).to_f32(s.full(name));
  const TInfo& t = s.info(name);
  const int64_t K = t.shape.back(), N = (int64_t)x.size() / K;
  const Source::Turn* const u = s.turn(name);
  parallel_ranges(N, std::max<int64_t>(1, (1 << 18) / K), [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) {
      const float* const v = &x[(size_t)(u && !u->rows.empty() ? u->rows[i] : i) * K];
      if (u && u->unit) for (size_t c = 0; c < u->cols.size(); c++) std::copy_n(v + (size_t)u->cols[c] * u->unit, u->unit, out + i * K + c * u->unit);
      else std::copy_n(v, K, out + i * K);
    }
  });
}

void gguf_rows16(const Source& s, const std::string& name, int64_t r0, int64_t n, bool f16, uint16_t* out, int64_t at, bool one) {
  const TInfo& t = s.info(name);
  const SafeTensors& f = s.file(name);
  const int64_t K = t.shape.back(), N = t.shape.size() > 1 ? t.shape[t.shape.size() - 2] : 1;
  if (t.gg < 0 || t.gg_row || r0 + n > N) FAIL("%s: rows %lld + %lld of a GGUF tensor", name.c_str(), (long long)r0, (long long)n);
  const size_t rb = gguf::row_bytes(t.gg, K);
  const uint8_t* const d = f.data(t) + (size_t)at * N * rb;
  const Source::Turn* const u = s.turn(name);
  const float gain = s.gain(name, at);
  auto run = [&](int64_t a, int64_t b) {
    std::vector<float> v(K);
    for (int64_t i = a; i < b; i++) {
      gguf::dequant_row(t.gg, d + (size_t)(u && !u->rows.empty() ? u->rows[r0 + i] : r0 + i) * rb, v.data(), K);
      if (gain != 1.f) for (float& x : v) x *= gain;
      uint16_t* const o = out + i * K;
      auto put = [&](int64_t from, int64_t to, int64_t m) {
        for (int64_t k = 0; k < m; k++) o[to + k] = f16 ? f2half(v[from + k]) : f2bf(v[from + k]);
      };
      if (u && u->unit) for (size_t c = 0; c < u->cols.size(); c++) put((int64_t)u->cols[c] * u->unit, (int64_t)c * u->unit, u->unit);
      else put(0, 0, K);
    }
  };
  if (one) run(0, n);
  else parallel_ranges(n, std::max<int64_t>(1, (1 << 18) / K), run);
}

// parts of a GGUF file through 16-bit rows on the host, stored as `conv` says
static Linear gguf_lin(const Source& s, const std::string& part, const WConv& conv) {
  const TInfo& t = s.info(part + ".weight");
  if (t.shape.size() != 2 && t.shape.size() != 1) FAIL("%s.weight has %zu dimensions", part.c_str(), t.shape.size());
  const bool f16 = conv.to == WT::F16;
  const int64_t K = t.shape.back(), N = t.shape.size() == 2 ? t.shape[0] : 1;
  std::vector<uint16_t> h((size_t)N * K);
  if (const std::vector<SafeTensors::Adapter>* const ad = s.changed(part)) {  // W + s B A, rounded once
    std::vector<float> v((size_t)N * K);
    gguf_rows32(s, part + ".weight", v.data());
    const Lows lows(ad, part, K);
    parallel_ranges(N, std::max<int64_t>(1, (1 << 18) / K), [&](int64_t n0, int64_t n1) {
      for (int64_t n = n0; n < n1; n++) lows.add(n, &v[(size_t)(n * K)]);
    });
    for (size_t i = 0; i < h.size(); i++) h[i] = f16 ? f2half(v[i]) : f2bf(v[i]);
    return linear_of_rows(h.data(), f16, (int)N, (int)K, conv);
  }
  gguf_rows16(s, part + ".weight", 0, N, f16, h.data());
  return linear_of_rows(h.data(), f16, (int)N, (int)K, conv);
}

static Linear coded_lin(const Source& s, const std::string& part, const WConv& conv) {
  const TInfo& t = s.info(part + ".weight");
  const bool f16 = conv.to == WT::F16;
  std::vector<uint16_t> h((size_t)(t.shape[0] * t.shape[1]));
  s.coded_rows16(part + ".weight", f16, h.data());
  return linear_of_rows(h.data(), f16, (int)t.shape[0], (int)t.shape[1], conv);
}

Linear load_lin(const Source& s, const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place) {
  if (!s.gguf() && gates(parts[0]) && s.info(parts[0] + ".weight").dt == DT::F8E4M3) return load_decoded(s, parts, conv, place);  // (files whose every matrix is fp8)
  if (s.info(parts[0] + ".weight").dt == DT::F8E4M3 && s.has(parts[0] + ".weight_scale_inv")) return load_decoded(s, parts, conv, place);
  for (auto& p : parts)
    if (const TInfo* const q = s.nf4(p + ".weight"); q && q->gg == gguf::NF4 && s.changed(p)) return load_decoded(s, parts, conv, place);
  for (auto& p : parts)
    if (nvfp4_apart(s, p + ".weight")) {
      for (auto& q : parts) if (s.info(q + ".weight").dt != DT::U8) FAIL("%s: NVFP4 beside another format, in shards", q.c_str());
      return load_decoded(s, parts, conv, place);
    }
  const SafeTensors* f0 = &s.file(parts[0] + ".weight");
  bool same = true;
  bool coded = false;
  for (auto& p : parts) same &= &s.file(p + ".weight") == f0, coded |= s.coded(p + ".weight");
  std::vector<std::string> full;
  for (auto& p : parts) full.push_back(strip_weight(s.full(p + ".weight")));
  if (same && !s.gguf() && !coded) return load_linear_placed(*f0, full, conv, false, place);
  // parts in different shards: convert each, stack, then place with a row gather
  std::vector<Linear> ls;
  RowPlace rows;
  rows.rows = true;
  for (size_t i = 0; i < parts.size(); i++) ls.push_back(s.coded(parts[i] + ".weight") ? coded_lin(s, parts[i], conv) : s.gguf() ? gguf_lin(s, parts[i], conv) : load_linear_placed(s.file(parts[i] + ".weight"), {full[i]}, conv, false, rows));
  Linear L;
  L.K = ls[0].K;
  L.wt = ls[0].wt;
  L.group = ls[0].group;
  for (auto& l : ls) {
    if (l.K != L.K || l.wt != L.wt || l.group != L.group || l.ldw) FAIL("%s: parts differ", parts[0].c_str());
    L.N += l.N;
  }
  const size_t rb = (size_t)L.K * kern::dt_bits(L.wt) / 8;
  DBuf cat((size_t)L.N * rb, false), cs;
  if (L.quantized()) cs = DBuf((size_t)L.N * 4, false);
  int64_t row = 0;
  for (auto& l : ls) {
    HIP_CHECK(hipMemcpyAsync(cat.as<uint8_t>() + row * rb, l.w.get(), (size_t)l.N * rb, hipMemcpyDeviceToDevice, st_main()));
    if (L.quantized()) HIP_CHECK(hipMemcpyAsync(cs.as<float>() + row, l.ws.get(), (size_t)l.N * 4, hipMemcpyDeviceToDevice, st_main()));
    row += l.N;
  }
  std::shared_ptr<const std::vector<int>> map = place.map;
  if (place.kind == RowPlace::Swiglu) {
    if (ls.size() != 2 || ls[0].N != ls[1].N) FAIL("%s: swiglu needs two equal parts", parts[0].c_str());
    map = swiglu_map(ls[0].N);
  }
  L.use = place.use;
  L.wl = sched::weight_layout(place.use, L.wt, (int64_t)rb, (s.gguf() || coded || device::nvidia()) && conv.act ? act_for(L.wt, *conv.act) : L.wt);
  if (place.rows || (kern::lay_steps(L.wl) && !datapath::can_shape(L.wl, L.N, rb, nullptr))) L.wl = kern::Layout::Rows;
  if (kern::dt_bits(L.wt) == 16 && !sched::llm_w16_frag_rows(L.N)) L.wl = kern::Layout::Rows;  // (odd row counts)
  if (map || L.wl != kern::Layout::Rows) {
    DBuf dinv;
    if (map) {
      std::vector<int> inv(L.N);
      for (int r = 0; r < L.N; r++) inv[(*map)[r]] = r;
      dinv = upload(inv);
    }
    DBuf g((size_t)kern::lay_bytes(L.wl, L.N, (int64_t)rb), false);
    datapath::shape_device(g.get(), L.wl, cat.get(), L.N, rb, dinv.as<int>(), st_main());
    cat = std::move(g);
    if (L.quantized() && map) {
      DBuf gs((size_t)L.N * 4, false);
      kern::gather_rows(cs.get(), gs.get(), dinv.as<int>(), L.N, 4, st_main());
      cs = std::move(gs);
    }
  }
  sync();
  L.w = std::move(cat);
  L.ws = std::move(cs);
  return L;
}

void pad_rows(Linear& L, int mult) {
  if (L.N % mult == 0) return;
  if (L.wl != kern::Layout::Rows) FAIL("pad_rows: %d rows laid out as fragments", L.N);
  const int N2 = (L.N + mult - 1) / mult * mult;
  const size_t rb = (size_t)L.wld() * kern::dt_bits(L.wt) / 8;
  DBuf w((size_t)N2 * rb, false);
  HIP_CHECK(hipMemsetAsync(w.get(), 0, w.size(), st_main()));
  HIP_CHECK(hipMemcpyAsync(w.get(), L.wp(), (size_t)L.N * rb, hipMemcpyDeviceToDevice, st_main()));
  if (L.quantized()) {
    std::vector<float> ones(N2, 1.f);
    DBuf ws = upload(ones, false);
    HIP_CHECK(hipMemcpyAsync(ws.get(), L.ws.get(), (size_t)L.N * 4, hipMemcpyDeviceToDevice, st_main()));
    sync();
    L.ws = std::move(ws);
  }
  sync();
  L.w = std::move(w);
  L.wext = nullptr;
  L.N = N2;
}

void frag_linear(Linear& L) {
  const size_t rb = (size_t)L.K * kern::dt_bits(L.wt) / 8;
  if (L.low || L.wl != kern::Layout::Rows || L.wld() != L.K || L.N % 8 || L.bias || !rt::seg_enabled() || !kern::lay_ok(kern::Layout::Frag, (int64_t)rb) ||
      sched::weight_layout(sched::WeightUse::Llm, L.wt, 4096, L.wt) != kern::Layout::Frag) return;  // (rows of any length: the hyper-connections' int4 rows have 128 or 160 bytes)
  DBuf g((size_t)kern::lay_bytes(kern::Layout::Frag, L.N, (int64_t)rb), false);
  datapath::shape_device(g.get(), kern::Layout::Frag, L.wp(), L.N, rb, nullptr, st_main());
  sync();
  L.w = std::move(g);
  L.wext = nullptr;
  L.wl = kern::Layout::Frag;
  L.use = L.N <= 384 ? sched::WeightUse::LlmNarrow : sched::WeightUse::Llm;
}

// The module for NVIDIA cards: a decoder's linear that was filled up with rows after lin_as_is, into the layout the kernels there read under activations of type xt (sched::weight_layout)
void step_linear(Linear& L, WT xt) {
  const size_t rb = (size_t)L.K * kern::dt_bits(L.wt) / 8;
  if (L.low || L.packed() || L.wl != kern::Layout::Rows || L.wld() != L.K || L.bias) return;
  const kern::Layout wl = sched::weight_layout(sched::WeightUse::Llm, L.wt, (int64_t)rb, xt);
  L.use = sched::WeightUse::Llm;
  if (!kern::lay_steps(wl) || !datapath::can_shape(wl, L.N, rb, nullptr)) return;
  DBuf g((size_t)kern::lay_bytes(wl, L.N, (int64_t)rb), false);
  datapath::shape_device(g.get(), wl, L.wp(), L.N, rb, nullptr, st_main());
  sync();
  L.w = std::move(g);
  L.wext = nullptr;
  L.wl = wl;
}

std::vector<float> host_f32(const Source& s, const std::string& name) {
  std::vector<float> v = s.file(name).to_f32(s.full(name));
  if (const float g = s.gain(name); g != 1.f) for (float& x : v) x *= g;
  const Source::Turn* u = s.turn(name);
  if (!u || u->rows.empty()) return v;
  const size_t K = v.size() / u->rows.size();
  if (K * u->rows.size() != v.size() || u->unit) FAIL("%s: %zu values for %zu rows", name.c_str(), v.size(), u->rows.size());
  std::vector<float> o(v.size());
  for (size_t r = 0; r < u->rows.size(); r++) memcpy(&o[r * K], &v[(size_t)u->rows[r] * K], K * 4);
  return o;
}

DBuf load_vec(const Source& s, const std::string& name, float add) {
  auto v = host_f32(s, name);
  if (add != 0.f)
    for (auto& x : v) x += add;
  return upload(v, false);
}

}  // namespace korat::llm
