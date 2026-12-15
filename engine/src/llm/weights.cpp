#include "core/os.h"
#include "llm/weights.h"
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "arch/kernels.h"

namespace korat::llm {

using json = nlohmann::json;

static bool is_dir(const std::string& p) {
  std::error_code ec;
  return std::filesystem::is_directory(p, ec);
}
static bool exists(const std::string& p) {
  std::error_code ec;
  return std::filesystem::exists(p, ec);
}

static std::string canon(const std::string& n) {
  static const char* pre[] = {"model.language_model.", "language_model.model.", "model.text_model.", "model."};
  if (n.rfind("model.visual.", 0) == 0 || n.rfind("visual.", 0) == 0) return "";
  for (const char* p : pre) {
    const size_t l = strlen(p);
    if (n.compare(0, l, p) == 0) return n.substr(l);
  }
  return n;  // lm_head.weight, mtp.*
}

Source::Source(const std::string& path) {
  std::vector<std::string> files;
  if (is_dir(path)) {
    dir_ = path;
    const std::string ix = path + "/model.safetensors.index.json";
    if (exists(ix)) {
      std::ifstream f(ix);
      json j = json::parse(f);
      std::map<std::string, int> seen;
      for (auto& [k, v] : j["weight_map"].items()) {
        const std::string fn = v.get<std::string>();
        if (!seen.count(fn)) {
          seen[fn] = (int)files.size();
          files.push_back(path + "/" + fn);
        }
      }
    } else if (exists(path + "/model.safetensors")) {
      files.push_back(path + "/model.safetensors");
    } else {
      FAIL("%s: no model.safetensors(.index.json)", path.c_str());
    }
  } else {
    single_ = path;
    dir_ = path.substr(0, os::last_sep(path));
    files.push_back(path);
  }
  for (auto& fn : files) {
    if (!exists(fn)) FAIL("missing shard %s", fn.c_str());
    files_.push_back(std::make_unique<SafeTensors>(fn));
    const int fi = (int)files_.size() - 1;
    for (auto& [name, ti] : files_.back()->all()) {
      std::string c = canon(name);
      if (c.empty()) continue;
      map_[c] = {fi, name};
    }
  }
  if (!dir_.empty() && exists(dir_ + "/x16.json")) {
    std::ifstream f(dir_ + "/x16.json");
    json j = json::parse(f);
    for (auto& [k, v] : j.items()) {
      std::string c = canon(k);
      if (!c.empty()) x16_[c] = dir_ + "/" + v.get<std::string>();
    }
  }
  LOGI("llm source %s: %zu files, %zu tensors, %zu x16 tensors", path.c_str(), files_.size(), map_.size(), x16_.size());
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
std::vector<std::string> Source::names() const {
  std::vector<std::string> v;
  for (auto& [k, _] : map_) v.push_back(k);
  return v;
}
std::string Source::config_path() const {
  std::string p = dir_ + "/config.json";
  return exists(p) ? p : "";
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
  return n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0 ? n.substr(0, n.size() - 7) : n;
}

Linear load_lin(const Source& s, const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place) {
  const SafeTensors* f0 = &s.file(parts[0] + ".weight");
  bool same = true;
  for (auto& p : parts) same &= &s.file(p + ".weight") == f0;
  std::vector<std::string> full;
  for (auto& p : parts) full.push_back(strip_weight(s.full(p + ".weight")));
  if (same) return load_linear_placed(*f0, full, conv, false, place);
  // parts in different shards: convert each, stack, then place with a row gather
  std::vector<Linear> ls;
  for (size_t i = 0; i < parts.size(); i++) ls.push_back(load_linear_placed(s.file(parts[i] + ".weight"), {full[i]}, conv, false, {}));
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
  if (map) {
    std::vector<int> inv(L.N);
    for (int r = 0; r < L.N; r++) inv[(*map)[r]] = r;
    DBuf dinv = upload(inv);
    DBuf g((size_t)L.N * rb, false);
    kern::gather_rows(cat.get(), g.get(), dinv.as<int>(), L.N, rb, st_main());
    cat = std::move(g);
    if (L.quantized()) {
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

std::vector<float> host_f32(const Source& s, const std::string& name) {
  return s.file(name).to_f32(s.full(name));
}

DBuf load_vec(const Source& s, const std::string& name, float add) {
  auto v = host_f32(s, name);
  if (add != 0.f)
    for (auto& x : v) x += add;
  return upload(v, false);
}

}  // namespace korat::llm
