// wz format detection: parse a safetensors / GGUF header and classify every tensor (see wz.h).
#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include "core/gguf.h"
#include "runtime/datapath/codec/wz/wz.h"

namespace korat::wz {
namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = (char)tolower((unsigned char)c);
  return s;
}
bool ends_with(const std::string& s, const std::string& e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

// ---------------- safetensors ----------------
struct StIndex {
  std::map<std::string, size_t> by_name;
  std::vector<Tensor>* t = nullptr;
  const Tensor* get(const std::string& n) const {
    auto it = by_name.find(n);
    return it == by_name.end() ? nullptr : &(*t)[it->second];
  }
  std::string dt(const std::string& n) const {
    const Tensor* x = get(n);
    return x ? x->dtype : std::string();
  }
};

int64_t numel(const Tensor& t) {
  int64_t n = 1;
  for (auto d : t.shape) n *= d;
  return n;
}

void classify_st(Tensor& t, const StIndex& ix, const std::map<std::string, std::string>& fmt_of, bool has_gidx) {
  const size_t dot = t.name.rfind('.');
  const std::string pre = dot == std::string::npos ? std::string() : t.name.substr(0, dot);
  const std::string leaf = dot == std::string::npos ? t.name : t.name.substr(dot + 1);
  std::string f;
  if (auto it = fmt_of.find(pre); it != fmt_of.end()) f = it->second;
  auto has = [&](const std::string& n) { return ix.get(n) != nullptr; };
  static const std::set<std::string> kScaleLeaves = {"scales", "scale", "weight_scale", "weight_scale_2", "scale_weight",
                                                     "input_scale", "weight_global_scale", "_weight_scale", "weight_s_rel",
                                                     "weight_s_channel", "absmax", "weight_scale_inv", "qzeros_scale"};
  const bool scaleish = kScaleLeaves.count(leaf) > 0;
  const std::string& d = t.dtype;
  t.width = 1;
  t.canon = kNone;
  if (d == "F64") {
    t.width = 8; t.canon = kSign64; t.label = "fp64";
  } else if (d == "F32") {
    t.width = 4; t.canon = kSign32; t.label = scaleish ? "fp32 scales" : "fp32";
  } else if (d == "F16") {
    t.width = 2; t.canon = kSign16; t.label = scaleish ? "fp16 scales" : "fp16";
  } else if (d == "BF16") {
    t.width = 2; t.canon = kSign16; t.label = scaleish ? "bf16 scales" : "bf16";
  } else if (d == "F8_E4M3") {
    t.canon = kByte80;
    const std::string wdt = ix.dt(pre + ".weight");
    if ((leaf == "weight_scale" && wdt == "U8") || (leaf == "weight_scale" && has(pre + ".weight_packed"))) {
      t.scale = true; t.label = "nvfp4 block scales (e4m3)";
    } else if (f.find("mxfp8") != std::string::npos ||
               (leaf == "weight" && (ix.dt(pre + ".weight_scale") == "F8_E8M0" ||
                                     (ix.dt(pre + ".weight_scale") == "U8" && f.find("fp8") == std::string::npos)))) {
      t.label = "mxfp8 codes (e4m3)";
    } else if (has(pre + ".weight_scale_inv")) {
      t.label = "fp8 e4m3 (128x128 block scales)";
    } else if (leaf == "weight" && ix.dt(pre + ".scale") == "F8_E8M0") {
      t.label = "fp8 e4m3 (e8m0 block scales)";
    } else if (leaf == "_weight_qdata") {
      t.label = "fp8 e4m3 (torchao)";
    } else if (scaleish) {
      t.scale = true; t.label = "e4m3 scales";
    } else {
      t.label = "fp8 e4m3";
    }
  } else if (d == "F8_E5M2") {
    t.canon = kByte80; t.label = "fp8 e5m2";
  } else if (d == "F8_E8M0") {
    t.scale = true;
    const std::string wdt = ix.dt(pre + ".weight");
    t.label = wdt == "F8_E4M3" ? "mxfp8 scales (e8m0)" : (wdt == "I8" || wdt == "U8") ? "mxfp4 scales (e8m0)" : "e8m0 scales";
  } else if (d == "I8") {
    if (leaf == "weight" && has(pre + ".weight_s_rel")) {
      t.label = f.find("w6a8") != std::string::npos ? "w6a8 packed codes" : "w4a8 packed codes";
    } else if (leaf == "weight" && ix.dt(pre + ".scale") == "F8_E8M0" &&
               numel(*ix.get(pre + ".scale")) * 16 == numel(t)) {
      t.canon = kNib8; t.label = "mxfp4 codes";  // DeepSeek-V4: two E2M1 codes per byte, e8m0 per 32
    } else if (f.find("convrot_w4a4") != std::string::npos || f.find("w4a4") != std::string::npos) {
      t.label = "int4 convrot (packed)";
    } else if (leaf == "_weight_qdata") {
      t.label = "int8 (torchao)";
    } else {
      t.label = f.find("convrot") != std::string::npos ? "int8 convrot" : "int8";
    }
  } else if (d == "U8") {
    std::string sib;
    if (ends_with(t.name, "_blocks")) sib = t.name.substr(0, t.name.size() - 7) + "_scales";
    if (!sib.empty() && has(sib)) {
      t.canon = kNib8; t.label = "mxfp4 codes (gpt-oss)";
    } else if (ends_with(t.name, "_scales") && has(t.name.substr(0, t.name.size() - 7) + "_blocks")) {
      t.scale = true; t.label = "mxfp4 scales (e8m0)";
    } else if (has(t.name + ".quant_state.bitsandbytes__nf4")) {
      t.label = "nf4 codes (bnb)";
    } else if (has(t.name + ".quant_state.bitsandbytes__fp4")) {
      t.canon = kNib8; t.label = "fp4 codes (bnb)";  // bnb's fp4 map has -0 at index 8
    } else if (ends_with(t.name, ".absmax") && t.name.find("nested_") == std::string::npos) {
      t.scale = true; t.label = "bnb absmax (u8, double quant)";
    } else if (t.name.find(".quant_state.") != std::string::npos || ends_with(t.name, ".absmax") ||
               ends_with(t.name, ".quant_map") || t.name.find("nested_") != std::string::npos) {
      t.label = "bnb state";
    } else if (leaf == "weight" && (f.find("nvfp4") != std::string::npos || ix.dt(pre + ".weight_scale") == "F8_E4M3")) {
      t.canon = kNib8; t.label = "nvfp4 codes";
    } else if (leaf == "weight_packed" && ix.dt(pre + ".weight_scale") == "F8_E4M3") {
      t.canon = kNib8; t.label = "nvfp4 codes (compressed-tensors)";
    } else if (leaf == "weight_scale" && ix.dt(pre + ".weight") == "F8_E4M3") {
      t.scale = true; t.label = "mxfp8 scales (e8m0)";
    } else if (leaf == "comfy_quant") {
      t.raw = true; t.label = "metadata";
    } else {
      t.label = "uint8";
    }
  } else if (d == "I32" || d == "U32") {
    if (leaf == "qweight") {
      t.label = has_gidx ? "gptq int4 qweight" : "awq int4 qweight";  // 8 nibbles per int32: bytes = nibble pairs
    } else if (leaf == "qzeros") {
      t.label = "int4 qzeros";
    } else if (leaf == "weight_packed") {
      t.label = "int4 packed (compressed-tensors)";
    } else {
      t.width = 4; t.label = "int32";
    }
  } else if (d == "I64" || d == "U64") {
    t.width = 8; t.label = "int64";
  } else if (d == "I16" || d == "U16") {
    t.width = 2; t.label = "int16";
  } else if (d == "BOOL") {
    t.label = "bool";
  } else {
    t.label = "dtype " + d;  // F4 / F6 / unknown: bytes as 8-bit codes
  }
}

Source scan_safetensors(const uint8_t* p, size_t size, const std::string& path) {
  Source s;
  s.kind = kSrcSafetensors;
  s.size = size;
  uint64_t hlen = 0;
  memcpy(&hlen, p, 8);
  if (hlen + 8 > size) throw std::runtime_error(path + ": bad safetensors header");
  const auto j = nlohmann::json::parse(std::string((const char*)p + 8, hlen));
  const uint64_t base = 8 + hlen;
  std::map<std::string, std::string> meta;
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() == "__metadata__") {
      for (auto m = it->begin(); m != it->end(); ++m)
        if (m->is_string()) meta[m.key()] = m->get<std::string>();
      continue;
    }
    Tensor t;
    t.name = it.key();
    t.dtype = (*it)["dtype"].get<std::string>();
    for (auto& x : (*it)["shape"]) t.shape.push_back(x.get<int64_t>());
    const auto off = (*it)["data_offsets"];
    t.off = base + off[0].get<uint64_t>();
    t.bytes = off[1].get<uint64_t>() - off[0].get<uint64_t>();
    if (t.off + t.bytes > size) throw std::runtime_error(path + ": " + t.name + " lies past the end of the file");
    s.t.push_back(std::move(t));
  }
  std::sort(s.t.begin(), s.t.end(), [](const Tensor& a, const Tensor& b) { return a.off < b.off; });
  StIndex ix;
  ix.t = &s.t;
  for (size_t i = 0; i < s.t.size(); i++) ix.by_name[s.t[i].name] = i;
  // quantisation format per layer prefix: .comfy_quant JSON tensors, then the _quantization_metadata header
  std::map<std::string, std::string> fmt_of;
  bool has_gidx = false;
  for (auto& t : s.t) {
    if (ends_with(t.name, ".g_idx")) has_gidx = true;
    if (!ends_with(t.name, ".comfy_quant") || t.bytes > 65536) continue;
    try {
      const auto q = nlohmann::json::parse(std::string((const char*)p + t.off, t.bytes));
      std::string f = q.value("format", "");
      if (q.value("convrot", false) || (q.contains("params") && q["params"].is_object() && q["params"].value("convrot", false)))
        f += " convrot";
      fmt_of[t.name.substr(0, t.name.size() - 12)] = lower(f);
    } catch (...) {
    }
  }
  if (auto m = meta.find("_quantization_metadata"); m != meta.end()) {
    try {
      const auto q = nlohmann::json::parse(m->second);
      if (q.contains("layers") && q["layers"].is_object())
        for (auto it = q["layers"].begin(); it != q["layers"].end(); ++it) {
          if (!it->is_object()) continue;
          std::string f = it->value("format", "");
          if (it->value("convrot", false)) f += " convrot";
          for (auto& t : s.t) {  // keys may omit the model prefix
            const size_t dot = t.name.rfind('.');
            if (dot == std::string::npos) continue;
            const std::string pre = t.name.substr(0, dot);
            if (pre == it.key() || ends_with(pre, "." + it.key())) fmt_of.emplace(pre, lower(f));
          }
        }
    } catch (...) {
    }
  }
  for (auto& t : s.t) classify_st(t, ix, fmt_of, has_gidx);
  return s;
}

// ---------------- GGUF (own minimal reader: any number of dimensions, unknown types tolerated) ----------------
struct Rd {
  const uint8_t* p;
  size_t size, pos;
  const std::string& path;
  void need(size_t n) {
    if (pos + n > size) throw std::runtime_error(path + ": truncated GGUF header");
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    need(n);
    std::string s((const char*)p + pos, n);
    pos += n;
    return s;
  }
};
const int kKvSize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

Source scan_gguf(const uint8_t* p, size_t size, const std::string& path) {
  Source s;
  s.kind = kSrcGguf;
  s.size = size;
  Rd r{p, size, 4, path};
  const uint32_t version = r.get<uint32_t>();
  if (version < 2 || version > 3) throw std::runtime_error(path + ": GGUF version not 2 / 3");
  const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    const std::string key = r.str();
    const uint32_t vt = r.get<uint32_t>();
    auto skip = [&](uint32_t t) {
      if (t == 8) { (void)r.str(); return; }
      if (t > 12 || t == 9) throw std::runtime_error(path + ": bad GGUF value type");
      r.need(kKvSize[t]);
      r.pos += kKvSize[t];
    };
    if (vt == 9) {
      const uint32_t et = r.get<uint32_t>();
      const uint64_t n = r.get<uint64_t>();
      if (et == 9 || et > 12) throw std::runtime_error(path + ": nested GGUF array");
      if (et == 8) for (uint64_t k = 0; k < n; k++) (void)r.str();
      else { r.need(n * kKvSize[et]); r.pos += n * kKvSize[et]; }
    } else if (key == "general.alignment" && (vt == 4 || vt == 5)) {
      align = r.get<uint32_t>();
    } else {
      skip(vt);
    }
  }
  if (!align || (align & (align - 1))) throw std::runtime_error(path + ": bad GGUF alignment");
  struct Info {
    std::string name;
    std::vector<int64_t> ne;
    int type;
    uint64_t off;
  };
  std::vector<Info> in(nt);
  for (auto& x : in) {
    x.name = r.str();
    const uint32_t nd = r.get<uint32_t>();
    if (nd > 16) throw std::runtime_error(path + ": " + x.name + " has too many dimensions");
    x.ne.resize(nd);
    for (auto& d : x.ne) d = (int64_t)r.get<uint64_t>();
    x.type = (int)r.get<uint32_t>();
    x.off = r.get<uint64_t>();
  }
  const uint64_t data = (r.pos + align - 1) / align * align;
  for (auto& x : in) {
    Tensor t;
    t.name = x.name;
    t.shape.assign(x.ne.rbegin(), x.ne.rend());
    t.off = data + x.off;
    t.gg = x.type;  // the ggml type until classified below
    const auto& ti = (x.type >= 0 && x.type < gguf::COUNT) ? gguf::info(x.type) : gguf::info(0);
    const bool known = x.type >= 0 && x.type < gguf::COUNT && gguf::info(x.type).name;
    t.dtype = known ? ti.name : "ggml type " + std::to_string(x.type);
    if (known) {
      int64_t n = 1;
      for (auto d : x.ne) n *= d;
      if (n % ti.blck) throw std::runtime_error(path + ": " + x.name + " not whole blocks");
      t.bytes = (uint64_t)(n / ti.blck) * ti.bytes;
    } else {
      t.raw = true;  // size from the next tensor below
    }
    s.t.push_back(std::move(t));
  }
  std::vector<size_t> ord(s.t.size());
  for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return s.t[a].off < s.t[b].off; });
  for (size_t k = 0; k < ord.size(); k++) {
    Tensor& t = s.t[ord[k]];
    if (t.raw && t.bytes == 0) t.bytes = (k + 1 < ord.size() ? s.t[ord[k + 1]].off : size) - t.off;
  }
  for (auto& t : s.t) {
    if (t.off + t.bytes > size) throw std::runtime_error(path + ": " + t.name + " lies past the end of the file");
    if (t.raw) { t.gg = -1; t.label = "gguf unknown type"; continue; }
    const int type = t.gg;
    t.gg = -1;
    using namespace gguf;
    t.label = "gguf " + t.dtype;
    switch (type) {
      case F32: t.width = 4; t.canon = kSign32; break;
      case F16: case BF16: t.width = 2; t.canon = kSign16; break;
      case F64: t.width = 8; t.canon = kSign64; break;
      case I8: t.width = 1; break;
      case I16: t.width = 2; break;
      case I32: t.width = 4; break;
      case I64: t.width = 8; break;
      default:
        t.width = 0;
        t.gg = type;
        if (type == MXFP4) t.canon = kGgMxfp4;
        if (type == NVFP4) t.canon = kGgNvfp4;
        break;
    }
  }
  std::sort(s.t.begin(), s.t.end(), [](const Tensor& a, const Tensor& b) { return a.off < b.off; });
  return s;
}

}  // namespace

std::vector<ggz::Spec> candidates(const Tensor& t) {
  std::vector<ggz::Spec> v;
  if (t.raw) return v;
  if (t.width == 0) {
    ggz::Spec s = ggz::spec(t.gg);
    if (!s.cls.empty()) v.push_back(std::move(s));
    return v;
  }
  v.push_back(ggz::spec_elem(t.width));
  if (t.width == 1 && t.scale) {
    v.push_back(ggz::spec_bytes_prev(0, 7));
    v.push_back(ggz::spec_bytes_prev(3, 7));
  }
  if (t.width == 1 && !t.scale) {
    // codes: the previous code's magnitude (fp8 exponent top bits / sign-magnitude fp4 hi nibble: bits 4-6;
    // two's complement int8 / int4 hi nibble: sign and top bits 5-7)
    v.push_back(ggz::spec_bytes_prev(4, 7));
    v.push_back(ggz::spec_bytes_prev(5, 7));
  }
  if (t.width == 2 || t.width == 4) {
    v.push_back(ggz::spec_elem(t.width, 0, 3));
    v.push_back(ggz::spec_elem(t.width, 0, 7));
  }
  return v;
}

Source scan(const uint8_t* p, size_t size, const std::string& path) {
  Source s;
  if (size >= 4 && memcmp(p, "GGUF", 4) == 0) s = scan_gguf(p, size, path);
  else if (size >= 10 && p[8] == '{') s = scan_safetensors(p, size, path);
  else { s.kind = kSrcRaw; s.size = size; return s; }
  // overlap check (tensors in file order)
  for (size_t i = 1; i < s.t.size(); i++)
    if (s.t[i].off < s.t[i - 1].off + s.t[i - 1].bytes && s.t[i].bytes && s.t[i - 1].bytes)
      throw std::runtime_error(path + ": tensors " + s.t[i - 1].name + " and " + s.t[i].name + " overlap");
  return s;
}

}  // namespace korat::wz
