#include "models/layers.h"
#include "runtime/seg.h"
#include <cinttypes>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <map>
#include <set>
#include <mutex>
#include <nlohmann/json.hpp>
#include "arch/gguf.h"
#include "core/gguf.h"
#include "runtime/ops.h"

namespace korat {

static int pick_group(int K) {
  if (K % 256 == 0) return 256;
  if (K % 64 == 0) return 64;
  if (K % 16 == 0) return 16;
  return 0;
}

WT act_for(WT w, WT req) {
  switch (w) {
    case WT::BF16: return WT::BF16;
    case WT::F16: return WT::F16;
    case WT::I8:
    case WT::FP8: return (req == WT::BF16 || req == WT::F16) ? req : w;
    case WT::I4: return req;
    case WT::NF4: return req == WT::F16 ? WT::F16 : WT::BF16;  // dequantised to 16 bits for the dense GEMM
    case WT::GG:
      switch (req) {
        case WT::F16: return WT::F16;
        case WT::I8: case WT::FP8: return WT::I8;
        case WT::I4: case WT::NVF4: case WT::MXF4: return WT::I4;
        default: return WT::BF16;
      }
    default: break;
  }
  return WT::BF16;
}

std::string wconv_name(const WConv& c) {
  std::string s = kern::dt_name(c.to);
  if ((c.to == WT::I8 || c.to == WT::I4) && c.rotate) s += "+rot";
  return s;
}

std::string prec_desc(const Linear& l, const StagePrec& p) {
  if (l.wt == WT::GG) {  // "W gguf IQ3_S+IQ4_XS / A bf16"
    std::string t;
    for (auto& g : l.gg)
      if (t.find(gguf::name(g.type)) == std::string::npos) t += (t.empty() ? " " : "+") + std::string(gguf::name(g.type));
    return strf("W gguf%s / A %s", t.c_str(), kern::dt_name(p.act(l.wt)));
  }
  return strf("W %s%s / A %s", kern::dt_name(l.wt), l.group ? strf("+rot%d", l.group).c_str() : "", kern::dt_name(p.act(l.wt)));
}

// small weight vectors go through the Uploader too: a synchronous h2d would wait for all queued GPU work
static DBuf upload_weight(const void* p, size_t bytes) {
  DBuf b(bytes, false);
  Uploader::get().copy(b.get(), p, bytes);
  Uploader::get().flush();
  return b;
}

DBuf load_vec_f32(const SafeTensors& st, const std::string& name, int pad_to, float add) {
  auto v = st.to_f32(name);
  if (add != 0.f) for (auto& x : v) x += add;
  if (pad_to > (int)v.size()) v.resize(pad_to, 0.f);
  return upload_weight(v.data(), v.size() * 4);
}

// ---- format metadata ----
namespace {
struct QuantFmt {
  std::string format;  // "" (plain), int8_tensorwise, convrot_w4a4, float8_e4m3fn, asym_w4a8_int8, ...
  int convrot = 0;     // rotation group (0 = none)
  int group_size = 16; // asym_w4a8_int8 / w6a8_int8 scale groups
};

// Per-layer entries of the safetensors `_quantization_metadata` header (parsed once per file).
const nlohmann::json* layer_meta(const SafeTensors& st) {
  static std::mutex mu;
  static std::map<std::string, nlohmann::json> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(st.path());
  if (it == cache.end()) {
    nlohmann::json j;
    auto m = st.metadata().find("_quantization_metadata");
    if (m != st.metadata().end()) {
      try {
        j = nlohmann::json::parse(m->second);
      } catch (...) {
        LOGW("%s: unreadable _quantization_metadata", st.path().c_str());
      }
    }
    it = cache.emplace(st.path(), std::move(j)).first;
  }
  if (it->second.is_object() && it->second.contains("layers")) return &it->second["layers"];
  return nullptr;
}

QuantFmt parse_fmt(const nlohmann::json& j) {
  QuantFmt f;
  f.format = j.value("format", "");
  bool convrot = j.value("convrot", false);
  int g = j.value("convrot_groupsize", 0);
  if (j.contains("params") && j["params"].is_object()) {
    convrot = j["params"].value("convrot", convrot);
    g = j["params"].value("convrot_groupsize", g);
  }
  if (f.format == "convrot_w4a4") convrot = true;
  if (convrot) f.convrot = g ? g : 256;
  f.group_size = j.value("group_size", 16);
  if (j.contains("params") && j["params"].is_object()) f.group_size = j["params"].value("group_size", f.group_size);
  return f;
}

QuantFmt find_fmt(const SafeTensors& st, const std::string& prefix) {
  if (const TInfo* cq = st.find(prefix + ".comfy_quant")) return parse_fmt(nlohmann::json::parse(st.str_u8(cq->name)));
  if (st.is_gguf()) {
    // ComfyUI-GGUF "CR" files: int8 tensors described by comfy.gguf.quant.<tensor> JSON (int8_tensorwise + convrot,
    // or int4_cr = the convrot_w4a4 layout: two signed nibbles per byte, a scale per row)
    std::string j = st.meta("comfy.gguf.quant." + prefix + ".weight");
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", "model."})
      if (j.empty() && prefix.rfind(p, 0) == 0) j = st.meta("comfy.gguf.quant." + prefix.substr(strlen(p)) + ".weight");
    if (!j.empty()) {
      nlohmann::json q;
      try {
        q = nlohmann::json::parse(j);
      } catch (...) {
        FAIL("%s: unreadable comfy.gguf.quant metadata for %s", st.path().c_str(), prefix.c_str());
      }
      if (q.value("format", "") == "int4_cr" || q.value("backing", "") == "w4a4") {
        if (!q.value("sym", true)) FAIL("%s: asymmetric int4_cr weights are not supported", prefix.c_str());
        q["format"] = "convrot_w4a4";
      }
      return parse_fmt(q);
    }
  }
  if (const nlohmann::json* L = layer_meta(st)) {
    // metadata keys may omit the model prefix
    if (L->contains(prefix)) return parse_fmt((*L)[prefix]);
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", "model."})
      if (prefix.rfind(p, 0) == 0 && L->contains(prefix.substr(strlen(p)))) return parse_fmt((*L)[prefix.substr(strlen(p))]);
  }
  return {};
}

std::vector<float> row_scales(const SafeTensors& st, const std::string& name, int N, const char* what) {
  std::vector<float> sc = st.to_f32(name);
  if (sc.size() == 1) sc.assign(N, sc[0]);
  if ((int)sc.size() != N) FAIL("%s: %s size %zu != N %d", name.c_str(), what, sc.size(), N);
  return sc;
}
DBuf upload_f32v(const std::vector<float>& v) { return upload_weight(v.data(), v.size() * 4); }
}  // namespace

// One linear through the GPU: formats that need decoding / conversion (the other ones read straight into place).
static Linear load_gpu(const SafeTensors& st, const std::string& prefix, const WConv& conv, bool want_bias) {
  Linear L;
  if (st.has(prefix + "._weight_qdata")) {  // torchao Float8Tensor / Int8Tensor (unsloth)
    const TInfo& t = st.info(prefix + "._weight_qdata");
    if (t.shape.size() != 2) FAIL("%s._weight_qdata is not 2D", prefix.c_str());
    L.N = (int)t.shape[0];
    L.K = (int)t.shape[1];
    if (t.dt == DT::F8E4M3) L.wt = WT::FP8;
    else if (t.dt == DT::I8) L.wt = WT::I8;
    else FAIL("%s: unsupported torchao qdata dtype", prefix.c_str());
    if (const TInfo* zp = st.find(prefix + "._weight_zero_point")) {
      for (float z : st.to_f32(zp->name))
        if (z != 0.f) FAIL("%s: asymmetric (zero-point) int8 weights are not supported", prefix.c_str());
    }
    L.ws = upload_f32v(row_scales(st, prefix + "._weight_scale", L.N, "_weight_scale"));
    L.w = st.upload_raw(prefix + "._weight_qdata");
  } else {
    const TInfo& t = st.info(prefix + ".weight");
    if (t.shape.size() != 2) FAIL("%s.weight is not 2D", prefix.c_str());
    L.N = (int)t.shape[0];
    L.K = (int)t.shape[1];
    if (t.dt == DT::I8) {
      const QuantFmt f = find_fmt(st, prefix);
      if (f.format == "asym_w4a8_int8" || f.format == "w6a8_int8") {
        // grouped 4 / 6-bit codes: decoded on the GPU to the int8 grid; with the per-channel scale they are an
        // int8 (convrot) weight exactly as ComfyUI's kernels see it
        const TInfo& sr = st.info(prefix + ".weight_s_rel");
        const int gs = f.group_size;
        const int Kd = (int)sr.shape[1] * gs;
        const int bits = (int)(t.shape[1] * 8 / Kd);
        if ((bits != 4 && bits != 6) || (int64_t)Kd * bits != t.shape[1] * 8) FAIL("%s: bad %s geometry", prefix.c_str(), f.format.c_str());
        if (st.has(prefix + ".weight_correction")) FAIL("%s: %s with a correction term is not supported", prefix.c_str(), f.format.c_str());
        L.K = Kd;
        L.wt = WT::I8;
        L.group = f.convrot;
        std::vector<float> sch = st.to_f32(prefix + ".weight_s_channel");
        if ((int)sch.size() != L.N) FAIL("%s: weight_s_channel size", prefix.c_str());
        L.ws = upload_f32v(sch);
        DBuf packed = st.upload_raw(prefix + ".weight");
        Uploader::get().flush();
        DBuf srel = upload_f32v(st.to_f32(prefix + ".weight_s_rel"));
        DBuf cb;
        if (st.has(prefix + ".weight_codebook")) cb = upload_f32v(st.to_f32(prefix + ".weight_codebook"));
        L.w = DBuf((size_t)L.N * L.K, false);
        kern::decode_grouped_int(packed.as<uint8_t>(), (int64_t)t.shape[1], srel.as<float>(), cb ? cb.as<float>() : nullptr, L.N,
                                 L.K, gs, bits, L.w.as<int8_t>(), st_main());
        sync();
      } else if (f.format == "convrot_w4a4") {
        L.wt = WT::I4;  // [N, K/2] packed, low nibble = even column
        L.K *= 2;
      } else if (f.format.empty() || f.format == "int8_tensorwise" || f.format == "int8_rowwise") {
        L.wt = WT::I8;
      } else {
        FAIL("%s: unsupported quantisation format %s", prefix.c_str(), f.format.c_str());
      }
      if (!L.w) {
        L.group = f.convrot;
        L.ws = upload_f32v(row_scales(st, prefix + ".weight_scale", L.N, "weight_scale"));
        L.w = st.upload_raw(prefix + ".weight");
      }
    } else if (t.dt == DT::F8E4M3) {
      L.wt = WT::FP8;
      std::vector<float> sc(L.N, 1.f);
      if (st.has(prefix + ".weight_scale")) sc = row_scales(st, prefix + ".weight_scale", L.N, "weight_scale");
      else if (st.has(prefix + ".scale_weight")) sc = row_scales(st, prefix + ".scale_weight", L.N, "scale_weight");
      L.ws = upload_f32v(sc);
      L.w = st.upload_raw(prefix + ".weight");
    } else if (t.dt == DT::F16 && conv.to == WT::F16) {  // fp16 kept bit-exact (bf16 would drop 3 mantissa bits)
      L.wt = WT::F16;
      L.w = st.upload_raw(prefix + ".weight");
    } else if (t.dt == DT::OTHER && t.gg >= 0 && conv.to == WT::F16) {  // GGUF block-quantised, dequantised to fp16
      L.wt = WT::F16;
      const std::vector<float> f = st.to_f32(prefix + ".weight");
      std::vector<uint16_t> h(f.size());
      for (size_t i = 0; i < f.size(); i++) h[i] = f2half(f[i]);
      L.w = upload_weight(h.data(), h.size() * 2);
    } else if (conv.to == WT::BF16) {
      L.w = st.upload_bf16(prefix + ".weight");
    } else {
      DBuf wb = st.upload_bf16(prefix + ".weight");
      Uploader::get().flush();
      L.wt = conv.to;
      if (conv.to == WT::F16) {
        L.w = DBuf((size_t)L.N * L.K * 2, false);
        kern::bf16_to_f16(wb.as<bf16_t>(), L.w.as<uint16_t>(), (int64_t)L.N * L.K, st_main());
      } else {
        L.group = (conv.to != WT::FP8 && conv.rotate) ? pick_group(L.K) : 0;
        L.w = DBuf((size_t)L.N * L.row_bytes(), false);
        L.ws = DBuf((size_t)L.N * 4, false);
        kern::quant_weight_rows(wb.as<bf16_t>(), L.N, L.K, L.group, conv.to, L.w.get(), L.ws.as<float>(), st_main());
      }
      sync();
    }
  }
  if (want_bias && st.has(prefix + ".bias")) L.bias = load_vec_f32(st, prefix + ".bias");
  Uploader::get().flush();
  return L;
}

static void d2d(void* dst, const void* src, size_t n) {
  HIP_CHECK(hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, st_main()));
}

namespace {
// How a linear's weight sits in the file. Direct: the rows of `rows` are the GPU rows as they are; else load_gpu.
struct WInfo {
  int N = 0, K = 0;
  WT wt = WT::BF16;
  int group = 0;
  const TInfo* rows = nullptr;
  std::string scale;  // per-row scale tensor of direct quantised weights ("": all ones)
  std::shared_ptr<TInfo> view;  // NF4: the packed codes as [N, K / 2] rows (`rows` points here)
  int qbs = 0;                  // NF4: elements per absmax (`scale` names the absmax tensor)
};

// bitsandbytes Linear4bit (nf4): packed codes `.weight` (uint8, N * K / 2 bytes), `.weight.absmax`,
// `.weight.quant_map`, `.weight.quant_state.bitsandbytes__nf4` (JSON: shape, blocksize, ...)
bool probe_nf4(const SafeTensors& st, const std::string& prefix, WInfo& w) {
  const TInfo* qs = st.find(prefix + ".weight.quant_state.bitsandbytes__nf4");
  if (!qs) return false;
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(st.str_u8(qs->name));
  } catch (...) {
    FAIL("%s: unreadable bitsandbytes quant_state", prefix.c_str());
  }
  if (j.value("quant_type", "nf4") != "nf4") FAIL("%s: bitsandbytes quant_type %s", prefix.c_str(), j.value("quant_type", "").c_str());
  if (st.has(prefix + ".weight.nested_absmax") || j.contains("nested_blocksize"))
    FAIL("%s: bitsandbytes nested (compressed) statistics are not supported", prefix.c_str());
  if (!j.contains("shape") || j["shape"].size() != 2) FAIL("%s: bitsandbytes quant_state without a 2D shape", prefix.c_str());
  w.N = j["shape"][0].get<int>();
  w.K = j["shape"][1].get<int>();
  w.qbs = j.value("blocksize", 64);
  const TInfo& t = st.info(prefix + ".weight");
  const TInfo& am = st.info(prefix + ".weight.absmax");
  if (t.nbytes != (size_t)w.N * w.K / 2 || w.K % 8 || w.qbs % 8 || w.K % w.qbs || am.dt != DT::F32 ||
      am.numel() != (int64_t)w.N * (w.K / w.qbs))
    FAIL("%s: unexpected bitsandbytes nf4 layout (N %d, K %d, blocksize %d)", prefix.c_str(), w.N, w.K, w.qbs);
  if (const TInfo* qm = st.find(prefix + ".weight.quant_map")) {  // bnb dequantises nf4 with its built-in code book
    static const float nf4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                                  -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                                  0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                                  0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
    const std::vector<float> m = st.to_f32(qm->name);
    for (int i = 0; i < 16 && m.size() == 16; i++)
      if (m[i] != nf4[i]) FAIL("%s: quant_map is not the NF4 code book", prefix.c_str());
  }
  w.wt = WT::NF4;
  w.view = std::make_shared<TInfo>(t);
  w.view->shape = {w.N, w.K / 2};
  w.rows = w.view.get();
  w.scale = prefix + ".weight.absmax";
  return true;
}

WInfo probe(const SafeTensors& st, const std::string& prefix, const WConv& conv) {
  WInfo w;
  if (const TInfo* t = st.find(prefix + "._weight_qdata")) {  // torchao Float8Tensor / Int8Tensor (unsloth)
    if (t->shape.size() != 2) FAIL("%s._weight_qdata is not 2D", prefix.c_str());
    w.N = (int)t->shape[0];
    w.K = (int)t->shape[1];
    if (t->dt == DT::F8E4M3) w.wt = WT::FP8;
    else if (t->dt == DT::I8) w.wt = WT::I8;
    else FAIL("%s: unsupported torchao qdata dtype", prefix.c_str());
    if (const TInfo* zp = st.find(prefix + "._weight_zero_point")) {
      for (float z : st.to_f32(zp->name))
        if (z != 0.f) FAIL("%s: asymmetric (zero-point) int8 weights are not supported", prefix.c_str());
    }
    w.rows = t;
    w.scale = prefix + "._weight_scale";
    return w;
  }
  if (probe_nf4(st, prefix, w)) return w;
  const TInfo& t = st.info(prefix + ".weight");
  if (t.shape.size() != 2) FAIL("%s.weight is not 2D", prefix.c_str());
  w.N = (int)t.shape[0];
  w.K = (int)t.shape[1];
  if (t.dt == DT::I8) {
    const QuantFmt f = find_fmt(st, prefix);
    w.wt = WT::I8;
    w.group = f.convrot;
    if (f.format == "asym_w4a8_int8" || f.format == "w6a8_int8") {  // decoded on the GPU
      w.K = (int)st.info(prefix + ".weight_s_rel").shape[1] * f.group_size;
      return w;
    }
    if (f.format == "convrot_w4a4") {
      w.wt = WT::I4;  // [N, K/2] packed, low nibble = even column
      w.K *= 2;
    } else if (!(f.format.empty() || f.format == "int8_tensorwise" || f.format == "int8_rowwise")) {
      FAIL("%s: unsupported quantisation format %s", prefix.c_str(), f.format.c_str());
    }
    w.rows = &t;
    w.scale = prefix + ".weight_scale";
  } else if (t.dt == DT::F8E4M3) {
    w.wt = WT::FP8;
    w.rows = &t;
    if (st.has(prefix + ".weight_scale")) w.scale = prefix + ".weight_scale";
    else if (st.has(prefix + ".scale_weight")) w.scale = prefix + ".scale_weight";
  } else if ((t.dt == DT::F16 && conv.to == WT::F16) || (t.dt == DT::BF16 && conv.to == WT::BF16)) {
    w.wt = conv.to;  // fp16 kept bit-exact (bf16 would drop 3 mantissa bits)
    w.rows = &t;
  } else {  // converted on the GPU
    w.wt = conv.to;
    if (conv.to == WT::I8 || conv.to == WT::I4) w.group = conv.rotate ? pick_group(w.K) : 0;
  }
  return w;
}

// destination row of each source row of [gate; up] (or [up; gate]): [16 gate | 16 up] groups
std::shared_ptr<const std::vector<int>> swiglu_map(int N, bool up_first) {
  const int F = N / 2;
  if (N % 32) FAIL("swiglu: feature count %d not a multiple of 16", F);
  auto m = std::make_shared<std::vector<int>>(N);
  const int g0 = up_first ? F : 0, u0 = up_first ? 0 : F;
  for (int j = 0; j < F / 16; j++)
    for (int i = 0; i < 16; i++) {
      (*m)[g0 + 16 * j + i] = 32 * j + i;
      (*m)[u0 + 16 * j + i] = 32 * j + 16 + i;
    }
  return m;
}

struct Plan {
  std::vector<WInfo> parts;
  Linear L;  // N, K, wt, group, ldw
  size_t rb = 0, pitch = 0;
  bool direct = true;
  std::shared_ptr<const std::vector<int>> map;
};

Plan plan(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place) {
  Plan p;
  for (auto& x : prefixes) p.parts.push_back(probe(st, x, conv));
  Linear& L = p.L;
  L.K = p.parts[0].K;
  L.wt = p.parts[0].wt;
  L.group = p.parts[0].group;
  L.qbs = p.parts[0].qbs;
  for (auto& w : p.parts) {
    if (w.K != L.K || w.wt != L.wt || w.group != L.group || w.qbs != L.qbs)
      FAIL("incompatible stacked linears at %s", prefixes[0].c_str());
    L.N += w.N;
    p.direct &= w.rows != nullptr;
  }
  p.map = place.map;
  if (place.kind != RowPlace::Keep) p.map = swiglu_map(L.N, place.kind == RowPlace::SwigluUpFirst);
  if (p.map && (int)p.map->size() != L.N) FAIL("%s: row map of %zu rows for %d", prefixes[0].c_str(), p.map->size(), L.N);
  p.rb = (size_t)L.row_bytes();
  // (NF4 rows are only read by the dequantisation: no padding; its 16-bit copy pads per nf4_dense)
  p.pitch = place.pad && p.rb % 4096 == 0 && L.wt != WT::NF4 ? p.rb + 128 : p.rb;
  if (p.pitch != p.rb) L.ldw = (int64_t)(p.pitch * 8 / kern::dt_bits(L.wt));
  return p;
}

template <class T>
std::vector<T> place_rows(const std::vector<T>& v, const std::shared_ptr<const std::vector<int>>& map, size_t width = 1) {
  if (!map) return v;
  std::vector<T> o(v.size());
  for (size_t r = 0; r < v.size() / width; r++)
    std::copy(v.begin() + r * width, v.begin() + (r + 1) * width, o.begin() + (size_t)(*map)[r] * width);
  return o;
}
}  // namespace

RowPlace place_gather(const std::vector<int>& idx) {
  auto m = std::make_shared<std::vector<int>>(idx.size(), -1);
  for (size_t i = 0; i < idx.size(); i++) {
    if (idx[i] < 0 || idx[i] >= (int)idx.size() || (*m)[idx[i]] >= 0) FAIL("place_gather: not a permutation");
    (*m)[idx[i]] = (int)i;
  }
  RowPlace p;
  p.map = m;
  return p;
}

// A/B tests: KORAT_GGUF_DEQUANT=1 runs every GGUF linear through the dequantised fallback, =2 only those of
// transformer blocks (names with "blocks." / "layers."), =3 only names containing KORAT_GGUF_DEQUANT_ONLY (a model
// too big to dequantise whole, one block at a time)
static int g_gg_force = -1;
static int gg_force_dequant() {
  if (g_gg_force < 0) g_gg_force = getenv("KORAT_GGUF_DEQUANT") ? atoi(getenv("KORAT_GGUF_DEQUANT")) : 0;
  return g_gg_force;
}
void set_gguf_dequant(int mode) { g_gg_force = mode; }
static int g_gg_dense = -1;
void set_gguf_dense(int mode) { g_gg_dense = mode; }
static thread_local GgTuneScope* t_gg_scope = nullptr;
GgTuneScope::GgTuneScope(std::shared_ptr<GgTune> t)
    : tune(t ? std::move(t) : std::make_shared<GgTune>()), prev(t_gg_scope) {
  t_gg_scope = this;
}
GgTuneScope::~GgTuneScope() { t_gg_scope = prev; }
static bool gg_forced(const std::string& name) {
  switch (gg_force_dequant()) {
    case 1: return true;
    case 2: return name.find("blocks.") != std::string::npos || name.find("layers.") != std::string::npos;
    case 3: {
      const char* only = getenv("KORAT_GGUF_DEQUANT_ONLY");
      return only && *only && name.find(only) != std::string::npos;
    }
  }
  return false;
}

size_t stored_gpu_bytes(const TInfo& t) {
  if (t.dt != DT::OTHER || t.gg < 0) return t.nbytes;
  const bool native = !gg_forced(t.name) && gguf::quant_type(t.gg) && kern::gg::supported(t.gg) && !t.gg_row &&
                      t.shape.size() == 2;
  return native || t.shape.size() < 2 ? t.nbytes : (size_t)t.numel() * 2;
}

std::pair<int, int> linear_nk(const SafeTensors& st, const std::string& prefix) {
  const WInfo w = probe(st, prefix, WConv{});
  return {w.N, w.K};
}

int glu_row(const Linear& lin, RowPlace::Kind kind, int r) {
  const int F = lin.N / 2;
  if (lin.wt == WT::GG) return kind == RowPlace::SwigluUpFirst ? (r + F) % lin.N : r;
  const bool second = r >= F;
  const int f = second ? r - F : r;
  const bool up = kind == RowPlace::SwigluUpFirst ? !second : second;
  return (f / 16) * 32 + (up ? 16 : 0) + f % 16;
}

// ---------------- GGUF block-quantised linears ----------------
namespace {
// a block-quantised GGUF tensor (any ggml type but the float / integer ones)
bool gg_block(const TInfo* t) { return t && t->dt == DT::OTHER && t->gg >= 0; }
const TInfo* gg_weight(const SafeTensors& st, const std::string& prefix) {
  const TInfo* t = st.find(prefix + ".weight");
  return gg_block(t) && gguf::quant_type(t->gg) ? t : nullptr;
}
bool any_block(const SafeTensors& st, const std::vector<std::string>& prefixes) {
  if (!st.is_gguf()) return false;
  for (auto& p : prefixes)
    if (gg_block(st.find(p + ".weight"))) return true;
  return false;
}
// destination row of each stacked source row (null: in order). Swiglu: [gate; up] stays; SwigluUpFirst: [up; gate]
// (MOSS-Image's [hidden; gate]) becomes [gate; up]; Keep: the placement's own map (a row gather).
std::shared_ptr<const std::vector<int>> gg_dest(const RowPlace& place, int N) {
  if (place.kind == RowPlace::SwigluUpFirst) {
    auto m = std::make_shared<std::vector<int>>(N);
    for (int r = 0; r < N; r++) (*m)[r] = (r + N / 2) % N;
    return m;
  }
  return place.kind == RowPlace::Keep ? place.map : nullptr;
}
struct GgPlan {
  bool ok = false;  // the fused kernels run it; else the weights are dequantised (gg_fallback)
  std::string why;
  Linear L;  // N, K, wt, gg, glu_split
  std::vector<const TInfo*> ts;
  std::vector<int> src0;                         // first stacked source row of each tensor
  std::shared_ptr<const std::vector<int>> dest;  // destination row of each source row (null: in order)
  bool one = false;                              // one type: all rows in one buffer, placed row by row
  std::vector<size_t> toff;                      // else each tensor's offset (its rows stay together)
  size_t bytes = 0;
};
GgPlan gg_plan(const SafeTensors& st, const std::vector<std::string>& prefixes, const RowPlace& place) {
  GgPlan p;
  Linear& L = p.L;
  L.wt = WT::GG;
  if (gg_forced(prefixes[0])) {
    p.why = "KORAT_GGUF_DEQUANT set";
    return p;
  }
  for (auto& x : prefixes) {
    const TInfo* w = st.find(x + ".weight");
    if (!w) FAIL("tensor %s.weight not found in %s", x.c_str(), st.path().c_str());
    if (!gg_block(w)) {
      p.why = strf("stacked with a %s part", w->gg >= 0 ? gguf::name(w->gg) : "16-bit");
      return p;
    }
    if (!gguf::quant_type(w->gg) || !kern::gg::supported(w->gg)) {
      p.why = strf("ggml type %s has no fused kernel", gguf::name(w->gg));
      return p;
    }
    if (w->shape.size() != 2 || w->gg_row) {
      p.why = "stored reshaped";
      return p;
    }
    const int K = (int)w->shape[1], n = (int)w->shape[0];
    if (L.K && K != L.K) FAIL("incompatible stacked linears at %s", prefixes[0].c_str());
    if (K % 32) FAIL("%s.weight: %d columns", x.c_str(), K);
    L.K = K;
    p.src0.push_back(L.N);
    L.N += n;
    p.ts.push_back(w);
  }
  L.glu_split = place.kind != RowPlace::Keep;
  L.gg_pad = place.pad;
  if (L.glu_split && L.N % 2) FAIL("%s: GGUF gate / up pair of %d rows", prefixes[0].c_str(), L.N);
  p.dest = gg_dest(place, L.N);
  if (p.dest && (int)p.dest->size() != L.N) FAIL("%s: row map of %zu rows for %d", prefixes[0].c_str(), p.dest->size(), L.N);
  const int F = L.N / 2;
  p.one = true;
  for (auto* t : p.ts) p.one &= t->gg == p.ts[0]->gg;
  if (p.one) {  // one buffer, rows placed one by one; a gate / up pair splits at F
    const int64_t rb = (int64_t)align_up(p.ts[0]->nbytes / p.ts[0]->shape[0], 16);
    auto part = [&](int n0, int n) {
      Linear::GgPart g;
      g.type = p.ts[0]->gg; g.n0 = n0; g.n = n; g.off = (size_t)n0 * rb; g.rb = rb;
      L.gg.push_back(g);
    };
    if (L.glu_split) { part(0, F); part(F, F); }
    else part(0, L.N);
    p.bytes = (size_t)L.N * rb;
    p.ok = true;
    return p;
  }
  // mixed types: each tensor a part, so its destination rows must be a run
  std::vector<std::pair<int, int>> order;  // (first destination row, tensor)
  for (size_t k = 0; k < p.ts.size(); k++) {
    const int n = (int)p.ts[k]->shape[0], d0 = p.dest ? (*p.dest)[p.src0[k]] : p.src0[k];
    for (int i = 1; i < n && p.dest; i++)
      if ((*p.dest)[p.src0[k] + i] != d0 + i) {
        p.why = "row placement splits a part";
        return p;
      }
    if (L.glu_split && d0 < F && d0 + n > F) {
      p.why = "a part straddles gate and up";
      return p;
    }
    order.push_back({d0, (int)k});
  }
  if (order.size() > (size_t)kern::gg::kMaxParts) {
    p.why = strf("%zu stacked parts of different types", order.size());
    return p;
  }
  std::sort(order.begin(), order.end());
  p.toff.assign(p.ts.size(), 0);
  for (auto [d0, k] : order) {
    const TInfo* t = p.ts[k];
    Linear::GgPart g;
    g.type = t->gg;
    g.n0 = d0;
    g.n = (int)t->shape[0];
    g.rb = (int64_t)align_up(t->nbytes / g.n, 16);
    g.off = align_up(p.bytes, 256);
    p.toff[k] = g.off;
    p.bytes = g.off + (size_t)g.n * g.rb;
    L.gg.push_back(g);
  }
  p.ok = true;
  return p;
}
Linear load_gg(const SafeTensors& st, const std::vector<std::string>& prefixes, bool want_bias, GgPlan& p, void* host) {
  Linear L = std::move(p.L);
  if (t_gg_scope) L.gg_tune = t_gg_scope->tune;
  uint8_t* dst = (uint8_t*)host;
  if (!host) {
    L.w = DBuf(p.bytes, false);
    dst = L.w.as<uint8_t>();
  }
  // straight from the file into place (asynchronous inside an UploadBatch); the row padding is never read
  for (size_t k = 0; k < p.ts.size(); k++) {
    RowDst d;
    d.device = !host;
    if (p.one) {
      d.base = dst;
      d.pitch = (size_t)L.gg[0].rb;
      d.map = p.dest;
      d.map_base = p.src0[k];
    } else {
      d.base = dst + p.toff[k];
      d.pitch = (size_t)align_up(p.ts[k]->nbytes / p.ts[k]->shape[0], 16);
    }
    st.read_rows(*p.ts[k], d);
  }
  if (want_bias) {
    std::vector<float> b;
    bool any = false;
    for (size_t k = 0; k < prefixes.size(); k++) {
      const int n = (int)p.ts[k]->shape[0];
      if (st.has(prefixes[k] + ".bias")) {
        auto v = st.to_f32(prefixes[k] + ".bias");
        if ((int)v.size() != n) FAIL("%s.bias: %zu values for %d rows", prefixes[k].c_str(), v.size(), n);
        b.insert(b.end(), v.begin(), v.end());
        any = true;
      } else {
        b.insert(b.end(), n, 0.f);
      }
    }
    if (any) L.bias = upload_f32v(place_rows(b, p.dest));
  }
  return L;
}
// a stack the fused kernels can't run is dequantised to 16 bits (fp16 when the stage asks for fp16, else bf16) and
// runs as a 16-bit linear; logged once per reason
WConv gg_fallback(const SafeTensors& st, const std::string& prefix, const GgPlan& p, const WConv& conv) {
  static std::mutex mu;
  static std::map<std::string, int> seen;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (seen[st.path() + "|" + p.why]++ == 0)
      LOGW("%s: %s: %s, dequantised to %s (further layers like it not logged)", st.path().c_str(), prefix.c_str(),
           p.why.c_str(), conv.to == WT::F16 ? "fp16" : "bf16");
  }
  return WConv{conv.to == WT::F16 ? WT::F16 : WT::BF16, false};
}
int gg_parts(const Linear& lin, kern::gg::Part* out) {
  const uint8_t* base = (const uint8_t*)lin.wp();
  if (!base) FAIL("linear: weights not resident");
  for (size_t k = 0; k < lin.gg.size(); k++) {
    out[k].w = base + lin.gg[k].off;
    out[k].rb = lin.gg[k].rb;
    out[k].type = lin.gg[k].type;
    out[k].n0 = lin.gg[k].n0;
    out[k].n = lin.gg[k].n;
  }
  return (int)lin.gg.size();
}
kern::gg::GAct gg_act(const Linear& lin, const QAct& qa, int r0, int n) {
  if (qa.K != lin.K) FAIL("linear: activation K %d != weight K %d", qa.K, lin.K);
  if (!kern::gg::act_ok(qa.xt)) FAIL("GGUF linear: activation %s", kern::dt_name(qa.xt));
  const bool q = qa.xt == WT::I8 || qa.xt == WT::I4;
  if (q && !qa.hx) FAIL("GGUF linear: int activations not prepared for GGUF weights");
  kern::gg::GAct a;
  a.x = (const uint8_t*)qa.x + (size_t)r0 * qa.ld * (q ? 1 : 2);
  a.ldx = qa.ld;
  a.xt = qa.xt;
  a.xs = q ? qa.sx + (size_t)r0 * (qa.ld / 32) : nullptr;
  a.xh = q ? qa.hx + (size_t)r0 * (qa.ld / 16) : nullptr;
  a.M = n;
  a.K = lin.K;
  return a;
}
// fp32 sums of rows [r0, r0 + n) (no bias) plus the LoRA tail `ex` -> acc [n][N], rounding as kern::gemm with a
// low-rank tail
void gg_sums(const Linear& lin, const QAct& qa, int r0, int n, const GemmExtra& ex, DBuf& acc) {
  kern::gg::Part parts[kern::gg::kMaxParts];
  const int np = gg_parts(lin, parts);
  acc = DBuf((size_t)n * lin.N * 4);
  kern::GemmOut t;
  t.out = acc.get(); t.ldo = lin.N; t.mode = kern::OutMode::StoreF32;
  kern::gg::gemm(parts, np, gg_act(lin, qa, r0, n), t, st_main());
  kern::gg::lora_acc(acc.as<float>(), lin.N, ex.lx + (size_t)r0 * ex.lr, ex.lr, ex.lw, ex.lr, n, lin.N, ex.lr, st_main());
}
// rows [r0, r0 + n) into o (o.out addresses row r0), with the LoRA tail `ex` when set
void gg_linear(const Linear& lin, const QAct& qa, int r0, int n, const kern::GemmOut& o, const GemmExtra& ex) {
  kern::GemmOut oo = o;
  if (lin.bias) oo.bias = lin.bias.as<float>();
  if (!ex) {
    kern::gg::Part parts[kern::gg::kMaxParts];
    const int np = gg_parts(lin, parts);
    kern::gg::gemm(parts, np, gg_act(lin, qa, r0, n), oo, st_main());
    return;
  }
  DBuf acc;
  gg_sums(lin, qa, r0, n, ex, acc);
  kern::gg::epilogue(acc.as<float>(), lin.N, n, lin.N, oo, st_main());
}
void gg_glu(const Linear& lin, const QAct& qa, int r0, int n, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
            const GemmExtra& ex) {
  if (!lin.glu_split) FAIL("GGUF linear: not a gate / up pair");
  const int F = lin.N / 2;
  void* o = (uint8_t*)out + (size_t)r0 * ldo * 2;
  if (ex) {
    DBuf acc;
    gg_sums(lin, qa, r0, n, ex, acc);
    kern::gg::glu_f32(acc.as<float>(), lin.N, n, F, o, ldo, out_f16, kind, st_main());
    return;
  }
  kern::gg::Part parts[kern::gg::kMaxParts];
  const int np = gg_parts(lin, parts);
  DBuf scratch((size_t)n * F * 4);  // fp32 gate values
  kern::gg::glu(parts, np, F, gg_act(lin, qa, r0, n), o, ldo, out_f16, kind, scratch.as<float>(), st_main());
}
// [q | k | v | rest] projection of rows [r0, r0 + n) (e addresses row 0): the bf16 GEMM output, then the per-head
// norm / RoPE and the V transpose, as kern::gemm_qkv's fused epilogue does them
void gg_qkv(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& e, const GemmExtra& ex) {
  const int hk = e.Hk ? e.Hk : e.H, nqkv = (e.H + 2 * hk) * 128, N = lin.N;
  if (e.H <= 0 || N < nqkv || (N > nqkv && !e.rest) || !e.vt || (!e.q && !e.q8) || (!e.k && !e.k8))
    FAIL("GGUF qkv: bad epilogue (H %d, Hk %d, N %d)", e.H, hk, N);
  DBuf y((size_t)n * N * 2);
  kern::GemmOut o;
  o.out = y.get(); o.ldo = N; o.mode = kern::OutMode::StoreBF16;
  gg_linear(lin, qa, r0, n, o, ex);
  kern::QKVEpi qe = e;  // rows [r0, r0 + n) of the q / k outputs, RoPE table and int8 scales
  qe.cs = e.cs ? e.cs + (size_t)r0 * 128 : nullptr;
  qe.q = e.q ? e.q + (size_t)r0 * e.ldq : nullptr;
  qe.k = e.k ? e.k + (size_t)r0 * e.ldk : nullptr;
  qe.q8 = e.q8 ? e.q8 + (size_t)r0 * e.ldq : nullptr; qe.sq = e.sq ? e.sq + (size_t)r0 * e.H : nullptr;
  qe.k8 = e.k8 ? e.k8 + (size_t)r0 * e.ldk : nullptr; qe.sk = e.sk ? e.sk + (size_t)r0 * hk : nullptr;
  kern::gg::qkv_epi16(y.as<bf16_t>(), N, n, qe, st_main());
  const bf16_t* v = y.as<bf16_t>() + (size_t)(e.H + hk) * 128;
  if (e.vt_hs == 128 * e.vt_ds) {
    kern::transpose_bf16(v, n, hk * 128, N, e.vt + r0, e.vt_ds, st_main());
  } else {
    for (int h = 0; h < hk; h++)
      kern::transpose_bf16(v + h * 128, n, 128, N, e.vt + (size_t)h * e.vt_hs + r0, e.vt_ds, st_main());
  }
  if (N > nqkv)
    HIP_CHECK(hipMemcpy2DAsync(e.rest + (size_t)r0 * e.ld_rest, e.ld_rest * 2, y.as<bf16_t>() + nqkv, (size_t)N * 2,
                               (size_t)(N - nqkv) * 2, n, hipMemcpyDeviceToDevice, st_main()));
}
// GGUF linears run one of two paths (the weight format only changes the dequantisation, not the runtime format):
// they read the block-quantised weights directly while a call is bound by weight bandwidth (latency: the fused GEMV
// up to kGemvMax rows, then the fused GEMM) and take the throughput path from the model's threshold (GgTune, measured
// at load) with 16-bit activations: the weights dequantised to the activation's type in a scratch buffer laid out as
// the dense loader lays a 16-bit linear out (gg_dense), then the dense GEMM with its epilogues. Both round the weights
// alike (ggml's value, RNE), and the GGUF GEMM accumulates, finishes its epilogues and adds a LoRA tail as the dense
// GEMM does, so the two give the same bits and the threshold only changes speed. Two dense epilogues differ in the
// last bits when compiled into the GGUF kernels (MOSS-Image's situ GLU, a QKV projection with a LoRA tail): those
// calls take the dense path from kGemvMax + 1 rows on every model (dense_only), so no threshold changes their numbers.
// The choice depends on the rows of the call (one item's segment), never on what else is batched with it. int8 / int4
// activations keep the fused GGUF GEMM (their per-32-column scales). A/B: KORAT_GGUF_FUSED_GEMM=1 never takes the
// dense path, =2 always does (more than kGemvMax rows); KORAT_GGUF_DENSE_MIN=n fixes the threshold.
static thread_local int t_gg_force = 0;  // gg_calibrate: 1 fused, 2 dense
static int gg_env_dense_min() {
  static const int v = getenv("KORAT_GGUF_DENSE_MIN") ? std::max(1, atoi(getenv("KORAT_GGUF_DENSE_MIN"))) : 0;
  return v;
}
bool gg_dense_path(const Linear& lin, const QAct& qa, int n, bool dense_only = false) {
  if (lin.wt != WT::GG || (qa.xt != WT::BF16 && qa.xt != WT::F16) || n <= kern::gg::kGemvMax) return false;
  if (t_gg_force) return t_gg_force == 2;
  static const int env_mode = getenv("KORAT_GGUF_FUSED_GEMM") ? atoi(getenv("KORAT_GGUF_FUSED_GEMM")) : 0;
  const int mode = g_gg_dense >= 0 ? g_gg_dense : env_mode;
  if (mode == 1 || mode == 2) return mode == 2;
  if (dense_only) return true;
  int t = gg_env_dense_min();
  if (!t) t = lin.gg_tune && lin.gg_tune->dense_min > 0 ? lin.gg_tune->dense_min : korat::sched::gg_dense_min();
  return n >= t;
}
// the dense 16-bit copy of a GGUF linear's weights (scratch; bias, LoRA and the rest stay with `lin`). glu: rows in
// the dense SwiGLU's [16 gate | 16 up] groups (gate / up pairs only), else in the GGUF linear's order.
Linear gg_dense(const Linear& lin, WT xt, bool glu) {
  if (glu && !lin.glu_split) FAIL("GGUF linear: not a gate / up pair");
  Linear d;
  d.N = lin.N; d.K = lin.K; d.wt = xt;
  const int64_t ld = lin.gg_pad && (lin.K * 2) % 4096 == 0 ? lin.K + 64 : lin.K;
  if (ld != lin.K) d.ldw = ld;
  d.w = DBuf((size_t)lin.N * ld * 2);
  kern::gg::Part parts[kern::gg::kMaxParts];
  const int np = gg_parts(lin, parts);
  kern::gg::dequant16(parts, np, lin.K, d.w.get(), ld, xt == WT::F16, glu, lin.N, st_main());
  return d;
}
// the LoRA tail of a gate / up pair on the dense SwiGLU: its low-rank up weights in the same row order
GemmExtra gg_glu_extra(const Linear& lin, const GemmExtra& ex, DBuf& lw) {
  if (!ex) return ex;
  lw = DBuf((size_t)lin.N * ex.lr * 2);
  kern::gg::glu_rows(ex.lw, (int64_t)ex.lr * 2, lw.get(), (int64_t)ex.lr * 2, lin.N, ex.lr * 2, st_main());
  GemmExtra e = ex;
  e.lw = lw.as<bf16_t>();
  return e;
}

// the 16-bit copy of an NF4 linear's weights (scratch, rows as loaded: already the dense layout, a gate / up pair in
// [16 gate | 16 up] groups); power-of-two row strides padded as the dense loader pads them
Linear nf4_dense(const Linear& lin, WT xt) {
  if (!lin.wp()) FAIL("linear: weights not resident");
  Linear d;
  d.N = lin.N; d.K = lin.K; d.wt = xt == WT::F16 ? WT::F16 : WT::BF16;
  const int64_t ld = (lin.K * 2) % 4096 == 0 ? lin.K + 64 : lin.K;
  if (ld != lin.K) d.ldw = ld;
  d.w = DBuf((size_t)lin.N * ld * 2);
  kern::nf4_dequant((const uint8_t*)lin.wp(), lin.wld() / 2, lin.ws.as<float>(), lin.qbs, lin.N, lin.K, d.wt == WT::F16,
                    d.w.get(), ld, st_main());
  return d;
}
// the dense copy a GEMM of `n` rows runs on instead of `lin` (empty: `lin` itself)
Linear dense_copy(const Linear& lin, WT xt, bool glu) {
  if (lin.wt == WT::NF4) return nf4_dense(lin, xt);
  if (lin.wt == WT::GG) return gg_dense(lin, xt, glu);
  return Linear();
}

// GGUF int8 / int4 activations: per-32-column scales (kern::QuantArgs::qblk)
void gg_quant_act(QAct& qa, kern::QuantArgs& a, int M, int K, int r0, WT xt) {
  const int64_t ld = K;
  if (qa.q.size() < (size_t)M * ld) qa.q = DBuf((size_t)M * ld);
  if (qa.s.size() < (size_t)M * (ld / 32) * 4) qa.s = DBuf((size_t)M * (ld / 32) * 4);
  if (qa.h.size() < (size_t)M * (ld / 16) * 4) qa.h = DBuf((size_t)M * (ld / 16) * 4);
  a.q = qa.q.as<int8_t>() + (size_t)r0 * ld;
  a.ldq = ld;
  a.qt = xt;
  a.sq = qa.s.as<float>() + (size_t)r0 * (ld / 32);
  a.hs = qa.h.as<float>() + (size_t)r0 * (ld / 16);
  a.qblk = 32;
  a.group = 0;
  qa.x = qa.q.get();
  qa.sx = qa.s.as<float>();
  qa.hx = qa.h.as<float>();
  qa.ld = ld;
}
}  // namespace

size_t placed_bytes(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv_in, const RowPlace& place) {
  WConv conv = conv_in;
  if (any_block(st, prefixes)) {
    GgPlan g = gg_plan(st, prefixes, place);
    if (g.ok) return g.bytes;
    conv = gg_fallback(st, prefixes[0], g, conv_in);
  }
  const Plan p = plan(st, prefixes, conv, place);
  return (size_t)p.L.N * p.pitch;
}

Linear load_linear_placed(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv_in,
                          bool want_bias, const RowPlace& place, void* host) {
  WConv conv = conv_in;
  if (any_block(st, prefixes)) {
    GgPlan g = gg_plan(st, prefixes, place);
    if (g.ok) return load_gg(st, prefixes, want_bias, g, host);
    conv = gg_fallback(st, prefixes[0], g, conv_in);
  }
  Plan p = plan(st, prefixes, conv, place);
  Linear L = std::move(p.L);
  const size_t bytes = (size_t)L.N * p.pitch;
  if (p.direct) {
    // the rows go straight from the file to their final place (asynchronous inside an UploadBatch)
    uint8_t* dst = (uint8_t*)host;
    if (!host) {
      L.w = DBuf(bytes, false);
      dst = L.w.as<uint8_t>();
    }
    if (p.pitch != p.rb) {  // zero padding (ordered before the reads' copies on the copy stream)
      if (host) memset(host, 0, bytes);
      else HIP_CHECK(hipMemsetAsync(dst, 0, bytes, dev().copy));
    }
    std::vector<float> sc;
    int64_t row = 0;
    for (auto& w : p.parts) {
      if (w.rows->nbytes != (size_t)w.N * p.rb) FAIL("%s: %zu bytes for %d rows of %zu", w.rows->name.c_str(), w.rows->nbytes, w.N, p.rb);
      RowDst d;
      d.base = dst;
      d.device = !host;
      d.pitch = p.pitch;
      d.map = p.map;
      d.map_base = row;
      st.read_rows(*w.rows, d);
      if (L.wt == WT::NF4) {  // absmax rows [N][K / qbs] follow their weight rows
        auto s = st.to_f32(w.scale);
        sc.insert(sc.end(), s.begin(), s.end());
      } else if (L.quantized()) {
        if (w.scale.empty()) sc.insert(sc.end(), w.N, 1.f);
        else {
          auto s = row_scales(st, w.scale, w.N, "weight scale");
          sc.insert(sc.end(), s.begin(), s.end());
        }
      }
      row += w.N;
    }
    if (L.quantized()) L.ws = upload_f32v(place_rows(sc, p.map, L.wt == WT::NF4 ? (size_t)(L.K / L.qbs) : 1));
  } else {
    // converted on the GPU, stacked, then placed with a row gather
    DBuf cat((size_t)L.N * p.rb, false), cat_s;
    if (L.quantized()) cat_s = DBuf((size_t)L.N * 4, false);
    int64_t row = 0;
    for (size_t k = 0; k < p.parts.size(); k++) {
      Linear x = load_gpu(st, prefixes[k], conv, false);
      if (x.N != p.parts[k].N || x.K != L.K || x.wt != L.wt || x.group != L.group) FAIL("%s: unexpected conversion result", prefixes[k].c_str());
      d2d(cat.as<uint8_t>() + (size_t)row * p.rb, x.w.get(), (size_t)x.N * p.rb);
      if (L.quantized()) d2d(cat_s.as<float>() + row, x.ws.get(), (size_t)x.N * 4);
      row += x.N;
      sync();
    }
    if (p.map) {
      std::vector<int> inv(L.N);
      for (int r = 0; r < L.N; r++) inv[(*p.map)[r]] = r;
      DBuf dinv = upload_weight(inv.data(), inv.size() * 4);
      DBuf g((size_t)L.N * p.rb, false);
      kern::gather_rows(cat.get(), g.get(), dinv.as<int>(), L.N, p.rb, st_main());
      if (L.quantized()) {
        DBuf gs((size_t)L.N * 4, false);
        kern::gather_rows(cat_s.get(), gs.get(), dinv.as<int>(), L.N, 4, st_main());
        sync();
        cat_s = std::move(gs);
      }
      sync();
      cat = std::move(g);
    }
    if (host) {
      sync();
      if (p.pitch != p.rb) memset(host, 0, bytes);
      HIP_CHECK(hipMemcpy2D(host, p.pitch, cat.get(), p.rb, p.rb, L.N, hipMemcpyDeviceToHost));
    } else if (p.pitch != p.rb) {
      L.w = DBuf(bytes, false);
      HIP_CHECK(hipMemsetAsync(L.w.get(), 0, bytes, st_main()));
      HIP_CHECK(hipMemcpy2DAsync(L.w.get(), p.pitch, cat.get(), p.rb, p.rb, L.N, hipMemcpyDeviceToDevice, st_main()));
      sync();
    } else {
      L.w = std::move(cat);
    }
    L.ws = std::move(cat_s);
  }
  if (want_bias) {
    std::vector<float> b;
    bool any = false;
    for (size_t k = 0; k < p.parts.size(); k++) {
      if (st.has(prefixes[k] + ".bias")) {
        auto v = st.to_f32(prefixes[k] + ".bias");
        if ((int)v.size() != p.parts[k].N) FAIL("%s.bias: %zu values for %d rows", prefixes[k].c_str(), v.size(), p.parts[k].N);
        b.insert(b.end(), v.begin(), v.end());
        any = true;
      } else {
        b.insert(b.end(), p.parts[k].N, 0.f);
      }
    }
    if (any) L.bias = upload_f32v(place_rows(b, p.map));
  }
  return L;
}

std::vector<size_t> block_image_offsets(const SafeTensors& st, const std::vector<std::vector<LinearSpec>>& blocks,
                                        const WConv& conv, size_t& bytes) {
  std::vector<size_t> mx;
  for (auto& specs : blocks) {
    if (mx.empty()) mx.assign(specs.size(), 0);
    if (specs.size() != mx.size()) FAIL("block_image_offsets: %zu linears in one block, %zu in another", specs.size(), mx.size());
    for (size_t k = 0; k < specs.size(); k++) mx[k] = std::max(mx[k], placed_bytes(st, specs[k].names, conv, specs[k].place));
  }
  std::vector<size_t> off;
  bytes = 0;
  for (size_t n : mx) {
    off.push_back(bytes);
    bytes += align_up(n, 256);
  }
  return off;
}

size_t gg_dense_scratch(const SafeTensors& st, const std::vector<LinearSpec>& specs) {
  if (!st.is_gguf()) return 0;
  std::set<size_t> cls;  // the scratch pool keeps one buffer per size class
  for (auto& s : specs) {
    int64_t N = 0, K = 0;
    for (auto& x : s.names) {
      const TInfo* w = st.find(x + ".weight");
      if (!w || !gg_block(w) || gg_forced(x) || !gguf::quant_type(w->gg) || !kern::gg::supported(w->gg) ||
          w->shape.size() != 2 || w->gg_row) {
        N = 0;
        break;
      }
      N += w->shape[0];
      K = w->shape[1];
    }
    if (!N) continue;
    const int64_t ld = s.place.pad && (K * 2) % 4096 == 0 ? K + 64 : K;
    cls.insert(scratch_size_class((size_t)N * ld * 2));
  }
  size_t n = 0;
  for (size_t c : cls) n += c;
  return n;
}

// the measured thresholds kept across runs, one line per GPU + model file + engine binary: "<key>\t<rows>"
namespace {
std::string gg_cache_file() {
  const char* x = getenv("XDG_CACHE_HOME");
  const char* h = getenv("HOME");
  if (x && *x) return std::string(x) + "/korat/gguf_dense_min.tsv";
  return h && *h ? std::string(h) + "/.cache/korat/gguf_dense_min.tsv" : "";
}
std::string gg_file_id(const std::filesystem::path& p) {
  std::error_code ec;
  const auto c = std::filesystem::weakly_canonical(p, ec);
  const auto& q = ec ? p : c;
  const auto sz = std::filesystem::is_regular_file(q, ec) ? std::filesystem::file_size(q, ec) : 0;
  const auto mt = std::filesystem::last_write_time(q, ec).time_since_epoch().count();
  return strf("%s:%llu:%lld", q.string().c_str(), (unsigned long long)sz, (long long)mt);
}
}  // namespace

void gg_calibrate(GgTune& t, const std::vector<const Linear*>& probe_in, const std::string& path, const std::string& part) {
  if (gg_env_dense_min()) return;  // fixed by the environment
  const std::string what = part.empty() ? path : path + " (" + part + ")";
  std::vector<const Linear*> probe;
  for (const Linear* l : probe_in)
    if (l && l->wt == WT::GG && l->w) probe.push_back(l);
  if (probe.empty()) {
    for (const Linear* l : probe_in)
      if (l && l->wt == WT::GG) {  // GGUF, but nothing resident to time
        LOGI("%s: GGUF throughput path from %d rows (device default; no resident block to measure)", what.c_str(),
             korat::sched::gg_dense_min());
        break;
      }
    return;
  }
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  const korat::device::Gpu& g = korat::device::gpu();
  std::error_code ec;
  const std::string key = strf("%s/%d/%zu/%zu|%s|%s|%s", g.gfx.c_str(), g.wgps, g.l2, g.vram, gg_file_id(path).c_str(),
                               part.c_str(), gg_file_id(std::filesystem::read_symlink("/proc/self/exe", ec)).c_str());
  const std::string cache = gg_cache_file();
  if (!cache.empty()) {
    std::ifstream f(cache);
    std::string line;
    int hit = 0;
    while (std::getline(f, line)) {
      const size_t tab = line.rfind('\t');
      if (tab != std::string::npos && line.compare(0, tab, key) == 0 && tab == key.size()) hit = atoi(line.c_str() + tab + 1);
    }
    if (hit > 0) {
      t.dense_min = hit;
      if (hit == INT_MAX) LOGI("%s: GGUF throughput path never (measured on this GPU before)", what.c_str());
      else LOGI("%s: GGUF throughput path from %d rows (measured on this GPU before)", what.c_str(), hit);
      return;
    }
  }
  Timer tm;
  static const int grid[] = {16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048};
  int64_t kmax = 0, ymax = 0, fmax = 0;
  size_t wmax = 0;
  for (const Linear* l : probe) {
    kmax = std::max<int64_t>(kmax, l->K);
    ymax = std::max<int64_t>(ymax, l->glu_split ? l->N / 2 : l->N);
    if (l->glu_split) fmax = std::max<int64_t>(fmax, l->N / 2);
    wmax = std::max(wmax, (size_t)l->N * (l->K + 64) * 2);
  }
  // rows the activation / output / GLU scratch leave room for next to one dense copy, within half the free VRAM
  const size_t avail = device_free_mem() / 2;
  int mcap = 0;
  for (int m : grid)
    if (wmax + (size_t)m * (2 * kmax + 2 * ymax + 4 * fmax) <= avail) mcap = m;
  if (!mcap) {
    LOGI("%s: GGUF throughput path from %d rows (device default; no VRAM to measure)", what.c_str(),
         korat::sched::gg_dense_min());
    return;
  }
  // bf16 activation rows: 128 rows of uniform [-1, 1) values repeated
  const int r = std::min(128, mcap);
  std::vector<bf16_t> h((size_t)r * kmax);
  uint32_t z = 0x9E3779B9u;
  for (auto& v : h) {
    z = z * 1664525u + 1013904223u;
    v = f2bf((int32_t)z * (1.f / 2147483648.f));
  }
  DBuf x((size_t)mcap * kmax * 2), y((size_t)mcap * ymax * 2);
  HIP_CHECK(hipMemcpyAsync(x.get(), h.data(), h.size() * 2, hipMemcpyHostToDevice, st_main()));
  for (int64_t done_r = r; done_r < mcap; done_r *= 2)
    HIP_CHECK(hipMemcpyAsync(x.as<bf16_t>() + done_r * kmax, x.get(), (size_t)std::min<int64_t>(done_r, mcap - done_r) * kmax * 2,
                             hipMemcpyDeviceToDevice, st_main()));
  hipEvent_t e0, e1;
  HIP_CHECK(hipEventCreate(&e0));
  HIP_CHECK(hipEventCreate(&e1));
  const int saved = t_gg_force;
  // the probe's calls at m rows on one path (1 fused, 2 dense), ms
  auto run = [&](int m, int path) {
    t_gg_force = path;
    HIP_CHECK(hipEventRecord(e0, st_main()));
    for (const Linear* l : probe) {
      QAct qa;
      qa.x = x.get(); qa.xt = WT::BF16; qa.ld = l->K; qa.M = m; qa.K = l->K;
      qa.xbp = x.as<bf16_t>(); qa.ldb = l->K;
      if (l->glu_split) {
        linear_swiglu(*l, qa, y.get(), l->N / 2, false);
      } else {
        kern::GemmOut o;
        o.out = y.get(); o.ldo = l->N; o.mode = kern::OutMode::StoreBF16;
        linear_rows(*l, qa, 0, m, o, {}, true);
      }
    }
    HIP_CHECK(hipEventRecord(e1, st_main()));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    return ms;
  };
  struct Pt { int m; float f, d; };
  std::vector<Pt> pts;
  int wins = 0;
  for (int m : grid) {
    if (m > mcap) break;
    run(m, 1);
    run(m, 2);  // warm-up (scratch sizes, tile choices)
    float f = 1e30f, d = 1e30f;
    for (int i = 0; i < 3; i++) {
      f = std::min(f, run(m, 1));
      d = std::min(d, run(m, 2));
    }
    pts.push_back({m, f, d});
    wins = d < f ? wins + 1 : 0;
    if (wins == 2) break;
  }
  t_gg_force = saved;
  HIP_CHECK(hipEventDestroy(e0));
  HIP_CHECK(hipEventDestroy(e1));
  // the first row count of the final run of dense wins (two in a row, or the largest one measured); none: never
  int dm = INT_MAX;
  size_t at = pts.size();
  if (wins > 0) {
    at = pts.size() - wins;
    dm = pts[at].m;
  }
  t.dense_min = dm;
  if (!cache.empty()) {
    std::filesystem::create_directories(std::filesystem::path(cache).parent_path(), ec);
    std::ofstream(cache, std::ios::app) << key << '\t' << dm << '\n';
  }
  std::string near;
  for (size_t i = at > 0 ? at - 1 : 0; i < pts.size() && i <= at + 1; i++)
    near += strf("%s%d %.2f/%.2f", near.empty() ? "" : ", ", pts[i].m, pts[i].f, pts[i].d);
  if (dm == INT_MAX)
    LOGI("%s: GGUF throughput path never (the fused GEMM is faster up to %d rows; fused / dense ms of %zu linears: %s), "
         "measured in %.0f ms",
         what.c_str(), pts.back().m, probe.size(), near.c_str(), tm.ms());
  else
    LOGI("%s: GGUF throughput path from %d rows on this GPU (fused / dense ms of %zu linears: %s), measured in %.0f ms",
         what.c_str(), dm, probe.size(), near.c_str(), tm.ms());
}

std::vector<size_t> block_bytes(const SafeTensors& st, const std::string& prefix, int L, const WConv& conv, const char* skip) {
  std::vector<size_t> per(std::max(L, 0), 0);
  for (auto it = st.all().lower_bound(prefix); it != st.all().end() && it->first.rfind(prefix, 0) == 0; ++it) {
    const char* s = it->first.c_str() + prefix.size();
    char* e = nullptr;
    const int64_t i = strtoll(s, &e, 10);
    if (e == s || *e != '.' || i < 0 || i >= L) continue;
    if (skip && it->first.find(skip) != std::string::npos) continue;
    const TInfo& ti = it->second;
    size_t n = stored_gpu_bytes(ti);
    if ((ti.dt == DT::BF16 || ti.dt == DT::F16 || ti.dt == DT::F32) && ti.shape.size() == 2)
      n = (size_t)ti.numel() * kern::dt_bits(conv.to) / 8;
    per[i] += n;
  }
  return per;
}

void load_block_linears(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                        const std::vector<Linear*>& out, uint8_t* host, const std::vector<size_t>& off) {
  for (size_t k = 0; k < specs.size(); k++)
    *out[k] = load_linear_placed(st, specs[k].names, conv, specs[k].bias, specs[k].place, host ? host + off[k] : nullptr);
}

std::vector<size_t> load_block_file(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                                    const std::vector<Linear*>& out) {
  {
    UploadBatch b;  // its own batch: the weights go as soon as their reads landed
    UploadBatch::Use use(b);
    load_block_linears(st, specs, conv, out);
    b.wait();
  }
  std::vector<size_t> sizes;
  for (Linear* l : out) {
    sizes.push_back(l->w.size());
    l->w.reset();
  }
  return sizes;
}

bool placed_direct(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place) {
  if (any_block(st, prefixes)) return gg_plan(st, prefixes, place).ok;
  return plan(st, prefixes, conv, place).direct;
}

bool read_placed_rows(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                      const RowPlace& place, uint8_t* dst, bool device) {
  if (any_block(st, prefixes)) {  // as load_gg
    GgPlan p = gg_plan(st, prefixes, place);
    if (!p.ok) return false;
    for (size_t k = 0; k < p.ts.size(); k++) {
      RowDst d;
      d.device = device;
      if (p.one) {
        d.base = dst;
        d.pitch = (size_t)p.L.gg[0].rb;
        d.map = p.dest;
        d.map_base = p.src0[k];
      } else {
        d.base = dst + p.toff[k];
        d.pitch = (size_t)align_up(p.ts[k]->nbytes / p.ts[k]->shape[0], 16);
      }
      st.read_rows(*p.ts[k], d);
    }
    return true;
  }
  Plan p = plan(st, prefixes, conv, place);  // as load_linear_placed's direct branch
  if (!p.direct) return false;
  if (!device && p.pitch != p.rb) memset(dst, 0, (size_t)p.L.N * p.pitch);
  int64_t row = 0;
  for (auto& w : p.parts) {
    RowDst d;
    d.base = dst;
    d.device = device;
    d.pitch = p.pitch;
    d.map = p.map;
    d.map_base = row;
    st.read_rows(*w.rows, d);
    row += w.N;
  }
  return true;
}

std::vector<datapath::WeightStream::Part> LinearBlockSource::parts(int u) {
  std::vector<datapath::WeightStream::Part> p;
  for (Linear* l : lins_[u]) p.push_back({&l->w, &l->wext, 0, 0});
  return p;
}

std::vector<size_t> LinearBlockSource::layout(const std::vector<int>& us, size_t& bytes) {
  std::vector<std::vector<LinearSpec>> all;
  for (int u : us) all.push_back(specs_[u]);
  return block_image_offsets(*st_, all, conv_, bytes);
}

void LinearBlockSource::load(int u, uint8_t* host, const std::vector<size_t>& off) {
  load_block_linears(*st_, specs_[u], conv_, lins_[u], host, off);
}

std::vector<size_t> LinearBlockSource::load_meta(int u) { return load_block_file(*st_, specs_[u], conv_, lins_[u]); }

void LinearBlockSource::reload(int u, std::vector<DBuf>& out) {  // fresh buffers (converted linears: synchronous)
  std::vector<Linear> tmp(specs_[u].size());
  std::vector<Linear*> p;
  for (Linear& l : tmp) p.push_back(&l);
  load_block_linears(*st_, specs_[u], conv_, p);
  out.clear();
  for (Linear& l : tmp) out.push_back(std::move(l.w));
}

bool LinearBlockSource::direct(int u) {
  for (const LinearSpec& x : specs_[u])
    if (!placed_direct(*st_, x.names, conv_, x.place)) return false;
  return true;
}

void LinearBlockSource::read_rows(int u, uint8_t* dst, bool device, const std::vector<size_t>& off) {
  const std::vector<LinearSpec>& s = specs_[u];
  for (size_t k = 0; k < s.size(); k++)
    if (!read_placed_rows(*st_, s[k].names, conv_, s[k].place, dst + off[k], device))
      FAIL("%s: %s is converted at load, it cannot be read as stored", st_->path().c_str(), s[k].names[0].c_str());
}

Linear load_linear(const SafeTensors& st, const std::string& prefix, const WConv& conv, bool want_bias) {
  return load_linear_placed(st, {prefix}, conv, want_bias, {});
}

Linear load_linear_cat(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv) {
  return load_linear_placed(st, prefixes, conv, true, {});
}

Linear load_linear_swiglu(const SafeTensors& st, const std::string& gate, const std::string& up, const WConv& conv) {
  RowPlace pl;
  pl.kind = RowPlace::Swiglu;
  return load_linear_placed(st, {gate, up}, conv, false, pl);
}

Linear load_linear_swiglu_fused(const SafeTensors& st, const std::string& gate_up, const WConv& conv) {
  RowPlace pl;
  pl.kind = RowPlace::Swiglu;
  return load_linear_placed(st, {gate_up}, conv, false, pl);
}

Linear load_linear_glu_hidden_first(const SafeTensors& st, const std::string& up_gate, const WConv& conv) {
  RowPlace pl;
  pl.kind = RowPlace::SwigluUpFirst;
  return load_linear_placed(st, {up_gate}, conv, false, pl);
}

void quant_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps,
               const Linear& lin, WT act, bool keep_bf16) {
  const WT xt = act_for(lin.wt, act);
  qa.M = M; qa.K = K; qa.xt = xt; qa.sx = nullptr; qa.hx = nullptr; qa.xbp = nullptr; qa.ldb = 0;
  const bool in16 = pro == kern::Pro::BF16 || pro == kern::Pro::F16;
  const WT in_t = pro == kern::Pro::F16 ? WT::F16 : WT::BF16;
  if (in16 && lin.group == 0 && xt == in_t && (!keep_bf16 || in_t == WT::BF16)) {  // use the rows as they are
    qa.x = x; qa.ld = ldx;
    if (keep_bf16) { qa.xbp = (const bf16_t*)x; qa.ldb = ldx; }
    return;
  }
  kern::QuantArgs a;
  a.x = x; a.ldx = ldx; a.M = M; a.K = K; a.pro = pro; a.vec = vec; a.eps = eps; a.group = lin.group;
  const int64_t ld = K == lin.K ? act_ld(lin, xt) : K;
  if (lin.wt == WT::GG && (xt == WT::I8 || xt == WT::I4)) {
    gg_quant_act(qa, a, M, K, 0, xt);
  } else if (kern::dt_quantized(xt)) {
    const size_t qb = (size_t)M * ld * kern::dt_bits(xt) / 8;
    if (qa.q.size() < qb) qa.q = DBuf(qb);
    if (qa.s.size() < (size_t)M * 4) qa.s = DBuf((size_t)M * 4);
    a.q = qa.q.get(); a.ldq = ld; a.qt = xt; a.sq = qa.s.as<float>();
    qa.x = qa.q.get();
    qa.sx = qa.s.as<float>();
  } else {
    if (qa.xr.size() < (size_t)M * ld * 2) qa.xr = DBuf((size_t)M * ld * 2);
    a.xr = qa.xr.as<bf16_t>(); a.ldxr = ld; a.xr_f16 = xt == WT::F16;
    qa.x = qa.xr.get();
  }
  qa.ld = ld;
  if (keep_bf16) {
    if (pro == kern::Pro::BF16) {
      qa.xbp = (const bf16_t*)x; qa.ldb = ldx;
    } else {
      if (qa.xb.size() < (size_t)M * K * 2) qa.xb = DBuf((size_t)M * K * 2);
      a.xo = qa.xb.as<bf16_t>(); a.ldxo = K;
      qa.xbp = qa.xb.as<bf16_t>(); qa.ldb = K;
    }
  }
  if (!rt::seg_quant(a)) kern::quant_rows(a, st_main());  // else queued: the prologue of the GEMV that reads it
}

void quant_act_seg(QAct& qa, const float* x, int64_t ldx, int M, int K, int r0, int n, kern::Pro pro, const float* vec,
                   const float* vec2, float eps, const Linear& lin, WT act, bool keep_bf16) {
  if (pro == kern::Pro::BF16 || pro == kern::Pro::F16) FAIL("quant_act_seg: needs an fp32 prologue");
  const WT xt = act_for(lin.wt, act);
  qa.M = M; qa.K = K; qa.xt = xt; qa.hx = nullptr;
  kern::QuantArgs a;
  a.x = x + (int64_t)r0 * ldx; a.ldx = ldx; a.M = n; a.K = K; a.pro = pro; a.vec = vec; a.vec2 = vec2; a.eps = eps;
  a.group = lin.group;
  const int64_t ld = K == lin.K ? act_ld(lin, xt) : K;
  if (lin.wt == WT::GG && (xt == WT::I8 || xt == WT::I4)) {
    gg_quant_act(qa, a, M, K, r0, xt);
  } else if (kern::dt_quantized(xt)) {
    const size_t qb = (size_t)M * ld * kern::dt_bits(xt) / 8;
    if (qa.q.size() < qb) qa.q = DBuf(qb);
    if (qa.s.size() < (size_t)M * 4) qa.s = DBuf((size_t)M * 4);
    a.q = qa.q.as<uint8_t>() + (size_t)r0 * ld * kern::dt_bits(xt) / 8; a.ldq = ld; a.qt = xt;
    a.sq = qa.s.as<float>() + r0;
    qa.x = qa.q.get();
    qa.sx = qa.s.as<float>();
  } else {
    if (qa.xr.size() < (size_t)M * ld * 2) qa.xr = DBuf((size_t)M * ld * 2);
    a.xr = qa.xr.as<bf16_t>() + (size_t)r0 * ld; a.ldxr = ld; a.xr_f16 = xt == WT::F16;
    qa.x = qa.xr.get();
    qa.sx = nullptr;
  }
  qa.ld = ld;
  qa.xbp = nullptr; qa.ldb = 0;
  if (keep_bf16) {
    if (qa.xb.size() < (size_t)M * K * 2) qa.xb = DBuf((size_t)M * K * 2);
    a.xo = qa.xb.as<bf16_t>() + (size_t)r0 * K; a.ldxo = K;
    qa.xbp = qa.xb.as<bf16_t>(); qa.ldb = K;
  }
  kern::quant_rows(a, st_main());
}

static void apply_extra(kern::GemmA& g, const GemmExtra& ex, int r0) {
  if (ex.lr > 0) { g.lx = ex.lx + (size_t)r0 * ex.lr; g.lw = ex.lw; g.lr = ex.lr; }
}

static kern::GemmA gemm_args(const Linear& lin, const QAct& qa) {
  if (lin.wt == WT::GG || lin.wt == WT::NF4) FAIL("internal: %s linear on the dense GEMM path", kern::dt_name(lin.wt));
  if (qa.K != lin.K) FAIL("linear: activation K %d != weight K %d", qa.K, lin.K);
  if (!lin.wp()) FAIL("linear: weights not resident");
  return kern::GemmA{qa.x, qa.ld, qa.xt, qa.sx, lin.wp(), lin.wld(), lin.wt,
                     lin.quantized() ? lin.ws.as<float>() : nullptr, qa.M, lin.N, lin.K};
}

void linear(const Linear& lin, const QAct& qa, const kern::GemmOut& o) {
  if (lin.wt == WT::GG || lin.wt == WT::NF4) {
    linear_rows(lin, qa, 0, qa.M, o, {}, true);
    return;
  }
  kern::GemmOut oo = o;
  if (lin.bias) oo.bias = lin.bias.as<float>();
  rt::gemm(gemm_args(lin, qa), oo, st_main());
}

void linear_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::GemmOut& o, const GemmExtra& ex,
                 bool no_lora) {
  if (n <= 0) return;
  if (lin.wt == WT::GG && !gg_dense_path(lin, qa, n)) {
    gg_linear(lin, qa, r0, n, o, ex);
    if (!ex && !no_lora && lin.lora_active()) {
      if (!qa.xbp) FAIL("linear_rows: LoRA branch needs the bf16 input rows");
      linear_lora(lin, qa.xbp + (size_t)r0 * qa.ldb, qa.ldb, n, o, r0);
    }
    return;
  }
  const Linear dv = dense_copy(lin, qa.xt, false);
  kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  g.x = (const uint8_t*)qa.x + (size_t)r0 * qa.ld * kern::dt_bits(qa.xt) / 8;
  if (g.sx) g.sx += r0;
  g.M = n;
  apply_extra(g, ex, r0);
  kern::GemmOut oo = o;
  if (lin.bias) oo.bias = lin.bias.as<float>();
  rt::gemm(g, oo, st_main());
  if (!ex && !no_lora && lin.lora_active()) {
    if (!qa.xbp) FAIL("linear_rows: LoRA branch needs the bf16 input rows");
    linear_lora(lin, qa.xbp + (size_t)r0 * qa.ldb, qa.ldb, n, o, r0);
  }
}

void linear_any(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, WT act) {
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, act, false);
  linear(lin, qa, o);
}

void linear_swiglu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16) {
  if (lin.wt == WT::GG) {
    if (lin.lora_active()) FAIL("GGUF gate / up pair with a runtime LoRA branch is not supported");
    if (!gg_dense_path(lin, qa, qa.M)) {
      gg_glu(lin, qa, 0, qa.M, out, ldo, out_f16, kern::Glu::Silu, {});
      return;
    }
    const Linear dv = gg_dense(lin, qa.xt, true);
    rt::gemm_swiglu(gemm_args(dv, qa), out, ldo, out_f16, st_main());
    return;
  }
  if (lin.wt == WT::NF4) {
    const Linear dv = nf4_dense(lin, qa.xt);
    rt::gemm_swiglu(gemm_args(dv, qa), out, ldo, out_f16, st_main());
    return;
  }
  rt::gemm_swiglu(gemm_args(lin, qa), out, ldo, out_f16, st_main());
}

void linear_glu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Glu kind, const GemmExtra& ex) {
  if (!ex && lin.lora_active()) FAIL("linear_glu: the runtime LoRA branch must come in as a GemmExtra");
  if (lin.wt == WT::GG) {
    if (!gg_dense_path(lin, qa, qa.M, kind == kern::Glu::Situ)) {
      gg_glu(lin, qa, 0, qa.M, out, ldo, out_f16, kind, ex);
      return;
    }
    const Linear dv = gg_dense(lin, qa.xt, true);
    DBuf lw;
    kern::GemmA g = gemm_args(dv, qa);
    apply_extra(g, gg_glu_extra(lin, ex, lw), 0);
    rt::gemm_glu(g, out, ldo, out_f16, kind, st_main());
    return;
  }
  const Linear dv = dense_copy(lin, qa.xt, true);
  kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  apply_extra(g, ex, 0);
  rt::gemm_glu(g, out, ldo, out_f16, kind, st_main());
}

static kern::GemmA rows_args(const Linear& lin, const QAct& qa, int r0, int n);

void linear_glu_rows(const Linear& lin, const QAct& qa, int r0, int n, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                     const GemmExtra& ex) {
  if (n <= 0) return;
  if (lin.wt == WT::GG && !gg_dense_path(lin, qa, n, kind == kern::Glu::Situ)) {
    gg_glu(lin, qa, r0, n, out, ldo, out_f16, kind, ex);
    return;
  }
  const Linear dv = dense_copy(lin, qa.xt, true);
  DBuf lw;
  kern::GemmA g = rows_args(dv.w ? dv : lin, qa, r0, n);
  apply_extra(g, lin.wt == WT::GG ? gg_glu_extra(lin, ex, lw) : ex, r0);
  rt::gemm_glu(g, (uint8_t*)out + (size_t)r0 * ldo * 2, ldo, out_f16, kind, st_main());
}

void linear_qkv_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& e, const GemmExtra& ex) {
  if (n <= 0) return;
  if (lin.wt == WT::GG && !gg_dense_path(lin, qa, n, (bool)ex)) {
    gg_qkv(lin, qa, r0, n, e, ex);
    return;
  }
  const Linear dv = dense_copy(lin, qa.xt, false);
  kern::GemmA g = rows_args(dv.w ? dv : lin, qa, r0, n);
  apply_extra(g, ex, r0);
  kern::QKVEpi q = e;
  if (q.cs) q.cs += (size_t)r0 * 128;
  if (q.q) q.q += (size_t)r0 * q.ldq;
  if (q.k) q.k += (size_t)r0 * q.ldk;
  if (q.q8) q.q8 += (size_t)r0 * q.ldq;
  if (q.sq) q.sq += (size_t)r0 * q.H;
  if (q.k8) q.k8 += (size_t)r0 * q.ldk;
  if (q.sk) q.sk += (size_t)r0 * (q.Hk ? q.Hk : q.H);
  if (q.vt) q.vt += r0;
  if (q.rest) q.rest += (size_t)r0 * q.ld_rest;
  rt::gemm_qkv(g, lin.bias ? lin.bias.as<float>() : nullptr, q, st_main());
}

static kern::GemmA rows_args(const Linear& lin, const QAct& qa, int r0, int n) {
  kern::GemmA g = gemm_args(lin, qa);
  g.x = (const uint8_t*)qa.x + (size_t)r0 * qa.ld * kern::dt_bits(qa.xt) / 8;
  if (g.sx) g.sx += r0;
  g.M = n;
  return g;
}

void linear_qkv(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex) {
  if (!ex && lin.lora_active()) FAIL("linear_qkv: the runtime LoRA branch must come in as a GemmExtra");
  if (lin.wt == WT::GG && !gg_dense_path(lin, qa, qa.M, (bool)ex)) {
    gg_qkv(lin, qa, 0, qa.M, e, ex);
    return;
  }
  const Linear dv = dense_copy(lin, qa.xt, false);
  kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  apply_extra(g, ex, 0);
  rt::gemm_qkv(g, lin.bias ? lin.bias.as<float>() : nullptr, e, st_main());
}

// ---------------- per-request LoRA strengths ----------------
static thread_local const LoraRun* t_lora_run = nullptr;
const LoraRun* lora_run() { return t_lora_run; }
LoraRun::Use::Use(const LoraRun* r) : prev(t_lora_run) { t_lora_run = r; }
LoraRun::Use::~Use() { t_lora_run = prev; }

void LoraRun::add(int r0, int n, const std::vector<float>& strengths) {
  if (nseg == 0 && nslots == 0) nslots = (int)strengths.size();
  if ((int)strengths.size() != nslots) FAIL("LoraRun: %zu strengths for %d LoRA slots", strengths.size(), nslots);
  if ((int)row_seg.size() < r0 + n) row_seg.resize(r0 + n, 0);
  for (int i = 0; i < n; i++) row_seg[r0 + i] = nseg;
  scale.insert(scale.end(), strengths.begin(), strengths.end());
  nseg++;
}
void LoraRun::upload_all() {
  if (nslots == 0 || row_seg.empty()) return;
  d_scale = upload(scale);
  d_row_seg = upload(row_seg);
}
bool LoraRun::row_uses(const LoraPart& p, int row) const {
  if (row < 0 || row >= (int)row_seg.size()) return false;
  const int sg = row_seg[row];
  for (int s : p.slot)
    if (s >= 0 && s < nslots && scale[(size_t)sg * nslots + s] != 0.f) return true;
  return false;
}

std::vector<RowRun> lora_runs(const Linear& lin, const std::vector<int>& starts, int M) {
  const LoraRun* run = lora_run();
  const bool act = lin.lora_active();
  if (!act || !run || run->nseg <= 1 || lin.loras.size() != 1 || lin.loras[0].slot.empty() || starts.size() <= 1)
    return {{0, M, act}};
  std::vector<RowRun> out;
  for (size_t i = 0; i < starts.size(); i++) {
    const int r0 = starts[i], r1 = i + 1 < starts.size() ? starts[i + 1] : M;
    const bool u = run->row_uses(lin.loras[0], r0);
    if (!out.empty() && out.back().lora == u) out.back().n += r1 - r0;
    else out.push_back({r0, r1 - r0, u});
  }
  return out;
}

bool LoraRun::any(const LoraPart& p) const {
  for (int sg = 0; sg < nseg; sg++)
    for (int s : p.slot)
      if (s >= 0 && s < nslots && scale[(size_t)sg * nslots + s] != 0.f) return true;
  return false;
}

bool Linear::lora_active() const {
  if (loras.empty()) return false;
  const LoraRun* run = lora_run();
  for (auto& p : loras) {
    if (p.slot.empty()) return true;               // fixed (folded) LoRA set
    if (run && run->nslots > 0 && run->any(p)) return true;
  }
  return false;
}

// scale the low-rank activations of rows [row0, row0 + M) of the current pass by their requests' strengths
static void lora_scale_rows(const LoraPart& p, bf16_t* lx, int M, int64_t row0) {
  if (p.slot.empty()) return;
  const LoraRun* run = lora_run();
  if (!run || run->nslots == 0 || !run->d_scale) FAIL("LoRA with per-request strengths used outside a LoraRun");
  if ((int64_t)run->row_seg.size() < row0 + M) FAIL("LoraRun covers %zu rows, pass uses %" PRId64 "", run->row_seg.size(), row0 + M);
  kern::lora_scale(lx, M, p.r, row0, run->d_row_seg.as<int>(), p.dslot.as<int>(), run->d_scale.as<float>(), run->nslots,
                   st_main());
}

GemmExtra lora_extra(const Linear& lin, const bf16_t* x, int64_t ldx, int M, DBuf& scratch) {
  GemmExtra ex;
  if (!lin.lora_active()) return ex;
  if (!x) FAIL("lora_extra: the LoRA branch needs the bf16 input rows");
  if (lin.loras.size() != 1 || lin.loras[0].r % 8 != 0) FAIL("lora_extra: expects one LoRA part of rank %% 8 == 0");
  const LoraPart& p = lin.loras[0];
  if (scratch.size() < (size_t)M * p.r * 2) scratch = DBuf((size_t)M * p.r * 2);
  kern::GemmOut t;
  t.out = scratch.get(); t.ldo = p.r; t.mode = kern::OutMode::StoreBF16;
  rt::gemm_bf16(x, ldx, p.a.as<bf16_t>(), lin.K, M, p.r, lin.K, t, st_main());
  lora_scale_rows(p, scratch.as<bf16_t>(), M, 0);
  ex.lx = scratch.as<bf16_t>(); ex.lw = p.b.as<bf16_t>(); ex.lr = p.r;
  return ex;
}

void linear_lora(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, int64_t row0) {
  if (!lin.lora_active()) return;
  kern::GemmOut oo = o;
  oo.bias = nullptr;
  oo.act = kern::Act::None;
  if (oo.mode == kern::OutMode::StoreBF16) oo.mode = kern::OutMode::AddBF16;
  if (oo.mode == kern::OutMode::StoreF32) oo.mode = kern::OutMode::AddF32;
  for (auto& p : lin.loras) {
    DBuf tmp((size_t)M * p.r * 2);
    kern::GemmOut t;
    t.out = tmp.get(); t.ldo = p.r; t.mode = kern::OutMode::StoreBF16;
    rt::gemm_bf16(x, ldx, p.a.as<bf16_t>(), lin.K, M, p.r, lin.K, t, st_main());
    lora_scale_rows(p, tmp.as<bf16_t>(), M, row0);
    rt::gemm_bf16(tmp.as<bf16_t>(), p.r, p.b.as<bf16_t>(), p.r, M, lin.N, p.r, oo, st_main());
  }
}

// f(i) for i in [0, n) on up to 8 threads (n large: load-time re-layouts)
template <class F>
static void parallel_for(int n, F&& f) {
  const int T = std::min(8, n / 16);
  if (T <= 1) {
    for (int i = 0; i < n; i++) f(i);
    return;
  }
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < T; t++)
    th.emplace_back([&] {
      for (int i; (i = next++) < n;) f(i);
    });
  for (auto& x : th) x.join();
}

Conv load_conv(const SafeTensors& st, const std::string& prefix, bool causal_last) {
  Conv c;
  const TInfo& t = st.info(prefix + ".weight");
  c.cout = (int)t.shape[0];
  c.cin = (int)t.shape[1];
  c.k = (int)t.shape.back();
  const int kh = (int)t.shape[t.shape.size() - 2];
  if (kh != c.k) FAIL("%s: non-square kernel", prefix.c_str());
  int kt = 1;  // temporal taps (causal 3D convolutions)
  for (size_t i = 2; i + 2 < t.shape.size(); i++) kt *= (int)t.shape[i];
  if (kt != 1 && !(causal_last && t.shape.size() == 5))
    FAIL("%s: temporal kernel size %d unsupported", prefix.c_str(), kt);
  c.cin_p = pad32(c.cin);
  c.cout_p = pad32(c.cout);
  const int taps = c.k * c.k;
  std::vector<uint16_t> h((size_t)c.cout_p * taps * c.cin_p, 0);
  // [Co][Ci][kt][taps] -> [Co_p][taps][Ci_p]; a single frame through a causal conv (zero frames in front) only
  // meets the last temporal tap
  auto relayout = [&](auto&& get) {
    parallel_for(c.cout, [&](int o) {
      for (int t2 = 0; t2 < taps; t2++) {
        uint16_t* d = h.data() + ((size_t)o * taps + t2) * c.cin_p;
        for (int i = 0; i < c.cin; i++) d[i] = get((((size_t)o * c.cin + i) * kt + (kt - 1)) * taps + t2);
      }
    });
  };
  if (t.dt == DT::BF16) {  // bf16 stays bf16 (f2bf(bf2f(x)) == x up to NaN quieting, kept)
    std::vector<uint16_t> w;
    const uint16_t* p = (const uint16_t*)st.data(t);
    if (t.nbytes >= (1u << 20)) {
      w.resize(t.nbytes / 2);
      st.read(t, w.data());
      p = w.data();
    }
    relayout([&](size_t j) {
      const uint16_t x = p[j];
      return (x & 0x7fff) > 0x7f80 ? (uint16_t)(x | 0x40) : x;
    });
  } else {
    const std::vector<float> w = st.to_f32(prefix + ".weight");
    relayout([&](size_t j) { return f2bf(w[j]); });
  }
  c.w = upload_weight(h.data(), h.size() * 2);
  std::vector<float> b(c.cout_p, 0.f);
  if (st.has(prefix + ".bias")) {
    auto bb = st.to_f32(prefix + ".bias");
    for (int o = 0; o < c.cout; o++) b[o] = bb[o];
  }
  c.b = upload_weight(b.data(), b.size() * 4);
  return c;
}

}  // namespace korat
