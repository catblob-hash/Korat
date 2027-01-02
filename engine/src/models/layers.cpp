#include "models/layers.h"
#include "runtime/datapath/codec/pak/pak.h"
#include <mutex>
#include "core/parallel.h"
#include "arch/wan.h"
#include "models/lllite.h"
#include "models/low_linear.h"
#include "arch/ernie.h"
#include "arch/gemma.h"
#include "arch/gemm_tile.h"
#include "arch/text.h"
#include "runtime/seg.h"
#include <cinttypes>
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <new>
#include <thread>
#include <map>
#include <set>
#include <mutex>
#include <nlohmann/json.hpp>
#include "arch/blockq.h"
#include "arch/lora_full.h"
#include "arch/stored_rows.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "nv/conv_weights.h"
#include "runtime/datapath/shape.h"
#include "runtime/ops.h"
#include "runtime/sched/peak.h"
#if defined(__x86_64__)
#include <immintrin.h>
#endif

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
    case WT::GG: return req == WT::F16 ? WT::F16 : WT::BF16;  // decoded to 16 bits, as NF4 (narrower activations would be less exact and no faster: docs/engine.md)
    case kern::lb::kType: return low_bits(req) == 8 ? WT::I8 : WT::BF16;  // (codes of 8 or 16 bits)
    default: break;
  }
  return WT::BF16;
}

std::string BlockActs::name() const {
  std::string s = kern::dt_name(one);
  for (size_t l = 0; l < by.size(); l++) s += (l ? "," : ":") + std::string(kern::dt_name(by[l]));
  return s;
}
std::string BlockActs::ran(WT w) const {
  if (by.empty()) return kern::dt_name(act_for(w, one));
  std::string s;
  for (WT t : by) s += (s.empty() ? "" : ",") + std::string(kern::dt_name(act_for(w == WT::BF16 || w == WT::F16 ? t : w, t)));
  return s;
}

bool conv_serves(const WConv& have, const WConv& want, WT stored, WT native) {
  if (!(have == want)) return false;
  auto acts = [&](const WConv& c) { return BlockActs(c.act ? *c.act : native, c.by); };
  const BlockActs a = acts(have), b = acts(want);
  auto agree = [&](WT t) {
    bool ok = sched::dit_layouts_agree(t, act_for(t, a.one), act_for(t, b.one));
    for (size_t l = 0; l < std::max(a.by.size(), b.by.size()); l++) ok &= sched::dit_layouts_agree(t, act_for(t, a[(int)l]), act_for(t, b[(int)l]));
    return ok;
  };
  const uint32_t types = have.types ? have.types->load() : 0u;
  for (int t = 0; t < 32; t++)
    if (types >> t & 1 && !agree((WT)t)) return false;
  return agree(stored);
}

std::string wconv_name(const WConv& c) {
  std::string s = kern::dt_name(c.to);
  if ((c.to == WT::I8 || c.to == WT::I4) && c.rotate) s += "+rot";
  if (c.follow)
    for (WT t : c.by) s += std::string(",") + kern::dt_name(t);
  return s;
}

static bool all_nf4(const Linear& l) { return !l.gg.empty() && std::all_of(l.gg.begin(), l.gg.end(), [](auto& g) { return g.type == gguf::NF4; }); }
std::string weight_name(const Linear& l) { return all_nf4(l) ? "nf4" : kern::dt_name(l.wt); }
std::string prec_desc(const Linear& l, const StagePrec& p) {
  if (l.low && l.low->copies) return low_name(l) + " / A bf16";
  if (l.low) return low_desc(l, low_bits(p.a.value_or(WT::BF16)));
  if (l.wt == WT::GG) {  // "W gguf IQ3_S+IQ4_XS / A bf16"
    std::string t;
    for (auto& g : l.gg)
      if (t.find(gguf::name(g.type)) == std::string::npos) t += (t.empty() ? " " : "+") + std::string(gguf::name(g.type));
    if (all_nf4(l)) return strf("W nf4 / A %s", kern::dt_name(p.act(l.wt)));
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
  int group_size = 16; // asym_w4a8_int8 / w3a8 / w5a8 / w6a8 scale groups
  bool grouped() const { return format == "asym_w4a8_int8" || format == "w3a8_int8" || format == "w5a8_int8" || format == "w6a8_int8"; }  // codes of 3 to 6 bits that stand for int8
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


// or "quant" for a text encoder with plain int8 names
struct Rotated {
  int group = 0;  // 0: nothing is
  bool all = false;
  std::set<std::string> names;
  int of(const std::string& prefix) const { return all || names.count(prefix) ? group : 0; }
};
const Rotated& unsloth_rotation(const SafeTensors& st) {
  static std::mutex mu;
  static std::map<std::string, Rotated> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(st.path());
  if (it != cache.end()) return it->second;
  Rotated r;
  if (const std::string m = st.meta("unsloth_metadata"); !m.empty()) {
    const nlohmann::json j = nlohmann::json::parse(m, nullptr, false);
    if (j.is_discarded()) FAIL("%s: unreadable unsloth_metadata", st.path().c_str());
    if (j.contains("activation_rotation") && j["activation_rotation"].is_string()) {
      if (j["activation_rotation"] != "convrot_hadamard_v1") FAIL("%s: a rotation of another kind: %s", st.path().c_str(), j["activation_rotation"].get<std::string>().c_str());
      r.group = j.at("activation_rotation_group").get<int>();
      for (auto& n : j.at("activation_rotation_fqns")) r.names.insert(n.get<std::string>());
    } else if (j.contains("quant") && j["quant"].is_object() && j["quant"].value("format", "") == "int8_convrot") {
      r.group = j["quant"].value("group_size", 256);
      r.all = true;
    }
  }
  return cache.emplace(st.path(), std::move(r)).first->second;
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
  // (formats that are never without it: their files name the group alone)
  if (f.format == "convrot_w4a4" || f.grouped()) convrot = true;
  if (convrot) f.convrot = g ? g : 256;
  f.group_size = j.value("group_size", 16);
  if (j.contains("params") && j["params"].is_object()) f.group_size = j["params"].value("group_size", f.group_size);
  return f;
}

// int8 rows with a scale each, or one for all. (A file made int8 from an fp8 one may still say float8_e4m3fn of its linears: what the tensor is counts. LTX-2.5's most
// used int8 copy)
bool plain_int8(const QuantFmt& f) { return f.format.empty() || f.format == "int8_tensorwise" || f.format == "int8_rowwise" || f.format == "float8_e4m3fn"; }

QuantFmt find_fmt(const SafeTensors& st, const std::string& name) {
  const std::string& prefix = st.whole_of(name);  // (a part of a linear has its format)
  // the file's own name of it, where the model reads it by another one (an alias, H3's): lists in a header go by that
  std::string own = prefix;
  for (const char* e : {".weight", "._weight_qdata"})
    if (const TInfo* t = st.find(name + e); t && t->whole && t->whole->name.size() > strlen(e)) own = t->whole->name.substr(0, t->whole->name.size() - strlen(e));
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
    for (const std::string& n : {prefix, own}) {
      if (L->contains(n)) return parse_fmt((*L)[n]);
      for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", "model."})
        if (n.rfind(p, 0) == 0 && L->contains(n.substr(strlen(p)))) return parse_fmt((*L)[n.substr(strlen(p))]);
    }
  }
  QuantFmt f;
  f.convrot = unsloth_rotation(st).of(own);
  return f;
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
#if defined(__x86_64__)
__attribute__((target("avx,f16c"))) static size_t to_halves_8(const float* x, uint16_t* y, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i*)(y + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  return i;
}
#endif
static void to_halves(const float* x, uint16_t* y, size_t n) {
  size_t i = 0;
#if defined(__x86_64__)
  if (__builtin_cpu_supports("f16c")) i = to_halves_8(x, y, n);
#endif
  for (; i < n; i++) y[i] = f2half(x[i]);
}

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
    L.group = find_fmt(st, prefix).convrot;
    L.ws = upload_f32v(row_scales(st, prefix + "._weight_scale", L.N, "_weight_scale"));
    L.w = st.upload_raw(prefix + "._weight_qdata");
  } else {
    const TInfo& t = st.info(prefix + ".weight");
    if (t.shape.size() != 2) FAIL("%s.weight is not 2D", prefix.c_str());
    L.N = (int)t.shape[0];
    L.K = (int)t.shape[1];
    if (t.dt == DT::I8) {
      const QuantFmt f = find_fmt(st, prefix);
      if (f.grouped()) {
        // grouped 3- to 6-bit codes: decoded on the GPU to the int8 grid; with the per-channel scale they are an
        // int8 (convrot) weight exactly as ComfyUI's kernels see it
        const TInfo& sr = st.info(prefix + ".weight_s_rel");
        const int gs = f.group_size;
        const int Kd = (int)sr.shape[1] * gs;
        const int bits = (int)(t.shape[1] * 8 / Kd);
        if (bits < 3 || bits > 6 || (int64_t)Kd * bits != t.shape[1] * 8 || (bits == 3 && !st.has(prefix + ".weight_codebook"))) FAIL("%s: bad %s geometry", prefix.c_str(), f.format.c_str());
        if (st.has(prefix + ".weight_correction")) FAIL("%s: %s with a correction term is not supported", prefix.c_str(), f.format.c_str());
        L.K = Kd;
        L.wt = WT::I8;
        L.group = f.convrot;
        std::vector<float> sch = st.to_f32(prefix + ".weight_s_channel");
        if ((int)sch.size() != L.N) FAIL("%s: weight_s_channel size", prefix.c_str());
        L.ws = upload_f32v(sch);
        DBuf packed = st.upload_raw(prefix + ".weight");
        Uploader::get().flush();
        DBuf srel = upload_f32v(st.fp8_f32(prefix + ".weight_s_rel"));
        DBuf cb;
        if (st.has(prefix + ".weight_codebook")) cb = upload_f32v(st.to_f32(prefix + ".weight_codebook"));
        L.w = DBuf((size_t)L.N * L.K, false);
        kern::decode_grouped_int(packed.as<uint8_t>(), (int64_t)t.shape[1], srel.as<float>(), cb ? cb.as<float>() : nullptr, L.N,
                                 L.K, gs, bits, L.w.as<int8_t>(), st_main());
        sync();
      } else if (f.format == "convrot_w4a4") {
        L.wt = WT::I4;  // [N, K/2] packed, low nibble = even column
        L.K *= 2;
      } else if (plain_int8(f)) {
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
    } else if (t.dt == DT::F32 && conv.to == WT::F16) {  // rounded once (by way of bf16 it would have bf16's bits)
      L.wt = WT::F16;
      const std::vector<float> f = st.to_f32(prefix + ".weight");
      std::vector<uint16_t> h(f.size());
      to_halves(f.data(), h.data(), f.size());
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

// formats with a scale for a block of columns, which no kernel reads
enum class BlockFmt { None, NvFp4, MxFp8 };
// NVFP4 as NVIDIA's ModelOpt writes it (Hugging Face folders with a hf_quant_config.json): told by its tensors, a file says nothing of it
static bool nvfp4_plain(const SafeTensors& st, const std::string& prefix) {
  const TInfo *t = st.find(prefix + ".weight"), *b = st.find(prefix + ".weight_scale"), *s = st.find(prefix + ".weight_scale_2");
  return t && b && s && t->dt == DT::U8 && t->shape.size() == 2 && b->dt == DT::F8E4M3 && b->shape.size() == 2 && b->shape[0] == t->shape[0] && b->shape[1] * 8 == t->shape[1] &&
         s->numel() == 1 && find_fmt(st, prefix).format.empty();
}
static BlockFmt block_fmt(const SafeTensors& st, const std::string& prefix) {
  const TInfo* t = st.find(prefix + ".weight");
  if (!t || t->shape.size() != 2 || (t->dt != DT::U8 && t->dt != DT::F8E4M3)) return BlockFmt::None;
  if (nvfp4_plain(st, prefix)) return BlockFmt::NvFp4;
  const std::string f = find_fmt(st, prefix).format;
  return t->dt == DT::U8 && f == "nvfp4" ? BlockFmt::NvFp4 : t->dt == DT::F8E4M3 && f == "mxfp8" ? BlockFmt::MxFp8 : BlockFmt::None;
}

static bool input_scaled(const SafeTensors& st, const std::string& prefix) { return st.has(prefix + ".pre_quant_scale"); }
// One linear as bf16 rows whatever the file holds: quantised rows decoded, a rotation undone. For weights that cannot run as they are stored: formats with
// block scales, parts of one stacked linear in different formats, rotated columns that have to be filled up. rows: the first so many (0: all)
static Linear decoded_rows(const SafeTensors& st, const std::string& prefix, int rows) {
  if (st.find(prefix + ".weight.quant_state.bitsandbytes__nf4")) {
    const auto [N, K] = linear_nk(st, prefix);
    const std::vector<float> top = nf4_absmax(st, prefix);
    const DBuf codes = st.upload_raw(prefix + ".weight"), scales = upload_f32v(top);
    Uploader::get().flush();
    Linear d;
    d.N = rows ? rows : N;
    d.K = K;
    d.w = DBuf((size_t)d.N * K * 2, false);
    kern::nf4_dequant(codes.as<uint8_t>(), K / 2, scales.as<float>(), (int)((int64_t)N * K / (int64_t)top.size()), d.N, K, false, d.w.get(), K, st_main());
    sync();
    return d;
  }
  Linear q;
  kern::StoredRows a;
  DBuf blocks, cols;
  if (const BlockFmt f = block_fmt(st, prefix); f != BlockFmt::None) {
    const TInfo& t = st.info(prefix + ".weight");
    const TInfo& b = st.info(prefix + ".weight_scale");
    const int per = f == BlockFmt::NvFp4 ? 16 : 32;
    q.N = (int)t.shape[0];
    q.K = (int)t.shape[1] * (f == BlockFmt::NvFp4 ? 2 : 1);
    a.plain = nvfp4_plain(st, prefix);
    if (q.K % per || b.nbytes != (a.plain ? (size_t)q.N * (q.K / per) : (size_t)((q.N + 127) / 128 * 128) * ((q.K / per + 3) / 4 * 4)))
      FAIL("%s: %zu block scales for %d x %d weights", prefix.c_str(), b.nbytes, q.N, q.K);
    if (f == BlockFmt::NvFp4) {
      const std::vector<float> s = st.to_f32(prefix + ".weight_scale_2");
      if (s.size() != 1) FAIL("%s.weight_scale_2: %zu values", prefix.c_str(), s.size());
      q.ws = upload_f32v(s);
    }
    a.kind = f == BlockFmt::NvFp4 ? kern::StoredRows::NVFP4 : kern::StoredRows::MXFP8;
    q.w = st.upload_raw(prefix + ".weight");
    blocks = st.upload_raw(prefix + ".weight_scale");
    a.blocks = blocks.as<uint8_t>();
  } else {
    q = load_gpu(st, prefix, WConv{WT::BF16}, false);
    if (rows) q.N = rows;
    if (q.wt == WT::BF16) {
      if (input_scaled(st, prefix)) FAIL("%s: 16-bit weights with a scale of their input", prefix.c_str());
      return q;
    }
    if (q.wt == WT::I8) a.kind = kern::StoredRows::I8;
    else if (q.wt == WT::I4) a.kind = kern::StoredRows::I4;
    else if (q.wt == WT::FP8) a.kind = kern::StoredRows::FP8;
    else FAIL("%s: %s weights cannot be decoded here", prefix.c_str(), kern::dt_name(q.wt));
  }
  if (input_scaled(st, prefix)) {
    std::vector<float> c = st.to_f32(prefix + ".pre_quant_scale");
    if ((int)c.size() != q.K) FAIL("%s.pre_quant_scale: %zu values for %d columns", prefix.c_str(), c.size(), q.K);
    cols = upload_f32v(c);
    a.cols = cols.as<float>();
  }
  Uploader::get().flush();
  if (rows) q.N = rows;
  a.w = q.w.get();
  a.s = q.ws.as<float>();
  a.N = q.N;
  a.K = q.K;
  a.group = q.group;
  Linear d;
  d.N = q.N;
  d.K = q.K;
  d.w = DBuf((size_t)d.N * d.K * 2, false);
  kern::decode_weight_rows(a, d.w.as<bf16_t>(), st_main());
  sync();
  return d;
}
static void d2d(void* dst, const void* src, size_t n);
// x += scale (w1 x w2), a piece of rows at a time that lie side by side in both: B = w2's rows, A = a row of w1, each value times the identity
static void add_kron(Linear& x, const SafeTensors::Adapter& a, const std::string& prefix) {
  const SafeTensors::Adapter::Kron& k = *a.kron;
  if (k.K1 * k.K2 != x.K || (a.rows ? (int)a.rows->size() < x.N : k.N1 * k.N2 != x.N)) FAIL("%s: a LoKr of another size", prefix.c_str());
  const DBuf w2 = upload(k.w2);
  std::vector<float> A((size_t)k.K2 * x.K);
  DBuf dA;
  int of = -1;
  for (int n = 0, m; n < x.N; n = m) {
    const int s = a.rows ? (*a.rows)[n] : n;
    for (m = n + 1; m < x.N && (s < 0 ? (*a.rows)[m] < 0 : (a.rows ? (*a.rows)[m] : m) == s + m - n && (s + m - n) / k.N2 == s / k.N2);) m++;
    if (s < 0) continue;
    if (s >= k.N1 * k.N2) FAIL("%s: a LoKr of another size", prefix.c_str());
    if (s / k.N2 != of) {
      sync();
      of = s / k.N2;
      std::fill(A.begin(), A.end(), 0.f);
      for (int j = 0; j < k.K1; j++)
        for (int l = 0; l < k.K2; l++) A[(size_t)l * x.K + j * k.K2 + l] = a.scale * k.w1[(size_t)of * k.K1 + j];
      dA = upload(A);
    }
    kern::lora_merge(x.w.as<bf16_t>() + (size_t)n * x.K, WT::BF16, x.K, m - n, x.K, w2.as<float>() + (size_t)(s % k.N2) * k.K2, dA.as<float>(), k.K2, st_main());
  }
  sync();
}
// What a linear's adapters change of it, in fp32: D [N, K] += .. (arch/lora_full.h). base(): its rows without them, for DoRA
static void changes32(const std::vector<SafeTensors::Adapter>& all, const std::string& prefix, int N, int K, const std::function<const float*()>& base, float* D) {
  const int64_t NK = (int64_t)N * K;
  for (auto& a : all) {
    auto wrong = [&](const std::string& t) { FAIL("%s: %s in %s has another size", prefix.c_str(), t.c_str(), a.from ? a.from->path().c_str() : "a LoRA"); };
    DBuf drows, C, dmag;
    const int* rows = nullptr;
    int most = N;  // rows the factors need
    if (a.rows) {
      if ((int)a.rows->size() < N) wrong("its rows");
      drows = upload(std::vector<int>(a.rows->begin(), a.rows->begin() + N));
      rows = drows.as<int>();
      most = 1 + *std::max_element(a.rows->begin(), a.rows->begin() + N);
    }
    auto held = [&](const std::string& t) { return upload(a.from->to_f32(t)); };
    float* to = D;
    if (!a.mag.empty()) {
      C = DBuf((size_t)NK * 4);
      C.zero();
      to = C.as<float>();
    }
    auto product = [&](const std::string& up, const std::string& down, float* out, float scale) {
      const TInfo &u = a.from->info(up), &d = a.from->info(down);
      const int r = d.shape.empty() ? 0 : (int)d.shape[0];
      if (r < 1 || d.numel() != (int64_t)r * K || u.numel() % r || u.numel() / r < most) wrong(up);
      const DBuf B = held(up), A = held(down);
      kern::delta_low_rank(out, N, K, rows, B.as<float>(), A.as<float>(), r, scale, st_main());
      sync();
    };
    if (a.kron) {
      if (a.kron->K1 * a.kron->K2 != K || a.kron->N1 * a.kron->N2 < most) wrong("a LoKr");
      const DBuf w1 = upload(a.kron->w1), w2 = upload(a.kron->w2);
      kern::delta_kron(to, N, K, rows, w1.as<float>(), a.kron->K1, w2.as<float>(), a.kron->N2, a.kron->K2, a.scale, st_main());
      sync();
    } else if (!a.diff.empty()) {
      if (a.from->info(a.diff).numel() < (int64_t)most * K || a.from->info(a.diff).numel() % K) wrong(a.diff);
      const DBuf F = held(a.diff);
      kern::delta_rows(to, N, K, rows, F.as<float>(), a.scale, st_main());
      sync();
    } else if (!a.a2.empty()) {
      DBuf P((size_t)NK * 4), Q((size_t)NK * 4);
      P.zero();
      Q.zero();
      product(a.b, a.a, P.as<float>(), 1.f);
      product(a.b2, a.a2, Q.as<float>(), 1.f);
      kern::delta_hadamard(to, P.as<float>(), Q.as<float>(), NK, a.scale, st_main());
      sync();
    } else {
      product(a.b, a.a, to, a.scale);
    }
    if (!a.mag.empty()) {
      const TInfo& m = a.from->info(a.mag);
      const bool by_row = !(m.shape.size() == 2 && m.shape[0] == 1 && m.shape[1] == K);
      if (by_row && m.numel() < most) wrong(a.mag);
      dmag = held(a.mag);
      DBuf len((size_t)std::max(N, K) * 4);
      kern::delta_dora(D, base(), to, N, K, rows, dmag.as<float>(), by_row, a.strength, len.as<float>(), st_main());
      sync();
    }
  }
}
// Rows that stay in the format they are stored in (I8, I4, FP8), changed there: the scale of a row stays, and what a value changes by less than a step is
// kept on average (kern::change_weight_rows); adding in bf16 and quantising again would round most of a LoRA away
static Linear load_kept(const SafeTensors& st, const std::string& prefix, const WConv& conv) {
  Linear q = load_gpu(st, prefix, conv, false);
  const auto* all = st.adapters(prefix);
  if (!all) return q;
  Uploader::get().flush();
  kern::StoredRows a;
  a.kind = q.wt == WT::I8 ? kern::StoredRows::I8 : q.wt == WT::I4 ? kern::StoredRows::I4 : kern::StoredRows::FP8;
  if (!q.ws) {  // (fp8 files without scales)
    q.ws = upload(std::vector<float>(q.N, 1.f));
  }
  a.w = q.w.get(), a.s = q.ws.as<float>(), a.N = q.N, a.K = q.K, a.group = q.group;
  DBuf D((size_t)q.N * q.K * 4), W;
  D.zero();
  changes32(*all, prefix, q.N, q.K, [&] {
    if (!W) {
      W = DBuf((size_t)q.N * q.K * 4);
      kern::decode_weight_rows32(a, W.as<float>(), st_main());
    }
    return W.as<float>();
  }, D.as<float>());
  kern::change_weight_rows(a, D.as<float>(), st_main());
  sync();
  return q;
}
std::vector<float> weight_rows32(const SafeTensors& st, const std::string& prefix) {
  std::vector<float> w = st.to_f32(prefix + ".weight");
  const auto* all = st.adapters(prefix);
  if (!all) return w;
  const std::vector<int64_t>& s = st.info(prefix + ".weight").shape;
  const DBuf W = upload(w);
  DBuf D(w.size() * 4);
  D.zero();
  changes32(*all, prefix, (int)s.at(0), (int)s.at(1), [&] { return W.as<float>(); }, D.as<float>());
  const std::vector<float> d = download<float>(D.get(), w.size());
  for (size_t i = 0; i < w.size(); i++) w[i] += d[i];
  return w;
}
// ... with what the checkpoint's adapters change of them (SafeTensors::add_adapter): the changes of all of them added up, one rounding
static Linear load_decoded(const SafeTensors& st, const std::string& prefix, int rows = 0) {
  Linear x = decoded_rows(st, prefix, rows);
  const auto* all = st.adapters(prefix);
  if (!all) return x;
  if (std::any_of(all->begin(), all->end(), [](auto& a) { return !a.plain() && !(a.kron && a.mag.empty()); })) {
    const int64_t n = (int64_t)x.N * x.K;
    DBuf W((size_t)n * 4), D((size_t)n * 4);
    D.zero();
    kern::bf16_to_f32(x.w.as<bf16_t>(), W.as<float>(), n, st_main());
    changes32(*all, prefix, x.N, x.K, [&] { return W.as<float>(); }, D.as<float>());
    kern::axpby(D.as<float>(), 1.f, W.as<float>(), 1.f, n, st_main());
    kern::f32_to_bf16(W.as<float>(), x.w.as<bf16_t>(), n, st_main());
    sync();
    return x;
  }
  int R = 0;
  for (auto& a : *all)
    if (a.kron) add_kron(x, a, prefix);
    else R += (int)a.from->info(a.a).shape[0];
  if (!R) return x;
  // (on the GPU: a distillation LoRA's 7 GB of factors took the CPU half a minute)
  DBuf dA((size_t)R * x.K * 4), dB((size_t)x.N * R * 4);
  int at = 0;
  for (auto& a : *all) {
    if (a.kron) continue;
    const TInfo &down = a.from->info(a.a), &up = a.from->info(a.b);
    const int r = (int)down.shape[0];
    if (down.numel() != (int64_t)r * x.K || up.numel() < (int64_t)(a.rows ? 1 : x.N) * r || (a.rows && (int)a.rows->size() < x.N)) FAIL("%s: an adapter of another size", prefix.c_str());
    auto values = [&](const TInfo& t, float* out, int64_t n) {  // the first n as fp32
      if (t.dt != DT::BF16 && t.dt != DT::F32) {
        std::vector<float> v = a.from->to_f32(t.name);
        v.resize(n);
        const DBuf f = upload_f32v(v);
        Uploader::get().flush();
        d2d(out, f.get(), (size_t)n * 4);
      } else {
        const DBuf f = a.from->upload_raw(t.name);
        Uploader::get().flush();
        if (t.dt == DT::F32) d2d(out, f.get(), (size_t)n * 4);
        else kern::bf16_to_f32(f.as<bf16_t>(), out, n, st_main());
      }
      sync();
    };
    values(down, dA.as<float>() + (size_t)at * x.K, down.numel());
    DBuf u((size_t)x.N * r * 4);
    if (a.rows) {  // (one row more, of zeros: where the file has none)
      const int64_t n = up.numel() / r;
      DBuf f((size_t)(n + 1) * r * 4);
      f.zero();
      values(up, f.as<float>(), n * r);
      std::vector<int> idx(a.rows->begin(), a.rows->begin() + x.N);
      for (int& i : idx) {
        if (i >= n) FAIL("%s: an adapter of another size", prefix.c_str());
        if (i < 0) i = (int)n;
      }
      const DBuf di = upload(idx);
      kern::gather_rows(f.get(), u.get(), di.as<int>(), x.N, (int64_t)r * 4, st_main());
      sync();
    } else values(up, u.as<float>(), (int64_t)x.N * r);
    if (a.scale != 1.f) kern::axpby(u.as<float>(), a.scale, u.as<float>(), 0.f, (int64_t)x.N * r, st_main());
    HIP_CHECK(hipMemcpy2DAsync(dB.as<float>() + at, (size_t)R * 4, u.get(), (size_t)r * 4, (size_t)r * 4, x.N, hipMemcpyDeviceToDevice, st_main()));
    sync();
    at += r;
  }
  kern::lora_merge(x.w.get(), WT::BF16, x.K, x.N, x.K, dB.as<float>(), dA.as<float>(), R, st_main());
  sync();
  return x;
}
// bf16 rows in another storage (as load_gpu converts 16-bit weights)
static Linear stored_as(Linear x, const WConv& conv) {
  if (conv.to == WT::BF16) return x;
  Linear q;
  q.N = x.N;
  q.K = x.K;
  q.wt = conv.to;
  if (conv.to == WT::F16) {
    q.w = DBuf((size_t)q.N * q.K * 2, false);
    kern::bf16_to_f16(x.w.as<bf16_t>(), q.w.as<uint16_t>(), (int64_t)q.N * q.K, st_main());
  } else {
    q.group = conv.to != WT::FP8 && conv.rotate ? pick_group(q.K) : 0;
    q.w = DBuf((size_t)q.N * q.row_bytes(), false);
    q.ws = DBuf((size_t)q.N * 4, false);
    kern::quant_weight_rows(x.w.as<bf16_t>(), q.N, q.K, q.group, conv.to, q.w.get(), q.ws.as<float>(), st_main());
  }
  sync();
  return q;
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
  if (!j.contains("shape") || j["shape"].size() != 2) FAIL("%s: bitsandbytes quant_state without a 2D shape", prefix.c_str());
  w.N = j["shape"][0].get<int>();
  w.K = j["shape"][1].get<int>();
  w.qbs = j.value("blocksize", 64);
  const TInfo& t = st.info(prefix + ".weight");
  const TInfo& am = st.info(prefix + ".weight.absmax");
  if (t.nbytes != (size_t)w.N * w.K / 2 || w.K % 8 || w.qbs % 8 || w.K % w.qbs || am.dt != (st.has(prefix + ".weight.nested_absmax") ? DT::U8 : DT::F32) ||
      am.numel() != (int64_t)w.N * (w.K / w.qbs))
    FAIL("%s: unexpected bitsandbytes nf4 layout (N %d, K %d, blocksize %d)", prefix.c_str(), w.N, w.K, w.qbs);
  if (const TInfo* qm = st.find(prefix + ".weight.quant_map")) {  // bnb dequantises nf4 with its built-in code book
    const std::vector<float> m = st.to_f32(qm->name);
    for (int i = 0; i < 16 && m.size() == 16; i++)
      if (m[i] != kNf4[i]) FAIL("%s: quant_map is not the NF4 code book", prefix.c_str());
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
    w.group = find_fmt(st, prefix).convrot;
    w.rows = t;
    w.scale = prefix + "._weight_scale";
    return w;
  }
  if (probe_nf4(st, prefix, w)) return w;
  if (const BlockFmt f = block_fmt(st, prefix); f != BlockFmt::None) {  // decoded, then as 16-bit weights
    const TInfo& t = st.info(prefix + ".weight");
    w.N = (int)t.shape[0];
    w.K = (int)t.shape[1] * (f == BlockFmt::NvFp4 ? 2 : 1);
    w.wt = conv.to;
    if (conv.to == WT::I8 || conv.to == WT::I4) w.group = conv.rotate ? pick_group(w.K) : 0;
    return w;
  }
  const TInfo& t = st.info(prefix + ".weight");
  if (t.shape.size() != 2) FAIL("%s.weight is not 2D", prefix.c_str());
  w.N = (int)t.shape[0];
  w.K = (int)t.shape[1];
  if (t.dt == DT::I8) {
    const QuantFmt f = find_fmt(st, prefix);
    w.wt = WT::I8;
    w.group = f.convrot;
    if (f.grouped()) {  // decoded on the GPU
      w.K = (int)st.info(prefix + ".weight_s_rel").shape[1] * f.group_size;
      return w;
    }
    if (f.format == "convrot_w4a4") {
      w.wt = WT::I4;  // [N, K/2] packed, low nibble = even column
      w.K *= 2;
    } else if (!(plain_int8(f))) {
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
  } else if (t.dt == DT::U8) {
    FAIL("%s.weight: packed 4-bit weights, and the file does not say in which format", prefix.c_str());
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
  size_t rb = 0, pitch = 0, bytes = 0;  // row bytes, row stride, the matrix in its layout (L.wl)
  bool direct = true;
  std::optional<WConv> dec;  // the parts go through bf16 rows (load_decoded) and are stored like this
  bool kept = false;         // ... but for these: changed in the format they have (load_kept)
  std::shared_ptr<const std::vector<int>> map;
};

int heads_to(int n, int head) {  // n rows or columns in heads of `head`, filled up to kHeadDim
  if (n % head || head > kHeadDim) FAIL("%d is not a number of heads of %d", n, head);
  return n / head * kHeadDim;
}
int filled(int n, int to) {
  if (n > to) FAIL("%d rows or columns to fill up to %d", n, to);
  return to;
}
Plan plan(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place) {
  Plan p;
  for (auto& x : prefixes) p.parts.push_back(probe(st, x, conv));
  // parts of one stacked linear in different formats (files quantised layer by layer: fp8 here, nvfp4 or bf16 there), and rotated columns between which
  // zeros have to go: 16-bit weights, which lose nothing any of them has
  bool mixed = false, blocks = false, kept = false;
  for (size_t k = 0; k < p.parts.size(); k++) {
    WInfo& w = p.parts[k];
    const WInfo& a = p.parts[0];
    const bool bs = block_fmt(st, prefixes[k]) != BlockFmt::None, changed = st.adapters(prefixes[k]) != nullptr;
    if (bs && place.head_n && w.N % place.head_n < 16) w.N -= w.N % place.head_n;  // (nvfp4 files fill the rows up to a multiple of 16)
    mixed |= w.wt != a.wt || w.group != a.group || w.qbs != a.qbs;
    blocks |= bs || changed;
    mixed |= !bs && input_scaled(st, prefixes[k]);
    const TInfo* t = st.find(prefixes[k] + ".weight");
    const bool b16 = t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32 || (t->dt == DT::OTHER && t->gg >= 0));  // (made anew in fewer bits here, a GGUF file's rows by way of 16 bits: changed before that, one rounding)
    if (changed && place.fills() && !b16) FAIL("%s: an adapter on a linear that is filled up", prefixes[k].c_str());  // (16-bit rows are changed, then filled up)
    kept |= changed && !bs && !b16 && st.changes_keep_format() && (w.wt == WT::I8 || w.wt == WT::I4 || w.wt == WT::FP8);
    const bool made = t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32 || bs);
    if (!made && w.group && (place.head_k || (place.to_k && place.to_k % w.group))) mixed = true;
  }
  if (mixed) p.dec = WConv{conv.to == WT::F16 ? WT::F16 : WT::BF16};
  else if (blocks) p.dec = kept ? WConv{p.parts[0].wt, p.parts[0].group > 0} : conv;
  p.kept = !mixed && blocks && kept;
  if (p.dec)
    for (auto& w : p.parts) {
      w.wt = p.dec->to;
      w.group = (w.wt == WT::I8 || w.wt == WT::I4) && p.dec->rotate ? pick_group(w.K) : 0;
      w.qbs = 0;
      w.rows = nullptr;
    }
  Linear& L = p.L;
  L.K = p.parts[0].K;
  L.wt = p.parts[0].wt;
  L.group = p.parts[0].group;
  L.qbs = p.parts[0].qbs;
  for (auto& w : p.parts) {
    if (w.K != L.K || w.wt != L.wt || w.group != L.group || w.qbs != L.qbs)
      FAIL("incompatible stacked linears at %s", prefixes[0].c_str());
    L.N += place.head_n ? heads_to(w.N, place.head_n) : place.to_n ? filled(w.N, place.to_n) : w.N;
    p.direct &= w.rows != nullptr && w.rows->made < 0;  // (a tensor worked out as it is read lies in no file)
  }
  if (place.fills()) {
    p.direct = false;
    if (place.head_k || place.to_k) {
      if (place.head_k) L.K = heads_to(L.K, place.head_k);
      if (place.to_k) L.K = filled(L.K, place.to_k);
      const TInfo* t = st.find(prefixes[0] + ".weight");
      const bool made = p.dec || (t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32));  // quantised here: rotated once filled up
      if (made) L.group = (L.wt == WT::I8 || L.wt == WT::I4) && conv.rotate ? pick_group(L.K) : 0;
      else if (L.group && (place.head_k || L.K % L.group)) FAIL("%s: rotated weights cannot be filled up to %d columns", prefixes[0].c_str(), L.K);
    }
  }
  p.map = place.map;
  if (place.kind != RowPlace::Keep) p.map = swiglu_map(L.N, place.kind == RowPlace::SwigluUpFirst);
  if (p.map && (int)p.map->size() != L.N) FAIL("%s: row map of %zu rows for %d", prefixes[0].c_str(), p.map->size(), L.N);
  p.rb = (size_t)L.row_bytes();
  // (NF4 rows are only read by the dequantisation: no padding; its 16-bit copy pads per nf4_dense)
  L.xpad = place.pad && p.rb % 4096 == 0 && L.wt != WT::NF4 && !device::nvidia();  // (there: every kernel takes rows without gaps, not all of them others)
  // the scheduler's layout where the data path can build it: the reader threads file rows (each part on its own), the
  // GPU step anything
  // (a linear nobody placed is an encoder's or a VAE's: WeightUse::Encoder; the LLM engine's own loader keeps Other)
  L.use = place.use == sched::WeightUse::Other ? sched::WeightUse::Encoder : place.use;
  L.wl = sched::weight_layout(L.use, L.wt, (int64_t)p.rb, act_for(L.wt, conv.act ? *conv.act : L.wt));
  if (conv.types && (int)L.wt < 32) *conv.types |= 1u << (int)L.wt;
  // (a decoder's 16-bit weights of odd row counts: rows, sched::llm_w16_frag_rows)
  if (L.use == sched::WeightUse::Llm && kern::dt_bits(L.wt) == 16 && !sched::llm_w16_frag_rows(L.N)) L.wl = kern::Layout::Rows;
  if (place.rows) L.wl = kern::Layout::Rows;
  if (kern::lay_steps(L.wl) && !datapath::can_shape(L.wl, L.N, p.rb, nullptr)) L.wl = kern::Layout::Rows;
  if (L.wl != kern::Layout::Rows && p.direct) {
    int block = 16;  // (the rows each part starts on)
    bool ok = datapath::can_shape(L.wl, L.N, p.rb, p.map.get(), &block);
    for (auto& w : p.parts) ok &= w.N % block == 0;
    if (!ok) L.wl = kern::Layout::Rows;
  }
  p.pitch = L.wl == kern::Layout::Rows && L.xpad ? p.rb + 128 : p.rb;
  if (p.pitch != p.rb) L.ldw = (int64_t)(p.pitch * 8 / kern::dt_bits(L.wt));
  p.bytes = (size_t)kern::lay_bytes(L.wl, L.N, (int64_t)p.pitch);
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

WT loaded_type(const SafeTensors& st, const std::string& prefix, const WConv& c) { return probe(st, prefix, c).wt; }
WConv settled(const SafeTensors& st, const std::string& lead, const WConv& conv) {
  WConv c = conv;
  if (!c.act) {
    const WT t = loaded_type(st, lead, conv);
    c.act = act_for(t, t);
  }
  return c;
}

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
  kern::bq::Fmt f;
  if (!gg_forced(t.name) && block_fmt(t.gg, &f) && !t.gg_row && t.shape.size() == 2) return (size_t)kern::bq::bytes(f, t.shape[0], (int)t.shape[1]);
  return t.shape.size() < 2 ? t.nbytes : (size_t)t.numel() * 2;
}

size_t stored_gpu_bytes(const SafeTensors& st, const std::string& name, const TInfo& t) {
  auto base = [&](const char* suffix) {  // the linear's prefix, "" when the name does not end in suffix
    const size_t n = strlen(suffix);
    return name.size() > n && name.compare(name.size() - n, n, suffix) == 0 ? name.substr(0, name.size() - n) : std::string();
  };
  if (!base(".weight_s_rel").empty()) return 0;
  if (const std::string p = base(".weight"); !p.empty())  // (as bf16; their block scales go)
    if (const BlockFmt f = block_fmt(st, p); f != BlockFmt::None) return (size_t)t.numel() * (f == BlockFmt::NvFp4 ? 4 : 2);
  if (const std::string p = base(".weight_scale"); !p.empty() && t.shape.size() == 2 && block_fmt(st, p) != BlockFmt::None) return 0;
  if (t.dt == DT::I8 && t.shape.size() == 2)
    if (const std::string p = base(".weight"); !p.empty())
      if (const TInfo* sr = st.find(p + ".weight_s_rel"); sr && sr->shape.size() == 2)
        return (size_t)t.shape[0] * sr->shape[1] * find_fmt(st, p).group_size;
  return stored_gpu_bytes(t);
}

std::pair<int, int> linear_nk(const SafeTensors& st, const std::string& prefix) {
  const WInfo w = probe(st, prefix, WConv{});
  return {w.N, w.K};
}

bool weight_remade(const SafeTensors& st, const std::string& prefix) { return block_fmt(st, prefix) != BlockFmt::None; }

int glu_row(const Linear& lin, RowPlace::Kind kind, int r) {
  const int F = lin.N / 2;
  const bool second = r >= F;
  const int f = second ? r - F : r;
  const bool up = kind == RowPlace::SwigluUpFirst ? !second : second;
  return (f / 16) * 32 + (up ? 16 : 0) + f % 16;
}

// ---------------- GGUF block-quantised linears ----------------
// Their weights stay in the file's blocks whatever the model and the part: tiles of arch/blockq.h (Linear::wl kBlocks), up to four runs of rows (GgPart), each of one type. A file mixes types
// from tensor to tensor (gate IQ3_S beside up IQ4_XS), and a stacked linear (q | k | v, gate | up) keeps them: the rows of a gate and of an up lie apart, and a run says which rows of the
// matrix it has, so that the matrix the kernels see is the one a 16-bit linear would have, [16 gate | 16 up] too. Everything else (epilogues, LoRA tails, layouts of the activations)
// is therefore as with 16-bit weights
namespace {
// a block-quantised GGUF tensor (any ggml type but the float / integer ones)
bool gg_block(const TInfo* t) { return t && t->dt == DT::OTHER && t->gg >= 0; }
// a linear's weights, in blocks where the file has them so or they can be read so (stored_forms.h nf4_forms)
const TInfo* gg_tensor(const SafeTensors& st, const std::string& prefix) {
  const TInfo* f = st.form(prefix + ".weight");
  return f ? f : st.find(prefix + ".weight");
}
bool any_block(const SafeTensors& st, const std::vector<std::string>& prefixes) {
  if (!st.is_gguf() && !st.has_forms()) return false;
  for (auto& p : prefixes)
    if (gg_block(gg_tensor(st, p))) return true;
  return false;
}
// a low-rank branch's A [r, K], in fragments where the asm GEMM reads them: the down projection is a linear of few columns (sched/gemm.cpp gemm_split)
void put_down(LoraPart& p, const std::vector<uint16_t>& a, int K, bool rows = false) {
  // (short rows, a patch embedding's 64 channels: fragments too, as the linear's own weights have them; in rows they were the last compiled product of a DiT's step with a LoRA)
  p.al = rows ? kern::Layout::Rows : sched::weight_layout(K < 128 ? sched::WeightUse::Encoder : sched::WeightUse::Dit, kern::DT::BF16, (int64_t)K * 2, kern::DT::BF16);
  p.a = DBuf(a.size() * 2, false);
  h2d(p.a.get(), a.data(), a.size() * 2);
  if (p.al == kern::Layout::Rows) return;
  DBuf f((size_t)kern::lay_bytes(p.al, p.r, (int64_t)K * 2), false);
  datapath::shape_device(f.get(), p.al, p.a.get(), p.r, (size_t)K * 2, nullptr, st_main());
  sync();
  p.a = std::move(f);
}
struct GgPiece { int t; int64_t r0; int n; int run; int at; };  // rows r0 .. of tensor t are rows at .. of a run
struct GgPlan {
  bool ok = false;  // the block kernels run it; else the weights are dequantised (gg_fallback)
  std::string why;
  Linear L;  // N, K, wt, wl, gg
  std::vector<const TInfo*> ts;
  std::vector<float> gain;                       // NVFP4: a tensor's own scale
  std::vector<GgPiece> pieces;
  std::vector<std::shared_ptr<std::vector<int>>> rows;  // a run's row n is row (*rows[run])[n] of its pieces' (null: n)
  std::vector<int> among;                        // ... which stay inside aligned groups of so many rows (0: they do not)
  std::shared_ptr<const std::vector<int>> dest;  // destination row of each stacked source row (null: in order)
  bool direct = true;                            // the readers make the tiles (no rows moved, no type recoded)
  size_t bytes = 0;
};
GgPlan gg_plan(const SafeTensors& st, const std::vector<std::string>& prefixes, const RowPlace& place) {
  namespace bq = kern::bq;
  GgPlan p;
  Linear& L = p.L;
  L.wt = WT::GG;
  L.wl = kern::kBlocks;
  L.use = place.use;
  auto no = [](const std::string& why) {
    GgPlan q;
    q.why = why;
    return q;
  };
  if (gg_forced(prefixes[0])) return no("KORAT_GGUF_DEQUANT set");
  if (place.dense) return no("run by kernels of dense weights");
  if (place.fills()) return no("filled up");
  for (auto& x : prefixes)
    if (const auto* all = st.adapters(x); all && !std::all_of(all->begin(), all->end(), [](auto& a) { return a.plain(); }))  // (what is of low rank runs beside the blocks: gg_tail)
      return no("a LoRA changes whole weights");
  std::vector<bq::Fmt> fmt;
  std::vector<int> src0;  // first stacked source row of each tensor
  for (auto& x : prefixes) {
    const TInfo* w = gg_tensor(st, x);
    if (!w) FAIL("tensor %s.weight not found in %s", x.c_str(), st.path().c_str());
    if (!gg_block(w)) return no(strf("stacked with a %s part", w->gg >= 0 ? gguf::name(w->gg) : "16-bit"));
    bq::Fmt f;
    if (w->gg == gguf::BF16) return no("");  // (16 bits: nothing is lost)
    if (!block_fmt(w->gg, &f)) return no(strf("ggml type %s has no block kernels", gguf::name(w->gg)));
    if (w->shape.size() != 2 || w->gg_row) return no("stored reshaped");
    const int K = (int)w->shape[1], n = (int)w->shape[0];
    if (L.K && K != L.K) FAIL("incompatible stacked linears at %s", prefixes[0].c_str());
    if (K % bq::src_block(f) || K > bq::kMaxK) FAIL("%s.weight: %d columns", x.c_str(), K);
    L.K = K;
    p.direct &= gguf::wider_type(w->gg) < 0 && w->made < 0;
    float g = 1.f;
    if (f == bq::Fmt::F4)
      if (const TInfo* sc = st.find(x + ".scale"); sc && sc->numel() == 1) g = st.to_f32(x + ".scale")[0];
    p.gain.push_back(g);
    fmt.push_back(f);
    src0.push_back(L.N);
    L.N += n;
    p.ts.push_back(w);
  }
  auto run = [&](int t, int n, int f0, int step) {
    Linear::GgPart g;
    g.type = p.ts[t]->gg; g.fmt = (int)fmt[t]; g.n = n; g.f0 = f0; g.step = step;
    L.gg.push_back(g);
    p.rows.emplace_back();
    p.among.push_back(bq::kTile);
  };
  if (place.kind != RowPlace::Keep) {  // [gate; up] or [up; gate], the halves of one tensor or two
    if (L.N % 32) return no(strf("a gate / up pair of %d rows", L.N));
    const int F = L.N / 2;
    auto m = std::make_shared<std::vector<int>>(L.N);
    for (int r = 0; r < L.N; r++) {
      const bool up = (r >= F) != (place.kind == RowPlace::SwigluUpFirst);
      (*m)[r] = r % F / 16 * 32 + (up ? 16 : 0) + r % F % 16;
    }
    p.dest = m;
    for (int h = 0; h < 2; h++) {
      const int from = (h == 1) != (place.kind == RowPlace::SwigluUpFirst) ? F : 0;  // the stacked row the gate (h = 0) or the up begins at
      size_t t = 0;
      while (t + 1 < p.ts.size() && src0[t + 1] <= from) t++;
      if (from + F > src0[t] + p.ts[t]->shape[0]) return no("a gate or an up of several tensors");
      run((int)t, F, h, 2);
      p.pieces.push_back({(int)t, from - src0[t], F, h, 0});
    }
  } else if (!place.map) {
    for (size_t t = 0; t < p.ts.size(); t++) {
      const int n = (int)p.ts[t]->shape[0];
      if (src0[t] % 16) return no("a type begins inside sixteen rows");
      const bool on = t && L.gg.back().fmt == (int)fmt[t] && p.gain[t] == p.gain[t - 1] && L.gg.back().n % bq::kTile == 0;
      if (!on) run((int)t, 0, src0[t] / 16, 1);
      p.pieces.push_back({(int)t, 0, n, (int)L.gg.size() - 1, L.gg.back().n});
      L.gg.back().n += n;
    }
  } else {  // rows moved: each tensor's stay together, or all are of one type
    if ((int)place.map->size() != L.N) FAIL("%s: row map of %zu rows for %d", prefixes[0].c_str(), place.map->size(), L.N);
    p.dest = place.map;
    const std::vector<int>& m = *place.map;
    bool apart = true, one = true;
    for (size_t t = 0; t < p.ts.size(); t++) {
      const auto [lo, hi] = std::minmax_element(m.begin() + src0[t], m.begin() + src0[t] + p.ts[t]->shape[0]);
      apart &= *hi - *lo + 1 == p.ts[t]->shape[0] && *lo % 16 == 0;
      one &= fmt[t] == fmt[0] && p.gain[t] == p.gain[0];
    }
    if (!apart && !one) return no("rows of several types moved among each other");
    if (one) run(0, 0, 0, 1);
    for (size_t t = 0; t < p.ts.size(); t++) {
      const int n = (int)p.ts[t]->shape[0], d0 = one ? 0 : *std::min_element(m.begin() + src0[t], m.begin() + src0[t] + n);
      if (!one) run((int)t, 0, d0 / 16, 1);
      const int k = (int)L.gg.size() - 1, at = L.gg[k].n;
      p.pieces.push_back({(int)t, 0, n, k, at});
      L.gg[k].n += n;
      if (!p.rows[k]) p.rows[k] = std::make_shared<std::vector<int>>();
      p.rows[k]->resize(L.gg[k].n);
      for (int r = 0; r < n; r++) (*p.rows[k])[m[src0[t] + r] - d0] = at + r;
    }
    // (the readers move rows inside the pieces they read, up to 1024 rows and a megabyte)
    for (size_t k = 0; k < L.gg.size(); k++) {
      const std::vector<int>& v = *p.rows[k];
      int& g = p.among[k];
      for (g = 0; int w : {64, 128, 256, 512, 1024}) {
        bool in = (size_t)w * bq::src_row((bq::Fmt)L.gg[k].fmt, L.K) <= (1u << 20);
        for (const GgPiece& x : p.pieces) in &= x.run != (int)k || x.at % w == 0;
        for (size_t n = 0; in && n < v.size(); n++) in = v[n] / w == (int)n / w;
        if (in) { g = w; break; }
      }
      p.direct &= g > 0;
    }
  }
  if (L.gg.size() > (size_t)kern::GemmBlocks::kMax) return no(strf("%zu stacked parts of different types", L.gg.size()));
  for (auto& g : L.gg) {
    g.off = p.bytes;
    p.bytes += align_up((size_t)bq::bytes((bq::Fmt)g.fmt, g.n, L.K), 256);
  }
  p.ok = true;
  return p;
}
// one piece's rows by the readers, into tiles at `base` (the matrix's)
void gg_read(const SafeTensors& st, const GgPlan& p, const GgPiece& x, uint8_t* base) {
  const TInfo& t = *p.ts[x.t];
  const Linear::GgPart& g = p.L.gg[x.run];
  const size_t rb = t.nbytes / (size_t)t.shape[0];
  RowDst d;
  d.base = base + g.off;
  d.pitch = rb;
  d.map_base = x.at;
  d.layout = kern::kBlocks;
  d.fmt = g.fmt; d.K = p.L.K; d.gain = p.gain[x.t];
  d.from = p.rows[x.run]; d.among = p.among[x.run];
  Uploader::get().read_rows(st.file(t), st.file_offset(t) + (size_t)x.r0 * rb, x.n, rb, d);
}
// what the file's adapters (SafeTensors::change) add to a stack that stays in blocks: Linear::tail, or null. A stack in the file's order whose tensors begin at multiples of 256 rows has a
// block of ranks a tensor (kern::LrBlocks), any other one all ranks for every row
std::shared_ptr<const LoraPart> gg_tail(const SafeTensors& st, const std::vector<std::string>& prefixes, const GgPlan& p, int N, int K) {
  struct Term { const SafeTensors::Adapter* a; int n0, n, c, r; };  // stacked rows, first rank column, ranks
  std::vector<Term> terms;
  LoraPart q;
  bool apart = !p.dest && prefixes.size() <= (size_t)kern::LrBlocks::kMax;
  for (size_t t = 0, n0 = 0; t < prefixes.size(); n0 += (size_t)p.ts[t++]->shape[0]) {
    const int n = (int)p.ts[t]->shape[0], c0 = q.r;
    apart &= n0 % 256 == 0;
    if (const auto* all = st.adapters(prefixes[t]))
      for (const SafeTensors::Adapter& a : *all) {
        const TInfo &down = a.from->info(a.a), &up = a.from->info(a.b);
        const int r = (int)down.shape[0];
        const int64_t have = up.numel() / r;  // rows of B: the linear's own, or those `rows` names
        if (down.numel() != (int64_t)r * K || up.numel() != have * r || (a.rows ? (int)a.rows->size() < n || *std::max_element(a.rows->begin(), a.rows->begin() + n) >= have : have != n))
          FAIL("%s: an adapter of another size", prefixes[t].c_str());
        terms.push_back({&a, (int)n0, n, q.r, r});
        q.r += r;
      }
    q.r = (q.r + 15) / 16 * 16;
    if (t < (size_t)kern::LrBlocks::kMax) q.lb.n1[t] = (int)n0 + n, q.lb.c0[t] = q.r > c0 ? c0 : 0, q.lb.r[t] = q.r - c0;
    q.rb = std::max(q.rb, q.r - c0);
  }
  if (terms.empty()) return nullptr;
  if (apart && prefixes.size() > 1) q.lb.n = (int)prefixes.size();
  else q.lb = {}, q.rb = q.r;
  std::vector<uint16_t> A((size_t)q.r * K, 0), B((size_t)N * q.rb, 0);
  for (const Term& t : terms) {
    const std::vector<float> down = t.a->from->to_f32(t.a->a), up = t.a->from->to_f32(t.a->b);
    parallel_for(t.r, 0, [&](int64_t c) { for (int k = 0; k < K; k++) A[(size_t)(t.c + c) * K + k] = f2bf(down[(size_t)c * K + k]); });
    int c0 = t.c;
    for (int b = 0; b < q.lb.n; b++) if (t.n0 + t.n == q.lb.n1[b]) c0 -= q.lb.c0[b];
    parallel_ranges(t.n, 256, [&](int64_t from, int64_t to) {
      for (int64_t n = from; n < to; n++) {
        uint16_t* const o = &B[(size_t)(p.dest ? (*p.dest)[t.n0 + n] : t.n0 + n) * q.rb + c0];
        const int64_t from_row = t.a->rows ? (*t.a->rows)[n] : n;
        if (from_row < 0) continue;
        for (int c = 0; c < t.r; c++) o[c] = f2bf(up[(size_t)from_row * t.r + c] * t.a->scale);
      }
    });
  }
  put_down(q, A, K);
  q.b = DBuf(B.size() * 2, false);
  h2d(q.b.get(), B.data(), B.size() * 2);
  return std::make_shared<const LoraPart>(std::move(q));
}
thread_local bool t_no_rows = false;  // (load_block_file: everything of a linear but its weights, which stay in the file)
Linear load_gg(const SafeTensors& st, const std::vector<std::string>& prefixes, bool want_bias, GgPlan& p) {
  namespace bq = kern::bq;
  if (t_gg_scope) p.L.gg_tune = t_gg_scope->tune;
  DBuf made;
  if (!p.direct || !t_no_rows) made = DBuf(p.bytes, false);
  if (p.direct && t_no_rows) {
  } else if (p.direct) {
    // straight from the file into place (asynchronous inside an UploadBatch)
    for (const GgPiece& x : p.pieces) gg_read(st, p, x, made.as<uint8_t>());
  } else {
    for (size_t k = 0; k < p.L.gg.size(); k++) {
      const Linear::GgPart& g = p.L.gg[k];
      const bq::Fmt f = (bq::Fmt)g.fmt;
      const size_t rb = (size_t)bq::src_row(f, p.L.K);
      const int n = (g.n + 15) / 16 * 16;
      DBuf raw(rb * g.n, false), dr, dg;
      for (const GgPiece& x : p.pieces) {
        if (x.run != (int)k) continue;
        const TInfo& t = *p.ts[x.t];
        const size_t rs = t.nbytes / (size_t)t.shape[0];
        if (gguf::wider_type(t.gg) >= 0) {
          const uint8_t* const src = (const uint8_t*)st.data(t) + (size_t)x.r0 * rs;
          std::vector<uint8_t> w((size_t)x.n * rb);
          for (int r = 0; r < x.n; r++) gguf::recode_row(t.gg, src + r * rs, w.data() + r * rb, p.L.K);
          HIP_CHECK(hipMemcpy(raw.as<uint8_t>() + x.at * rb, w.data(), w.size(), hipMemcpyHostToDevice));
        } else if (t.made >= 0) {  // (another form's codes, put in these blocks as they are read)
          std::vector<uint8_t> w((size_t)x.n * rs);
          st.read_at(t, (size_t)x.r0 * rs, w.size(), w.data());
          HIP_CHECK(hipMemcpy(raw.as<uint8_t>() + x.at * rb, w.data(), w.size(), hipMemcpyHostToDevice));
        } else {
          Uploader::get().copy_file(raw.as<uint8_t>() + x.at * rb, st.file(t), st.file_offset(t) + (size_t)x.r0 * rs, (size_t)x.n * rs);
        }
      }
      Uploader::get().flush();
      std::vector<int> rows(n, -1);
      for (int r = 0; r < g.n; r++) rows[r] = p.rows[k] ? (*p.rows[k])[r] : r;
      dr = upload_weight(rows.data(), rows.size() * 4);
      if (f == bq::Fmt::F4) {
        std::vector<float> gn(n / 16, 1.f);
        for (const GgPiece& x : p.pieces) if (x.run == (int)k) std::fill(gn.begin() + x.at / 16, gn.begin() + (x.at + x.n + 15) / 16, p.gain[x.t]);
        dg = upload_weight(gn.data(), gn.size() * 4);
      }
      bq::PackA a;
      a.src = raw.as<uint8_t>(); a.rb = (int64_t)rb; a.f = f; a.N = n; a.K = p.L.K; a.row = dr.as<int>(); a.gain = dg.as<float>(); a.out = made.as<uint8_t>() + g.off;
      bq::pack(a, st_main());
      sync();
    }
  }
  Linear L = std::move(p.L);
  L.w = std::move(made);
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
  L.tail = gg_tail(st, prefixes, p, L.N, L.K);
  return L;
}
// a stack the fused kernels can't run is dequantised to 16 bits (fp16 when the stage asks for fp16, else bf16) and
// runs as a 16-bit linear; logged once per reason
WConv gg_fallback(const SafeTensors& st, const std::string& prefix, const GgPlan& p, const WConv& conv, bool dense) {
  if (dense || p.why.empty() || st.has_forms()) return conv;  // (NF4: as the file has it)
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
// f(n0, columns, first column of lx, ranks) for every block of a low-rank term with ranks (kern::LrBlocks)
template <class F>
void lr_blocks(const kern::LrBlocks& lb, int N, int r, F&& f) {
  if (lb.n == 0) return f(0, N, 0, r);
  for (int b = 0, n0 = 0; b < lb.n; n0 = lb.n1[b++])
    if (lb.r[b] > 0) f(n0, lb.n1[b] - n0, lb.c0[b], lb.r[b]);
}
// A launch on such a linear reads the blocks where they lie (kern::gemm_blocks_ok: the "b" kernels of the tile GEMM, plain and GLU), or has them unpacked first, to fragments of the
// activations' type in a scratch buffer, and is then the launch of a 16-bit linear, whichever that is (the fused QKVs and the other ends without a "b" kernel always are). Both round the weights
// alike (ggml's value, to the nearest) and add in the same order: the same bits, so the choice is one of speed alone. Unpacking costs the same for any number of rows, decoding grows with
// them, so a call takes the second way from the model's threshold on (GgTune, measured at load). It depends on the rows of the call (one item's segment), never on what else is batched with
// it. A/B: KORAT_GGUF_FUSED_GEMM=1 blocks wherever a kernel takes them, =2 always unpacked; KORAT_GGUF_DENSE_MIN=n fixes the threshold.
static bool is_pair(const Linear& l) { return l.gg.size() == 2 && l.gg[0].step == 2; }  // gate and up
static thread_local int t_gg_force = 0;  // gg_calibrate: 1 blocks, 2 unpacked
static int gg_env_dense_min() {
  static const int v = getenv("KORAT_GGUF_DENSE_MIN") ? std::max(1, atoi(getenv("KORAT_GGUF_DENSE_MIN"))) : 0;
  return v;
}
bool blocks_forced() { return t_gg_force == 1 || g_gg_dense == 1; }  // (tests, gg_calibrate)
static bool nf4_blocks(const Linear& l) { return !l.gg.empty() && kern::bq::nf4((kern::bq::Fmt)l.gg[0].fmt); }  // (no product of theirs with a DiT's epilogues: always a copy)
bool gg_unpacks(const Linear& lin, int n) {
  if (nf4_blocks(lin)) return true;
  if (t_gg_force) return t_gg_force == 2;
  static const int env_mode = getenv("KORAT_GGUF_FUSED_GEMM") ? atoi(getenv("KORAT_GGUF_FUSED_GEMM")) : 0;
  const int mode = g_gg_dense >= 0 ? g_gg_dense : env_mode;
  if (mode == 1 || mode == 2) return mode == 2;
  int t = gg_env_dense_min();
  if (!t && lin.gg_tune) t = is_pair(lin) ? lin.gg_tune->pair_min : lin.gg_tune->dense_min;
  if (!t) t = korat::sched::gg_dense_min();
  return n >= t;
}
const kern::GemmBlocks& gg_runs(const Linear& lin) {  // (at the address its launches read them from)
  const uint8_t* base = (const uint8_t*)lin.wp();
  if (!base) FAIL("linear: weights not resident");
  kern::GemmBlocks& b = lin.gb;
  b.n = (int)lin.gg.size();
  for (int k = 0; k < b.n; k++) b.r[k] = {base + lin.gg[k].off, lin.gg[k].fmt, lin.gg[k].n, lin.gg[k].f0, lin.gg[k].step};
  return b;
}
// the 16-bit copy of a GGUF linear's weights (scratch; bias, LoRA and the rest stay with `lin`), laid out as the loader lays a 16-bit linear out
// (the NVIDIA module: what its kernels for this linear's end read of 16-bit weights)
static kern::Layout gg_dense_layout(const Linear& lin, WT t) {
  if (device::nvidia()) return lin.N % 16 ? kern::Layout::Rows : sched::weight_layout(lin.use, t, (int64_t)lin.K * 2, t);
  return sched::gemm_use_asm() ? kern::Layout::Frag : kern::Layout::Rows;
}
Linear gg_dense(const Linear& lin, WT xt) {
  Linear d;
  d.N = lin.N; d.K = lin.K; d.wt = xt == WT::F16 ? WT::F16 : WT::BF16; d.use = lin.use;
  d.wl = gg_dense_layout(lin, d.wt);
  d.w = DBuf((size_t)kern::lay_bytes(d.wl, lin.N, (int64_t)lin.K * 2));
  const kern::GemmBlocks& b = gg_runs(lin);
  for (int k = 0; k < b.n; k++) {
    kern::bq::UnpackA u;
    u.w = b.r[k].w; u.f = (kern::bq::Fmt)b.r[k].fmt; u.N = b.r[k].n; u.K = lin.K; u.f16 = d.wt == WT::F16; u.ol = d.wl; u.out = d.w.get(); u.ldo = d.wl == kern::Layout::Step16 ? lin.N : lin.K; u.f0 = b.r[k].f0; u.step = b.r[k].step;
    kern::bq::unpack(u, st_main());
  }
  return d;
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
Linear dense_copy(const Linear& lin, WT xt) {
  if (lin.low) return low_dense(lin);
  if (lin.wt == WT::NF4) return nf4_dense(lin, xt);
  if (lin.wt == WT::GG) return gg_dense(lin, xt);
  return Linear();
}

}  // namespace

size_t placed_bytes(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv_in, const RowPlace& place) {
  WConv conv = conv_in;
  if (any_block(st, prefixes)) {
    GgPlan g = gg_plan(st, prefixes, place);
    if (g.ok) return g.bytes;
    conv = gg_fallback(st, prefixes[0], g, conv_in, place.dense);
  }
  return plan(st, prefixes, conv, place).bytes;
}

// x filled up with zeros as p says
static Linear fill_heads(Linear x, const RowPlace& p) {
  const int hn = p.head_n, hk = p.head_k;
  Linear y;
  y.N = hn ? heads_to(x.N, hn) : x.N;
  y.K = hk ? heads_to(x.K, hk) : x.K;
  if (p.to_n) y.N = filled(y.N, p.to_n);
  if (p.to_k) y.K = filled(y.K, p.to_k);
  y.wt = x.wt;
  y.group = x.group;
  const int bits = kern::dt_bits(x.wt);
  const size_t sr = (size_t)x.K * bits / 8, dr = (size_t)y.K * bits / 8, cw = (size_t)(hk ? hk : x.K) * bits / 8, cd = (size_t)(hk ? kHeadDim : x.K) * bits / 8;
  y.w = DBuf((size_t)y.N * dr, false);
  HIP_CHECK(hipMemsetAsync(y.w.get(), 0, y.w.size(), st_main()));
  const int rh = hn ? hn : x.N;
  for (int r = 0; r < x.N / rh; r++)
    for (size_t c = 0; c < sr / cw; c++)
      HIP_CHECK(hipMemcpy2DAsync(y.w.as<uint8_t>() + (size_t)r * (hn ? kHeadDim : 0) * dr + c * cd, dr, x.w.as<uint8_t>() + (size_t)r * rh * sr + c * cw, sr,
                                 cw, rh, hipMemcpyDeviceToDevice, st_main()));
  sync();
  if (x.ws) {
    std::vector<float> s = download<float>(x.ws.get(), x.N), t(y.N, 1.f);
    for (int i = 0; i < x.N; i++) t[hn ? i / hn * kHeadDim + i % hn : i] = s[i];
    y.ws = upload_f32v(t);
  }
  return y;
}
// one source of a placement with heads to fill up, converted as `conv`
static Linear load_heads(const SafeTensors& st, const std::string& prefix, const WConv& conv, const RowPlace& place, int decode) {
  if (decode) return stored_as(fill_heads(load_decoded(st, prefix, decode), place), conv);
  const TInfo* t = st.find(prefix + ".weight");
  const bool made = t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32) && conv.to != WT::BF16 && conv.to != WT::F16;
  Linear x = fill_heads(load_gpu(st, prefix, made ? WConv{WT::BF16} : conv, false), place);
  if (!made) return x;
  Linear q;  // as load_gpu, from the filled rows
  q.N = x.N; q.K = x.K; q.wt = conv.to;
  q.group = conv.to != WT::FP8 && conv.rotate ? pick_group(q.K) : 0;
  q.w = DBuf((size_t)q.N * q.row_bytes(), false);
  q.ws = DBuf((size_t)q.N * 4, false);
  kern::quant_weight_rows(x.w.as<bf16_t>(), q.N, q.K, q.group, conv.to, q.w.get(), q.ws.as<float>(), st_main());
  sync();
  return q;
}

Linear load_linear_placed(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv_in,
                          bool want_bias, const RowPlace& place) {
  WConv conv = conv_in;
  if (any_block(st, prefixes)) {
    GgPlan g = gg_plan(st, prefixes, place);
    if (g.ok) return load_gg(st, prefixes, want_bias, g);
    conv = gg_fallback(st, prefixes[0], g, conv_in, place.dense);
  }
  Plan p = plan(st, prefixes, conv, place);
  Linear L = std::move(p.L);
  const size_t bytes = p.bytes;
  if (p.direct) {
    // the rows go straight from the file to their final place (asynchronous inside an UploadBatch)
    if (!t_no_rows) L.w = DBuf(bytes, false);
    if (p.pitch != p.rb && !t_no_rows) HIP_CHECK(hipMemsetAsync(L.w.get(), 0, bytes, dev().copy));  // zero padding (ordered before the reads' copies on the copy stream)
    std::vector<float> sc;
    int64_t row = 0;
    for (auto& w : p.parts) {
      if (w.rows->nbytes != (size_t)w.N * p.rb) FAIL("%s: %zu bytes for %d rows of %zu", w.rows->name.c_str(), w.rows->nbytes, w.N, p.rb);
      RowDst d;
      d.base = L.w.get();
      d.pitch = p.pitch;
      d.map = p.map;
      d.map_base = row;
      d.layout = L.wl;
      d.rows = L.N;
      if (!t_no_rows) st.read_rows(*w.rows, d);
      if (L.wt == WT::NF4) {  // absmax rows [N][K / qbs] follow their weight rows
        auto s = nf4_absmax(st, w.scale.substr(0, w.scale.size() - strlen(".weight.absmax")));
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
    // converted on the GPU, stacked, then placed and laid out in one step
    DBuf cat((size_t)L.N * p.rb, false), cat_s;
    if (L.quantized()) cat_s = DBuf((size_t)L.N * 4, false);
    int64_t row = 0;
    for (size_t k = 0; k < p.parts.size(); k++) {
      Linear x = place.fills() ? load_heads(st, prefixes[k], p.dec ? *p.dec : conv, place, p.dec ? p.parts[k].N : 0)
                 : p.kept      ? load_kept(st, prefixes[k], *p.dec)
                 : p.dec       ? stored_as(load_decoded(st, prefixes[k], p.parts[k].N), *p.dec)
                               : load_gpu(st, prefixes[k], conv, false);
      if (x.N != (place.to_n ? place.to_n : place.head_n ? heads_to(p.parts[k].N, place.head_n) : p.parts[k].N) || x.K != L.K || x.wt != L.wt || x.group != L.group) FAIL("%s: unexpected conversion result", prefixes[k].c_str());
      d2d(cat.as<uint8_t>() + (size_t)row * p.rb, x.w.get(), (size_t)x.N * p.rb);
      if (L.quantized()) d2d(cat_s.as<float>() + row, x.ws.get(), (size_t)x.N * 4);
      row += x.N;
      sync();
    }
    if (p.map || L.wl != kern::Layout::Rows) {
      DBuf dinv;
      if (p.map) {
        std::vector<int> inv(L.N);
        for (int r = 0; r < L.N; r++) inv[(*p.map)[r]] = r;
        dinv = upload_weight(inv.data(), inv.size() * 4);
      }
      DBuf g((size_t)kern::lay_bytes(L.wl, L.N, (int64_t)p.rb), false);
      datapath::shape_device(g.get(), L.wl, cat.get(), L.N, p.rb, dinv.as<int>(), st_main());
      if (L.quantized() && p.map) {
        DBuf gs((size_t)L.N * 4, false);
        kern::gather_rows(cat_s.get(), gs.get(), dinv.as<int>(), L.N, 4, st_main());
        sync();
        cat_s = std::move(gs);
      }
      sync();
      cat = std::move(g);
    }
    if (p.pitch != p.rb) {
      L.w = DBuf(bytes, false);
      HIP_CHECK(hipMemsetAsync(L.w.get(), 0, bytes, st_main()));
      HIP_CHECK(hipMemcpy2DAsync(L.w.get(), p.pitch, cat.get(), p.rb, p.rb, L.N, hipMemcpyDeviceToDevice, st_main()));
      sync();
    } else {
      L.w = std::move(cat);
    }
    L.ws = std::move(cat_s);
  }
  if (want_bias && place.head_n) FAIL("%s: a bias behind rows filled up", prefixes[0].c_str());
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
      if (place.to_n) b.resize(b.size() + place.to_n - p.parts[k].N, 0.f);
    }
    if (any) L.bias = upload_f32v(place_rows(b, p.map));
  }
  return L;
}

const float kNf4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};


std::vector<float> nf4_absmax(const SafeTensors& st, const std::string& prefix) {
  const std::string w = prefix + ".weight.";
  if (!st.has(w + "nested_absmax")) return st.to_f32(w + "absmax");
  const auto j = nlohmann::json::parse(st.str_u8(w + "quant_state.bitsandbytes__nf4"));
  const std::vector<float> top = st.to_f32(w + "nested_absmax"), map = st.to_f32(w + "nested_quant_map");
  const TInfo& t = st.info(w + "absmax");
  const int bs = j.value("nested_blocksize", 256);
  const float move = j.value("nested_offset", 0.f);
  std::vector<uint8_t> c(t.nbytes);
  st.read(t, c.data());
  if (map.size() != 256 || bs < 1 || top.size() != (c.size() + bs - 1) / bs) FAIL("%s: unexpected bitsandbytes nested statistics", prefix.c_str());
  std::vector<float> v(c.size());
  for (size_t i = 0; i < c.size(); i++) v[i] = map[c[i]] * top[i / bs] + move;
  return v;
}

Linear linear_of_rows(const uint16_t* rows, bool f16, int N, int K, const WConv& conv) {
  Linear x;
  x.N = N; x.K = K; x.wt = f16 ? WT::F16 : WT::BF16;
  x.w = upload_weight(rows, (size_t)N * K * 2);
  Uploader::get().flush();
  return conv.to == x.wt ? std::move(x) : stored_as(std::move(x), conv);
}

size_t gg_dense_scratch(const SafeTensors& st, const std::vector<LinearSpec>& specs) {
  if (!st.is_gguf() && !st.has_forms()) return 0;
  std::set<size_t> cls;  // the scratch pool keeps one buffer per size class
  for (auto& s : specs) {
    if (!any_block(st, s.names)) continue;
    const GgPlan p = gg_plan(st, s.names, s.place);
    if (p.ok) cls.insert(scratch_size_class((size_t)kern::lay_bytes(kern::Layout::Frag, p.L.N, (int64_t)p.L.K * 2)));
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
std::string gg_file_id(const std::filesystem::path& model) {
  std::error_code ec;
  const std::filesystem::path p = pak::stands_for(model.string());
  const auto c = std::filesystem::weakly_canonical(p, ec);
  const auto& q = ec ? p : c;
  const auto sz = std::filesystem::is_regular_file(q, ec) ? std::filesystem::file_size(q, ec) : 0;
  const auto mt = std::filesystem::last_write_time(q, ec).time_since_epoch().count();
  return strf("%s:%llu:%lld", q.string().c_str(), (unsigned long long)sz, (long long)mt);
}
}  // namespace

void gg_calibrate(GgTune& t, const std::vector<const Linear*>& probe_in, const std::string& path, const std::string& part) {
  if (gg_env_dense_min() || !sched::gemm_act_frags()) return;  // fixed by the environment, or one way only
  const std::string what = part.empty() ? path : path + " (" + part + ")";
  std::vector<const Linear*> probe;
  for (const Linear* l : probe_in)
    if (l && l->wt == WT::GG && nf4_blocks(*l)) return;
    else if (l && l->wt == WT::GG && l->w) probe.push_back(l);
  if (probe.empty()) {
    for (const Linear* l : probe_in)
      if (l && l->wt == WT::GG) {  // GGUF, but nothing resident to time
        LOGI("%s: GGUF weights unpacked from %d rows on (device default; no resident block to measure)", what.c_str(),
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
  auto from = [](int a, int b) {
    auto one = [](int m) { return m == INT_MAX ? std::string("never") : strf("from %d rows on", m); };
    return a == b ? one(a) : one(a) + strf(" (gate / up pairs: %s)", one(b).c_str());
  };
  if (!cache.empty()) {
    std::ifstream f(cache);
    std::string line;
    int hit = 0, hit2 = 0;
    while (std::getline(f, line)) {
      const size_t tab = line.rfind('\t');
      if (tab != std::string::npos && line.compare(0, tab, key) == 0 && tab == key.size()) sscanf(line.c_str() + tab + 1, "%d %d", &hit, &hit2);
    }
    if (hit > 0 && hit2 > 0) {
      t.dense_min = hit; t.pair_min = hit2;
      LOGI("%s: GGUF weights unpacked %s (measured on this GPU before)", what.c_str(), from(hit, hit2).c_str());
      return;
    }
  }
  Timer tm;
  static const int grid[] = {16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048, 3072, 4096};
  int64_t kmax = 0, ymax = 0;
  size_t wmax = 0;
  for (const Linear* l : probe) {
    kmax = std::max<int64_t>(kmax, l->K);
    ymax = std::max<int64_t>(ymax, l->N);
    wmax = std::max(wmax, (size_t)l->N * l->K * 2);
  }
  // rows the activation / output / GLU scratch leave room for next to one dense copy, within half the free VRAM
  const size_t avail = device_free_mem() / 2;
  int mcap = 0;
  for (int m : grid)
    if (wmax + (size_t)(m + 64) * (2 * kmax + 2 * ymax) <= avail) mcap = m;
  if (!mcap) {
    LOGI("%s: GGUF weights unpacked from %d rows on (device default; no VRAM to measure)", what.c_str(),
         korat::sched::gg_dense_min());
    return;
  }
  mcap = (mcap + 63) / 64 * 64;
  // bf16 activations (in fragments; any order will do): 128 rows of uniform [-1, 1) values repeated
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
  // the probe's calls of one kind (1: gate / up pairs) at m rows on one path (1 where the blocks lie, 2 unpacked), ms
  auto run = [&](int kind, int m, int path) {
    t_gg_force = path;
    HIP_CHECK(hipEventRecord(e0, st_main()));
    for (const Linear* l : probe) {
      if (is_pair(*l) != (kind == 1)) continue;
      QAct qa;
      qa.x = x.get(); qa.xt = WT::BF16; qa.ld = l->K; qa.M = m; qa.K = l->K; qa.xl = kern::Layout::Frag;
      if (kind) {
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
  int least[2] = {0, 0};
  std::string near;
  for (int kind = 0; kind < 2; kind++) {
    if (!std::count_if(probe.begin(), probe.end(), [&](const Linear* l) { return is_pair(*l) == (kind == 1); })) continue;
    std::vector<Pt> pts;
    int wins = 0;
    for (int m : grid) {
      if (m > mcap) break;
      run(kind, m, 1);
      run(kind, m, 2);  // warm-up (scratch sizes, tile choices)
      float f = 1e30f, d = 1e30f;
      for (int i = 0; i < 3; i++) {
        f = std::min(f, run(kind, m, 1));
        d = std::min(d, run(kind, m, 2));
      }
      pts.push_back({m, f, d});
      wins = d < f ? wins + 1 : 0;
      if (wins == 2) break;
    }
    // the first row count of the final run of unpacked wins (two in a row, or the largest one measured); none: never
    const size_t at = pts.size() - wins;
    least[kind] = wins ? pts[at].m : INT_MAX;
    for (size_t i = at > 0 ? at - 1 : 0; i < pts.size() && i <= at + 1; i++) near += strf("%s%d %.2f/%.2f", near.empty() ? "" : i == (at > 0 ? at - 1 : 0) ? "; pairs " : ", ", pts[i].m, pts[i].f, pts[i].d);
  }
  t_gg_force = saved;
  HIP_CHECK(hipEventDestroy(e0));
  HIP_CHECK(hipEventDestroy(e1));
  t.dense_min = least[0] ? least[0] : least[1];
  t.pair_min = least[1] ? least[1] : least[0];
  if (!cache.empty()) {
    std::filesystem::create_directories(std::filesystem::path(cache).parent_path(), ec);
    std::ofstream(cache, std::ios::app) << key << '\t' << t.dense_min << ' ' << t.pair_min << '\n';
  }
  LOGI("%s: GGUF weights unpacked %s, on this GPU (ms of the calls decoded in the products / unpacked: %s), measured in %.0f ms", what.c_str(), from(t.dense_min, t.pair_min).c_str(), near.c_str(), tm.ms());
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
    size_t n = stored_gpu_bytes(st, it->first, ti);
    if ((ti.dt == DT::BF16 || ti.dt == DT::F16 || ti.dt == DT::F32) && ti.shape.size() == 2)
      n = conv.to == kern::lb::kType ? (size_t)ti.numel() * 7 / 32 : (size_t)ti.numel() * kern::dt_bits(conv.to_at((int)i)) / 8;  // (1.75 bits: low_linear.h)
    per[i] += n;
  }
  return per;
}

void load_block_linears(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                        const std::vector<Linear*>& out) {
  for (size_t k = 0; k < specs.size(); k++)
    *out[k] = load_linear_placed(st, specs[k].names, conv, specs[k].bias, specs[k].place);
}

std::vector<size_t> load_block_file(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                                    const std::vector<Linear*>& out) {
  if (std::all_of(specs.begin(), specs.end(), [&](const LinearSpec& s) { return placed_direct(st, s.names, conv, s.place); })) {
    t_no_rows = true;
    struct Back { ~Back() { t_no_rows = false; } } back;
    load_block_linears(st, specs, conv, out);
    std::vector<size_t> sizes;
    for (const LinearSpec& s : specs) sizes.push_back(placed_bytes(st, s.names, conv, s.place));
    return sizes;
  }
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
  if (any_block(st, prefixes)) {
    const GgPlan p = gg_plan(st, prefixes, place);
    return p.ok && p.direct;
  }
  return plan(st, prefixes, conv, place).direct;
}

bool read_placed_rows(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                      const RowPlace& place, uint8_t* dst) {
  if (any_block(st, prefixes)) {  // as load_gg
    const GgPlan p = gg_plan(st, prefixes, place);
    if (!p.ok || !p.direct) return false;
    for (const GgPiece& x : p.pieces) gg_read(st, p, x, dst);
    return true;
  }
  Plan p = plan(st, prefixes, conv, place);  // as load_linear_placed's direct branch
  if (!p.direct) return false;
  int64_t row = 0;
  for (auto& w : p.parts) {
    RowDst d;
    d.base = dst;
    d.pitch = p.pitch;
    d.map = p.map;
    d.map_base = row;
    d.layout = p.L.wl;
    d.rows = p.L.N;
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

// a block's linears that pack level `lv` takes (BlockPlan::pack)
static bool pack_takes(const LinearSpec& s, int lv) { return lv > (s.place.use == sched::WeightUse::DitQkv ? 1 : 0); }

BlockPlan plan_blocks(const SafeTensors& st, const std::vector<std::vector<std::vector<LinearSpec>>>& specs, const WConv& conv,
                      const std::vector<std::vector<size_t>>& per, const std::vector<double>& uses, const datapath::UnitStack::Fit& fit, int rows) {
  const size_t S = per.size();
  if (conv.to == kern::lb::kType && !low_values(st, specs)) {  // asked for, but the file's weights are none
    LOGW("%s: no weights of one or two bits in %s, kept as bf16", fit.what, st.path().c_str());
    auto whole = per;
    for (auto& v : whole)
      for (size_t& b : v) b = b / 7 * 32;
    return plan_blocks(st, specs, WConv{WT::BF16, conv.rotate, conv.act}, whole, uses, fit, rows);
  }
  BlockPlan p;
  p.pack.resize(S);
  p.streamed = datapath::UnitStack::plan_group(per, uses, fit);
  if (conv.to == kern::lb::kType) {
    for (size_t s = 0; s < S; s++) p.pack[s].assign(per[s].size(), 3);
    return p;
  }
  static const int env = getenv("KORAT_DIT_PACK12") ? atoi(getenv("KORAT_DIT_PACK12")) : -1;  // 0: never; 1, 2: every block at that level
  size_t gone = 0;
  for (auto& v : p.streamed) gone += v.size();
  if (env == 0 || (env < 0 && (!gone || rows <= 0)) || conv.to != WT::BF16 || !conv.by.empty() || !sched::gemm_act_frags()) return p;
  // what a level saves of each block, and the bytes it unpacks before their products
  std::vector<std::vector<std::array<size_t, 3>>> save(S);
  std::vector<size_t> qkv(S);
  for (size_t s = 0; s < S; s++)
    for (auto& b : specs[s]) {
      std::array<size_t, 3> v{};
      for (const LinearSpec& x : b) {
        if (any_block(st, x.names)) continue;
        RowPlace pl = x.place;
        if (pl.use != sched::WeightUse::DitQkv) pl.use = sched::WeightUse::Dit;  // (as LinearBlockSource)
        const Plan q = plan(st, x.names, conv, pl);
        if (q.L.wt != WT::BF16 || q.L.group || q.L.wl != kern::Layout::Frag || !kern::Pack12::ok(q.L.N, q.L.K)) continue;
        for (int lv : {1, 2})
          if (pack_takes(x, lv)) v[lv] += q.bytes - (size_t)kern::Pack12::size(q.L.N, q.L.K);
        if (!pack_takes(x, 1)) qkv[s] += q.bytes;
      }
      save[s].push_back(v);
    }
  // the blocks at a level, their placement, and the seconds a pass over the stacks that run every step then takes: the products (measured on an
  // RX 9070 XT: 1.5e14 bytes of bf16 weights times rows a second, 4% more time from 12 bits, QKVs unpacked at 200 GB/s, streamed blocks decoded as fast as this card was seen to) and those of a
  // stack's copies that its own products do not hide
  const double most = *std::max_element(uses.begin(), uses.end()), part = device::gpu().wgps / 32.0;
  auto at = [&](int lv, std::vector<std::vector<int>>& streamed) {
    std::vector<std::vector<size_t>> n = per;
    for (size_t s = 0; s < S; s++)
      for (size_t u = 0; u < n[s].size(); u++) n[s][u] -= save[s][u][lv];
    streamed = datapath::UnitStack::plan_group(n, uses, fit);
    double t = 0;
    for (size_t s = 0; s < S; s++) {
      if (uses[s] < most) continue;
      double all = 0, copy = 0;
      for (size_t b : per[s]) all += b;
      for (int u : streamed[s]) copy += n[s][u];
      const double work = all * rows / (1.5e14 * part) * (lv ? 1.04 : 1) + (lv == 2 ? qkv[s] / (200e9 * part) : 0) + datapath::rate::decode(copy);
      t += std::max(work, copy / datapath::rate::weights(lv ? datapath::rate::kCoded : datapath::rate::kCoded16));
    }
    return t;
  };
  int lv = std::max(0, std::min(env, 2));
  std::vector<std::vector<int>> streamed[3];
  double t[3] = {};
  for (int k = 0; k < 3; k++) {
    t[k] = at(k, streamed[k]);
    if (env < 0 && t[k] < 0.97 * t[lv]) lv = k;
  }
  if (!lv) return p;
  p.streamed = streamed[lv];
  size_t got = 0;
  for (size_t s = 0; s < S; s++) {
    p.pack[s].assign(per[s].size(), lv);
    for (auto& v : save[s]) got += v[lv];
  }
  LOGI("%s: bf16 weights in 12 bits%s, %.2f GiB less (a pass of %d rows about %.0f ms, %.0f as they are)", fit.what, lv == 2 ? ", the QKVs too" : "",
       got / 1073741824.0, rows, t[lv] * 1e3, t[0] * 1e3);
  return p;
}

void LinearBlockSource::load_packed(int u, const std::vector<Linear*>& out, const std::vector<Linear*>* like) {
  {
    UploadBatch b;  // its own batch: the weights are packed when they are there
    UploadBatch::Use use(b);
    load_block_linears(*st_, specs_[u], conv_.at(u), out);
    b.wait();
  }
  if (level(u) == 3) {  // weights of one to two bits (low_linear.h)
    for (size_t k = 0; k < out.size(); k++)
      if (!pack_low(*out[k], like ? (*like)[k]->low : nullptr) && like && (*like)[k]->low) FAIL("%s: weights that are no longer one or two bits", specs_[u][k].names[0].c_str());
    return;
  }
  for (size_t k = 0; k < out.size(); k++)
    if (like ? (*like)[k]->packed() : pack_takes(specs_[u][k], level(u))) {
      if (!pack_linear(*out[k]) && like) FAIL("%s: weights that no longer fit 12 bits", specs_[u][k].names[0].c_str());
    }
}

double LinearBlockSource::stored() const {
  const FileSrc& f = st_->all().empty() ? st_->file() : st_->file(st_->all().begin()->second);
  return f.pak ? (double)f.pak->h.bytes / (double)std::max<uint64_t>(f.pak->h.src_bytes, 1) : 1;
}

size_t LinearBlockSource::image_bytes(int u) const {
  if (level(u)) return 0;  // (known once they are packed, on the GPU)
  size_t n = 0;
  for (const LinearSpec& s : specs_[u]) n += align_up(placed_bytes(*st_, s.names, conv_.at(u), s.place), 256);
  return n;
}

void LinearBlockSource::load(int u) {
  if (level(u)) return load_packed(u, lins_[u], nullptr);
  load_block_linears(*st_, specs_[u], conv_.at(u), lins_[u]);
}

std::vector<size_t> LinearBlockSource::load_meta(int u) {
  if (!level(u)) return load_block_file(*st_, specs_[u], conv_.at(u), lins_[u]);
  load_packed(u, lins_[u], nullptr);
  sync();
  std::vector<size_t> sizes;
  for (Linear* l : lins_[u]) {
    sizes.push_back(l->w.size());
    l->w.reset();
  }
  return sizes;
}

void LinearBlockSource::reload(int u, std::vector<DBuf>& out) {  // fresh buffers (converted linears: synchronous)
  std::vector<Linear> tmp(specs_[u].size());
  std::vector<Linear*> p;
  for (Linear& l : tmp) p.push_back(&l);
  if (level(u)) load_packed(u, p, &lins_[u]);
  else load_block_linears(*st_, specs_[u], conv_.at(u), p);
  out.clear();
  for (Linear& l : tmp) out.push_back(std::move(l.w));
}

bool LinearBlockSource::direct(int u) {
  if (level(u)) return false;
  for (const LinearSpec& x : specs_[u])
    if (!placed_direct(*st_, x.names, conv_.at(u), x.place)) return false;
  return true;
}

void LinearBlockSource::read_rows(int u, uint8_t* dst, const std::vector<size_t>& off) {
  const std::vector<LinearSpec>& s = specs_[u];
  for (size_t k = 0; k < s.size(); k++)
    if (!read_placed_rows(*st_, s[k].names, conv_.at(u), s[k].place, dst + off[k]))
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

Linear load_linear_swiglu_fused(const SafeTensors& st, const std::string& gate_up, const WConv& conv, bool bias, bool pad) {
  RowPlace pl;
  pl.kind = RowPlace::Swiglu;
  pl.pad = pad;
  return load_linear_placed(st, {gate_up}, conv, bias, pl);
}

Linear load_linear_glu_hidden_first(const SafeTensors& st, const std::string& up_gate, const WConv& conv) {
  RowPlace pl;
  pl.kind = RowPlace::SwigluUpFirst;
  return load_linear_placed(st, {up_gate}, conv, false, pl);
}

// layout of the activations quant_act writes for `lin`: as its weights lie where the LDS-free GEMM reads both
// (sched::act_layout), else rows
static kern::Layout act_layout(const Linear& lin, WT xt, int K, int M) {
  return K == lin.K ? sched::act_layout(lin.use, lin.wl, lin.wt, xt, (int64_t)K * kern::dt_bits(xt) / 8, M) : kern::Layout::Rows;
}
// a DiT's LoRA reads the GEMM's own input where that is the bf16 rows as they are: no second copy of them (other models read QAct::xbp themselves, as rows)
static bool tail_reads_x(const Linear& lin, WT xt) { return xt == WT::BF16 && !lin.group && (lin.use == sched::WeightUse::Dit || lin.use == sched::WeightUse::DitQkv); }
kern::Layout act_in_layout(const Linear& lin, WT act, WT rows, bool keep_bf16, const Linear* from, int M) {
  if (low_native(lin) || (from && low_native(*from))) return kern::Layout::Rows;
  keep_bf16 = keep_bf16 || lin.lora_active();
  // (a rotated input too: quant_act turns the fragments where they lie - not where a LoRA needs them as they were)
  if ((keep_bf16 && !tail_reads_x(lin, rows)) || (lin.group != 0 && !kern::quant_place_ok(lin.K, lin.group)) || act_for(lin.wt, act) != rows) return kern::Layout::Rows;
  // (the GEMMs that write fragments are the ones that read them: kern route())
  if (from && act_layout(*from, act_for(from->wt, act), from->K, M) != kern::Layout::Frag) return kern::Layout::Rows;
  return act_layout(lin, rows, lin.K, M);
}
// quant_act's GEMM input: `dst` (M rows of ld elements of xt) for the rows from r0 on
// QuantBatch: the calls held back, all of one shape (so that none of them reallocates the buffers of those before)
namespace {
struct QuantHeld {
  bool on = false;
  std::vector<kern::QuantArgs> a;
  const QAct* qa = nullptr;
  int M = 0, K = 0;
  WT xt = WT::BF16;
  kern::Layout xl = kern::Layout::Rows;
  int64_t ld = 0;
  bool keep = false;
};
thread_local QuantHeld g_held;
void quant_flush() {
  if (!g_held.a.empty()) kern::quant_rows(g_held.a.data(), (int)g_held.a.size(), st_main());
  g_held.a.clear();
}
}  // namespace

QuantBatch::QuantBatch() {
  if (g_held.on) FAIL("internal: nested QuantBatch");
  g_held.on = true;
}
QuantBatch::~QuantBatch() {
  quant_flush();
  g_held.on = false;
}


// launch before has just put them. lora_rows takes it from here. The same bits; behind MOSS-Image's attention (4142 rows of 3072 numbers, 2026-12-27) 51 + 60 us
// become 54 + 49. Rows of more than half the cache do not lie there whole
static void lora_product(const LoraPart& p, int K, const bf16_t* x, int64_t ldx, int r0, int n, DBuf& to);
namespace {
struct LoraAhead { const LoraPart* p = nullptr; const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0; DBuf* lx = nullptr; };   // (lx: the activations' own QAct::tail)
thread_local LoraAhead g_ahead;
}  // namespace
static void lora_ahead(const Linear& lin, QAct& qa, int M) {
  static const bool off = getenv("KORAT_LORA_AHEAD") && !atoi(getenv("KORAT_LORA_AHEAD"));   // (A/B)
  if (off) return;
  const int64_t mall = device::mall() ? (int64_t)device::mall() : 64 << 20;
  if (M < 512 || lin.loras.size() != 1 || lin.loras[0].r % 8 || !lin.lora_active() || qa.ldb <= 0 || (int64_t)M * qa.ldb * 2 > mall / 2) return;
  lora_product(lin.loras[0], lin.K, qa.xbp, qa.ldb, 0, M, qa.tail);
  g_ahead.lx = &qa.tail; g_ahead.p = &lin.loras[0]; g_ahead.x = qa.xbp; g_ahead.ldx = qa.ldb; g_ahead.M = M;
}

static void act_out(QAct& qa, kern::QuantArgs& a, DBuf& dst, int M, int r0, int64_t ld) {
  const int bits = kern::dt_bits(qa.xt);
  const size_t qb = (size_t)kern::lay_bytes(qa.xl, M, ld * bits / 8);
  if (dst.size() < qb) dst = DBuf(qb);
  uint8_t* p = dst.as<uint8_t>() + (qa.xl == kern::Layout::Rows ? (size_t)r0 * ld * bits / 8 : 0);
  if (kern::dt_quantized(qa.xt)) {
    a.q = p; a.ldq = ld; a.qt = qa.xt;
  } else {
    a.xr = (bf16_t*)p; a.ldxr = ld; a.xr_f16 = qa.xt == WT::F16;
  }
  a.ol = qa.xl;
  a.or0 = qa.xl == kern::Layout::Rows ? 0 : r0;
  qa.x = dst.get();
}

Linear as_16bit(const Linear& lin) {
  if (lin.wt != WT::GG || lin.tail) FAIL("as_16bit: a %s linear", kern::dt_name(lin.wt));
  Linear d = gg_dense(lin, WT::BF16);
  DBuf w(d.w.size(), false);
  d2d(w.get(), d.w.get(), w.size());
  sync();
  d.w = std::move(w);
  if (lin.bias) { d.bias = DBuf(lin.bias.size(), false); d2d(d.bias.get(), lin.bias.get(), lin.bias.size()); sync(); }
  return d;
}

static thread_local bool t_few = false;
FewRows::FewRows(bool on) : prev(t_few) { t_few = on; }
FewRows::~FewRows() { t_few = prev; }
bool few_rows() { return t_few; }
// lin as a linear of the language models' products (models/low_linear.h), or null: its runs as parts, a gate / up pair as two
static const Linear* few_of(const Linear& lin) {
  if (lin.wt != WT::GG || lin.gg.empty() || lin.bias || lin.tail || lin.has_lora() || !lin.wp() || lin.K < 64 || lin.K % 32) return nullptr;
  if (!lin.few) {
    auto low = std::make_shared<LowBit>();
    int n0 = 0;
    for (const Linear::GgPart& g : lin.gg) {
      if (g.n % 16 || (!is_pair(lin) && g.f0 * 16 != n0)) return nullptr;
      low->parts.push_back({(kern::bq::Fmt)g.fmt, n0, g.n, g.off});
      n0 += g.n;
    }
    low->two = is_pair(lin);
    auto f = std::make_shared<Linear>();
    f->N = lin.N; f->K = lin.K; f->wt = kern::lb::kType; f->low = std::move(low);
    lin.few = std::move(f);
  }
  lin.few->wext = lin.wp();  // (a streamed block's weights move)
  return lin.few.get();
}
// ... the product of rows quant_act made for it: a gate's and an up's in one launch
static void few_linear(const Linear& lin, const QAct& qa, void* out, int64_t ldo, kern::OutMode mode, bool swiglu) {
  const Linear* f = few_of(lin);
  if (!f || (!swiglu && mode != kern::OutMode::StoreBF16 && mode != kern::OutMode::StoreF32 && mode != kern::OutMode::AddF32)) FAIL("internal: a decode step's rows for a launch that takes others");
  // one row of up to 8192 outputs: a launch of the decode kernel; wider: kern::bq::one; two rows and more: codes and product as launches. 9070 XT as shipped, 2026-12-25 (tools/lm_time blocks), us,
  // decode kernel / launches: 1 row Q4_K 4096 x 4096 17.2 / 18.6, 12288 x 4096 26.0 / 25.2, Q6_K 36.1 / 32.7; 2 to 8 rows Q4_K 4096 26 / 24, 12288 47 / 33, Q6_K 54 / 40, Q2_K 75 / 47
  const rt::SegScope scope(qa.M == 1 && lin.N <= 8192 && !rt::seg_scope_open());
  low_linear(*f, qa, out, ldo, mode, swiglu);
}

void quant_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps,
               const Linear& lin, WT act, bool keep_bf16, kern::Layout in, bool turned) {
  quant_flush();  // (calls a QuantBatch holds go first)
  g_ahead.p = nullptr;   // (nobody asked for it)
  if (t_few && M <= 8 && lin.wt == WT::GG && in == kern::Layout::Rows && (pro == kern::Pro::BF16 || pro == kern::Pro::F32 || pro == kern::Pro::RMSNormW))
    if (const Linear* f = few_of(lin)) return quant_act(qa, x, ldx, M, K, pro, vec, eps, *f, WT::BF16, keep_bf16);
  if (low_native(lin)) {
    if (in != kern::Layout::Rows) FAIL("quant_act: fragments of rows for a linear of one or two bits or in a GGUF file's blocks");
    if (low_by_copy(lin, M, act)) {
      Linear d;
      d.N = lin.N; d.K = lin.K; d.wt = act == WT::F16 ? WT::F16 : WT::BF16; d.wl = kern::Layout::Frag; d.use = lin.use;
      qa.lazyq.reset();
      return quant_act(qa, x, ldx, M, K, pro, vec, eps, d, d.wt, keep_bf16 || lin.lora_active(), in, turned);
    }
    if (keep_bf16 || lin.lora_active()) {  // (the bf16 rows by their own step, first: the codes have a range a block)
      QAct b;
      Linear plain;
      plain.K = K;
      quant_act(b, x, ldx, M, K, pro, vec, eps, plain, WT::BF16);
      low_act(qa, x, ldx, M, K, pro, vec, eps, lin, low_bits(act));
      qa.xb = std::move(b.xr); qa.xbp = (const bf16_t*)b.x; qa.ldb = b.ld;
      return;
    }
    return low_act(qa, x, ldx, M, K, pro, vec, eps, lin, low_bits(act));
  }
  keep_bf16 = keep_bf16 || lin.lora_active();
  const WT xt = act_for(lin.wt, act);
  qa.xl = in;
  qa.M = M; qa.K = K; qa.xt = xt; qa.sx = nullptr; qa.xbp = nullptr; qa.ldb = 0; qa.tail_of = nullptr;
  const bool in16 = pro == kern::Pro::BF16 || pro == kern::Pro::F16;
  const WT in_t = pro == kern::Pro::F16 ? WT::F16 : WT::BF16;
  // rows over narrower weights in fragments, kept for the LoRA branch: a copy in fragments pays from a few hundred rows on (the
  // GEMM on rows takes 1.4x the cycles)
  // (weights in 12 bits or a GGUF file's blocks: their GEMMs read nothing else; where such a matrix is unpacked first, what it becomes takes the rows as they are, like any dense one)
  const bool to_frags = in == kern::Layout::Rows && (lin.packed() || (lin.wl == kern::kBlocks && !gg_unpacks(lin, M)) || (keep_bf16 && M >= 512 && xt != lin.wt)) && act_layout(lin, xt, K, M) == kern::Layout::Frag;
  if (in16 && (lin.group == 0 || turned) && xt == in_t && (!keep_bf16 || in_t == WT::BF16) && !to_frags) {  // use the rows as they are
    qa.x = x; qa.ld = ldx;
    if (keep_bf16) { qa.xbp = (const bf16_t*)x; qa.ldb = in == kern::Layout::Rows ? ldx : -ldx; }
    return;
  }
  if (in != kern::Layout::Rows) {
    if (keep_bf16 || !in16 || xt != in_t || !kern::quant_place_ok(K, lin.group)) FAIL("quant_act: fragment input only where act_in_layout says so");
    kern::QuantArgs a;
    a.x = x; a.ldx = K; a.M = M; a.K = K; a.pro = pro; a.group = lin.group; a.il = a.ol = in;
    a.xr = (bf16_t*)const_cast<void*>(x); a.ldxr = K; a.xr_f16 = in_t == WT::F16;
    sched::quant_plan(a);
    kern::quant_rows(a, st_main());
    qa.x = x; qa.ld = K;
    return;
  }
  kern::QuantArgs a;
  a.x = x; a.ldx = ldx; a.M = M; a.K = K; a.pro = pro; a.vec = vec; a.eps = eps; a.group = lin.group;
  qa.xl = act_layout(lin, xt, K, M);
  const int64_t ld = K == lin.K && qa.xl == kern::Layout::Rows ? act_ld(lin, xt) : K;
  if (kern::dt_quantized(xt)) {
    if (qa.s.size() < (size_t)M * 4) qa.s = DBuf((size_t)M * 4);
    a.sq = qa.s.as<float>();
    act_out(qa, a, qa.q, M, 0, ld);
    qa.sx = qa.s.as<float>();
  } else {
    act_out(qa, a, qa.xr, M, 0, ld);
  }
  qa.ld = ld;
  if (keep_bf16) {
    if (pro == kern::Pro::BF16) {
      qa.xbp = (const bf16_t*)x; qa.ldb = ldx;
    } else if (tail_reads_x(lin, xt)) {
      qa.xbp = (const bf16_t*)qa.x; qa.ldb = qa.xl == kern::Layout::Rows ? ld : -ld;
    } else {
      if (qa.xb.size() < (size_t)M * K * 2) qa.xb = DBuf((size_t)M * K * 2);
      a.xo = qa.xb.as<bf16_t>(); a.ldxo = K;
      qa.xbp = qa.xb.as<bf16_t>(); qa.ldb = K;
    }
  }
  if (keep_bf16 && pro == kern::Pro::BF16) lora_ahead(lin, qa, M);
  sched::quant_plan(a);
  if (!rt::seg_quant(a)) kern::quant_rows(a, st_main());  // else queued: the prologue of the GEMV that reads it
}

// the output side of quant_act_seg: a has the input rows [r0, r0 + a.M) and the prologue set
static void quant_seg_out(QAct& qa, kern::QuantArgs a, int M, int r0, const Linear& lin, WT act, bool keep_bf16) {
  const WT xt = act_for(lin.wt, act);
  const int K = a.K;
  const kern::Layout xl = act_layout(lin, xt, K, M);
  const int64_t ld = K == lin.K && xl == kern::Layout::Rows ? act_ld(lin, xt) : K;
  const bool hold = g_held.on;
  if (!g_held.a.empty() && (!hold || g_held.qa != &qa || g_held.M != M || g_held.K != K || g_held.xt != xt || g_held.xl != xl ||
                            g_held.ld != ld || g_held.keep != keep_bf16))
    quant_flush();
  qa.M = M; qa.K = K; qa.xt = xt; qa.tail_of = nullptr;
  a.group = lin.group;
  qa.xl = xl;
  if (kern::dt_quantized(xt)) {
    if (qa.s.size() < (size_t)M * 4) qa.s = DBuf((size_t)M * 4);
    a.sq = qa.s.as<float>() + r0;
    act_out(qa, a, qa.q, M, r0, ld);
    qa.sx = qa.s.as<float>();
  } else {
    act_out(qa, a, qa.xr, M, r0, ld);
    qa.sx = nullptr;
  }
  qa.ld = ld;
  qa.xbp = nullptr; qa.ldb = 0;
  if (keep_bf16 && tail_reads_x(lin, xt)) {
    qa.xbp = (const bf16_t*)qa.x; qa.ldb = xl == kern::Layout::Rows ? ld : -ld;
  } else if (keep_bf16) {
    if (qa.xb.size() < (size_t)M * K * 2) qa.xb = DBuf((size_t)M * K * 2);
    a.xo = qa.xb.as<bf16_t>() + (size_t)r0 * K; a.ldxo = K;
    qa.xbp = qa.xb.as<bf16_t>(); qa.ldb = K;
  }
  sched::quant_plan(a);
  if (!hold) {
    kern::quant_rows(a, st_main());
    return;
  }
  g_held.a.push_back(a);
  g_held.qa = &qa; g_held.M = M; g_held.K = K; g_held.xt = xt; g_held.xl = xl; g_held.ld = ld; g_held.keep = keep_bf16;
}

void quant_act_seg(QAct& qa, const float* x, int64_t ldx, int M, int K, int r0, int n, kern::Pro pro, const float* vec,
                   const float* vec2, float eps, const Linear& lin, WT act, bool keep_bf16) {
  if (pro == kern::Pro::BF16 || pro == kern::Pro::F16) FAIL("quant_act_seg: needs an fp32 prologue");
  kern::QuantArgs a;
  a.x = x + (int64_t)r0 * ldx; a.ldx = ldx; a.M = n; a.K = K; a.pro = pro; a.vec = vec; a.vec2 = vec2; a.eps = eps;
  quant_seg_out(qa, a, M, r0, lin, act, keep_bf16);
}

void quant_act_resid(QAct& qa, float* x, int64_t ldx, const float* y, int64_t ldy, const float* g, float reps, int M, int K,
                     int r0, int n, const float* w, float eps, const Linear& lin, WT act, bool keep_bf16) {
  float* xr = x + (int64_t)r0 * ldx;
  const float* yr = y + (int64_t)r0 * ldy;
  if (!kern::resid_quant_ok(K)) {
    kern::resid_rms_gate(xr, ldx, yr, ldy, n, K, g, reps, st_main());
    quant_act_seg(qa, x, ldx, M, K, r0, n, kern::Pro::RMSNormW, w, nullptr, eps, lin, act, keep_bf16);
    return;
  }
  kern::QuantArgs a;
  a.x = xr; a.ldx = ldx; a.M = n; a.K = K; a.pro = kern::Pro::ResidRMSNormW; a.vec = w; a.eps = eps;
  a.ry = yr; a.ldry = ldy; a.rg = g; a.reps = reps;
  quant_seg_out(qa, a, M, r0, lin, act, keep_bf16);
}

bool pack12_ok(const Linear& L) {
  return L.wt == WT::BF16 && L.w && !L.group && !L.has_lora() && L.wld() == L.K && (L.wl == kern::Layout::Rows || L.wl == kern::Layout::Frag) &&
         kern::Pack12::ok(L.N, L.K);
}

bool pack_linear(Linear& L) {
  if (!pack12_ok(L)) return false;
  DBuf pk((size_t)kern::Pack12::size(L.N, L.K), false), bad(4);
  bad.zero();
  datapath::pack12_device(pk.get(), pk.as<uint8_t>() + kern::Pack12::bytes(L.N, L.K), L.w.get(), L.wl, L.N, L.K, bad.as<int>(), st_main());
  if (const int n = download<int>(bad.get(), 1)[0]) {
    LOGI("%d x %d weights: %d of %d tiles do not fit 12 bits, kept as bf16", L.N, L.K, n, L.N / kern::Pack12::kRows);
    return false;
  }
  L.w = std::move(pk);
  L.wl = kern::Layout::Pack12;
  return true;
}

Linear unpacked(const Linear& L, int n0, int n, kern::Layout wl) {
  Linear S;
  S.N = n; S.K = L.K; S.wt = L.wt; S.wl = wl; S.use = L.use;
  S.w = DBuf((size_t)kern::lay_bytes(S.wl, n, (int64_t)L.K * 2));
  datapath::unpack12_device(S.w.get(), S.wl, L.wp(), L.pk_head(), n0, n, L.K, st_main());
  return S;
}
static kern::GemmA rows_args(const Linear& lin, const QAct& qa, int r0, int n);
static bool blocks_qkv(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& q, const GemmExtra& ex);
// The copy the GEMM of n of qa's rows from r0 on runs on instead of `lin` (empty: `lin` itself): dense_copy; weights in 12 bits unpacked where their own kernels do not take the call (fragments of
// x from a whole tile of rows on, kern::gemm_pack_ok; no QKV epilogue); a GGUF file's blocks unpacked where theirs do not (`own`: they have this end) or from the model's threshold of rows on
static Linear plain_copy(const Linear& lin, const QAct& qa, int r0, int n, bool own) {
  if (lin.wt == WT::GG) return own && (qa.xl == kern::Layout::Frag || !device::rdna4()) && !gg_unpacks(lin, n) && kern::gemm_blocks_ok(rows_args(lin, qa, r0, n)) ? Linear() : gg_dense(lin, qa.xt);
  if (!lin.packed()) return dense_copy(lin, qa.xt);
  return own && qa.xl == kern::Layout::Frag && r0 % kern::kFragRows == 0 ? Linear() : unpacked(lin, 0, lin.N);
}

static void apply_extra(kern::GemmA& g, const GemmExtra& ex, int r0) {
  if (ex.lr > 0) { g.lx = ex.lx + (size_t)r0 * ex.lr; g.lw = ex.lw; g.lr = ex.lr; g.ldlx = ex.lr; g.ldlw = ex.ldlw; g.lrb = ex.lrb; }
}

static kern::GemmA gemm_args(const Linear& lin, const QAct& qa) {
  if (lin.wt == WT::NF4) FAIL("internal: %s linear on the dense GEMM path", kern::dt_name(lin.wt));
  if (qa.K != lin.K) FAIL("linear: activation K %d != weight K %d", qa.K, lin.K);
  if (!lin.wp()) FAIL("linear: weights not resident");
  kern::GemmA g{qa.x, qa.ld, qa.xt, qa.sx, lin.wp(), lin.wld(), lin.wt,
                lin.packed() ? lin.pk_head() : lin.quantized() ? lin.ws.as<float>() : nullptr, qa.M, lin.N, lin.K};
  g.wl = lin.wl;
  g.xl = qa.xl;
  if (lin.wt == WT::GG) { g.w = &gg_runs(lin); g.wt = qa.xt; }
  return g;
}
// the call's rows [r0, r0 + n) of the prepared activations
static void x_rows(kern::GemmA& g, const QAct& qa, int r0, int n) {
  if (qa.xl == kern::Layout::Rows) g.x = (const uint8_t*)qa.x + (size_t)r0 * qa.ld * kern::dt_bits(qa.xt) / 8;
  else g.xr0 = r0;
  if (g.sx) g.sx += r0;
  g.M = n;
}

static GemmExtra lora_rows(const Linear& lin, const bf16_t* x, int64_t ldx, int r0, int n, DBuf& scratch);
static GemmExtra tail_extra(const LoraPart& p, const bf16_t* lx) {
  GemmExtra e;
  e.lx = lx; e.lw = p.b.as<bf16_t>(); e.lr = p.r; e.ldlw = p.rb; e.lrb = p.lb;
  return e;
}
// `ex`, or where a linear in blocks has a low-rank change of its own (Linear::tail) that: the activations' rows times A, made once for all launches on them
static GemmExtra with_tail(const Linear& lin, const QAct& qa, const GemmExtra& ex) {
  if (!lin.tail) return ex;
  if (ex) FAIL("internal: a LoRA of the model's beside one of the file's on a %d x %d linear", lin.N, lin.K);
  const LoraPart& p = *lin.tail;
  if (qa.tail_of != &p) {
    if (lin.wt != WT::GG || qa.K != lin.K || kern::dt_bits(qa.xt) != 16) FAIL("internal: a low-rank change on other activations");
    if (qa.tail.size() < (size_t)qa.M * p.r * 2) qa.tail = DBuf((size_t)qa.M * p.r * 2);
    const bool h = qa.xt == WT::F16;  // (A in the activations' type)
    if (h && !p.af) {
      p.af = DBuf(p.a.size(), false);
      kern::bf16_to_f16(p.a.as<bf16_t>(), p.af.as<uint16_t>(), (int64_t)(p.a.size() / 2), st_main());
    }
    kern::GemmA g{qa.x, qa.ld, qa.xt, nullptr, h ? p.af.get() : p.a.get(), lin.K, qa.xt, nullptr, qa.M, p.r, lin.K};
    g.xl = qa.xl; g.wl = p.al;
    kern::GemmOut t;
    t.out = qa.tail.get(); t.ldo = p.r; t.mode = kern::OutMode::StoreBF16;
    rt::gemm(g, t, st_main());
    qa.tail_of = &p;
  }
  return tail_extra(p, qa.tail.as<bf16_t>());
}

void linear(const Linear& lin, const QAct& qa, const kern::GemmOut& o) {
  if (low_native(lin) && low_copied(qa)) return linear(low_dense(lin, qa.xt), qa, o);
  if (low_native(lin)) return low_linear(lin, qa, o.out, o.ldo, o.mode, false);
  if (lin.wt == WT::GG || lin.wt == WT::NF4 || lin.packed() || lin.low) {
    linear_rows(lin, qa, 0, qa.M, o, {}, true);
    return;
  }
  kern::GemmOut oo = o;
  if (lin.bias) oo.bias = lin.bias.as<float>();
  const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
  rt::gemm(gemm_args(lin, qa), oo, st_main());
}

void linear_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::GemmOut& o, const GemmExtra& ex_,
                 bool no_lora) {
  if (n <= 0) return;
  if (lin.wt == WT::GG && qa.xt == kern::bq::kType) {  // (FewRows)
    if (r0 || n != qa.M || ex_ || o.act != kern::Act::None || o.post) FAIL("internal: a decode step's rows in parts, or with an activation");
    return few_linear(lin, qa, o.out, o.ldo, o.mode, false);
  }
  DBuf ls;
  const GemmExtra ex = with_tail(lin, qa, !ex_ && !no_lora ? lora_rows(lin, qa.xbp, qa.ldb, r0, n, ls) : ex_);
  kern::GemmOut oo = o;
  if (lin.bias) oo.bias = lin.bias.as<float>();
  kern::GemmA tail{};
  tail.lr = ex.lr;
  const Linear dv = plain_copy(lin, qa, r0, n, lin.wt != WT::GG || (ex.lr % 16 == 0 && kern::gemm_blocks_out(tail, oo)));
  kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  x_rows(g, qa, r0, n);
  apply_extra(g, ex, r0);
  const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
  rt::gemm(g, oo, st_main());
}

void linear_tail(const Linear& lin, const QAct& qa, int M, const kern::GemmOut& o) {
  if (lin.lora_active()) linear_rows(lin, qa, 0, M, o);
  else linear(lin, qa, o);
}

void linear_any(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, WT act) {
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, act, false);
  linear(lin, qa, o);
}

void linear_swiglu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Layout ol) {
  if (lin.wt == WT::GG && qa.xt == kern::bq::kType && !out_f16 && ol == kern::Layout::Rows) return few_linear(lin, qa, out, ldo, kern::OutMode::StoreBF16, true);  // (FewRows)
  if (lin.tail) return linear_glu(lin, qa, out, ldo, out_f16, kern::Glu::Silu, {}, ol);
  if (low_native(lin) && low_copied(qa)) return linear_swiglu(low_dense(lin, qa.xt), qa, out, ldo, out_f16, ol);
  if (low_native(lin)) return low_linear(lin, qa, out, ldo, kern::OutMode::StoreBF16, true);
  if (ol != kern::Layout::Rows && lin.wt == WT::NF4) FAIL("linear_swiglu: %s pairs write rows", kern::dt_name(lin.wt));
  if (lin.wt == WT::NF4) {
    const Linear dv = nf4_dense(lin, qa.xt);
    rt::gemm_swiglu(gemm_args(dv, qa), out, ldo, out_f16, st_main());
    return;
  }
  const Linear dv = plain_copy(lin, qa, 0, qa.M, lin.wt != WT::GG || kern::gemm_blocks_glu(lin.N, kern::Glu::Silu, ol, nullptr, 0));
  const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
  rt::gemm_glu(gemm_args(dv.w ? dv : lin, qa), out, ldo, out_f16, kern::Glu::Silu, st_main(), nullptr, ol);
}

void linear_glu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Glu kind, const GemmExtra& ex_,
                kern::Layout ol) {
  const GemmExtra ex = with_tail(lin, qa, ex_);
  if (!ex && lin.lora_active()) FAIL("linear_glu: the runtime LoRA branch must come in as a GemmExtra");
  if (kind == kern::Glu::GeluErf) {
    if (lin.wt != WT::NF4 && !lin.low) {
      const Linear dv = lin.wt == WT::GG ? gg_dense(lin, qa.xt) : Linear();
      const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
      kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
      apply_extra(g, ex, 0);
      if (sched::glu_erf_ok(g)) return rt::gemm_glu(g, out, ldo, out_f16, kind, st_main(), lin.bias ? lin.bias.as<float>() : nullptr, ol);
    }
    if (ol != kern::Layout::Rows) FAIL("linear_glu: the GELU gate behind this GEMM writes rows");
    DBuf u((size_t)qa.M * lin.N * 4);  // the linear's sums, then the gate
    kern::GemmOut go;
    go.out = u.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreF32;
    linear_rows(lin, qa, 0, qa.M, go, ex, !ex);
    kern::glu_gelu_erf(u.as<float>(), lin.N, qa.M, lin.N / 2, out, ldo, out_f16, st_main(), false);
    return;
  }
  if (kind == kern::Glu::Gelu) {
    if (ex || out_f16 || lin.bias) FAIL("linear_glu: the GELU gate writes bf16, without bias or LoRA");
    if (lin.wt != WT::NF4 && !lin.low) {
      const Linear dv = lin.wt == WT::GG ? gg_dense(lin, qa.xt) : Linear();
      const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
      const kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
      if (sched::glu_gelu_ok(g)) return rt::gemm_glu(g, out, ldo, false, kind, st_main(), nullptr, ol);
    }
    if (ol != kern::Layout::Rows) FAIL("linear_glu: the GELU gate behind this GEMM writes rows");
    if (blocks_gelu(lin, qa, out, ldo)) return;
    DBuf u((size_t)qa.M * lin.N * 4);  // the linear's sums, then the gate
    kern::GemmOut go;
    go.out = u.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreF32;
    linear(lin, qa, go);
    kern::glu_gelu(u.as<float>(), lin.N, qa.M, lin.N / 2, (bf16_t*)out, ldo, st_main());
    return;
  }
  if (kind == kern::Glu::SiluBf16) {
    if (ex || out_f16 || lin.bias || ol != kern::Layout::Rows) FAIL("linear_glu: SiluBf16 writes bf16 rows, without bias or LoRA");
    if (lin.wt != WT::NF4 && !lin.low) {
      const Linear dv = lin.wt == WT::GG ? gg_dense(lin, qa.xt) : Linear();
      const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
      const kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
      if (sched::glu_bf16_ok(g)) return rt::gemm_glu(g, out, ldo, false, kind, st_main());
    }
    DBuf u((size_t)qa.M * lin.N * 2);  // the linear's rows, then the activation
    kern::GemmOut go;
    go.out = u.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreBF16;
    linear(lin, qa, go);
    kern::vidu::swiglu(u.as<bf16_t>(), lin.N, qa.M, lin.N / 2, (bf16_t*)out, ldo, st_main(), true);
    return;
  }
  const Linear dv = plain_copy(lin, qa, 0, qa.M, lin.wt != WT::GG || kern::gemm_blocks_glu(lin.N, kind, ol, lin.bias.as<float>(), ex.lr));
  kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  apply_extra(g, ex, 0);
  const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
  rt::gemm_glu(g, out, ldo, out_f16, kind, st_main(), lin.bias ? lin.bias.as<float>() : nullptr, ol);
}

void linear_glu_rows(const Linear& lin, const QAct& qa, int r0, int n, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                     const GemmExtra& ex_, kern::Layout ol) {
  if (n <= 0) return;
  const GemmExtra ex = with_tail(lin, qa, ex_);
  if (lin.bias) FAIL("linear_glu_rows: gate / up pairs with a bias run whole (linear_glu)");
  const Linear dv = plain_copy(lin, qa, r0, n, lin.wt != WT::GG || kern::gemm_blocks_glu(lin.N, kind, ol, nullptr, ex.lr));
  kern::GemmA g = rows_args(dv.w ? dv : lin, qa, r0, n);
  apply_extra(g, ex, r0);
  const bool fr = ol != kern::Layout::Rows;
  const sched::AsmGemmScope enc_asm_(sched::asm_scope_for(lin.use, lin.wt, lin.wl));
  rt::gemm_glu(g, (uint8_t*)out + (fr ? 0 : (size_t)r0 * ldo * 2), ldo, out_f16, kind, st_main(), nullptr, ol, fr ? r0 : 0);
}

bool qkv_asm_takes(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex) {
  if (lin.wt == WT::NF4 || lin.low) return false;
  kern::GemmA g = gemm_args(lin, qa);
  if (lin.wt == WT::GG) g.wl = gg_dense_layout(lin, qa.xt == WT::F16 ? WT::F16 : WT::BF16);  // (what gg_dense makes of it; nothing is read here)
  apply_extra(g, !ex && lin.tail ? tail_extra(*lin.tail, lin.tail->b.as<bf16_t>()) : ex, 0);  // (its ranks count, not where they are)
  return sched::qkv_asm(g, e);
}

bool qkv_gemm_fuses(const Linear&, const QAct&, int, const GemmExtra&) { return true; }

std::vector<float> linear_vec(const Linear& lin, const std::vector<float>& x, bool silu) {
  if ((int64_t)x.size() != lin.K) FAIL("linear_vec: %zu values for %d inputs", x.size(), (int)lin.K);
  std::vector<uint16_t> h(x.size());
  for (size_t i = 0; i < x.size(); i++) h[i] = f2bf(silu ? x[i] / (1.f + expf(-x[i])) : x[i]);
  DBuf d = upload(h), o((size_t)lin.N * 4);
  kern::GemmOut go;
  go.out = o.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreF32;
  const bool lo = lin.lora_active() && lora_run();
  QAct qa;
  quant_act(qa, d.get(), lin.K, 1, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lo);
  if (lo) linear_rows(lin, qa, 0, 1, go);
  else linear(lin, qa, go);
  return download<float>(o.get(), lin.N);
}

static void epi_rows(kern::QKVEpi& q, int r0) {  // the outputs' row r0
  if (q.cs) q.cs += (size_t)r0 * q.hd;
  if (q.q) q.q += (size_t)r0 * q.ldq;
  if (q.k) q.k += (size_t)r0 * q.ldk;
  if (q.q8) q.q8 += (size_t)r0 * q.ldq;
  if (q.sq) q.sq += (size_t)r0 * q.H;
  if (q.k8) q.k8 += (size_t)r0 * q.ldk;
  if (q.sk) q.sk += (size_t)r0 * (q.Hk ? q.Hk : q.H);
  if (q.ss) q.ss += (size_t)r0 * (q.H + (q.q_only ? 0 : q.Hk ? q.Hk : q.H));
  if (q.vt) q.vt += r0;
  if (q.rest) q.rest += (size_t)r0 * q.ld_rest;
  if (q.tiles && q.hd == 128) q.ring_r0 += r0;
}

// The compiled fused projection works on pairs of heads. An odd number of either kind (Boogu: 7 key heads), k and v^T in their plain form: q and k by launches of
// their own, an odd one with the head behind it in a buffer whose first columns are kept, v as rows and turned: the same bits
static bool qkv_odd(const kern::QKVEpi& e) { return !device::nvidia() && e.hd == 128 && !e.q_only && !e.tiles && !e.ss && !e.rest && (e.H % 2 || e.Hk % 2); }
static kern::GemmA columns_of(const kern::GemmA& g, int from, int n) {  // output columns [from, from + n), from a multiple of 64
  kern::GemmA s = g;
  s.N = n;
  s.w = (const uint8_t*)g.w + (size_t)from * g.ldw * kern::dt_bits(g.wt) / 8;
  if (g.sw) s.sw += from;
  if (g.wsc) s.wsc += g.wt == kern::DT::FP8B ? (size_t)from / 32 * g.ldsc : (size_t)from * (g.wt == kern::DT::NVF4 ? 2 : 1);
  if (g.lw) s.lw += (size_t)from * (g.ldlw ? g.ldlw : g.lr);
  s.lrb = kern::LrBlocks{};
  for (int b = 0; b < g.lrb.n; b++) {
    if (g.lrb.n1[b] <= from || (s.lrb.n && s.lrb.n1[s.lrb.n - 1] == n)) continue;
    s.lrb.n1[s.lrb.n] = std::min(g.lrb.n1[b] - from, n); s.lrb.c0[s.lrb.n] = g.lrb.c0[b]; s.lrb.r[s.lrb.n] = g.lrb.r[b];
    s.lrb.n++;
  }
  return s;
}
static void qkv_odd_heads(const kern::GemmA& g, const float* bias, const kern::QKVEpi& e) {
  const int H = e.H, Hk = e.Hk ? e.Hk : e.H, D = e.hd, M = g.M;
  auto normed = [&](int from, int heads, const float* w, const float* w1, bf16_t* y, int64_t ldy, int8_t* y8, float* sy) {
    const int n = heads + heads % 2;
    const bool whole = n == heads;
    DBuf t, ts;
    if (!whole) {
      t = DBuf((size_t)M * n * D * (y8 ? 1 : 2));
      if (y8) ts = DBuf((size_t)M * n * 4);
    }
    kern::QKVEpi q = e;
    q.q_only = true; q.H = n; q.Hk = 0; q.qw = w; q.qw1 = w1;
    q.q = y8 ? nullptr : whole ? y : t.as<bf16_t>();
    q.q8 = !y8 ? nullptr : whole ? y8 : t.as<int8_t>();
    q.sq = !y8 ? nullptr : whole ? sy : ts.as<float>();
    q.ldq = whole ? ldy : n * D;
    q.k = q.vt = nullptr; q.k8 = nullptr; q.sk = nullptr;
    rt::gemm_qkv(columns_of(g, from * D, n * D), bias ? bias + from * D : nullptr, q, st_main());
    if (whole) return;
    const size_t eb = y8 ? 1 : 2;
    HIP_CHECK(hipMemcpy2DAsync(y8 ? (void*)y8 : (void*)y, ldy * eb, t.get(), n * D * eb, heads * D * eb, M, hipMemcpyDeviceToDevice, st_main()));
    if (y8) HIP_CHECK(hipMemcpy2DAsync(sy, heads * 4, ts.get(), n * 4, heads * 4, M, hipMemcpyDeviceToDevice, st_main()));
  };
  normed(0, H, e.qw, e.qw1, e.q, e.ldq, e.q8, e.sq);
  normed(H, Hk, e.kw, e.kw1, e.k, e.ldk, e.k8, e.sk);
  if (e.vt_hs != D * e.vt_ds) FAIL("internal: values of an odd number of heads %lld apart", (long long)e.vt_hs);
  DBuf v((size_t)M * Hk * D * 2);
  kern::GemmOut o;
  o.out = v.get(); o.ldo = Hk * D; o.mode = kern::OutMode::StoreBF16;
  if (bias) o.bias = bias + (H + Hk) * D;
  rt::gemm(columns_of(g, (H + Hk) * D, Hk * D), o, st_main());
  kern::transpose_bf16(v.as<bf16_t>(), M, Hk * D, Hk * D, e.vt, e.vt_ds, st_main());
}

void linear_qkv_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& e, const GemmExtra& ex_) {
  // (rows that only fill the matrix up behind the last sequence with tiles: their keys would be written past the tiles)
  if (e.tiles && e.ring_n) n = (int)std::min<int64_t>(n, (int64_t)e.ring_n * e.ring_S - e.ring_r0 - r0);
  if (n <= 0) return;
  const GemmExtra ex = with_tail(lin, qa, ex_);
  kern::QKVEpi q = e;
  epi_rows(q, r0);
  if (blocks_qkv(lin, qa, r0, n, q, ex)) return;
  const Linear dv = plain_copy(lin, qa, r0, n, false);
  kern::GemmA g = rows_args(dv.w ? dv : lin, qa, r0, n);
  apply_extra(g, ex, r0);
  const float* bias = lin.bias ? lin.bias.as<float>() : nullptr;
  if (qkv_odd(q) && !sched::qkv_asm(g, q)) return qkv_odd_heads(g, bias, q);
  rt::gemm_qkv(g, bias, q, st_main());
}

static kern::GemmA rows_args(const Linear& lin, const QAct& qa, int r0, int n) {
  kern::GemmA g = gemm_args(lin, qa);
  x_rows(g, qa, r0, n);
  return g;
}

void linear_ltx(const Linear& lin, const QAct& qa, int M, const kern::LtxEpi& e, DBuf& tmp, const GemmExtra& ex) {
  if (lin.N != kern::ltx_cols(e)) FAIL("LTX: a projection of %d columns where %d were to come", lin.N, kern::ltx_cols(e));
  if (lin.wt != WT::NF4 && !ex && !lin.tail) {
    const Linear dv = plain_copy(lin, qa, 0, M, false);
    if (rt::gemm_ltx(rows_args(dv.w ? dv : lin, qa, 0, M), lin.bias ? lin.bias.as<float>() : nullptr, e, st_main())) return;
  }
  if (tmp.size() < (size_t)M * lin.N * 2) tmp = DBuf((size_t)M * lin.N * 2);
  kern::GemmOut go;
  go.out = tmp.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreBF16;
  linear_rows(lin, qa, 0, M, go, ex);
  kern::ltx_epi(tmp.as<bf16_t>(), lin.N, M, e, st_main());
}

// one launch for the sets a and b (a's rows, then b's): its arguments, or false
static bool two_sets(const RowSet& a, const RowSet& b, kern::GemmA& g) {
  const Linear &p = *a.lin, &q = *b.lin;
  if (a.qa != b.qa || b.r0 != a.r0 + a.n || a.n <= 0 || b.n <= 0 || a.qa->xl != kern::Layout::Frag) return false;
  const bool gates = &p == &q;  // (one linear, a gate a set)
  if (a.ex != b.ex || a.no_lora != b.no_lora) return false;
  for (const RowSet* s : {&a, &b}) {
    const Linear& l = *s->lin;
    if (l.wt == WT::NF4 || l.low || (l.wl != kern::Layout::Frag && !(gates && (l.packed() || l.wt == WT::GG))) || (!gates && (l.bias || s->ex))) return false;
    if (l.lora_active() && !s->no_lora && !(s->ex && *s->ex)) return false;
  }
  if (!gates && a.n % kern::kFragRows) return false;
  if (p.wt != q.wt || p.N != q.N || p.K != q.K || p.wld() != q.wld()) return false;
  g = rows_args(p, *a.qa, a.r0, a.n + b.n);
  g.r1 = a.n;
  g.w1 = gates ? g.w : q.wp();
  g.sw1 = q.quantized() ? q.ws.as<float>() : nullptr;
  if (!gates && (p.tail || q.tail)) return false;
  if (a.ex) apply_extra(g, *a.ex, a.r0);
  else if (p.tail) apply_extra(g, with_tail(p, *a.qa, {}), a.r0);
  if (p.wt == WT::GG && gg_unpacks(p, g.M)) return false;
  return sched::gemm_act_frags() && (p.wt == WT::GG ? kern::gemm_blocks_ok(g) : p.packed() ? kern::gemm_pack_ok(g) : kern::gemm_asm_ok(g));
}
// f(g, a, b) for two neighbours that run as one launch, f1(a) for a set that runs alone
template <class F, class F1>
static void each_sets(std::vector<RowSet>& s, F&& f, F1&& f1) {
  std::sort(s.begin(), s.end(), [](const RowSet& a, const RowSet& b) { return a.r0 < b.r0; });
  for (size_t i = 0; i < s.size(); i++) {
    kern::GemmA g{};
    if (i + 1 < s.size() && two_sets(s[i], s[i + 1], g) && f(g, s[i], s[i + 1])) i++;
    else f1(s[i]);
  }
}

void linear_sets(std::vector<RowSet> sets, const kern::GemmOut& o) {
  const size_t eb = o.mode == kern::OutMode::StoreBF16 || o.mode == kern::OutMode::AddBF16 ? 2 : 4;
  if (o.ol != kern::Layout::Rows || o.post) FAIL("linear_sets: rows out, no post");
  auto at = [&](const RowSet& a) {
    kern::GemmOut go = o;
    go.out = (uint8_t*)o.out + (size_t)a.r0 * o.ldo * eb;
    if (a.gate) go.gate = a.gate;
    return go;
  };
  each_sets(sets, [&](const kern::GemmA& g, const RowSet& a, const RowSet& b) {
    kern::GemmOut go = at(a);
    go.gate1 = b.gate ? b.gate : o.gate;
    if (g.r1 % kern::kFragRows && o.mode != kern::OutMode::ResidGateF32) return false;
    if (a.lin->bias) go.bias = a.lin->bias.as<float>();
    rt::gemm(g, go, st_main());
    return true;
  }, [&](const RowSet& a) { linear_rows(*a.lin, *a.qa, a.r0, a.n, at(a), a.ex ? *a.ex : GemmExtra{}, a.no_lora); });
}

void linear_glu_sets(std::vector<RowSet> sets, void* out, int64_t ldo, bool out_f16, kern::Glu kind, kern::Layout ol) {
  const bool fr = ol != kern::Layout::Rows;
  each_sets(sets, [&](const kern::GemmA& g, const RowSet& a, const RowSet&) {
    rt::gemm_glu(g, (uint8_t*)out + (fr ? 0 : (size_t)a.r0 * ldo * 2), ldo, out_f16, kind, st_main(), nullptr, ol, fr ? a.r0 : 0);
    return true;
  }, [&](const RowSet& a) { linear_glu_rows(*a.lin, *a.qa, a.r0, a.n, out, ldo, out_f16, kind, {}, ol); });
}

void linear_qkv_sets(std::vector<RowSet> sets, const kern::QKVEpi& e) {
  auto at = [&](const RowSet& a) {
    kern::QKVEpi q = e;
    if (a.qw) q.qw = a.qw;
    if (a.kw) q.kw = a.kw;
    return q;
  };
  each_sets(sets, [&](const kern::GemmA& g, const RowSet& a, const RowSet& b) {
    kern::QKVEpi q = at(a);
    q.qw1 = b.qw ? b.qw : e.qw;
    q.kw1 = b.kw ? b.kw : e.kw;
    epi_rows(q, a.r0);
    if (!sched::qkv_asm(g, q)) return false;
    rt::gemm_qkv(g, nullptr, q, st_main());
    return true;
  }, [&](const RowSet& a) { linear_qkv_rows(*a.lin, *a.qa, a.r0, a.n, at(a), {}); });
}

bool linear_qkv_asm(const Linear& lin, const QAct& qa, const kern::QKVEpi& e) {
  if (lin.lora_active() || lin.tail) return false;
  const Linear dv = dense_copy(lin, qa.xt);
  const kern::GemmA g = gemm_args(dv.w ? dv : lin, qa);
  if (!sched::qkv_asm(g, e)) return false;
  rt::gemm_qkv(g, lin.bias ? lin.bias.as<float>() : nullptr, e, st_main());
  return true;
}
// Few rows of a projection in blocks: the product where they lie, its sums to memory, then the epilogue's kernel (kern::gemm_qkv_sums), instead of unpacking the matrix for the launch that
// does both; the same bits. q: with its outputs at the first of the rows. From half the model's threshold or a quarter of the matrix's width on the unpacked way is faster (the sums, 4 bytes
// each, are written and read again; the matrix, 2 each, written)
static bool blocks_qkv(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& q, const GemmExtra& ex) {
  if (lin.wt != WT::GG || !lin.wp() || qa.xl != kern::Layout::Frag || gg_unpacks(lin, 2 * n) || (4 * n > lin.K && !blocks_forced()) || ex.lr % 16) return false;
  kern::GemmA g = rows_args(lin, qa, r0, n), d = g;
  apply_extra(d, ex, r0);
  d.wl = kern::Layout::Frag;
  if (!kern::gemm_blocks_ok(g) || !sched::qkv_asm(d, q) || !kern::gemm_qkv_sums_ok(d, q)) return false;
  DBuf s((size_t)n * lin.N * 4);
  kern::GemmOut o;
  o.out = s.get(); o.ldo = lin.N; o.mode = kern::OutMode::StoreF32;
  rt::gemm(g, o, st_main());
  const sched::QkvPlan p = sched::qkv_asm_plan(d, q);
  kern::gemm_qkv_sums(s.as<float>(), lin.N, d, lin.bias.as<float>(), q, p.heads, p.rows, p.wgps, st_main());
  return true;
}

void linear_qkv(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex_) {
  const GemmExtra ex = with_tail(lin, qa, ex_);
  if (blocks_qkv(lin, qa, 0, qa.M, e, ex)) return;
  if (!ex && lin.lora_active()) FAIL("linear_qkv: the runtime LoRA branch must come in as a GemmExtra");
  const Linear dv = plain_copy(lin, qa, 0, qa.M, false);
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

// zero the last tile of every kv head when the segment's keys do not fill it (keys past it: K, V^T and scales 0)
static void ring_zero_tail(uint8_t* t, int n, int kv_heads, bool q8) {
  if (n % kern::ring128_bk(q8) == 0) return;
  const size_t hs = (size_t)kern::ring128_hs(n, q8), tb = (size_t)kern::ring128_tbt(q8);
  HIP_CHECK(hipMemset2DAsync(t + hs - tb, hs, 0, tb, (size_t)kv_heads, st_main()));
}

void KVTiles::alloc(int keys, int kv_heads, bool int8) {
  n = keys; heads = kv_heads; q8 = int8;
  t = DBuf((size_t)kv_heads * kern::ring128_hs(n, q8), false);
  ring_zero_tail(t.as<uint8_t>(), n, heads, q8);
}

void KVTiles::fill(const kern::AttnArgs& a, bool seg_b) {
  const int keys = seg_b ? a.lenB : a.lenA;
  if (!t || n != keys || heads != a.heads / a.heads_per_kv || q8 != a.qk8) alloc(keys, a.heads / a.heads_per_kv, a.qk8);
  kern::attention_ring_tile_seg(a, seg_b, t.get(), kern::ring128_hs(n, q8), st_main());
}

void RingTiles::plan(const kern::AttnArgs& a, const std::vector<RowRun>& calls, bool ok, bool b, KVTiles* into, const std::function<bool(int)>& fuses) {
  ring = -1;
  cur_b = b;
  at.clear();
  if (!ok || calls.empty()) return;
  const int n = calls[0].n, stride = calls.size() > 1 ? calls[1].r0 - calls[0].r0 : (n + 15) / 16 * 16;
  if (n <= 0 || calls[0].r0 % 8 || (cur_b ? a.lenB : a.lenA) != n || (into && calls.size() != 1)) return;
  bool even = stride >= n && stride % 8 == 0;
  for (size_t i = 0; i < calls.size(); i++) even = even && calls[i].n == n && calls[i].r0 == calls[0].r0 + (int)i * stride;
  if (!even) {
    if (!fuses) return;
    for (auto& c : calls)
      if (c.n <= 0 || c.r0 % kern::kFragRows || !fuses(c.n)) return;
  }
  ring = rt::attention_ring_produced(a);
  if (ring < 0) return;
  q8 = a.qk8;
  const int hk = a.heads / a.heads_per_kv;
  item = hk * kern::ring128_hs(n, q8);
  if (into) {
    into->alloc(n, hk, q8);
    tiles = into->t.as<uint8_t>();
    return;
  }
  if (!even) {
    int64_t bytes = 0;
    for (auto& c : calls) at.push_back(bytes), bytes += hk * kern::ring128_hs(c.n, q8);
    buf = DBuf((size_t)bytes);
    tiles = buf.as<uint8_t>();
    for (size_t i = 0; i < calls.size(); i++) ring_zero_tail(of(i), calls[i].n, hk, q8);
    return;
  }
  buf = DBuf((size_t)item * calls.size());
  tiles = buf.as<uint8_t>();
  ring_zero_tail(tiles, n, hk * (int)calls.size(), q8);
}

void RingTiles::route(kern::QKVEpi& qe, const std::vector<RowRun>& calls) const {
  if (ring < 0) return;
  const int n = calls[0].n;
  qe.k = nullptr; qe.k8 = nullptr; qe.sk = nullptr; qe.vt = nullptr;
  qe.tiles = tiles; qe.nt = (n + kern::ring128_bk(q8) - 1) / kern::ring128_bk(q8);
  qe.ring_T = n; qe.ring_S = calls.size() > 1 ? calls[1].r0 - calls[0].r0 : (n + 15) / 16 * 16;
  qe.ring_r0 = -calls[0].r0;  // (linear_qkv_rows adds a run's first row)
  qe.ring_item = item;
  qe.ring_n = (int)calls.size();
}

void RingTiles::produce(const kern::QKVEpi& e, const std::vector<RowRun>& calls, const std::vector<RowRun>& runs, const std::function<void(const RowRun&, const kern::QKVEpi&)>& launch) const {
  if (ring < 0 || at.empty()) {
    kern::QKVEpi q = e;
    route(q, calls);
    for (const RowRun& r : runs) launch(r, q);
    return;
  }
  for (size_t i = 0; i < calls.size(); i++) {
    RingTiles own;
    own.ring = ring; own.q8 = q8; own.item = i + 1 < calls.size() ? at[i + 1] - at[i] : (int64_t)buf.size() - at[i]; own.tiles = of(i);
    kern::QKVEpi q = e;
    own.route(q, {calls[i]});
    for (const RowRun& r : runs) {
      const int r0 = std::max(r.r0, calls[i].r0), r1 = std::min(r.r0 + r.n, calls[i].r0 + calls[i].n);
      if (r1 > r0) launch({r0, r1 - r0, r.lora}, q);
    }
  }
}

void RingTiles::attend(const kern::AttnArgs& a, size_t i, const KVTiles* other) const {
  const int n = cur_b ? a.lenB : a.lenA, no = cur_b ? a.lenA : a.lenB;
  const bool two = other && *other && no > 0;
  if (ring < 0 && !two) {
    rt::attention(a, st_main());
    return;
  }
  if (no > 0 && (!two || other->n != no || other->q8 != a.qk8)) FAIL("attention: the other key segment has no tiles");
  const int var = ring >= 0 ? ring : rt::attention_ring_produced(a);
  if (var < 0) FAIL("attention: a tiled key segment without a ring plan");
  kern::RingKV cur{of(i), kern::ring128_hs(n, a.qk8)};
  DBuf tmp;
  if (ring < 0) {
    tmp = DBuf((size_t)(a.heads / a.heads_per_kv) * cur.hs);
    kern::attention_ring_tile_seg(a, cur_b, tmp.get(), cur.hs, st_main());
    cur.t = tmp.as<uint8_t>();
  }
  const kern::RingKV oth = two ? other->kv() : kern::RingKV{};
  kern::attention_ring2(a, cur_b ? oth : cur, cur_b ? cur : oth, var, st_main());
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

std::vector<std::pair<int, int>> pass_chunks(const std::vector<int>& rows, int cap) {
  std::vector<std::pair<int, int>> out;
  const int n = (int)rows.size();
  for (int k = 0; k < n;) {
    int e = k + 1, m = rows[k];
    while (e < n && m + rows[e] <= cap) m += rows[e++];
    out.push_back({k, e});
    k = e;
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
  if (run && run->force) return true;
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

LoraPart make_lora_part(const std::vector<float>& A, const std::vector<float>& B, int R, int N, int K, const std::vector<int>& slot,
                        bool one_block, const std::vector<std::pair<int, int>>* span, std::vector<int>* pos, bool a_rows) {
  constexpr int TB = 256;  // a block starts where any GEMM tile starts
  struct Block { int b0, b1; std::vector<int> cols; };
  std::vector<Block> bl;  // disjoint runs of 256-column blocks, ascending; their rank columns in the given order
  std::vector<int> lo(R, -1), hi(R, -1);  // first / last row of each rank column that is not zero
  std::mutex mu;
  parallel_ranges(N, 256, [&](int64_t n0, int64_t n1) {  // (a LoRA of rank 576: 3 billion values)
    std::vector<int> l(R, -1), h(R, -1);
    for (int n = (int)n0; n < (int)n1; n++)
      for (int c = 0; c < R; c++)
        if (f2bf(B[(size_t)n * R + c]) & 0x7fff) { if (l[c] < 0) l[c] = n; h[c] = n; }
    std::lock_guard<std::mutex> g(mu);
    for (int c = 0; c < R; c++)
      if (l[c] >= 0) lo[c] = lo[c] < 0 ? l[c] : std::min(lo[c], l[c]), hi[c] = std::max(hi[c], h[c]);
  });
  if (span)
    for (int c = 0; c < R; c++)
      if ((*span)[c].first >= 0) lo[c] = (*span)[c].first, hi[c] = (*span)[c].second;
  for (int c = 0; c < R; c++) {
    if (lo[c] < 0) continue;
    Block x{lo[c] / TB, hi[c] / TB + 1, {c}};
    for (size_t i = 0; i < bl.size();) {
      if (bl[i].b0 < x.b1 && x.b0 < bl[i].b1) {
        x.b0 = std::min(x.b0, bl[i].b0); x.b1 = std::max(x.b1, bl[i].b1);
        x.cols.insert(x.cols.end(), bl[i].cols.begin(), bl[i].cols.end());
        bl.erase(bl.begin() + i);
        i = 0;
      } else i++;
    }
    std::sort(x.cols.begin(), x.cols.end());
    bl.insert(std::upper_bound(bl.begin(), bl.end(), x, [](const Block& p, const Block& q) { return p.b0 < q.b0; }), std::move(x));
  }
  LoraPart p;
  std::vector<int> col;  // rank column of B / A behind each column of lx (-1: padding)
  auto add = [&](int n1, const std::vector<int>& cols) {
    const int r = ((int)cols.size() + 15) / 16 * 16, b = p.lb.n++;
    if (b < kern::LrBlocks::kMax) { p.lb.n1[b] = n1; p.lb.c0[b] = r ? (int)col.size() : 0; p.lb.r[b] = r; }
    col.insert(col.end(), cols.begin(), cols.end());
    col.resize(col.size() + r - cols.size(), -1);
    p.rb = std::max(p.rb, r);
  };
  int at = 0;
  for (auto& x : bl) {
    if (x.b0 > at) add(x.b0 * TB, {});  // columns no LoRA touches
    at = x.b1;
    add(std::min(N, at * TB), x.cols);
  }
  if (at * TB < N) add(N, {});
  if (one_block || p.lb.n < 2 || p.lb.n > kern::LrBlocks::kMax) {  // one block: every column of B for every row
    p = LoraPart{};
    col.clear();
    for (int c = 0; c < R; c++) col.push_back(c);
    col.resize(std::max(16, (R + 15) / 16 * 16), -1);
    p.rb = (int)col.size();
  }
  p.r = (int)col.size();
  if (pos) {
    pos->assign(R, -1);
    for (int c = 0; c < p.r; c++)
      if (col[c] >= 0) (*pos)[col[c]] = c;
  }
  std::vector<uint16_t> a((size_t)p.r * K, 0), b((size_t)N * p.rb + (a_rows ? (p.rb + 255) / 256 * 256 : 0), 0);  // (lora_tail reads B's rows 256 numbers at a time)
  parallel_ranges(p.r, 8, [&](int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; c++)
      if (col[c] >= 0)
        for (int k = 0; k < K; k++) a[(size_t)c * K + k] = f2bf(A[(size_t)col[c] * K + k]);
  });
  lr_blocks(p.lb, N, p.r, [&](int n0, int nn, int c0, int r) {
    parallel_ranges(nn, 256, [&](int64_t from, int64_t to) {
      for (int64_t n = n0 + from; n < n0 + to; n++)
        for (int c = 0; c < r; c++)
          if (col[c0 + c] >= 0) b[(size_t)n * p.rb + c] = f2bf(B[(size_t)n * R + col[c0 + c]]);
    });
  });
  put_down(p, a, K, a_rows);
  p.b = DBuf(b.size() * 2, false);
  h2d(p.b.get(), b.data(), b.size() * 2);
  if (!slot.empty()) {
    p.slot.assign(p.r, -1);
    for (int c = 0; c < p.r; c++)
      if (col[c] >= 0) p.slot[c] = slot[col[c]];
    p.dslot = upload(p.slot, false);
  }
  return p;
}

static void lora_product(const LoraPart& p, int K, const bf16_t* x, int64_t ldx, int r0, int n, DBuf& to) {
  if (to.size() < (size_t)n * p.r * 2) to = DBuf((size_t)n * p.r * 2);
  kern::GemmOut t;
  t.out = to.get(); t.ldo = p.r; t.mode = kern::OutMode::StoreBF16;
  if (p.abias) t.bias = p.abias.as<float>();
  kern::GemmA a{x, ldx, kern::DT::BF16, nullptr, p.a.get(), K, kern::DT::BF16, nullptr, n, p.r, K};
  a.wl = p.al;
  if (ldx < 0) a.ldx = -ldx, a.xl = kern::Layout::Frag, a.xr0 = r0;
  else a.x = x + (size_t)r0 * ldx;
  rt::gemm(a, t, st_main());
}
// rows [r0, r0 + n) of x times A; what comes back is told as from row 0 of the pass on (apply_extra)
static GemmExtra lora_rows(const Linear& lin, const bf16_t* x, int64_t ldx, int r0, int n, DBuf& scratch) {
  GemmExtra ex;
  if (!lin.lora_active()) return ex;
  if (!x) FAIL("the LoRA branch of a %d x %d linear needs its bf16 input rows", lin.N, lin.K);
  if (lin.loras.size() != 1 || lin.loras[0].r % 8 != 0) FAIL("lora_extra: expects one LoRA part of rank %% 8 == 0");
  const LoraPart& p = lin.loras[0];
  if (g_ahead.p == &p && g_ahead.x == x && g_ahead.ldx == ldx && g_ahead.M == n && r0 == 0) std::swap(scratch, *g_ahead.lx);
  else lora_product(p, lin.K, x, ldx, r0, n, scratch);
  g_ahead.p = nullptr;
  lora_scale_rows(p, scratch.as<bf16_t>(), n, r0);
  if (!p.lites.empty()) {
    if (r0) FAIL("LLLite: the rows of a pass from its first on");
    lite_tail(p, scratch.as<bf16_t>(), n);
  }
  ex.lx = scratch.as<bf16_t>() - (size_t)r0 * p.r; ex.lw = p.b.as<bf16_t>(); ex.lr = p.r; ex.ldlw = p.rb; ex.lrb = p.lb;
  return ex;
}
GemmExtra lora_extra(const Linear& lin, const bf16_t* x, int64_t ldx, int M, DBuf& scratch) { return lora_rows(lin, x, ldx, 0, M, scratch); }
// (a language model's long passes, whose products run elsewhere: llm/lora.cpp lora_tail. All others: the tail of the product, linear_tail)
void linear_lora(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, int64_t row0) {
  if (!lin.lora_active()) return;
  for (auto& p : lin.loras)
    if (!p.lites.empty()) FAIL("LLLite: this linear's tail runs inside its product");
  kern::GemmOut oo = o;
  oo.bias = nullptr;
  oo.act = kern::Act::None;
  if (oo.mode == kern::OutMode::StoreBF16) oo.mode = kern::OutMode::AddBF16;
  if (oo.mode == kern::OutMode::StoreF32) oo.mode = kern::OutMode::AddF32;
  for (auto& p : lin.loras) {
    DBuf tmp((size_t)M * p.r * 2);
    kern::GemmOut t;
    t.out = tmp.get(); t.ldo = p.r; t.mode = kern::OutMode::StoreBF16;
    rt::gemm_bf16(x, ldx, p.a.as<bf16_t>(), lin.K, M, p.r, lin.K, t, st_main(), p.al);
    lora_scale_rows(p, tmp.as<bf16_t>(), M, row0);
    lr_blocks(p.lb, lin.N, p.r, [&](int n0, int nn, int c0, int r) {
      kern::GemmOut ob = oo;
      ob.out = (uint8_t*)oo.out + (size_t)n0 * (oo.mode == kern::OutMode::AddBF16 ? 2 : 4);
      if (ob.gate) ob.gate += n0;
      rt::gemm_bf16(tmp.as<bf16_t>() + c0, p.r, p.b.as<bf16_t>() + (size_t)n0 * p.rb, p.rb, M, nn, r, ob, st_main());
    });
  }
}

// f(i) for i in [0, n) on T threads (load-time re-layouts)
template <class F>
static void parallel_for(int n, int T, F&& f) {
  T = std::min(T, n);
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

// host memory for a re-layout: whole cache lines (frag16 streams them), not cleared
struct HostTmp {
  uint8_t* p;
  explicit HostTmp(size_t n) : p((uint8_t*)::operator new(n, std::align_val_t(64))) {}
  ~HostTmp() { ::operator delete(p, std::align_val_t(64)); }
  HostTmp(const HostTmp&) = delete;
  HostTmp& operator=(const HostTmp&) = delete;
};

static thread_local const WinoWeights* t_wino = nullptr;
static thread_local size_t t_wino_bytes = 0;
static size_t wino_extra(int cin_p, int cout_p, bool pair, bool up = false) {
  if (device::nvidia()) return (size_t)(kern::nv::conv_weight_bytes(up ? kern::nv::ConvW::WinoUp : kern::nv::ConvW::Wino, cin_p, cout_p, 9) - kern::nv::conv_weight_bytes(kern::nv::ConvW::Direct, cin_p, cout_p, 9));
  return (size_t)kern::lay_bytes(kern::Layout::Frag, cout_p, pair ? kern::wint_pitch(cin_p) : kern::wino_pitch(cin_p)) - (size_t)cout_p * cin_p * 18;
}
WinoWeights::WinoWeights(bool on, const char* stretch, const SafeTensors& st, int frames, const std::vector<WinoConv>& convs) : was_(t_wino), was_bytes_(t_wino_bytes) {
  struct Cand { double share; std::string name; size_t bytes; int how; };
  std::vector<Cand> v;
  for (const WinoConv& c : convs) {
    const TInfo* t = on ? st.find(c.name + ".weight") : nullptr;
    const size_t d = t ? t->shape.size() : 0;
    if ((d != 4 && d != 5) || t->shape[d - 1] != 3 || t->shape[d - 2] != 3) continue;
    const int ci = pad32((int)t->shape[1]) * (d == 5 ? frames : 1), co = pad32((int)t->shape[0]);
    const bool two = c.pair && d == 5 && frames == 3 && sched::conv_pair_weights(ci, co, 3);
    if (two || sched::conv_wino_weights(ci, co, 3, c.front)) v.push_back({c.share, c.name, wino_extra(ci, co, two, c.up), two ? 2 : c.up && device::nvidia() ? 3 : 1});
  }
  std::stable_sort(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.share != b.share ? a.share > b.share : a.bytes < b.bytes; });
  const size_t cap = (size_t)sched::peak_line(stretch) << 20;
  size_t sum = 0;
  for (const Cand& c : v)
    if (!cap || sum + c.bytes <= cap) sum += c.bytes, take_[c.name] = c.how;
  if (on) LOGI("convolutions of half the products: %d of %d, %.0f MiB beyond the plain weights (%s %.0f)", (int)take_.size(), (int)v.size(), sum / 1048576., stretch, cap / 1048576.);
  t_wino = this;
  t_wino_bytes = 0;
}
WinoWeights::~WinoWeights() { t_wino = was_; t_wino_bytes = was_bytes_; }
size_t WinoWeights::bytes() const { return t_wino_bytes; }
int WinoWeights::takes(const std::string& name) {
  if (!t_wino) return 0;
  const auto i = t_wino->take_.find(name);
  return i == t_wino->take_.end() ? 0 : i->second;
}

std::vector<WinoConv> wan21_convs(const SafeTensors& st, bool encoder, bool decoder, bool video) {
  std::vector<WinoConv> v;
  for (const bool enc : {true, false}) {
    if (!(enc ? encoder : decoder)) continue;
    const std::string part = enc ? "encoder." : "decoder.", b = part + (enc ? "downsamples." : "upsamples.");
    int T = enc ? 4 : 1;  // the frames of a chunk there (wan_video_vae.cpp)
    auto both = [&](const std::string& r, double s) { for (const char* c : {".residual.2", ".residual.6"}) v.push_back({r + c, s, video && T >= 2}); };
    double s = 1.;  // of what runs next; the decoder counts from its smallest map up, and is put right behind it
    const size_t first = v.size();
    if (enc) v.push_back({part + "conv1", s, video});
    else v.push_back({part + "conv1", s}), both(part + "middle.0", s), both(part + "middle.2", s);
    for (int i = 0;; i++) {
      const std::string p = b + strf("%d", i);
      if (st.has(p + ".residual.0.gamma")) { both(p, s); continue; }
      if (!st.has(p + ".resample.1.weight")) break;
      const double t = video && st.has(p + ".time_conv.weight") ? 2. : 1.;
      s = enc ? s / (4 * t) : s * 4 * t;
      T = enc ? T / (int)t : T * (int)t;
      if (!enc) v.push_back({p + ".resample.1", s, false, false, true});
    }
    if (enc) both(part + "middle.0", s), both(part + "middle.2", s);
    v.push_back({part + "head.2", s, video && T >= 2});
    if (!enc) for (size_t k = first; k < v.size(); k++) v[k].share /= s;
  }
  return v;
}

static void wino_weights(Conv& c, const std::function<void(int, uint16_t*)>& fill, bool pair) {
  const size_t zb = (size_t)(pair ? kern::wint_pitch(c.cin_p) : kern::wino_pitch(c.cin_p)), all = (size_t)kern::lay_bytes(kern::Layout::Frag, c.cout_p, (int64_t)zb);
  const HostTmp z(all);
  parallel_for((int)(all / zb / 16), (int)std::min<size_t>(8, all >> 18), [&](int g) {
    static thread_local std::vector<uint16_t> row, out;
    row.resize((size_t)9 * c.cin_p);
    out.assign(8 * zb, 0);
    for (int o = g * 16; o < std::min(g * 16 + 16, c.cout); o++) {
      std::fill(row.begin(), row.end(), 0);
      fill(o, row.data());
      (pair ? datapath::wint_row : datapath::wino_row)(row.data(), c.cin_p, out.data() + (size_t)(o - g * 16) * (zb / 2));
    }
    datapath::frag16(z.p + kern::lay_row(kern::Layout::Frag, (int64_t)g * 16, (int64_t)zb), (size_t)kern::lay_step32(kern::Layout::Frag), (const uint8_t*)out.data(), zb);
    datapath::frag_fence();
  });
  (pair ? c.wt : c.wz) = upload_weight(z.p, all);
  t_wino_bytes += wino_extra(c.cin_p, c.cout_p, pair);
}

// the weights of a 3 x 3 or 1 x 1 convolution as NVIDIA's module reads them: a range of 32 output channels at a time. how: WinoWeights::takes
static void nv_weights(Conv& c, const std::function<void(int, uint16_t*)>& fill, int how) {
  using kern::nv::ConvW;
  const ConvW l = how == 3 ? ConvW::WinoUp : how ? ConvW::Wino : ConvW::Direct;
  const int taps = c.k * c.k;
  const size_t rb = (size_t)kern::nv::conv_range_bytes(l, c.cin_p, taps), all = (size_t)kern::nv::conv_weight_bytes(l, c.cin_p, c.cout_p, taps);
  const HostTmp h(all);
  parallel_for((int)(all / rb), (int)std::min<size_t>(8, all >> 18), [&](int g) {
    static thread_local std::vector<uint16_t> row;
    memset(h.p + (size_t)g * rb, 0, rb);
    for (int o = g * 32; o < std::min(g * 32 + 32, c.cout); o++) {
      row.assign((size_t)taps * c.cin_p, 0);
      fill(o, row.data());
      kern::nv::conv_row(l, row.data(), c.cin_p, taps, o & 31, h.p + (size_t)g * rb);
    }
  });
  (how ? c.wz : c.wf) = upload_weight(h.p, all);
  if (how) t_wino_bytes += wino_extra(c.cin_p, c.cout_p, false, how == 3);
}

void conv_weights(Conv& c, bool linear, const std::function<void(int, uint16_t*)>& fill, const std::string& name) {
  if (device::nvidia() && !linear && (c.k == 3 || c.k == 1) && c.cin_p % 32 == 0) return nv_weights(c, fill, c.stride != 1 ? 0 : WinoWeights::takes(name));
  if (const int how = linear || c.stride != 1 ? 0 : WinoWeights::takes(name)) return wino_weights(c, fill, how == 2);
  const int taps = c.k * c.k;
  const size_t rb = (size_t)taps * c.cin_p * 2;
  const bool frag = linear ? sched::weight_layout(sched::WeightUse::Encoder, kern::DT::BF16, (int64_t)rb, kern::DT::BF16) == kern::Layout::Frag
                           : sched::conv_frag(c.cin_p, c.cout_p, taps);
  const kern::Layout l = frag ? kern::Layout::Frag : kern::Layout::Rows;
  const size_t bytes = (size_t)kern::lay_bytes(l, c.cout_p, (int64_t)rb);
  const HostTmp h(bytes);
  // 16 rows at a time (cout_p is a multiple of 32): filled in this thread's cache, then written once as fragments
  parallel_for((int)(bytes / rb / 16), (int)std::min<size_t>(8, bytes >> 18), [&](int g) {
    uint8_t* d = h.p + kern::lay_row(l, (int64_t)g * 16, (int64_t)rb);
    static thread_local std::vector<uint8_t> rows;
    if (frag && rows.size() < 16 * rb) rows.resize(16 * rb);
    uint8_t* s = frag ? rows.data() : d;
    memset(s, 0, 16 * rb);
    for (int o = g * 16; o < std::min(g * 16 + 16, c.cout); o++) fill(o, (uint16_t*)(s + (size_t)(o - g * 16) * rb));
    if (!frag) return;
    datapath::frag16(d, (size_t)kern::lay_step32(l), s, rb);
    datapath::frag_fence();
  });
  (frag ? c.wf : c.w) = upload_weight(h.p, bytes);
}

AttnValues::AttnValues(const bf16_t* v, int P, int C, int64_t ldx, int Pp) {
  const bool dry = scratch_dry();
  DBuf r((size_t)C * Pp * 2);
  if (!dry) {
    if (P != Pp) r.zero();
    kern::transpose_bf16(v, P, C, ldx, r.as<bf16_t>(), Pp, st_main());
  }
  if (!sched::vae_keys_frag(Pp, true)) {
    t = std::move(r);
    return;
  }
  const int Cp = (C + 63) / 64 * 64;
  l = kern::Layout::Frag;
  t = DBuf((size_t)kern::lay_bytes(l, Cp, (int64_t)Pp * 2));
  if (!dry) kern::rows_to_frag_bf16(r.as<bf16_t>(), C, Pp, Pp, t.as<bf16_t>(), Cp, st_main());
}

Linear conv_linear(Conv&& c) {
  Linear L;
  L.N = c.cout_p; L.K = c.cin_p;
  L.wl = c.wf ? kern::Layout::Frag : kern::Layout::Rows;
  L.w = std::move(c.wf ? c.wf : c.w);
  L.bias = std::move(c.b);
  L.use = sched::WeightUse::Encoder;
  return L;
}

Conv load_conv(const SafeTensors& st, const std::string& prefix, bool causal_last, bool linear, int stride) {
  Conv c;
  c.stride = stride;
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
  // [Co][Ci][kt][taps] -> [Co_p][taps][Ci_p]; a single frame through a causal conv (zero frames in front) only
  // meets the last temporal tap
  auto relayout = [&](auto&& get) {
    conv_weights(c, linear, [&](int o, uint16_t* d) {
      for (int t2 = 0; t2 < taps; t2++, d += c.cin_p)
        for (int i = 0; i < c.cin; i++) d[i] = get((((size_t)o * c.cin + i) * kt + (kt - 1)) * taps + t2);
    }, prefix);
  };
  if (t.dt == DT::BF16) {  // bf16 stays bf16 (f2bf(bf2f(x)) == x up to NaN quieting, kept)
    const bool big = t.nbytes >= (1u << 20);
    const HostTmp w(big ? t.nbytes : 64);
    if (big) st.read(t, w.p);
    const uint16_t* p = big ? (const uint16_t*)w.p : (const uint16_t*)st.data(t);
    relayout([&](size_t j) {
      const uint16_t x = p[j];
      return (x & 0x7fff) > 0x7f80 ? (uint16_t)(x | 0x40) : x;
    });
  } else {
    const std::vector<float> w = st.to_f32(prefix + ".weight");
    relayout([&](size_t j) { return f2bf(w[j]); });
  }
  std::vector<float> b(c.cout_p, 0.f);
  if (st.has(prefix + ".bias")) {
    auto bb = st.to_f32(prefix + ".bias");
    for (int o = 0; o < c.cout; o++) b[o] = bb[o];
  }
  c.b = upload_weight(b.data(), b.size() * 4);
  return c;
}

}  // namespace korat
