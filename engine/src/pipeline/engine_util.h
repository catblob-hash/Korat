// Helpers shared by the engine's pipelines.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include "models/lora_files.h"
#include "pipeline/engine.h"
#include "runtime/sched/common.h"

namespace korat {

inline uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}
inline std::string hex(uint64_t v) { return strf("%016llx", (unsigned long long)v); }

// auto | bf16 | fp16 | int8 | fp8 | int4 (auto / native / "" = unset); legacy DiT activation names w8a16 / w8a8
inline std::optional<WT> parse_wt(const std::string& v, const char* what) {
  if (v == "auto" || v == "native" || v.empty()) return std::nullopt;
  if (v == "bf16" || v == "w8a16" || v == "w16a16") return WT::BF16;
  if (v == "fp16" || v == "f16") return WT::F16;
  if (v == "int8" || v == "w8a8" || v == "i8") return WT::I8;
  if (v == "fp8") return WT::FP8;
  if (v == "int4" || v == "i4") return WT::I4;
  if (v == "low") return kern::lb::kType;  // (one to two bits, where a DiT's weights are that: models/low_linear.h)
  FAIL("unknown %s precision %s", what, v.c_str());
}

// "rounding" of a stage's precision: "free" lets it run on kernels that round otherwise than their baseline (sched::FreeRounding). No type changes with it. "kept", or nothing: the baseline's bits
inline bool stage_free(const json& P, const char* key) {
  if (!P.is_object() || !P.contains(key) || !P[key].is_object()) return false;
  const std::string v = P[key].value("rounding", std::string("kept"));
  if (v != "kept" && v != "free") FAIL("precision.%s.rounding: %s (kept, free)", key, v.c_str());
  return v == "free";
}

// Per-stage precision of a job (StagePrec), `P` = the job's "precision" object:
//   {"te": {"w": "int8", "a": "bf16"}, "vision": {"w": .., "a": ..}, "dit": {"w": .., "a": .., "attn": "bf16" | "int8", "blocks": [a, a, ..]},
//    "vae": {.., "rounding": "kept" | "free"}}   (PE jobs: {"pe": {..}, "vision": {..}}; "rounding": of any stage, stage_free)
// with values auto | bf16 | fp16 | int8 | fp8 | int4. A stage that is missing gets `def`. Older jobs:
// "te" / "pe": "w8a16" | "w8a8" (int8 weights, bf16 / int8 activations); "dit": <activation>, "dit_weights":
// <weights> ("native" = follow the activation), "attn".
inline StagePrec parse_stage(const json& P, const char* key, const StagePrec& def) {
  if (!P.is_object() || !P.contains(key)) return def;
  const json& j = P[key];
  StagePrec s;
  auto attn = [&](const std::string& v) {
    if (v != "bf16" && v != "int8") FAIL("unknown attention precision %s", v.c_str());
    return v == "int8";
  };
  if (j.is_string()) {
    const std::string v = j.get<std::string>();
    if (!strcmp(key, "dit")) {
      s.a = parse_wt(v, key);
      s.w = parse_wt(P.value("dit_weights", std::string("native")), "dit_weights");
      s.attn8 = attn(P.value("attn", std::string("bf16")));
      return s;
    }
    if (v == "w8a16") return StagePrec{WT::I8, WT::BF16};
    if (v == "w8a8") return StagePrec{WT::I8, WT::I8};
    FAIL("unknown %s precision %s", key, v.c_str());
  }
  if (!j.is_object()) FAIL("precision.%s must be an object {w, a}", key);
  s.w = parse_wt(j.value("w", std::string("auto")), key);
  s.a = parse_wt(j.value("a", std::string("auto")), key);
  s.attn8 = attn(j.value("attn", std::string("bf16")));
  s.free = stage_free(P, key);
  if (j.contains("blocks") && !j["blocks"].is_null()) {  // the activation types block by block
    if (!j["blocks"].is_array()) FAIL("precision.%s.blocks must be a list of types", key);
    for (auto& v : j["blocks"]) {
      const std::optional<WT> t = v.is_string() ? parse_wt(v.get<std::string>(), key) : std::nullopt;
      if (!t || kern::dt_bits(*t) < 4) FAIL("precision.%s.blocks: %s is no activation type (bf16, fp16, int8, fp8, int4)", key, v.dump().c_str());
      s.by.push_back(*t);
    }
    while (s.by.size() > 1 && s.by[s.by.size() - 2] == s.by.back()) s.by.pop_back();  // (the last holds for the rest)
    if (s.by.size() == 1 && s.a == s.by[0]) s.by.clear();
  }
  return s;
}
inline bool rounds_free(const json& job, const char* key) { return stage_free(job.value("precision", json::object()), key); }
// What the job of this thread lets its VAE do: a VAE that is called while another stage has the thread (a picture encoded between two uses of the DiT) runs under VaePhase
inline thread_local bool t_vae_free = false;
struct VaeRounds {
  explicit VaeRounds(const json& job) : was_(t_vae_free), free_((t_vae_free = rounds_free(job, "vae"))) {}
  ~VaeRounds() { t_vae_free = was_; }
  VaeRounds(const VaeRounds&) = delete;
  VaeRounds& operator=(const VaeRounds&) = delete;
 private:
  bool was_;
  sched::FreeRounding free_;
};
struct VaePhase : sched::FreeRounding {
  VaePhase() : sched::FreeRounding(t_vae_free) {}
};
// a VAE in the keys of what it encoded: its bits are others then
inline std::string vae_key(const std::string& path) { return path + (sched::free_rounding() ? "|free" : ""); }
// key of a stage's precision for conditioning caches
inline std::string stage_key(const StagePrec& p) {
  return strf("w=%s,a=%s%s", p.w ? kern::dt_name(*p.w) : "auto", p.a ? kern::dt_name(*p.a) : "auto", p.free ? ",free" : "");
}
// defaults of stages a job leaves out (what the engine ran before per-stage precision existed)
inline const StagePrec kTeDefault{WT::I8, WT::BF16};   // int8 weights (16-bit checkpoints quantised at load), W8A16
inline const StagePrec kAutoDefault{};                  // the checkpoint's own format and WxAx
inline const StagePrec kH3VaeDefault{WT::F16, WT::F16};  // MiniMax H3 ViT VAEs
// The image VAEs' decoders, for the memory a decode takes (Engine::decode_room): while the VAE is not loaded yet, from its
// bytes per output pixel run whole and at the least (in the smallest bands), and the cap between them (sched/peak.h)
struct DecodeMem {
  size_t whole, least;
};
inline constexpr DecodeMem kQwenDecode{2048, 260}, kFlux2Decode{1610, 900}, kWan21Decode{770, 200};
inline constexpr size_t kH3VideoVaeWork = 1600ull << 20;  // H3 video VAE: 12 tiles at a time (1394 MiB), with slack

// The LoRAs of a job, "models": {"loras": [{"path", "strength", "blocks": [[first, last, weight], ..]}]}, as the models take them. dynamic: loaded once, each request with
// its own strengths; files whose kinds cannot (LoKr, DoRA, whole differences ..) and strengths a block are fixed when loaded
struct JobLoras {
  std::vector<LoraSpec> specs;
  std::vector<float> strengths;  // dynamic: the request's
  std::string key;               // of caches of what the model makes with them
  const std::vector<float>* per_request() const { return strengths.empty() ? nullptr : &strengths; }
};
inline JobLoras job_loras(const json& M, bool dynamic) {
  JobLoras j;
  if (dynamic) j.key = "|dyn";
  if (!M.contains("loras")) return j;
  for (auto& l : M["loras"]) {
    LoraSpec s;
    s.path = l.at("path").get<std::string>();
    s.strength = l.value("strength", 1.f);
    if (l.contains("blocks") && l["blocks"].is_array())
      for (auto& b : l["blocks"]) s.blocks.push_back({b.at(0).get<int>(), b.at(1).get<int>(), b.at(2).get<float>()});
    float mine = 1.f;
    if (dynamic && s.blocks.empty() && !LoraSet::fixed(s.path)) std::swap(mine, s.strength);
    j.key += lora_key(s);
    j.specs.push_back(std::move(s));
    if (dynamic) j.strengths.push_back(mine);
  }
  return j;
}

// img2img / inpainting of a generate job: "init": {path, w, h} (raw RGBA at the output size), "denoise": f in (0, 1],
// "mask": {path, w: lw, h: lh} (raw u8 per latent token, 255 = regenerate). Jobs without "init" run as before.
struct InitLatent {
  bool on = false;
  float denoise = 1.f;
  int C = 0;                 // latent channels per token
  std::vector<float> x0;     // the init image's latent [T, C] (the sampler's layout)
  std::vector<float> m;      // per-token mask in [0, 1]; empty = no mask (img2img)
  std::vector<float> noise;  // the starting noise draw [T, C], for re-noising the kept tokens

  bool masked() const { return !m.empty(); }
  // x at sigmas[0]: (1 - s0) x0 + s0 noise; `x` holds the noise draw on entry
  void start(std::vector<float>& x, float s0) {
    noise = x;
    for (size_t k = 0; k < x.size(); k++) x[k] = (1.f - s0) * x0[k] + s0 * noise[k];
  }
  // after sampling: the kept tokens are the init latent's
  void finish(std::vector<float>& x) const {
    if (!masked()) return;
    for (size_t k = 0; k < x.size(); k++) {
      const float mk = m[k / C];
      x[k] = mk * x[k] + (1.f - mk) * x0[k];
    }
  }
};

// behind the key of a job's weights: none other has the same (a job that changes them on its way)
inline std::string alone(bool on) {
  static std::atomic<uint64_t> n{0};
  return on ? strf("|alone %llu", (unsigned long long)++n) : std::string();
}

// "weights" of a prompt, one for each of its n tokens; empty where all are 1
inline std::vector<float> token_weights(const json& j, size_t n) {
  std::vector<float> w = j.value("weights", std::vector<float>());
  if (std::all_of(w.begin(), w.end(), [](float v) { return v == 1.f; })) return {};
  if (w.size() != n) FAIL("%zu weights for a prompt of %zu tokens", w.size(), n);
  return w;
}

// ... of the tokens a DiT is given: those behind the first `drop` that are not `gone` (a picture's places)
inline std::vector<float> kept_weights(const json& j, const std::vector<int>& ids, int drop, int gone = -1) {
  const std::vector<float> w = token_weights(j, ids.size());
  std::vector<float> o;
  if (!w.empty())
    for (size_t i = drop; i < ids.size(); i++)
      if (ids[i] != gone) o.push_back(w[i]);
  if (std::all_of(o.begin(), o.end(), [](float v) { return v == 1.f; })) o.clear();
  return o;
}
inline std::string Engine::Cond::worded() const { return weights.empty() ? std::string() : "|w" + hex(fnv(weights.data(), weights.size() * 4)); }

// The per-token u8 mask of a job, as weights in [0, 1].
inline std::vector<float> load_token_mask(const json& j, int lw, int lh) {
  const int w = j.at("w").get<int>(), h = j.at("h").get<int>();
  if (w != lw || h != lh) FAIL("mask is %dx%d tokens, the output has %dx%d", w, h, lw, lh);
  const std::string path = j.at("path").get<std::string>();
  std::vector<uint8_t> raw((size_t)w * h);
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) FAIL("cannot read mask %s", path.c_str());
  const size_t got = fread(raw.data(), 1, raw.size(), fp);
  fclose(fp);
  if (got != raw.size()) FAIL("mask %s: expected %zu bytes", path.c_str(), raw.size());
  std::vector<float> m(raw.size());
  for (size_t i = 0; i < raw.size(); i++) m[i] = raw[i] / 255.f;
  return m;
}

// The schedule of a denoise < 1 job: the last steps + 1 sigmas of the schedule for steps / denoise steps
// (ComfyUI KSampler denoise). `make(n)` builds the full schedule of n steps (with its final 0).
inline std::vector<float> denoise_tail(int steps, float denoise, const std::function<std::vector<float>(int)>& make) {
  if (!(denoise < 1.f)) return make(steps);
  const int total = std::min(10000, std::max(steps, (int)(steps / denoise)));
  std::vector<float> full = make(total);
  const size_t keep = std::min(full.size(), (size_t)steps + 1);
  return std::vector<float>(full.end() - keep, full.end());
}

// The denoiser of a masked job: the kept tokens enter the model on the init image's noised trajectory and leave it
// as the init latent (ComfyUI KSamplerX0Inpaint for a flow model). `base` and `in` must outlive the result.
inline Denoiser masked_denoiser(const Denoiser& base, const InitLatent& in) {
  return [&base, &in](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    const size_t n = xin.size();
    std::vector<float> xm(n);
    for (size_t k = 0; k < n; k++) {
      const float mk = in.m[k / in.C];
      xm[k] = mk * xin[k] + (1.f - mk) * ((1.f - sigma) * in.x0[k] + sigma * in.noise[k]);
    }
    base(xm, sigma, x0);
    for (size_t k = 0; k < n; k++) {
      const float mk = in.m[k / in.C];
      x0[k] = mk * x0[k] + (1.f - mk) * in.x0[k];
    }
  };
}

// Lossy acceleration of a job. Training-free and calibration-free: it works on every checkpoint and fine-tune of a
// model as it is (no new weight format), in every precision. All off by default (the job then runs exactly as
// without it).
//   "accel": {"cache": {"threshold": 0.1, "front": 1, "back": 0, "start": 0.2, "end": 1, "max_run": 0,
//                       "blocks": [0, 0.1, ...], "steps": [0, 0, 0.1, ...] or "ccaaar..."},
//             "cfg": {"start": 0, "end": 1, "every": 1, "steps": "ffrrn..."}}
// cache: step cache (models/step_cache.h). threshold = relative L1 change of the front blocks' residual below which
//   the middle blocks are reused (0 = off); front / back = blocks always computed; start / end = the fraction of the
//   steps in which a reuse may happen (steps before start always compute); max_run = consecutive reuses at most
//   (0 = no limit). Finest form: blocks = a threshold per block (replaces threshold / front / back; 0 = always runs,
//   consecutive equal values = one segment); steps = a threshold per step (replaces start / end; 0 = computed whole):
//   blocks are reused where the change is below both lists' values, below the step's alone from block 1 on when only
//   steps are given. The last value of either list holds for the blocks or steps after it. steps as a text, a policy per
//   step: c compute, a auto (threshold, max_run), r reuse whenever there is a reference; steps past its end compute.
// cfg: guidance only on the steps in [start, end) (fraction of the steps; elsewhere the uncond pass is not run and
//   v = v_cond); inside, the uncond pass runs only every `every` steps and the steps between reuse the last
//   guidance difference v_cond - v_uncond. Finest form: steps = a mode per step (replaces start / end / every): f full
//   (uncond pass), r reuse the last difference (full when there is none yet), n none (cond only); past its end: full.
struct Accel {
  float thr = 0.f;
  int front = 1, back = 0;
  // (windows in double: as float, 0.6 would be 0.6000000238 and step 18 of 30 would fall inside [0, 0.6); the
  // backend and the app expand the windows into per-step plans with the same arithmetic)
  double c_start = 0, c_end = 1;
  int max_run = 0;
  std::vector<float> blocks;  // per-block thresholds (finest)
  std::vector<float> steps;   // per-step thresholds (finest)
  std::string c_steps;        // per-step cache policy
  double g_start = 0, g_end = 1;
  int every = 1;
  std::string g_steps;        // per-step guidance (finest)
  bool cache_on() const {
    auto some = [](const std::vector<float>& l) { return std::any_of(l.begin(), l.end(), [](float t) { return t > 0.f; }); };
    if (!steps.empty() && !some(steps)) return false;
    return blocks.empty() ? thr > 0.f || !steps.empty() : some(blocks);
  }
  void no_cache() {
    thr = 0.f;
    blocks.clear();
    steps.clear();
  }
  bool cfg_on() const {
    if (!g_steps.empty()) return g_steps.find_first_not_of('f') != std::string::npos;
    return g_start > 0.0 || g_end < 1.0 || every > 1;
  }
  bool any() const { return cache_on() || cfg_on(); }
  // cached segments when L is not known (memory estimates)
  int segments() const { return blocks.empty() ? 1 : std::max(1, StepCache::count_segments(blocks)); }
  std::string desc() const {
    std::string d;
    if (cache_on()) {
      if (!blocks.empty()) d += strf("cache blocks %d segs", StepCache::count_segments(blocks));
      else if (thr > 0.f) d += strf("cache %.3g F%dB%d", thr, front, back);
      else d += "cache";
      if (!steps.empty()) {
        d += " steps";
        for (size_t i = 0; i < steps.size(); i++) d += strf(i ? ",%g" : " %g", steps[i]);
      } else d += c_steps.empty() ? strf(" %g-%g", c_start, c_end) : " plan " + c_steps;
      if (max_run > 0) d += strf(" run<=%d", max_run);
    }
    if (cfg_on()) {
      d += d.empty() ? "" : ", ";
      d += g_steps.empty() ? strf("cfg %g-%g every %d", g_start, g_end, every) : "cfg plan " + g_steps;
    }
    return d;
  }
};
inline Accel parse_accel(const json& job) {
  Accel a;
  if (!job.contains("accel") || job["accel"].is_null()) return a;
  const json& j = job["accel"];
  if (!j.is_object()) FAIL("accel must be an object");
  auto frac = [](const json& o, const char* k, double d) {
    const double v = o.value(k, d);
    if (!(v >= 0.0 && v <= 1.0)) FAIL("accel: %s must be in [0, 1]", k);
    return v;
  };
  auto plan = [](const json& o, const char* what, const char* letters) {
    std::string s;
    if (o.contains("steps") && !o["steps"].is_null()) {
      if (!o["steps"].is_string()) FAIL("%s.steps must be a string", what);
      s = o["steps"].get<std::string>();
      for (char ch : s)
        if (!strchr(letters, ch)) FAIL("%s.steps: '%c' is not one of %s", what, ch, letters);
    }
    return s;
  };
  if (j.contains("cache") && j["cache"].is_object()) {
    const json& c = j["cache"];
    a.thr = c.value("threshold", 0.f);
    if (!(a.thr >= 0.f && a.thr <= 10.f)) FAIL("accel.cache.threshold must be in [0, 10]");
    a.front = std::max(1, c.value("front", 1));
    a.back = std::max(0, c.value("back", 0));
    a.c_start = frac(c, "start", 0.0);
    a.c_end = frac(c, "end", 1.0);
    a.max_run = std::max(0, c.value("max_run", 0));
    auto list = [&](const char* k, std::vector<float>& to) {
      if (!c[k].is_array()) FAIL("accel.cache.%s must be a list of thresholds", k);
      for (auto& v : c[k]) {
        if (!v.is_number()) FAIL("accel.cache.%s must be a list of numbers", k);
        const float t = v.get<float>();
        if (!(t >= 0.f && t <= 10.f)) FAIL("accel.cache.%s: thresholds must be in [0, 10]", k);
        to.push_back(t);
      }
    };
    if (c.contains("blocks") && !c["blocks"].is_null()) list("blocks", a.blocks);
    if (c.contains("steps") && c["steps"].is_array()) list("steps", a.steps);
    else a.c_steps = plan(c, "accel.cache", "car");
  }
  if (j.contains("cfg") && j["cfg"].is_object()) {
    const json& g = j["cfg"];
    a.g_start = frac(g, "start", 0.0);
    a.g_end = frac(g, "end", 1.0);
    a.every = std::max(1, g.value("every", 1));
    a.g_steps = plan(g, "accel.cfg", "frn");
  }
  return a;
}

// A job's guidance scale: "cfg", or "cfgs", one a step of its schedule (hand-written, as "sigmas" are). A step at 1 has no uncond pass, as a job at 1
// has none (above_one: nor below it)
struct StepCfg {
  float one = 1.f;
  std::vector<float> by;
  bool above_one = true;
  bool guides(float c) const { return above_one ? c > 1.f : c != 1.f; }
  float operator[](int step) const { return by.empty() ? one : by[std::clamp(step, 0, (int)by.size() - 1)]; }
  bool on(int step) const { return guides((*this)[step]); }
  bool on() const { return by.empty() ? guides(one) : std::any_of(by.begin(), by.end(), [&](float c) { return guides(c); }); }
  void fit(int steps) const {
    if (!by.empty() && (int)by.size() != steps) FAIL("cfgs: %zu values for %d steps", by.size(), steps);
  }
};
inline StepCfg parse_cfg(const json& job, float def, bool above_one) {
  StepCfg c;
  c.one = job.value("cfg", def);
  c.above_one = above_one;
  if (job.contains("cfgs") && !job["cfgs"].is_null()) {
    if (!job["cfgs"].is_array()) FAIL("cfgs must be a list of numbers");
    for (auto& v : job["cfgs"]) {
      if (!v.is_number()) FAIL("cfgs must be a list of numbers");
      c.by.push_back(v.get<float>());
    }
  }
  return c;
}

// The sampler side of a job's acceleration: the step cache of its passes and the guidance schedule.
struct AccelRun {
  Accel o;
  StepCache cache;
  int nsteps = 1;
  std::vector<float> delta;  // last guidance difference v_cond - v_uncond (reused steps)
  int last_u = -1;           // step of the last uncond pass
  int evals = 0, uncond = 0, reused = 0;
  enum Guide { None, Full, Reuse };
  AccelRun(const Accel& a, int steps) : o(a), nsteps(std::max(1, steps)) {
    // (a list of steps alone: one segment, and each step says below what)
    cache.thresh = a.thr > 0.f || a.steps.empty() ? a.thr : 10.f;
    cache.front = a.front;
    cache.back = a.back;
    cache.blocks = a.blocks;
    cache.max_run = a.max_run;
  }
  StepCache* cache_ptr() { return o.cache_on() ? &cache : nullptr; }
  // the step an evaluation at `sigma` belongs to
  static int step_of(const std::vector<float>& sigmas, float sigma) {
    const int n = (int)sigmas.size() - 1;
    int s = 0;
    while (s < n && sigmas[s] > sigma) s++;
    // a sigma between two of the schedule's (er_sde evaluates a first sigma of 1 just below it): the nearer one
    if (s > 0 && sigmas[s] != sigma && sigmas[s - 1] - sigma < sigma - sigmas[s]) s--;
    return s;
  }
  bool in(double lo, double hi, int step) const {
    const double p = (double)step / nsteps;
    return p >= lo - 1e-9 && p < hi - 1e-9;
  }
  bool keeps_delta() const { return o.g_steps.empty() ? o.every > 1 : o.g_steps.find('r') != std::string::npos; }
  // before an evaluation at `step`; returns the guidance mode when the job uses CFG
  Guide begin(int step, bool use_cfg) {
    evals++;
    if (!o.cache_on()) cache.mode = StepCache::Compute;
    else if (!o.steps.empty()) {
      cache.most = step < 0 ? 0.f : o.steps[std::min((size_t)step, o.steps.size() - 1)];
      cache.mode = cache.most > 0.f ? StepCache::Auto : StepCache::Compute;
    } else if (!o.c_steps.empty()) {
      const char m = step >= 0 && step < (int)o.c_steps.size() ? o.c_steps[step] : 'c';
      cache.mode = m == 'a' ? StepCache::Auto : m == 'r' ? StepCache::Reuse : StepCache::Compute;
    } else cache.mode = in(o.c_start, o.c_end, step) ? StepCache::Auto : StepCache::Compute;
    if (!use_cfg) return None;
    if (!o.g_steps.empty()) {
      const char m = step >= 0 && step < (int)o.g_steps.size() ? o.g_steps[step] : 'f';
      if (m == 'n') return None;
      // (a repeated evaluation of a step that ran its uncond pass, e.g. Heun's second, runs it again)
      if (m == 'r' && !delta.empty() && last_u >= 0 && step > last_u) {
        reused++;
        return Reuse;
      }
      uncond++;
      last_u = step;
      return Full;
    }
    if (!in(o.g_start, o.g_end, step)) return None;
    if (o.every > 1 && !delta.empty() && last_u >= 0 && step - last_u < o.every && step > last_u) {
      reused++;
      return Reuse;
    }
    uncond++;
    last_u = step;
    return Full;
  }
  // v = guided velocity from the cond (v) and uncond (vu) results of mode g; cfg = guidance scale
  void combine(Guide g, float cfg, std::vector<float>& v, const std::vector<float>& vu) {
    if (g == Full) {
      if (keeps_delta()) {
        delta.resize(v.size());
        for (size_t k = 0; k < v.size(); k++) delta[k] = v[k] - vu[k];
      }
      for (size_t k = 0; k < v.size(); k++) v[k] = vu[k] + cfg * (v[k] - vu[k]);
    } else if (g == Reuse) {
      for (size_t k = 0; k < v.size(); k++) v[k] += (cfg - 1.f) * delta[k];
    }
  }
  json report() const {
    json r = {{"evals", evals}};
    if (o.cache_on()) {
      r["cache_hits"] = cache.hits();
      if (cache.stat.size() > 1) {
        json segs = json::array();
        for (auto& s : cache.stat) segs.push_back({{"blocks", {s.a, s.b}}, {"threshold", s.thr}, {"hits", s.hits}});
        r["cache_segments"] = segs;
      }
    }
    if (o.cfg_on()) { r["uncond_evals"] = uncond; r["uncond_reused"] = reused; }
    r["desc"] = o.desc();
    return r;
  }
  // persistent cache memory of `passes` passes with T decision rows and n rows of width D (+ one pass' transient)
  size_t bytes(int passes, int T, int n, int D) const {
    if (!o.cache_on()) return 0;
    const int segs = o.segments();
    return (size_t)passes * segs * StepCache::pass_bytes(T, n, D) +
           StepCache::transient_bytes(T, D) * passes * (segs > 1 ? 2 : 1);
  }
};

// The jobs of one "samples" command (Engine::samples): they start sampling together, so their steps stack in the
// same passes from the first on (and share modulation segments). A job's thread points tl_group at its group.
struct SampleGroup {
  std::mutex mu;
  std::condition_variable cv;
  int alive = 0;    // jobs not finished
  int arrived = 0;  // jobs at the start of their sampler loop, or past it
  int blocked = 0;  // jobs waiting for VRAM admission (they wait for jobs in flight to finish: not waited for)
  bool open = false;
  // a job at the start of its sampler loop: waits until every other job of the group is there (or blocked, or
  // finished); after the first start, nobody waits
  void arrive() {
    std::unique_lock<std::mutex> lk(mu);
    arrived++;
    cv.notify_all();
    cv.wait_for(lk, std::chrono::seconds(10), [&] { return open || arrived + blocked >= alive; });
    open = true;
    cv.notify_all();
  }
  void finished() {
    std::lock_guard<std::mutex> lk(mu);
    alive--;
    cv.notify_all();
  }
};
extern thread_local SampleGroup* tl_group;
// while alive: this job waits for VRAM admission
struct GroupBlocked {
  SampleGroup* g = tl_group;
  GroupBlocked() {
    if (!g) return;
    std::lock_guard<std::mutex> lk(g->mu);
    g->blocked++;
    g->cv.notify_all();
  }
  ~GroupBlocked() {
    if (!g) return;
    std::lock_guard<std::mutex> lk(g->mu);
    g->blocked--;
  }
};

// a job thread inside its sampler loop (the batcher waits for an evaluation from each of them)
struct SamplingScope {
  Engine& e;
  explicit SamplingScope(Engine& eng) : e(eng) {
    {
      std::lock_guard<std::mutex> lk(e.st_mu_);
      e.sampling_++;
    }
    // (counted first: the batcher then waits for this job's evaluations once its group starts)
    if (tl_group) tl_group->arrive();
  }
  ~SamplingScope() {
    {
      std::lock_guard<std::mutex> lk(e.st_mu_);
      e.sampling_--;
    }
    e.batch_cv_.notify_all();
  }
};


}  // namespace korat
