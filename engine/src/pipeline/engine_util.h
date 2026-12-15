// Helpers shared by the engine's pipelines.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include "pipeline/engine.h"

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
  FAIL("unknown %s precision %s", what, v.c_str());
}

// Per-stage precision of a job (StagePrec), `P` = the job's "precision" object:
//   {"te": {"w": "int8", "a": "bf16"}, "vision": {"w": .., "a": ..}, "dit": {"w": .., "a": .., "attn": "bf16" | "int8"},
//    "vae": {..}}   (PE jobs: {"pe": {..}, "vision": {..}})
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
  return s;
}
// key of a stage's precision for conditioning caches
inline std::string stage_key(const StagePrec& p) {
  return strf("w=%s,a=%s", p.w ? kern::dt_name(*p.w) : "auto", p.a ? kern::dt_name(*p.a) : "auto");
}
// defaults of stages a job leaves out (what the engine ran before per-stage precision existed)
inline const StagePrec kTeDefault{WT::I8, WT::BF16};   // int8 weights (16-bit checkpoints quantised at load), W8A16
inline const StagePrec kAutoDefault{};                  // the checkpoint's own format and WxAx
inline const StagePrec kH3VaeDefault{WT::F16, WT::F16};  // MiniMax H3 ViT VAEs
// VAE decode working memory per output pixel (KORAT_BATCH_MEM=1: Qwen-Image VAE ~2020, FLUX.2 small decoder ~1200)
inline constexpr size_t kQwenDecodePerPixel = 2200, kFlux2DecodePerPixel = 1300;
// Qwen-Image (Wan2.1) VAE decode (Krea 2): measured 576 B / px at 1024^2 (chunked mid attention)
inline constexpr size_t kWan21DecodePerPixel = 700;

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
//                       "blocks": [0, 0.1, ...], "steps": "ccaaar..."},
//             "cfg": {"start": 0, "end": 1, "every": 1, "steps": "ffrrn..."}}
// cache: step cache (models/step_cache.h). threshold = relative L1 change of the front blocks' residual below which
//   the middle blocks are reused (0 = off); front / back = blocks always computed; start / end = the fraction of the
//   steps in which a reuse may happen (steps before start always compute); max_run = consecutive reuses at most
//   (0 = no limit). Finest form: blocks = a threshold per block (replaces threshold / front / back; 0 = always runs,
//   consecutive equal values = one segment); steps = a policy per step (replaces start / end): c compute, a auto
//   (threshold, max_run), r reuse whenever there is a reference; steps past its end compute.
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
  std::string c_steps;        // per-step cache policy (finest)
  double g_start = 0, g_end = 1;
  int every = 1;
  std::string g_steps;        // per-step guidance (finest)
  bool cache_on() const {
    if (!blocks.empty()) {
      for (float t : blocks)
        if (t > 0.f) return true;
      return false;
    }
    return thr > 0.f;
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
      if (blocks.empty()) d += strf("cache %.3g F%dB%d", thr, front, back);
      else d += strf("cache blocks %d segs", StepCache::count_segments(blocks));
      d += c_steps.empty() ? strf(" %g-%g", c_start, c_end) : " plan " + c_steps;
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
    if (c.contains("blocks") && !c["blocks"].is_null()) {
      if (!c["blocks"].is_array()) FAIL("accel.cache.blocks must be a list of thresholds");
      for (auto& v : c["blocks"]) {
        if (!v.is_number()) FAIL("accel.cache.blocks must be a list of numbers");
        const float t = v.get<float>();
        if (!(t >= 0.f && t <= 10.f)) FAIL("accel.cache.blocks: thresholds must be in [0, 10]");
        a.blocks.push_back(t);
      }
    }
    a.c_steps = plan(c, "accel.cache", "car");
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
    cache.thresh = a.thr;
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
    else if (!o.c_steps.empty()) {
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

// a job thread inside its sampler loop (the batcher waits for an evaluation from each of them)
struct SamplingScope {
  Engine& e;
  explicit SamplingScope(Engine& eng) : e(eng) {
    std::lock_guard<std::mutex> lk(e.st_mu_);
    e.sampling_++;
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
