// Krea 2 generation: Qwen3-VL-4B (12 hidden-state taps) -> Krea 2 DiT -> Qwen-Image (Wan2.1) VAE.
// Job fields (besides the common ones, see engine.cpp):
//   "model": "krea"
//   "cond" / "uncond": {"tokens": [...], "drop": 34}   template token ids [system prefix | prompt | assistant suffix]
//                       without padding; the first `drop` rows (the system prefix) are not text conditioning
//   "te_taps": [2, 5, ..., 35]  Qwen3-VL hidden_states indices fed to the text fusion (official default)
//   "cfg": standard CFG scale, v = u + cfg (c - u) (Krea's guidance_scale g is cfg = g + 1); <= 1: no uncond pass
//                       "weights": one a token, as (word:1.2) and (word:-1) have them (NegPiP; models/words.h; Qwen-Image 2.1, Z-Image and MiniMax-H3-Image too)
//   "cond" / "uncond" may hold "te_images": [{path, w, h}], the pictures the encoder sees at the tokens' picture runs
//   "refs": [{path, w, h} or {"value": id}, "frame": 1, "at": [y, x], "by": [dy, dx], "boost": 1, "where": {path, w, h}}]: reference pictures as tokens for
//          the adapters made for them (KreaRef; at / by in the target's tokens; where: raw u8 a token, from 128 on the boost is for it)
//   "ref_mode": "joint" | "kept" | "source" (KreaRefs)
//   "controls": pipeline/dit_controls.h: control LoRAs that widen the input layer; the path is the LoRA's;
//          ControlNet-LLLite files (pipeline/controls.h), several at once
//   "mu": time-shift (default: 1.15 when "distilled" is set, else resolution dependent 0.5 .. 1.15)
//   "scheduler": "krea" (official) or an engine scheduler; "steps"; "sampler"; img2img / inpainting as MOSS-Image.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/controls.h"
#include "pipeline/dit_controls.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/guidance.h"
#include "pipeline/regions.h"
#include "runtime/sched/peak.h"

namespace korat {

std::string strengths_key(const std::vector<float>& s);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

#include "pipeline/preview_wan21.inc"

// preview at 1/8 resolution from 2x2-patch tokens [h*w, 64] (features (c, dy, dx))
std::vector<uint8_t> Engine::preview_rgb_wan21(const std::vector<float>& x0, int h, int w) {
  const int W2 = 2 * w;
  std::vector<uint8_t> rgb((size_t)4 * h * w * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
          const float* t = x0.data() + ((size_t)y * w + x) * 64;
          for (int c = 0; c < 3; c++) {
            float v = kWan21RgbBias[c];
            for (int k = 0; k < 16; k++) v += t[k * 4 + dy * 2 + dx] * kWan21Rgb[k][c];
            v = std::min(1.f, std::max(-1.f, v));
            rgb[(((size_t)(2 * y + dy)) * W2 + 2 * x + dx) * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
          }
        }
  return rgb;
}

// latent [lh*2, lw*2, 16] <-> 2x2-patch tokens [lh*lw, 64], features (c, dy, dx)
static std::vector<float> patchify16(const std::vector<float>& lat, int lh, int lw) {
  std::vector<float> t((size_t)lh * lw * 64);
  const int W8 = 2 * lw;
  for (int y = 0; y < lh; y++)
    for (int x = 0; x < lw; x++)
      for (int c = 0; c < 16; c++)
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++)
            t[((size_t)y * lw + x) * 64 + c * 4 + dy * 2 + dx] = lat[((size_t)(2 * y + dy) * W8 + 2 * x + dx) * 16 + c];
  return t;
}
static std::vector<float> unpatchify16(const std::vector<float>& t, int lh, int lw) {
  std::vector<float> lat((size_t)lh * lw * 64);
  const int W8 = 2 * lw;
  for (int y = 0; y < lh; y++)
    for (int x = 0; x < lw; x++)
      for (int c = 0; c < 16; c++)
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++)
            lat[((size_t)(2 * y + dy) * W8 + 2 * x + dx) * 16 + c] = t[((size_t)y * lw + x) * 64 + c * 4 + dy * 2 + dx];
  return lat;
}

void Engine::ensure_krea(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                         const std::vector<KreaDiT::LoraSpec>& loras, bool dynamic, bool lites, size_t reserve, size_t ahead) {
  dit_reserve_ = reserve + ahead;  // what the job keeps free when it starts (the text encoder leaves it)
  bool load = !(krea_.loaded() && krea_.path() == path &&
                conv_serves(krea_.conv(), conv, krea_.weight_type(), krea_.native_act()));
  if (!load && krea_.lora_needs_reload(loras, dynamic)) {
    LOGI("Krea DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(krea_.weights(), reserve, "krea", "Krea DiT", ahead);
  }
  if (load) {
    if (krea_.loaded()) { krea_.unload(); krea_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("blocks.") != std::string::npos && kv.first.find("txtfusion") == std::string::npos)
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    drop_krea_caches();
    make_room(need + reserve + ahead, "krea");
    krea_.expect_loras(loras);
    krea_.load(path, conv, reserve + ahead);  // (not into the decode's room: as fit)
    vram_.fit(krea_.weights(), reserve, "krea", "Krea DiT", ahead);  // the VAE decode's room from the text encoder
  }
  krea_.set_act({act ? *act : krea_.native_act(), conv.by});
  krea_.set_attn8(attn8);
  krea_.set_loras(loras, dynamic, lites);
  std::string key = path + "|" + wconv_name(conv) + (dynamic ? "|dyn" : "");
  for (auto& l : loras) key += lora_key(l);
  if (key != krea_key_) drop_krea_caches();
  krea_key_ = key;
}

std::pair<std::string, Engine::Cond> Engine::krea_text(const std::string& te_path, const StagePrec& te_p, const StagePrec& vis_p, const std::vector<int>& taps,
                                                       const json& c, const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  std::string tk;
  for (int v : taps) tk += strf("%d,", v);
  const std::vector<int> ids = c.at("tokens").get<std::vector<int>>();
  const int drop = c.value("drop", 0);
  std::vector<VLImage> seen;
  std::string pk;
  if (c.contains("te_images"))
    for (auto& p : c["te_images"]) {
      const RGBAImage im = load_rgba(p.at("path").get<std::string>(), p.at("w").get<int>(), p.at("h").get<int>());
      VLImage v;
      v.w = im.w; v.h = im.h;
      v.rgb.resize((size_t)im.w * im.h * 3);
      for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
        const int a = im.px[i * 4 + 3];
        for (int k = 0; k < 3; k++) v.rgb[i * 3 + k] = (uint8_t)((im.px[i * 4 + k] * a + 255 * (255 - a) + 127) / 255);
      }
      pk += "|" + hex(fnv(v.rgb.data(), v.rgb.size(), v.w * 31 + v.h));
      seen.push_back(std::move(v));
    }
  const std::string ck =
      "krea|" + te_path + "|" + stage_key(te_p) + "|" + tk + "|" + strf("%d|", drop) + hex(fnv(ids.data(), ids.size() * 4)) + pk + (pk.empty() ? "" : "|" + stage_key(vis_p));
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    if ((int)ids.size() <= drop) FAIL("token list shorter than the dropped prefix");
    ensure_te(te_path, te_p, seen.empty() ? StagePrec{} : vis_p, false, !seen.empty());
    if (te_.cfg().hybrid) LOGW("Krea 2 expects the Qwen3-VL-4B text encoder; %s is a Qwen3.5 checkpoint", te_path.c_str());
    DBuf hb;
    with_room("text encoder", &te_.weights(), [&] { hb = te_.encode_taps(ids, taps, Qwen3VL::Pad{0, 0, -1}, seen); });
    const int Hd = te_.cfg().hidden;
    const size_t row = (size_t)taps.size() * Hd;
    Cond out;
    out.L = (int)ids.size() - drop;
    out.emb.resize((size_t)out.L * row);
    d2h(out.emb.data(), hb.as<float>() + (size_t)drop * row, out.emb.size() * 4);
    cond_cache_[ck] = std::move(out);
    timings["te_mode"] = te_.mode_desc();
  }
  Cond out = cond_cache_.at(ck);
  out.weights = kept_weights(c, ids, drop);
  return {ck + out.worded(), std::move(out)};
}

std::vector<float> Engine::krea_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev) {
  const VaePhase rounds;
  const std::string k = vae_key(vae_path) + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_vae(vae_path);
    if (!vae_.wan21()) FAIL("this model needs the Qwen-Image (Wan2.1, 16 channel) VAE; %s is another VAE", vae_path.c_str());
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    const int lh = im.h / 16, lw = im.w / 16;
    DBuf l;
    with_room("VAE encode", nullptr, [&] { l = vae_.encode(im.px.data(), im.h, im.w); });
    lat_cache_[k] = patchify16(download<float>(l.get(), (size_t)lh * lw * 64), lh, lw);
  }
  return lat_cache_.at(k);
}

std::vector<uint8_t> Engine::krea_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x,
                                        int lh, int lw) {
  const int W = lw * 16, H = lh * 16;
  ensure_vae(vae_path);
  if (!vae_.wan21()) FAIL("this model needs the Qwen-Image (Wan2.1, 16 channel) VAE; %s is another VAE", vae_path.c_str());
  const std::vector<float> lat = unpatchify16(x, lh, lw);
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    FILE* fp = fopen(strf("%s/krea_final_latent.f32", dd).c_str(), "wb");
    fwrite(lat.data(), 4, lat.size(), fp);
    fclose(fp);
  }
  DBuf dl = upload(lat);
  // a phase of its own: its room was made ahead (ensure_*'s `ahead`); short of it, from the weights not running now
  vram_.phase_room(decode_room(kWan21Decode, W, H), "vae", "VAE decode");
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  const size_t mbase = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
  std::vector<uint8_t> img;
  for (int attempt = 1;; attempt++) {
    try {
      std::optional<RoomScope> room;
      if (attempt <= 2) room.emplace();  // then with whatever the driver hands out
      const sched::PeakTight tight(attempt);
      img = vae_.decode(dl.as<float>(), 2 * lh, 2 * lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, decode_room(kWan21Decode, W, H), "vae");
    }
  }
  if (mem_log) {
    const size_t pk = scratch_peak_reset() - mbase;
    LOGI("vae decode %dx%d: scratch peak %.0f MiB (%.0f B / pixel)", W, H, pk / 1048576.0, (double)pk / ((double)W * H));
  }
  return img;
}

void Engine::generate_krea(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  // (a "sample" job with its conditionings and init as values needs no text encoder, and no VAE when it keeps its
  // latent)
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault), vis_p = parse_stage(P, "vision", kAutoDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const StepCfg cfg = parse_cfg(job, 1.f, true);
  // a control LoRA: its pairs work as a LoRA's, its input layer takes the control picture's latent beside the noisy one
  const std::vector<ControlJob> ctl = parse_controls(job, W, H);
  if (ctl.size() > 1) FAIL("Krea 2 has one input layer: one control LoRA at a time");
  for (auto& c : ctl) {
    if (!KreaDiT::is_control_lora(SafeTensors(c.path))) FAIL("%s is no control LoRA for Krea 2", c.path.c_str());
    if (!c.image) FAIL("a control LoRA for Krea 2 takes a control picture");
  }
  const TimedLoras loras = timed_loras(M, lora_dynamic_, ctl);
  const std::vector<int> taps = job.value("te_taps", std::vector<int>{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35});

  std::string wkey = "krea|" + dit_path + "|" + wconv_name(dit_conv) + loras.key + lites_key(job) + alone(loras.swaps());
  if (has_lites(job)) wkey += "|s=" + strengths_key(loras.strengths);  // (their part of the products holds the LoRAs)
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // ---- text encoder: selected hidden states of the kept tokens [L, taps, hidden] (or text values) ----
  Timer t;
  int ntaps = (int)taps.size();
  auto text_in = [&](const json& cj) -> std::pair<std::string, Cond> {
    if (is_value(cj)) {
      auto v = cond_value(cj, "krea");
      ntaps = v->taps;
      return {v->key, v->c};
    }
    return krea_text(te_path, te_p, vis_p, taps, cj, ev, timings);
  };
  const std::pair<std::string, Cond> tc = text_in(job.at("cond"));
  const bool has_uncond = job.contains("uncond") && !job["uncond"].is_null();
  const bool use_cfg = cfg.on() && has_uncond;
  const std::pair<std::string, Cond> tu = use_cfg ? text_in(job.at("uncond")) : std::pair<std::string, Cond>();
  const std::string& ck = tc.first;
  const std::string& uk = tu.first;
  const Regions regions = Regions::of(job, lh, lw, false);
  std::vector<std::pair<std::string, Cond>> tr;
  for (auto& r : regions.all) tr.push_back(text_in(r.cond));
  const Cond& cond_c = tc.second;
  const Cond& cond_u = tu.second;
  const int te_hidden = cond_c.L > 0 && ntaps > 0 ? (int)(cond_c.emb.size() / ((size_t)cond_c.L * ntaps)) : 0;
  while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- VAE: img2img / inpainting init latent ----
  t.reset();
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    init.C = 64;
    if (is_value(J)) {
      auto v = latent_value(J, "krea");
      if (v->w != lw || v->h != lh) FAIL("init latent is %dx%d, the output is %dx%d", v->w * 16, v->h * 16, W, H);
      init.x0 = v->x;
    } else {
      RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = krea_latent(vae_path, im, ev);
    }
    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw, lh);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  // ---- reference pictures as tokens, the control picture ----
  struct Ref {
    std::vector<float> x;
    KreaRef r;
  };
  std::vector<Ref> refs;
  std::string ref_key;
  KreaRefs ref_mode = KreaRefs::Joint;
  if (job.contains("refs") && !job["refs"].is_null()) {
    const std::string m = job.value("ref_mode", std::string("joint"));
    if (m != "joint" && m != "kept" && m != "source") FAIL("ref_mode must be joint, kept or source");
    ref_mode = m == "kept" ? KreaRefs::Kept : m == "source" ? KreaRefs::Source : KreaRefs::Joint;
    for (const json& j : job["refs"]) {
      Ref f;
      if (is_value(j)) {
        auto v = latent_value(j, "krea");
        f.x = v->x; f.r.h = v->h; f.r.w = v->w;
      } else {
        const RGBAImage im = load_rgba(j.at("path").get<std::string>(), j.at("w").get<int>(), j.at("h").get<int>());
        f.x = krea_latent(vae_path, im, ev); f.r.h = im.h / 16; f.r.w = im.w / 16;
      }
      f.r.frame = j.value("frame", (double)refs.size() + 1);
      const auto at = j.value("at", std::vector<double>{0, 0}), by = j.value("by", std::vector<double>{1, 1});
      if (at.size() != 2 || by.size() != 2) FAIL("a reference's at and by are pairs");
      f.r.y = at[0]; f.r.x = at[1]; f.r.dy = by[0]; f.r.dx = by[1];
      f.r.boost = j.value("boost", 1.f);
      if (j.contains("where") && !j["where"].is_null())
        for (float v : load_token_mask(j["where"], f.r.w, f.r.h)) f.r.where.push_back(v >= 0.5f);
      ref_key += strf("|%s %dx%d %g %g %g %g %g %g %s", hex(fnv(f.x.data(), f.x.size() * 4)).c_str(), f.r.w, f.r.h, f.r.frame, f.r.y, f.r.x, f.r.dy, f.r.dx, f.r.boost,
                      hex(fnv(f.r.where.data(), f.r.where.size())).c_str());
      refs.push_back(std::move(f));
    }
    if (!refs.empty()) ref_key += "|" + m;
  }
  int ref_rows = 0;
  for (auto& f : refs) ref_rows += f.r.h * f.r.w;
  std::vector<float> ctl_lat;
  if (!ctl.empty()) ctl_lat = krea_latent(vae_path, *ctl[0].image, ev);
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const size_t per_row = 170000;  // stacked-pass scratch per row (estimate; KORAT_BATCH_MEM=1 measures)
  const int live = ref_mode == KreaRefs::Kept ? 0 : ref_rows;  // (kept: keys alone)
  const int rows_c = T + cond_c.L + live, rows_u = use_cfg ? T + cond_u.L + live : 0;
  const size_t kept = ref_mode == KreaRefs::Kept ? (size_t)ref_rows * 1536 * 4 * 28 * (use_cfg ? 2 : 1) : (size_t)live * 6144 * 4 * (use_cfg ? 2 : 1);
  const int rows = rows_c + rows_u;
  const Accel accel = parse_accel(job);
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, std::max(rows_c, rows_u), D); };
  std::vector<LoraSpec> in = loras.specs_first();  // the weights' LoRAs now
  std::function<void()> weights;
  {
    const int Mrows = std::max({rows_c, rows_u, ref_rows});
    // the sampling phase's; the VAE decode's beyond its passes' made ahead from the text encoder (as in generate_qwen)
    const size_t pass = (size_t)Mrows * per_row;
    size_t reserve = pass + kept + cache_bytes(krea_.loaded() ? krea_.dim() : 6144) + (1536ull << 20);
    const size_t full = reserve - pass + std::max(pass, decode_room(kWan21Decode, W, H));
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, pass_work(max_batch_rows_, per_row) + (1536ull << 20));
    rounds_dit.emplace(dit_p.free);
    weights = [&, reserve, full] { ensure_krea(dit_path, dit_conv, dit_p.a, dit_p.attn8, in, loras.dynamic, has_lites(job), reserve, full > reserve ? full - reserve : 0); };
    weights();
  }
  if (te_hidden && te_hidden != krea_.text_dim()) FAIL("text encoder hidden size %d, Krea 2 needs %d", te_hidden, krea_.text_dim());
  if (ntaps != krea_.text_taps()) FAIL("%d hidden-state taps, the DiT fuses %d", ntaps, krea_.text_taps());
  const BlockActs act = krea_.act();
  const bool attn8 = dit_p.attn8;
  timings["dit_mode"] = krea_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // ---- the schedule ----
  const float mu = job.contains("mu") && job["mu"].is_number() ? job["mu"].get<float>()
                                                               : (job.value("distilled", false) ? 1.15f : -1.f);
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    const int steps = job.value("steps", 28);
    const std::string sched = job.value("scheduler", std::string("krea"));
    return denoise_tail(steps, init.on ? init.denoise : 1.f, [&](int n) {
      if (sched == "krea") return krea_sigmas(n, mu, T);
      ScheduleParams sp;
      sp.scheduler = sched;
      sp.steps = n;
      sp.mu = mu < 0.f ? krea_mu(T) : mu;
      sp.shift_terminal = 0.f;
      return make_sigmas(sp, T);
    });
  });
  const double mu_of = mu < 0.f ? krea_mu(T) : mu;
  // ---- its parts: which LoRAs work in a step ----
  struct Phase {
    std::string key;
    std::vector<float> strengths;
    bool wide = false;
    std::shared_ptr<KreaCond> pc, pu;
    std::vector<std::shared_ptr<KreaCond>> pr;  // the regions' prompts
  } phase;
  auto phase_at = [&](float sigma) {
    Phase p;
    p.strengths = loras.at(sigma, mu_of);
    p.wide = !ctl.empty() && ctl[0].when.has(sigma, mu_of);
    p.key = krea_key_ + "|a=" + act.name() + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(p.strengths) + ref_key + (p.wide ? "|w" : "");
    return p;
  };
  auto cond_key = [&](const Phase& p, bool un) { return p.key + "#" + (un ? uk : ck) + strf("#%dx%d", lw, lh); };
  auto region_cond = [&](const Phase& p, size_t i) { return p.key + "#" + tr[i].first + strf("#%dx%d", lw, lh); };
  auto prune = [&](const Phase& p) {
    const std::string kc = cond_key(p, false), ku = use_cfg ? cond_key(p, true) : "";
    std::vector<std::string> kr;
    for (size_t i = 0; i < tr.size(); i++) kr.push_back(region_cond(p, i));
    krea_conds_.remove_if([&](const KreaCondEntry& e) { return e.c.use_count() == 1 && e.key != kc && e.key != ku && !region_key(kr, e.key); });
  };
  prune(phase_at(sigmas[0]));
  const LiteInputs lites = lite_inputs(job, W, H, (float)exp(mu_of));
  {
    size_t more = 0;
    for (auto& r : tr) more += (size_t)r.second.L * krea_.dim() * 4 + (size_t)T * 64 * 8;
    const size_t resident = more + (size_t)(cond_c.L + cond_u.L) * krea_.dim() * 4 + (size_t)rows * 64 * 4 * 8 + cache_bytes(krea_.dim()) + lites.bytes;
    wait_vram(g, resident, rows, per_row, decode_room(kWan21Decode, W, H));
    job_rows = rows;
  }
  krea_.set_act(act);
  krea_.set_attn8(attn8);
  std::unique_ptr<KreaDiT::Wide> wide;
  if (!ctl.empty()) {
    DBuf d = upload(ctl_lat);
    wide = std::make_unique<KreaDiT::Wide>();
    krea_.widen(SafeTensors(ctl[0].path), d.as<float>(), T, *wide);
  }
  auto get_cond = [&](const Phase& p, const std::string& key, const Cond& c) -> std::shared_ptr<KreaCond> {
    for (auto& e : krea_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    std::vector<DBuf> hold;
    std::vector<KreaRef> rv;
    for (auto& f : refs) {
      hold.push_back(upload(f.x));
      rv.push_back(f.r);
      rv.back().lat = hold.back().as<float>();
    }
    std::shared_ptr<KreaCond> kc2;
    with_room("conditioning", &krea_.weights(), [&] {
      kc2 = std::make_shared<KreaCond>();
      krea_.prepare_cond(demb.as<float>(), c.L, lh, lw, *kc2, p.strengths.empty() ? nullptr : &p.strengths, rv, ref_mode, c.weights);
    });
    krea_conds_.push_back({key, kc2});
    return kc2;
  };
  auto enter = [&](float sigma) {  // under the GPU lock
    if (loras.swaps() && loras.specs_at(sigma, mu_of) != in) {
      phase = Phase();
      in = loras.specs_at(sigma, mu_of);
      weights();
    }
    Phase p = phase_at(sigma);
    if (p.key == phase.key) return;
    phase = Phase();
    prune(p);
    krea_.set_lites(lites.paths, p.strengths.empty() ? nullptr : &p.strengths);
    p.pc = get_cond(p, cond_key(p, false), cond_c);
    if (use_cfg) p.pu = get_cond(p, cond_key(p, true), cond_u);
    for (size_t i = 0; i < tr.size(); i++) p.pr.push_back(get_cond(p, region_cond(p, i), tr[i].second));
    phase = std::move(p);
  };
  enter(sigmas[0]);
  std::vector<int> pr_rows;
  for (auto& r : tr) pr_rows.push_back(T + r.second.L + live);
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- sampling ----
  t.reset();
  SamplerParams smp;
  smp.sampler = job.value("sampler", "euler");
  smp.eta = job.value("eta", 1.f);
  uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> x((size_t)T * 64);
  rng.normal(x.data(), x.size());
  if (init.on) init.start(x, sigmas[0]);
  else
    for (auto& v : x) v *= sigmas[0];
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto wr = [&](const std::string& n, const std::vector<float>& v) {
      FILE* fp = fopen(strf("%s/%s", dd, n.c_str()).c_str(), "wb");
      fwrite(v.data(), 4, v.size(), fp);
      fclose(fp);
    };
    wr("krea_cond.f32", cond_c.emb);
    if (use_cfg) wr("krea_uncond.f32", cond_u.emb);
    wr("krea_noise.f32", x);
    wr("krea_sigmas.f32", sigmas);
  }
  auto dx = std::make_unique<DBuf>((size_t)T * 64 * 4);
  auto dv = std::make_unique<DBuf>((size_t)T * 64 * 4);
  std::unique_ptr<DBuf> dvu;
  if (use_cfg) dvu = std::make_unique<DBuf>((size_t)T * 64 * 4);
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("a=%s%s%s", act.name().c_str(), attn8 ? "|attn8" : "", dit_p.free ? "|free" : "");
  std::vector<float> v, vu;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  cfg.fit((int)sigmas.size() - 1);
  Guidance guide = Guidance::of(job);
  RegionPasses<KreaDiT::Item, KreaCond> others{regions, sigmas, (size_t)T, 64, phase.pr, pr_rows};
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    if (phase_at(sigma).key != phase.key || (loras.swaps() && loras.specs_at(sigma, mu_of) != in)) {  // a LoRA comes or goes
      std::unique_lock<std::timed_mutex> own(gpu_mu_);
      others.c.clear();
      enter(sigma);
      others.c = phase.pr;
      ac.cache.invalidate();
    }
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg && cfg.on(AccelRun::step_of(sigmas, sigma)));
    EvalReq r;
    r.family = 2; r.key = bkey; r.free = dit_p.free; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>();
    KreaDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.sigma = sigma; it.c = phase.pc.get(); it.wide = phase.wide ? wide.get() : nullptr;
    it.lites = lites ? &lites.job : nullptr;
    it.strengths = phase.strengths.empty() ? nullptr : &phase.strengths;
    it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.krea.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows_c;
    others.add(r, r.krea, it, sigma);
    if (gm == AccelRun::Full) {
      KreaDiT::Item u = it;
      u.c = phase.pu.get(); u.v_out = dvu->as<float>(); u.cache_pass = 1;
      r.krea.push_back(u); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
      r.rows += rows_u;
    }
    eval(r);
    wait_ms += r.wait_ms;
    others.mix(v);
    if (use_cfg) guide.combine(ac, gm, cfg[AccelRun::step_of(sigmas, sigma)], v, vu, xin.data(), sigma, AccelRun::step_of(sigmas, sigma), (int)(v.size() / T));
    for (size_t k = 0; k < v.size(); k++) x0[k] = xin[k] - sigma * v[k];
  };
  Timer step_t;
  StepCallback cb = [&](int step, int tot, const std::vector<float>& x0) {
    json e = {{"event", "step"}, {"step", step}, {"total", tot}, {"ms", step_t.ms()}};
    step_t.reset();
    if (!preview_path.empty() && (step % preview_every == 0 || step == tot)) {
      auto rgb = preview_rgb_wan21(x0, lh, lw);
      const std::string p = preview_path + strf(".%d", step);
      std::ofstream(p, std::ios::binary).write((const char*)rgb.data(), rgb.size());
      e["preview"] = p;
      e["preview_w"] = 2 * lw;
      e["preview_h"] = 2 * lh;
    }
    ev(e);
    return !cancel.load();
  };
  Denoiser masked;
  if (init.masked()) masked = masked_denoiser(model, init);
  bool ok;
  g.unlock();
  {
    SamplingScope sc(*this);
    ok = sample(smp, sigmas, x, rng, init.masked() ? masked : model, cb);
  }
  g.lock();
  ac.cache.release();
  others.c.clear(); others.out.clear();
  phase = Phase();
  wide.reset();
  dvu.reset(); dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();

  dx.reset();
  if (keep_latent) {  // "sample": the latent stays here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {"krea", 64, lh, lw, std::move(x)});
    timings["total_ms"] = total.ms();
    if (!others_in_flight()) device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  int uh = lh, uw = lw, one = 1;  // the size it is decoded at
  if (job.contains("upscaler") && enlarge(job["upscaler"], "krea", vae_path, x, one, uh, uw, ev, cancel, timings).empty()) { ev({{"event", "cancelled"}}); return; }

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = krea_image(g, vae_path, x, uh, uw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", 16 * uw}, {"height", 16 * uh}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
