// Ideogram 4.6 generation: Qwen3-VL-8B (13 layer-output taps) -> Ideogram 4.6 DiT -> FLUX.2 VAE (raw latents with

// Job fields (besides the common ones, see engine.cpp):
//   "model": "ideogram"
//   "cond": {"tokens": [...]}  "<|im_start|>user\n{prompt}<|im_end|>\n" (+ "<|im_start|>assistant\n" when there are no
//            reference images) token ids
//   "refs": [{"path", "w", "h"}]  reference images (RGBA8 raw files, alpha dropped as PIL's convert("RGB")), already
//            at their token-grid size (sides multiples of 32; the backend snaps and resizes them)
//   "te_taps": Qwen3-VL hidden_states indices (default 1, 4, ..., 34, 36 = the outputs of layers 0, 3, ..., 33, 35)
//   "steps" (12), "mu" (1.25), "std" (2.25), "alpha" (0.25): the resolution-aware logit-normal schedule;
//   "sigmas" (sigma = 1 - t) overrides it; "sampler" (euler); img2img / inpainting ("init", "denoise", "mask") as
//   MOSS-Image.
//   "controls": [{"path", "image": {path, w, h}, "strength" (1.24), "start", "end" (parts of the steps), "invert", "fade"}], one: gili123123's QR net (klinter007's ComfyUI-IdeogramQR), led by a
//      grey picture on middle grey
//   "fitted": {"path": weights.json, "runs": "6" | "5" | "4" | "auto" | "edit"}: only so many of the 12 steps, jumps between them (pipeline/fitted_steps.h); Euler, the model's own schedule,
//   no guidance
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/dit_controls.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/regions.h"
#include "pipeline/fitted_steps.h"
#include "pipeline/guidance.h"
#include "pipeline/ideo_guide.h"
#include "runtime/sched/peak.h"

namespace korat {

#include "pipeline/ideogram_latent_norm.inc"

std::string strengths_key(const std::vector<float>& s);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

// RGBA8 -> RGB in [-1, 1] (alpha dropped, as PIL's convert("RGB"))
static std::vector<float> rgb_m11(const RGBAImage& im) {
  std::vector<float> o((size_t)im.w * im.h * 3);
  for (size_t i = 0; i < (size_t)im.w * im.h; i++)
    for (int c = 0; c < 3; c++) o[i * 3 + c] = im.px[i * 4 + c] / 127.5f - 1.f;
  return o;
}

// raw latent [lh][lw][32] -> normalised tokens of p x p patches [(lh/p)(lw/p)][p * p * 32], features (row, col, c);
// the statistics are per (row % 2, col % 2, c) slot
static std::vector<float> ideo_pack(const std::vector<float>& lat, int lh, int lw, int p) {
  const int gh = lh / p, gw = lw / p, F = p * p * 32;
  std::vector<float> t((size_t)gh * gw * F);
  for (int y = 0; y < lh; y++)
    for (int x = 0; x < lw; x++)
      for (int c = 0; c < 32; c++) {
        const int slot = ((y % 2) * 2 + (x % 2)) * 32 + c;
        const float v = (lat[((size_t)y * lw + x) * 32 + c] - kIdeoShift[slot]) / kIdeoScale[slot];
        t[((size_t)(y / p) * gw + x / p) * F + ((y % p) * p + x % p) * 32 + c] = v;
      }
  return t;
}

// output tokens [h*w][128] -> raw latent [2h][2w][32]
static std::vector<float> ideo_unpack(const std::vector<float>& t, int h, int w) {
  std::vector<float> lat((size_t)4 * h * w * 32);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int k = 0; k < 128; k++) {
        const int dy = k / 64, dx = (k / 32) % 2, c = k % 32;
        lat[((size_t)(2 * y + dy) * 2 * w + 2 * x + dx) * 32 + c] = t[((size_t)y * w + x) * 128 + k] * kIdeoScale[k] + kIdeoShift[k];
      }
  return lat;
}

#include "pipeline/preview_ideogram.inc"

// preview at 1/8 resolution: each pixel of a patch token through its slot's map
static std::vector<uint8_t> preview_ideo(const std::vector<float>& x0, int h, int w) {
  const int W2 = 2 * w;
  std::vector<uint8_t> rgb((size_t)4 * h * w * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
          const int s = dy * 2 + dx;
          const float* t = x0.data() + ((size_t)y * w + x) * 128 + s * 32;
          for (int c = 0; c < 3; c++) {
            float v = kIdeoRgbBias[s][c];
            for (int k = 0; k < 32; k++) v += t[k] * kIdeoRgb[s][k][c];
            v = std::min(1.f, std::max(-1.f, v));
            rgb[(((size_t)(2 * y + dy)) * W2 + 2 * x + dx) * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
          }
        }
  return rgb;
}

void Engine::ensure_ideogram(const std::string& path, const WConv& conv, std::optional<WT> act,
                             const std::vector<IdeogramDiT::LoraSpec>& loras, bool dynamic, size_t reserve, size_t ahead) {
  dit_reserve_ = reserve + ahead;  // what the job keeps free when it starts (the text encoder leaves it)
  bool load = !(ideo_.loaded() && ideo_.path() == path &&
                conv_serves(ideo_.conv(), conv, ideo_.weight_type(), ideo_.native_act()));
  if (!load && ideo_.lora_needs_reload(loras, dynamic)) {
    LOGI("Ideogram DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(ideo_.weights(), reserve, "ideogram", "Ideogram DiT", ahead);
  }
  if (load) {
    if (ideo_.loaded()) { ideo_.unload(); ideo_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("layers.") != std::string::npos && kv.first.find("adaln_modulation") == std::string::npos)
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    ideo_.expect_loras(loras);
    drop_ideo_caches();
    make_room(need + reserve + ahead, "ideogram");
    ideo_.load(path, conv, reserve + ahead);  // (not into the decode's room: as fit)
    vram_.fit(ideo_.weights(), reserve, "ideogram", "Ideogram DiT", ahead);  // the VAE decode's room from the text encoder
  }
  ideo_.set_act({act ? *act : ideo_.native_act(), conv.by});
  ideo_.set_loras(loras, dynamic);
  std::string key = path + "|" + wconv_name(conv) + (dynamic ? "|dyn" : "");
  for (auto& l : loras) key += lora_key(l);
  if (key != ideo_key_) drop_ideo_caches();
  ideo_key_ = key;
}

// p = 2 tokens [h][w][128] -> p = 4 tokens [h/2][w/2][512] (the same normalised values: the statistics slot of a
// latent cell is (row % 2, col % 2, c) in both)
static std::vector<float> ideo_repack4(const std::vector<float>& t2, int h, int w) {
  const int gw = w / 2;
  std::vector<float> t4(t2.size());
  for (int Y = 0; Y < 2 * h; Y++)
    for (int X = 0; X < 2 * w; X++)
      for (int c = 0; c < 32; c++)
        t4[((size_t)(Y / 4) * gw + X / 4) * 512 + ((Y % 4) * 4 + X % 4) * 32 + c] =
            t2[((size_t)(Y / 2) * w + X / 2) * 128 + ((Y % 2) * 2 + X % 2) * 32 + c];
  return t4;
}

std::pair<std::string, Engine::Cond> Engine::ideo_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& taps,
                                                       const std::vector<int>& ids, const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  std::string tk;
  for (int v : taps) tk += strf("%d,", v);
  if (ids.empty()) FAIL("empty prompt");
  const std::string ck = "ideogram|" + te_path + "|" + stage_key(te_p) + "|" + tk + "|" + hex(fnv(ids.data(), ids.size() * 4));
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te(te_path, te_p, StagePrec{}, false);
    if (te_.cfg().hybrid) LOGW("Ideogram 4.6 expects the Qwen3-VL-8B text encoder; %s is a Qwen3.5 checkpoint", te_path.c_str());
    DBuf hb;
    with_room("text encoder", &te_.weights(), [&] { hb = te_.encode_taps(ids, taps); });
    const int te_hidden = te_.cfg().hidden;
    Cond c;
    c.L = (int)ids.size();
    c.emb.resize((size_t)c.L * taps.size() * te_hidden);
    d2h(c.emb.data(), hb.get(), c.emb.size() * 4);
    cond_cache_[ck] = std::move(c);
    timings["te_mode"] = te_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<float> Engine::ideo_latent(const std::string& vae_path, const RGBAImage& im, int p, const std::function<void(json)>& ev) {
  const VaePhase rounds;
  if (p == 4 && (im.w % 32 || im.h % 32)) FAIL("reference image %dx%d: sides must be multiples of 32", im.w, im.h);
  if (im.w % (8 * p) || im.h % (8 * p)) FAIL("image size %dx%d must be a multiple of %d", im.w, im.h, 8 * p);
  const std::string k = "ideo|" + vae_key(vae_path) + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + (p == 4 ? "" : strf("|%d", p));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_fvae(vae_path);
    if (fvae_.zc() != 32) FAIL("Ideogram 4.6 needs the FLUX.2 VAE (32 latent channels); %s has %d", vae_path.c_str(), fvae_.zc());
    const std::vector<float> rgb = rgb_m11(im);
    with_room("VAE encode", nullptr,
              [&] { lat_cache_[k] = ideo_pack(fvae_.encode_raw(rgb.data(), im.h, im.w), im.h / 8, im.w / 8, p); });
  }
  return lat_cache_.at(k);
}

// The guide's tokens for a control net: the grey picture's latent, each place by how far it is from middle grey (and what lies around it), and that number behind it
std::vector<float> Engine::ideo_guide(const std::string& vae_path, const RGBAImage& im, bool invert, const std::function<void(json)>& ev) {
  const int W = im.w, H = im.h, h = H / 16, w = W / 16;
  std::vector<float> rgb;
  const std::vector<float> counts = guide_counts(im.px.data(), W, H, invert, rgb);
  ev({{"event", "stage"}, {"stage", "vae_encode"}});
  ensure_fvae(vae_path);
  if (fvae_.zc() != 32) FAIL("Ideogram 4.6 needs the FLUX.2 VAE (32 latent channels); %s has %d", vae_path.c_str(), fvae_.zc());
  std::vector<float> z;
  with_room("VAE encode", nullptr, [&] { z = ideo_pack(fvae_.encode_raw(rgb.data(), H, W), H / 8, W / 8, 2); });
  std::vector<float> out((size_t)h * w * IdeogramDiT::CNET);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const float a = counts[(size_t)y * w + x];
      const size_t t = (size_t)y * w + x;
      for (int k = 0; k < 128; k++) out[t * IdeogramDiT::CNET + k] = z[t * 128 + k] * a;
      out[t * IdeogramDiT::CNET + 128] = a;
    }
  return out;
}

std::vector<uint8_t> Engine::ideo_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x,
                                        int lh, int lw) {
  const int W = lw * 16, H = lh * 16;
  ensure_fvae(vae_path);
  if (fvae_.zc() != 32) FAIL("Ideogram 4.6 needs the FLUX.2 VAE (32 latent channels); %s has %d", vae_path.c_str(), fvae_.zc());
  const std::vector<float> lat = ideo_unpack(x, lh, lw);
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    FILE* fp = fopen(strf("%s/ideo_final_tokens.f32", dd).c_str(), "wb");
    fwrite(x.data(), 4, x.size(), fp);
    fclose(fp);
  }
  DBuf dl = upload(lat);
  // a phase of its own: its room was made ahead (ensure_*'s `ahead`); short of it, from the weights not running now
  vram_.phase_room(decode_room(kFlux2Decode, W, H), "fvae", "VAE decode");
  std::vector<float> rgb;
  for (int attempt = 1;; attempt++) {
    try {
      std::optional<RoomScope> room;
      if (attempt <= 2) room.emplace();  // then with whatever the driver hands out
      const sched::PeakTight tight(attempt);
      rgb = fvae_.decode_raw(dl.as<float>(), 2 * lh, 2 * lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, decode_room(kFlux2Decode, W, H), "fvae");
    }
  }
  std::vector<uint8_t> img((size_t)W * H * 4);
  for (size_t i = 0; i < (size_t)W * H; i++) {
    for (int c = 0; c < 3; c++) img[i * 4 + c] = (uint8_t)std::nearbyint((rgb[i * 3 + c] + 1.f) * 127.5f);
    img[i * 4 + 3] = 255;
  }
  return img;
}

void Engine::generate_ideogram(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  // (a "sample" job with its conditioning, references and init as values needs no text encoder, and no VAE when it
  // keeps its latent)
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  const TimedLoras loras = timed_loras(M, lora_dynamic_);
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const std::vector<int> taps = job.value("te_taps", std::vector<int>{1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36});

  json control;
  size_t net_bytes = 0;
  if (job.contains("controls") && job["controls"].is_array() && !job["controls"].empty()) {
    if (job["controls"].size() > 1) FAIL("Ideogram 4.6 takes one control picture");
    control = job["controls"][0];
    const SafeTensors st(control.at("path").get<std::string>());
    if (!IdeogramDiT::is_net(st)) FAIL("%s is no ControlNet for Ideogram 4.6", st.path().c_str());
    for (auto& kv : st.all()) net_bytes += stored_gpu_bytes(st, kv.first, kv.second);
  }
  const std::string net_path = control.is_null() ? "" : control["path"].get<std::string>();
  std::string wkey = "ideogram|" + dit_path + "|" + wconv_name(dit_conv) + loras.key + alone(loras.swaps()) + (net_path.empty() ? "" : "|net:" + net_path);
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // ---- text encoder: layer outputs of the prompt tokens [L, taps, hidden] (or a text value) ----
  Timer t;
  int ntaps = (int)taps.size();
  std::pair<std::string, Cond> tc;
  if (is_value(job.at("cond"))) {
    auto v = cond_value(job.at("cond"), "ideogram");
    ntaps = v->taps;
    tc = {v->key, v->c};
  } else {
    tc = ideo_text(te_path, te_p, taps, job.at("cond").at("tokens").get<std::vector<int>>(), ev, timings);
  }
  const std::string& ck = tc.first;
  const Cond& cond_c = tc.second;
  const int te_hidden = cond_c.L > 0 && ntaps > 0 ? (int)(cond_c.emb.size() / ((size_t)cond_c.L * ntaps)) : 0;
  // guidance (ComfyUI's CFGGuider; the model is made without): the negative prompt sees the same references
  const StepCfg cfg = parse_cfg(job, 1.f, false);
  const bool use_cfg = cfg.on() && job.contains("uncond") && !job["uncond"].is_null();
  std::pair<std::string, Cond> tu;
  if (use_cfg) {
    if (is_value(job["uncond"])) {
      auto v = cond_value(job["uncond"], "ideogram");
      if (v->taps != ntaps) FAIL("the negative prompt has %d layers of the text encoder, the prompt %d", v->taps, ntaps);
      tu = {v->key, v->c};
    } else {
      tu = ideo_text(te_path, te_p, taps, job["uncond"].at("tokens").get<std::vector<int>>(), ev, timings);
    }
  }
  const Regions regions = Regions::of(job, H / 16, W / 16, false);
  std::vector<std::pair<std::string, Cond>> tr;
  for (auto& r : regions.all) {
    if (!is_value(r.cond)) { tr.push_back(ideo_text(te_path, te_p, taps, r.cond.at("tokens").get<std::vector<int>>(), ev, timings)); continue; }
    auto v = cond_value(r.cond, "ideogram");
    if (v->taps != ntaps) FAIL("a region's prompt has %d layers of the text encoder, the picture's %d", v->taps, ntaps);
    tr.push_back({v->key, v->c});
  }
  while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- VAE: reference latents (4x4 patches) and the img2img init latent ----
  t.reset();
  std::vector<float> refs;
  std::vector<std::pair<int, int>> ref_grids;
  std::string rkey;
  if (job.contains("refs") && job["refs"].is_array()) {
    int ntok = 0;
    for (auto& R : job["refs"]) {
      int gh, gw;
      if (is_value(R)) {  // a latent (2x2 patches): 4x4 patches of the same values
        auto v = latent_value(R, "ideogram");
        if (v->w % 2 || v->h % 2) FAIL("reference latent %dx%d: sides must be multiples of 32", v->w * 16, v->h * 16);
        const std::vector<float> z = ideo_repack4(v->x, v->h, v->w);
        refs.insert(refs.end(), z.begin(), z.end());
        gh = v->h / 2;
        gw = v->w / 2;
        rkey += "v" + hex(fnv(v->x.data(), v->x.size() * 4, v->w * 31 + v->h)) + ";";
      } else {
        RGBAImage im = load_rgba(R.at("path").get<std::string>(), R.at("w").get<int>(), R.at("h").get<int>());
        const std::vector<float> z = ideo_latent(vae_path, im, 4, ev);
        refs.insert(refs.end(), z.begin(), z.end());
        gh = im.h / 32;
        gw = im.w / 32;
        rkey += "ideo|" + vae_key(vae_path) + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + ";";
      }
      ref_grids.push_back({gh, gw});
      ntok += gh * gw;
    }
    if (ntok > 20480) FAIL("%d reference tokens, Ideogram 4.6 takes at most 20480", ntok);
  }
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    init.C = 128;
    if (is_value(J)) {
      auto v = latent_value(J, "ideogram");
      if (v->w != lw || v->h != lh) FAIL("init latent is %dx%d, the output is %dx%d", v->w * 16, v->h * 16, W, H);
      init.x0 = v->x;
    } else {
      RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = ideo_latent(vae_path, im, 2, ev);
    }
    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw, lh);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  std::vector<float> guide;
  if (!control.is_null()) {
    const json& J = control.at("image");
    const RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
    if (im.w != W || im.h != H) FAIL("a control picture of %dx%d for one of %dx%d", im.w, im.h, W, H);
    guide = ideo_guide(vae_path, im, control.value("invert", false), ev);
  }
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const size_t per_row = 150000;  // stacked-pass scratch per row (estimate; KORAT_BATCH_MEM=1 measures)
  const int R = (int)(refs.size() / IdeogramDiT::CREF);
  const int rows_c = T + cond_c.L + R, rows_u = use_cfg ? T + tu.second.L + R : 0, rows = rows_c + rows_u;
  const Accel accel = parse_accel(job);
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, std::max(rows_c, rows_u), D); };
  std::vector<LoraSpec> in = loras.specs_first();  // the weights' LoRAs now
  std::function<void()> weights;
  {
    // the sampling phase's; the VAE decode's beyond its passes' made ahead from the text encoder (as in generate_qwen)
    const size_t pass = (size_t)rows * per_row * (net_path.empty() ? 1 : 3);  // (a net's two streams beside the model's)
    size_t reserve = pass + (size_t)std::max(cond_c.L, tu.second.L) * 53248 * 10 + cache_bytes(ideo_.loaded() ? ideo_.dim() : 4608) + (1536ull << 20);
    const size_t full = reserve - pass + std::max(pass, decode_room(kFlux2Decode, W, H));
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, pass_work(max_batch_rows_, per_row) + (1536ull << 20));
    // a net's blocks beside the model's: each has its share of the card, the rest comes from RAM block by block
    rounds_dit.emplace(dit_p.free);
    if (!net_path.empty() && !(ideo_net_.loaded() && ideo_net_.path() == net_path)) {
      ideo_net_.unload();
      size_t own = 0;
      const SafeTensors st(dit_path);
      for (auto& kv : st.all()) own += stored_gpu_bytes(st, kv.first, kv.second);
      const size_t room = dev().total_mem > full + (1ull << 30) ? dev().total_mem - full - (1ull << 30) : 0;
      const size_t share = std::min(net_bytes, (size_t)((double)room * net_bytes / (net_bytes + own)));
      ensure_ideogram(dit_path, dit_conv, dit_p.a, in, loras.dynamic, reserve + share, full > reserve ? full - reserve : 0);
      ideo_net_.load(net_path, dit_conv.whole(), reserve);
    } else {
      ensure_ideogram(dit_path, dit_conv, dit_p.a, in, loras.dynamic, reserve, full > reserve ? full - reserve : 0);
    }
    weights = [&, reserve, full] { ensure_ideogram(dit_path, dit_conv, dit_p.a, in, loras.dynamic, reserve, full > reserve ? full - reserve : 0); };
    if (!net_path.empty()) {
      vram_.fit(ideo_net_.weights(), reserve, "ideogram", "Ideogram ControlNet", full > reserve ? full - reserve : 0);
      ideo_net_.set_act(dit_p.a ? *dit_p.a : ideo_net_.native_act());
    }
  }
  if (ntaps * (te_hidden ? te_hidden : ideo_.text_features() / ntaps) != ideo_.text_features())
    FAIL("%d taps of %d features, the DiT takes %d text features", ntaps, te_hidden, ideo_.text_features());
  if (cond_c.emb.size() != (size_t)cond_c.L * ideo_.text_features())
    FAIL("text features %zu per token, the DiT takes %d", cond_c.emb.size() / cond_c.L, ideo_.text_features());
  if (use_cfg && tu.second.emb.size() != (size_t)tu.second.L * ideo_.text_features()) FAIL("the negative prompt's text features do not fit the DiT");
  const BlockActs act = ideo_.act();
  timings["dit_mode"] = ideo_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // ---- schedule: sigma = 1 - t (t = 0 noise, 1 clean) ----
  std::vector<float> times;  // the official float32 t of each sigma (1 - (1 - t) is not always t in float)
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    const int steps = job.value("steps", 12);
    const double mu = job.value("mu", 1.25), sd = job.value("std", 2.25), al = job.value("alpha", 0.25);
    return denoise_tail(steps, init.on ? init.denoise : 1.f, [&](int n) {
      times = ideogram_times(n, H, W, mu, sd, al);
      std::vector<float> s;
      for (float tv : times) s.push_back(1.f - tv);
      return s;
    });
  });
  auto time_of = [&](float sigma) {
    for (size_t i = 0; i < times.size(); i++)
      if (1.f - times[i] == sigma) return times[i];
    return 1.f - sigma;
  };
  // ---- its parts: which LoRAs work in a step (this model's time shift is 1) ----
  struct Phase {
    std::string key;
    std::vector<float> strengths;
    std::shared_ptr<IdeoCond> pc, pu;
    std::vector<std::shared_ptr<IdeoCond>> pr;  // the regions' prompts
    const std::vector<float>* per_request() const { return strengths.empty() ? nullptr : &strengths; }
  } phase;
  auto phase_at = [&](float sigma) {
    Phase p;
    p.strengths = loras.at(sigma, 0);
    p.key = ideo_key_ + "|a=" + act.name() + "|s=" + strengths_key(p.strengths);
    return p;
  };
  auto cond_key = [&](const Phase& p, const std::string& text) { return p.key + "#" + text + "#" + rkey + strf("#%dx%d", lw, lh); };
  auto prune = [&](const Phase& p) {
    std::vector<std::string> keep{cond_key(p, ck), use_cfg ? cond_key(p, tu.first) : std::string()};
    for (auto& r : tr) keep.push_back(cond_key(p, r.first));
    ideo_conds_.remove_if([&](const IdeoCondEntry& e) { return e.c.use_count() == 1 && !region_key(keep, e.key); });
  };
  prune(phase_at(sigmas[0]));
  {
    size_t more = 0;
    for (auto& r : tr) more += (size_t)(r.second.L + R) * ideo_.dim() * 4 + (size_t)T * 128 * 8;
    const size_t resident = more + (size_t)(cond_c.L + R + (use_cfg ? tu.second.L + R : 0)) * ideo_.dim() * 4 + (size_t)rows * 512 + (size_t)T * 128 * 4 * 8 +
                            cache_bytes(ideo_.dim());
    const int busy = rows * (net_path.empty() ? 1 : 3);
    wait_vram(g, resident, busy, per_row, decode_room(kFlux2Decode, W, H));
    job_rows = busy;
  }
  ideo_.set_act(act);
  auto prepared = [&](const Phase& ph, const std::string& text, const Cond& c) {
    const std::string key = cond_key(ph, text);
    for (auto& e : ideo_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    DBuf drefs = R ? upload(refs) : DBuf();
    std::shared_ptr<IdeoCond> p;
    with_room("conditioning", &ideo_.weights(), [&] {
      p = std::make_shared<IdeoCond>();
      ideo_.prepare_cond(demb.as<float>(), c.L, ntaps, R ? drefs.as<float>() : nullptr, ref_grids, lh, lw, *p, ph.per_request());
    });
    ideo_conds_.push_back({key, p});
    return p;
  };
  auto enter = [&](float sigma) {  // under the GPU lock
    if (loras.swaps() && loras.specs_at(sigma, 0) != in) {
      phase = Phase();
      in = loras.specs_at(sigma, 0);
      weights();
    }
    Phase p = phase_at(sigma);
    if (p.key == phase.key) return;
    phase = Phase();
    prune(p);
    p.pc = prepared(p, ck, cond_c);
    if (use_cfg) p.pu = prepared(p, tu.first, tu.second);
    for (auto& r : tr) p.pr.push_back(prepared(p, r.first, r.second));
    phase = std::move(p);
  };

  enter(sigmas[0]);
  std::vector<int> pr_rows;
  for (auto& r : tr) pr_rows.push_back(T + r.second.L + R);
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  t.reset();
  SamplerParams smp;
  smp.sampler = job.value("sampler", "euler");
  smp.eta = job.value("eta", 1.f);
  uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> x((size_t)T * 128);
  rng.normal(x.data(), x.size());  // the official sampler starts from unscaled noise at t = t_min (sigma ~ 1)
  if (init.on) init.start(x, sigmas[0]);
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto wr = [&](const std::string& n, const std::vector<float>& v) {
      FILE* fp = fopen(strf("%s/%s", dd, n.c_str()).c_str(), "wb");
      fwrite(v.data(), 4, v.size(), fp);
      fclose(fp);
    };
    wr("ideo_taps.f32", cond_c.emb);
    if (R) wr("ideo_refs.f32", refs);
    wr("ideo_noise.f32", x);
    wr("ideo_sigmas.f32", sigmas);
  }
  auto dx = std::make_unique<DBuf>((size_t)T * 128 * 4);
  auto dv = std::make_unique<DBuf>((size_t)T * 128 * 4);
  std::unique_ptr<DBuf> dvu;
  if (use_cfg) dvu = std::make_unique<DBuf>((size_t)T * 128 * 4);
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("a=%s%s", act.name().c_str(), dit_p.free ? "|free" : "");
  std::vector<float> v, vu;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  cfg.fit((int)sigmas.size() - 1);
  Guidance cfg_way = Guidance::of(job);
  std::unique_ptr<FittedSteps> fitted;
  if (job.contains("fitted") && job["fitted"].is_object()) {
    const std::vector<float> own = ideogram_times(FittedSteps::kSteps, H, W, 1.25, 2.25, 0.25);
    bool same = sigmas.size() == own.size() && !init.on && !use_cfg && smp.sampler == "euler";
    for (size_t i = 0; same && i < own.size(); i++) same = fabsf(1.f - own[i] - sigmas[i]) <= 0.01f;
    if (!same) FAIL("the fast sampler's jumps were fitted to %d Euler steps of Ideogram 4.6's own schedule from noise, without guidance", FittedSteps::kSteps);
    fitted = std::make_unique<FittedSteps>(job["fitted"].at("path").get<std::string>(), job["fitted"].value("runs", "6"), lh, lw, R > 0);
  }
  const int all_steps = (int)sigmas.size() - 1;
  IdeoNet net;
  DBuf dguide;
  int first = 0, last = 0;                     // of the steps it works in, [first, last)
  if (!net_path.empty()) {
    if (fitted) FAIL("the fast sampler's jumps were fitted without a control net");
    dguide = upload(guide);
    net.net = &ideo_net_, net.guide = dguide.as<float>();
    first = std::max(0, (int)ceil(control.value("start", 0.0) * all_steps - 1e-4)), last = std::min(all_steps, (int)ceil(control.value("end", 1.0) * all_steps - 1e-4));
  }
  auto net_at = [&](int step) -> const IdeoNet* {
    if (!net.net || step < first || step >= last) return nullptr;
    net.strength = control.value("strength", 1.24f);
    if (control.value("fade", false) && last - first > 1) net.strength *= (float)(0.2 + 0.4 * (1 + cos(M_PI * (step - first) / (last - 1 - first))));
    return net.strength != 0.f ? &net : nullptr;
  };
  RegionPasses<IdeogramDiT::Item, IdeoCond> others{regions, sigmas, (size_t)T, 128, phase.pr, pr_rows};
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    const int step = AccelRun::step_of(sigmas, sigma);
    if (fitted && !fitted->evaluates(step)) { x0 = fitted->last(); return; }
    if (phase_at(sigma).key != phase.key || (loras.swaps() && loras.specs_at(sigma, 0) != in)) {  // a LoRA comes or goes
      std::unique_lock<std::timed_mutex> own(gpu_mu_);
      others.c.clear();
      enter(sigma);
      others.c = phase.pr;
      ac.cache.invalidate();
    }
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg && cfg.on(AccelRun::step_of(sigmas, sigma)));
    EvalReq r;
    r.family = 3; r.key = bkey; r.free = dit_p.free; r.act = act; r.x = &xin; r.dx = dx->as<float>();
    IdeogramDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.t = time_of(sigma); it.c = phase.pc.get(); it.strengths = phase.per_request();
    it.v_out = dv->as<float>();
    it.net = net_at(step);
    if (it.net) r.key += "|net";              // (a pass with a net keeps no step cache: not in one with jobs that do)
    it.cache = it.net ? nullptr : ac.cache_ptr(); it.cache_pass = 0;
    r.ideo.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows_c;
    others.add(r, r.ideo, it, sigma);
    if (gm == AccelRun::Full) {
      IdeogramDiT::Item u = it;
      u.c = phase.pu.get(); u.v_out = dvu->as<float>(); u.cache_pass = 1;
      r.ideo.push_back(u); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
      r.rows += rows_u;
    }
    eval(r);
    wait_ms += r.wait_ms;
    others.mix(v);
    if (use_cfg) cfg_way.combine_onward(ac, gm, cfg[AccelRun::step_of(sigmas, sigma)], v, vu, xin.data(), sigma, step, (int)(v.size() / T));
    for (size_t k = 0; k < v.size(); k++) x0[k] = xin[k] + sigma * v[k];
    if (fitted) x0 = fitted->mix(step, xin, std::vector<float>(x0));
  };
  Timer step_t;
  StepCallback cb = [&](int step, int tot, const std::vector<float>& x0) {
    json e = {{"event", "step"}, {"step", step}, {"total", tot}, {"ms", step_t.ms()}};
    step_t.reset();
    if (!preview_path.empty() && (step % preview_every == 0 || step == tot)) {
      auto rgb = preview_ideo(x0, lh, lw);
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
  dvu.reset();
  dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();

  dx.reset();
  if (keep_latent) {  // "sample": the latent stays here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {"ideogram", 128, lh, lw, std::move(x)});
    timings["total_ms"] = total.ms();
    if (!others_in_flight()) device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  // ---- decode: z * scale + shift, unpatch, VAE decoder, clamp, round ----
  int uh = lh, uw = lw, one = 1;  // the size it is decoded at
  if (job.contains("upscaler") && enlarge(job["upscaler"], "ideogram", vae_path, x, one, uh, uw, ev, cancel, timings).empty()) { ev({{"event", "cancelled"}}); return; }
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = ideo_image(g, vae_path, x, uh, uw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", 16 * uw}, {"height", 16 * uh}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
