// MOSS-Image generation: Qwen3.5 text encoder -> MOSS DiT (optional reference images / colour-depth control)
// -> FLUX.2 VAE. Job fields (besides the common ones, see engine.cpp):
//   "cond" / "uncond": {"tokens": [...]}  full chat-template token ids (vision pads included for te_images); "weights": one a token, as (word:1.2) and (word:-1) have them: the picture finds a
//      word by its weight and takes one of a negative weight off (NegPiP, MossDiT::prepare_cond); left out: 1 each
//   "te_images": [{path, w, h}]           images seen by the text encoder's vision tower (ai-toolkit edit LoRAs)
//   "images": [{path, w, h}]              reference images for the VAE (edit LoRAs), already sized by the server
//   "ref_mode": none | isolated | isolated_text_start | in_sequence
//   "image_strength": attention multiplier of the text encoder's image tokens (1 = unchanged)
//   "control": {"color": {path,w,h}, "depth": {...}, "strength", "start", "end"}  colour / depth adapter maps
//   "snapref": {"path", "mode": auto | cs | char | style | duo | mix, "refs": [{path, w, h}], "strength" (1), "fidelity" (1)}: reference pictures by a SnapRef adapter (snapref-moss/1); a
//      picture with transparency is read where it is not transparent. Beside no other reference
//   "controls": ControlNet-LLLite files (pipeline/controls.h)
//   "shift" (5), "scheduler" ("moss" = official grid), "cfg" ("cfgs": one a step, as every family's: engine_util.h StepCfg), "uncond_skip" ([22]), "slg": {layers, scale, start, end}
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/controls.h"
#include "pipeline/dit_controls.h"
#include "pipeline/engine_util.h"
#include "pipeline/guidance.h"
#include "pipeline/regions.h"
#include "runtime/sched/peak.h"

namespace korat {

#include "pipeline/preview_moss.inc"

// preview at 1/8 resolution: packed (c, dy, dx) channels unpacked, each pixel through its slot's map
std::vector<uint8_t> Engine::preview_rgb_flux2(const std::vector<float>& x0, int h, int w) {
  const int W2 = 2 * w;
  std::vector<uint8_t> rgb((size_t)4 * h * w * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
          const float* t = x0.data() + ((size_t)y * w + x) * 128;
          const int s = dy * 2 + dx;
          for (int c = 0; c < 3; c++) {
            float v = kMossRgbBias[s][c];
            for (int k = 0; k < 32; k++) v += t[k * 4 + s] * kMossRgb[s][k][c];
            v = std::min(1.f, std::max(-1.f, v));
            rgb[(((size_t)(2 * y + dy)) * W2 + 2 * x + dx) * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
          }
        }
  return rgb;
}

std::string strengths_key(const std::vector<float>& s);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

void Engine::ensure_fvae(const std::string& path) {
  if (fvae_.serves(path)) return;
  make_room((sched::free_rounding() ? 1300ull : 900ull) << 20, "fvae");
  fvae_.load(path);
}

std::pair<std::string, Engine::Cond> Engine::moss_text(const std::string& te_path, const StagePrec& te_p,
                                                       const StagePrec& vis_p, const std::vector<int>& ids,
                                                       const std::vector<RGBAImage>& te_imgs, const std::string& te_key,
                                                       const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  const std::string ck = "moss|" + te_path + "|" + stage_key(te_p) + (te_imgs.empty() ? "" : "|v:" + stage_key(vis_p)) + "|" +
                         hex(fnv(ids.data(), ids.size() * 4)) + "|" + te_key;
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    if (ids.empty()) FAIL("empty token list");
    ensure_te(te_path, te_p, vis_p, false, !te_imgs.empty());
    if (!te_.cfg().hybrid) LOGW("MOSS-Image expects the Qwen3.5-9B text encoder; %s is not a Qwen3.5 checkpoint", te_path.c_str());
    std::vector<VLImage> vl;
    for (auto& im : te_imgs) {
      VLImage v;
      v.w = im.w; v.h = im.h;
      v.rgb.resize((size_t)im.w * im.h * 3);
      for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
        const int a = im.px[i * 4 + 3];
        for (int ch = 0; ch < 3; ch++) v.rgb[i * 3 + ch] = (uint8_t)((im.px[i * 4 + ch] * a + 255 * (255 - a) + 127) / 255);
      }
      vl.push_back(std::move(v));
    }
    DBuf hbuf;
    with_room("text encoder", &te_.weights(), [&] { hbuf = te_.encode(ids, vl, true); });
    const int Hd = te_.cfg().hidden;
    if (Hd != MossDiT::TXT) FAIL("text encoder hidden size %d, MOSS-Image needs %d", Hd, MossDiT::TXT);
    Cond out;
    out.emb = download<float>(hbuf.get(), ids.size() * Hd);
    out.L = (int)ids.size();
    cond_cache_[ck] = std::move(out);
    timings["te_mode"] = te_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<float> Engine::flux2_encode(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev) {
  const VaePhase rounds;
  const std::string k = vae_key(vae_path) + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_fvae(vae_path);
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    DBuf l;
    with_room("VAE encode", nullptr, [&] { l = fvae_.encode(im.px.data(), im.h, im.w); });
    lat_cache_[k] = download<float>(l.get(), (size_t)(im.h / 16) * (im.w / 16) * 128);
  }
  return lat_cache_.at(k);
}

std::vector<uint8_t> Engine::flux2_decode(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path,
                                          const std::vector<float>& x, int lh, int lw) {
  ensure_fvae(vae_path);
  DBuf dx((size_t)lh * lw * 128 * 4);
  h2d(dx.get(), x.data(), x.size() * 4);
  // a phase of its own: its room was made ahead (ensure_*'s `ahead`); short of it, from the weights not running now
  vram_.phase_room(decode_room(kFlux2Decode, lw * 16, lh * 16), "fvae", "VAE decode");
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  const size_t mbase = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
  std::vector<uint8_t> img;
  for (int attempt = 1;; attempt++) {
    try {
      std::optional<RoomScope> room;
      if (attempt <= 2) room.emplace();  // then with whatever the driver hands out
      const sched::PeakTight tight(attempt);
      img = fvae_.decode(dx.as<float>(), lh, lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, decode_room(kFlux2Decode, lw * 16, lh * 16), "fvae");
    }
  }
  if (mem_log) {
    const size_t pk = scratch_peak_reset() - mbase;
    LOGI("vae decode %dx%d: scratch peak %.0f MiB (%.0f B / pixel)", lw * 16, lh * 16, pk / 1048576.0, (double)pk / ((double)lw * 16 * lh * 16));
  }
  return img;
}

void Engine::ensure_moss(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                         const std::vector<MossDiT::LoraSpec>& loras, size_t reserve, size_t ahead, bool lites, bool dyn) {
  dyn |= lora_dynamic_;
  dit_reserve_ = reserve + ahead;  // what the job keeps free when it starts (the text encoder leaves it)
  bool load = !(moss_.loaded() && moss_.path() == path &&
                conv_serves(moss_.conv(), conv, moss_.weight_type(), moss_.native_act()));
  if (!load && moss_.lora_needs_reload(loras, dyn)) {
    LOGI("MOSS DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(moss_.weights(), reserve, "moss", "MOSS DiT", ahead);
  }
  if (load) {
    if (moss_.loaded()) { moss_.unload(); moss_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("layers.") != std::string::npos)
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    moss_.expect_loras(loras);
    drop_moss_caches();
    make_room(need + reserve + ahead, "moss");
    moss_.load(path, conv, reserve + ahead);  // (not into the decode's room: as fit)
    vram_.fit(moss_.weights(), reserve, "moss", "MOSS DiT", ahead);  // the VAE decode's room from the text encoder
  }
  moss_.set_act({act ? *act : moss_.native_act(), conv.by});
  moss_.set_attn8(attn8);
  moss_.set_loras(loras, dyn, lites);
  std::string key = path + "|" + wconv_name(conv) + (dyn ? "|dyn" : "");
  for (auto& l : loras) key += lora_key(l);
  if (key != moss_key_) drop_moss_caches();
  moss_key_ = key;
}

void Engine::prune_moss(const std::vector<std::string>& keep_conds, const std::string& keep_rkv) {
  moss_conds_.remove_if([&](const MossCondEntry& e) {
    return e.c.use_count() == 1 && std::find(keep_conds.begin(), keep_conds.end(), e.key) == keep_conds.end();
  });
  moss_rkv_.remove_if([&](const RefKVEntry& e) { return e.kv.use_count() == 1 && e.key != keep_rkv; });
}


void Engine::generate_moss(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  // (a "sample" job with conditionings, references and init as values needs no text encoder, and no VAE when it
  // keeps its latent)
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  std::vector<SnapReader> snap;
  const json SR = job.contains("snapref") && job["snapref"].is_object() ? job["snapref"] : json::object();
  const float ref_strength = SR.value("strength", 1.f), fidelity = std::min(1.f, std::max(0.f, SR.value("fidelity", 1.f)));
  if (SR.contains("refs") && !SR["refs"].empty() && ref_strength != 0.f) snap = snap_moss(SR.at("path").get<std::string>(), SR.value("mode", "auto"), (int)SR["refs"].size());
  // (an adapter's LoRAs work on some rows and not on others: every LoRA is a branch then)
  const TimedLoras own = timed_loras(M, lora_dynamic_ || !snap.empty());
  // what the model holds: the job's own and what the adapter draws with, whose strengths are 0 but in what a reader's queries and outputs are made with
  auto all_loras = [&](std::vector<LoraSpec> l) {
    for (auto& r : snap) l.push_back(r.draw);
    return l;
  };
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault), vis_p = parse_stage(P, "vision", kAutoDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const StepCfg cfg = parse_cfg(job, 3.f, false);
  const float shift = job.value("shift", 5.f);
  const std::string mode_s = job.value("ref_mode", std::string("none"));
  MossDiT::RefMode mode = MossDiT::RefMode::None;
  if (mode_s == "isolated") mode = MossDiT::RefMode::Isolated;
  else if (mode_s == "isolated_text_start") mode = MossDiT::RefMode::IsolatedTextStart;
  else if (mode_s == "in_sequence") mode = MossDiT::RefMode::InSequence;
  else if (mode_s != "none") FAIL("unknown ref_mode %s", mode_s.c_str());
  const float image_strength = job.value("image_strength", 1.f);

  std::string wkey = "moss|" + dit_path + "|" + wconv_name(dit_conv) + own.key + alone(own.swaps()) + lites_key(job) + (snap.empty() ? "" : "|snap:" + SR.at("path").get<std::string>() + "|" + SR.value("mode", "auto"));
  if (has_lites(job)) wkey += "|s=" + strengths_key(own.strengths);  // (their part of the products holds the LoRAs)
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // a reference: a picture (VAE-encoded here) or a latent value
  struct RefIn {
    RGBAImage im;
    std::shared_ptr<const LatentVal> val;
  };
  auto load_list = [&](const char* key, std::vector<RefIn>& out, std::string& hkey) {
    if (!job.contains(key)) return;
    for (auto& im : job[key]) {
      if (is_value(im)) {
        auto v = latent_value(im, "flux2");
        hkey += "v" + hex(fnv(v->x.data(), v->x.size() * 4, v->w * 31 + v->h)) + ",";
        out.push_back({RGBAImage(), std::move(v)});
        continue;
      }
      out.push_back({load_rgba(im.at("path").get<std::string>(), im.at("w").get<int>(), im.at("h").get<int>()), nullptr});
      const RGBAImage& b = out.back().im;
      hkey += hex(fnv(b.px.data(), b.px.size(), b.w * 31 + b.h)) + ",";
    }
  };
  std::vector<RefIn> refs_img, te_in;
  std::string ref_key, te_key;
  load_list("images", refs_img, ref_key);
  load_list("te_images", te_in, te_key);
  std::vector<RGBAImage> te_imgs;
  for (auto& r : te_in) {
    if (r.val) FAIL("te_images are pictures, not latents");
    te_imgs.push_back(std::move(r.im));
  }
  if (mode == MossDiT::RefMode::None && !refs_img.empty()) {
    LOGW("reference images given without a ref_mode; using isolated (ai-toolkit kv_cache) layout");
    mode = MossDiT::RefMode::Isolated;
  }
  if (mode != MossDiT::RefMode::None && refs_img.empty()) mode = MossDiT::RefMode::None;

  // ---- text encoder (Qwen3.5, final-normed last hidden states of every token) ----
  Timer t;
  // a conditioning: tokens encoded here, or a text value
  struct TextIn {
    std::string key;
    Cond c;
    std::vector<int> tokens;
    bool te_images = false;
  };
  auto text_in = [&](const json& cj) -> TextIn {
    if (is_value(cj)) {
      auto v = cond_value(cj, "moss");
      return {v->key, v->c, v->tokens, v->te_images};
    }
    std::vector<int> ids = cj.at("tokens").get<std::vector<int>>();
    auto r = moss_text(te_path, te_p, vis_p, ids, te_imgs, te_key, ev, timings);
    r.second.weights = token_weights(cj, ids.size());
    return {r.first, std::move(r.second), std::move(ids), !te_imgs.empty()};
  };
  const TextIn tc = text_in(job.at("cond"));
  const bool has_uncond = job.contains("uncond") && !job["uncond"].is_null();
  const bool use_cfg = cfg.on() && has_uncond;
  const TextIn tu = use_cfg ? text_in(job.at("uncond")) : TextIn();
  const std::string& ck = tc.key;
  const std::string& uk = tu.key;
  const Regions regions = Regions::of(job, lh, lw, false);
  std::vector<TextIn> tr;
  for (auto& r : regions.all) tr.push_back(text_in(r.cond));
  const Cond& cond_c = tc.c;
  const Cond& cond_u = tu.c;
  while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // text-token attention bias: log(image_strength) on the vision tokens
  auto text_bias = [&](const TextIn& c) {
    std::vector<float> b;
    if (image_strength == 1.f || !c.te_images) return b;
    const float lb = image_strength > 0.f ? logf(image_strength) : -1e4f;
    const int img_tok = te_.loaded() ? te_.cfg().image_token : 248056;
    for (int tok : c.tokens) b.push_back(tok == img_tok ? lb : 0.f);
    return b;
  };

  // ---- VAE: reference latents, control maps ----
  t.reset();
  auto vae_latent = [&](const RGBAImage& im) -> std::vector<float> { return flux2_encode(vae_path, im, ev); };
  std::vector<std::vector<float>> ref_lat;
  std::vector<std::pair<int, int>> ref_hw;
  for (auto& r : refs_img) {
    if (r.val) {
      ref_lat.push_back(r.val->x);
      ref_hw.push_back({r.val->h, r.val->w});
      continue;
    }
    ref_lat.push_back(vae_latent(r.im));
    ref_hw.push_back({r.im.h / 16, r.im.w / 16});
  }
  std::vector<float> ctrl;  // [T, 256] colour | depth
  float ctrl_strength = 0.f, ctrl_start = 0.f, ctrl_end = 1.f;
  bool have_ctrl = false;
  if (job.contains("control") && job["control"].is_object()) {
    const json& C = job["control"];
    ctrl_strength = C.value("strength", 1.f);
    ctrl_start = C.value("start", 0.f);
    ctrl_end = C.value("end", 1.f);
    ctrl.assign((size_t)T * 256, 0.f);
    for (int k = 0; k < 2; k++) {
      const char* name = k == 0 ? "color" : "depth";
      if (!C.contains(name) || C[name].is_null()) continue;
      std::vector<float> l;
      if (is_value(C[name])) {
        auto v = latent_value(C[name], "flux2");
        if (v->w != lw || v->h != lh) FAIL("%s map is %dx%d, the output is %dx%d", name, v->w * 16, v->h * 16, W, H);
        l = v->x;
      } else {
        RGBAImage im = load_rgba(C[name].at("path").get<std::string>(), C[name].at("w").get<int>(), C[name].at("h").get<int>());
        if (im.w != W || im.h != H) FAIL("%s map is %dx%d, the output is %dx%d", name, im.w, im.h, W, H);
        l = vae_latent(im);
      }
      for (int i = 0; i < T; i++)
        for (int c = 0; c < 128; c++) ctrl[(size_t)i * 256 + k * 128 + c] = l[(size_t)i * 128 + c] * ctrl_strength;
      have_ctrl = true;
    }
  }
  // img2img / inpainting: the init image's latent and the per-token mask
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    init.C = 128;
    if (is_value(J)) {
      auto v = latent_value(J, "flux2");
      if (v->w != lw || v->h != lh) FAIL("init latent is %dx%d, the output is %dx%d", v->w * 16, v->h * 16, W, H);
      init.x0 = v->x;
    } else {
      RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = vae_latent(im);
    }
    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw, lh);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  int R = 0;
  for (auto& hw : ref_hw) R += hw.first * hw.second;
  const bool iso = mode == MossDiT::RefMode::Isolated || mode == MossDiT::RefMode::IsolatedTextStart;
  const size_t kv_row = (size_t)MossDiT::D * 2 * 2 * 42;
  const size_t per_row = 84000;  // measured stacked-pass scratch ~75 KiB per row (KORAT_BATCH_MEM=1)
  const int Rin = mode == MossDiT::RefMode::InSequence ? R : 0;
  const int rows_c = T + cond_c.L + Rin, rows_u = use_cfg ? T + cond_u.L + Rin : 0;
  // evaluation rows: cond + uncond (+ a guidance pass of the cond rows when SLG is on)
  const bool slg_on = job.contains("slg") && job["slg"].is_object() && job["slg"].value("scale", 0.f) > 0.f;
  const int rows = rows_c + rows_u + (slg_on ? rows_c : 0);
  const Accel accel = parse_accel(job);
  const size_t cache_bytes = AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, std::max(rows_c, rows_u), MossDiT::D);
  std::vector<LoraSpec> in = own.specs_first();  // the weights' LoRAs now
  std::function<void()> weights;
  {
    const int Mrows = std::max(rows_c, rows_u);
    // the sampling phase's; the VAE decode's beyond its passes' made ahead from the text encoder (as in generate_qwen)
    const size_t pass = (size_t)Mrows * per_row;
    size_t reserve = pass + (iso ? (size_t)R * (kv_row + per_row) : 0) + cache_bytes + (1536ull << 20);
    const size_t full = reserve - pass + std::max(pass, decode_room(kFlux2Decode, W, H));
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, pass_work(max_batch_rows_, per_row) + (1536ull << 20));
    rounds_dit.emplace(dit_p.free);
    weights = [&, reserve, full] { ensure_moss(dit_path, dit_conv, dit_p.a, dit_p.attn8, all_loras(in), reserve, full > reserve ? full - reserve : 0, has_lites(job), own.dynamic); };
    weights();
  }
  // ---- SnapRef: what each reader makes of its pictures, for the prompt's length (and the negative one's, by 1 - fidelity), kept for the next request ----
  const bool both = !snap.empty() && use_cfg && fidelity < 1.f;
  std::vector<std::vector<float>> lat;
  std::vector<std::pair<int, int>> size;
  std::vector<std::vector<char>> keep;
  std::string pics;
  size_t read_rows = 0;
  if (!snap.empty()) {
    if (iso || Rin) FAIL("SnapRef reads its pictures by itself: no other references beside it");
    for (auto& r : SR["refs"]) {
      RGBAImage im = load_rgba(r.at("path").get<std::string>(), r.at("w").get<int>(), r.at("h").get<int>());
      if (im.w % 16 || im.h % 16) FAIL("a reference picture of %dx%d: sides must be multiples of 16", im.w, im.h);
      pics += "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
      // tokens of the foreground: half of their alpha and more (a picture that is not transparent: all)
      const int h = im.h / 16, w = im.w / 16;
      std::vector<char> k;
      uint8_t least = 255;
      for (size_t i = 3; i < im.px.size(); i += 4) least = std::min(least, im.px[i]);
      if (least < 250) {
        k.resize((size_t)h * w);
        for (int y = 0; y < h; y++)
          for (int x = 0; x < w; x++) {
            int sum = 0;
            for (int i = 0; i < 256; i++) sum += im.px[((size_t)(y * 16 + i / 16) * im.w + x * 16 + i % 16) * 4 + 3];
            k[(size_t)y * w + x] = sum * 2 >= 255 * 256;
          }
      }
      for (size_t i = 0; i < im.px.size(); i += 4) {
        const int a = im.px[i + 3];
        for (int c = 0; c < 3; c++) im.px[i + c] = (uint8_t)((im.px[i + c] * a + 255 * (255 - a) + 127) / 255);
        im.px[i + 3] = 255;
      }
      lat.push_back(flux2_encode(vae_path, im, ev)), size.push_back({h, w}), keep.push_back(std::move(k));
    }
    for (auto& r : snap)
      for (int k : r.pictures) read_rows += (size_t)size[k].first * size[k].second;
  }
  auto read_refs = [&](const std::vector<float>& mine, std::vector<std::shared_ptr<MossRead>>& read_c, std::vector<std::shared_ptr<MossRead>>& read_u) {
    const std::string base = moss_key_ + pics + "|" + strengths_key(mine) + strf("|%s|%d|%g", moss_.act().name().c_str(), (int)dit_p.attn8, ref_strength);
    bool changed = false;
    std::vector<DBuf> dev;
    for (size_t i = 0; i < snap.size(); i++) {
      std::vector<LoraSpec> rl = in;
      std::vector<float> rs = mine;
      rl.push_back(snap[i].read), rs.push_back(1.f);
      bool on = false;
      for (int side = 0; side < (both ? 2 : 1); side++) {
        const int L = side ? cond_u.L : cond_c.L;
        const float gain = ref_strength * (side ? 1.f - fidelity : 1.f);
        const std::string key = base + strf("|%zu|%d|%g", i, L, gain);
        std::shared_ptr<MossRead> r;
        for (auto& e : moss_reads_)
          if (e.first == key) r = e.second;
        if (!r) {
          ev({{"event", "stage"}, {"stage", "prefix"}});
          if (!on) moss_.set_loras(rl, true), on = changed = true;
          if (dev.empty())
            for (auto& l : lat) dev.push_back(upload(l));
          std::vector<MossDiT::ReadIn> in;
          for (int k : snap[i].pictures) in.push_back({{dev[k].as<float>(), size[k].first, size[k].second}, keep[k]});
          std::vector<float> lam = snap[i].lam;
          for (float& v : lam) v *= gain;
          r = std::make_shared<MossRead>();
          with_room("reference pictures", &moss_.weights(), [&] { moss_.read_refs(in, snap[i].step, (float)L, snap[i].role, lam, &rs, *r); });
          moss_reads_.push_front({key, r});
        }
        (side ? read_u : read_c).push_back(r);
      }
    }
    if (changed) moss_.set_loras(all_loras(in), true, has_lites(job));
    for (auto it = moss_reads_.begin(); it != moss_reads_.end();) it = it->second.use_count() == 1 ? moss_reads_.erase(it) : std::next(it);
  };
  const LiteInputs lites = lite_inputs(job, W, H, shift);
  const BlockActs act = moss_.act();
  const bool attn8 = dit_p.attn8;
  std::vector<float> all_on = own.strengths;
  if (own.dynamic) all_on.resize(all_on.size() + snap.size(), 0.f);
  const int cin = moss_.in_channels_for(all_on.empty() ? nullptr : &all_on);
  if (have_ctrl && cin == MossDiT::CIN)
    FAIL("colour / depth maps need the MOSS-Image colour-depth control LoRA (it widens the latent input)");
  timings["dit_mode"] = moss_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // ---- schedule ----
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    const int steps = job.value("steps", 50);
    const std::string sched = job.value("scheduler", std::string("moss"));
    return denoise_tail(steps, init.on ? init.denoise : 1.f, [&](int n) {
      std::vector<float> sg;
      if (sched == "moss") {
        sg = moss_sigmas(n, shift);
        sg.push_back(0.f);
      } else {
        ScheduleParams sp;
        sp.scheduler = sched;
        sp.steps = n;
        sp.mu = logf(shift);  // static shift s == exponential time shift with mu = ln s
        sp.shift_terminal = 0.f;
        sg = make_sigmas(sp, T);
      }
      return sg;
    });
  });
  // ---- its parts: which LoRAs work in a step ----
  const float mu = logf(shift);
  struct Phase {
    std::string key;
    std::vector<float> strengths;              // of all the model holds
    std::vector<std::vector<float>> q, o;      // by SnapRef's reader: the strengths its queries are made with, and what it adds to the output's projection
    std::shared_ptr<MossCond> pc, pu;
    std::vector<std::shared_ptr<MossCond>> pr;  // the regions' prompts
    std::shared_ptr<MossRefKV> rkv;
    std::vector<std::shared_ptr<MossRead>> read_c, read_u;
    int cin = 0;
    const std::vector<float>* per_request() const { return strengths.empty() ? nullptr : &strengths; }
  } phase;
  auto phase_at = [&](float sigma) {
    Phase p;
    p.strengths = own.at(sigma, mu);
    const size_t mine = p.strengths.size();
    p.strengths.resize(mine + snap.size(), 0.f);
    for (size_t i = 0; i < snap.size(); i++) {
      p.q.push_back(p.strengths), p.o.push_back(std::vector<float>(p.strengths.size(), 0.f));
      p.q[i][mine + i] = p.o[i][mine + i] = 1.f;
      // (the one behind them that is always on, LLLite's: part of the queries, no part of what is added)
      p.q[i].push_back(1.f), p.o[i].push_back(0.f);
    }
    p.key = moss_key_ + "|a=" + act.name() + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(p.strengths);
    return p;
  };
  auto cond_full_key = [&](const Phase& p, const TextIn& cj) {
    const std::vector<float> bias = text_bias(cj);
    return p.key + "#" + cj.key + strf("#%dx%d#%s#%s#%g", lw, lh, mode_s.c_str(), ref_key.c_str(), bias.empty() ? 1.f : image_strength) +
           (cj.c.weights.empty() ? "" : "#w" + hex(fnv(cj.c.weights.data(), cj.c.weights.size() * 4)));
  };
  auto rkv_key = [&](const Phase& p) { return iso ? p.key + "#" + ref_key : std::string(); };
  auto prune = [&](const Phase& p) {
    std::vector<std::string> keep{cond_full_key(p, tc), use_cfg ? cond_full_key(p, tu) : std::string()};
    for (auto& r : tr) keep.push_back(cond_full_key(p, r));
    prune_moss(keep, rkv_key(p));
  };
  prune(phase_at(sigmas[0]));
  {
    size_t resident = (size_t)(cond_c.L + cond_u.L) * MossDiT::D * 4 + (size_t)rows * 128 * 4 * 8;
    for (auto& r : tr) resident += (size_t)r.c.L * MossDiT::D * 4 + (size_t)T * 128 * 8;
    if (iso) resident += (size_t)R * kv_row;
    resident += (size_t)R * 128 * 4 + cache_bytes + lites.bytes;
    resident += read_rows * (both ? 2 : 1) * kv_row;
    wait_vram(g, resident, rows, per_row, decode_room(kFlux2Decode, W, H));
    job_rows = rows;
  }
  moss_.set_act(act);
  moss_.set_attn8(attn8);
  std::vector<DBuf> ref_dev;
  std::vector<MossRef> refs;
  for (size_t i = 0; i < ref_lat.size(); i++) {
    ref_dev.push_back(upload(ref_lat[i]));
    refs.push_back({ref_dev.back().as<float>(), ref_hw[i].first, ref_hw[i].second});
  }
  // isolated reference K/V (shared by cond and uncond)
  auto get_rkv = [&](const Phase& p) {
    std::shared_ptr<MossRefKV> rkv;
    const std::string rk = rkv_key(p);
    for (auto& e : moss_rkv_)
      if (e.key == rk) rkv = e.kv;
    if (!rkv) {
      ev({{"event", "stage"}, {"stage", "prefix"}});
      if (te_.loaded() && device_free_mem() < (size_t)R * MossDiT::D * 4 * 42 + (2ull << 30)) {
        LOGI("unloading text encoder to fit the reference K/V");
        te_.unload();
        device_trim();
      }
      with_room("reference K/V", &moss_.weights(), [&] {
        rkv = std::make_shared<MossRefKV>();
        moss_.build_ref_kv(refs, *rkv, p.per_request());
      });
      moss_rkv_.push_back({rk, rkv});
    }
    return rkv;
  };
  // prepared conditionings
  auto get_cond = [&](const Phase& p, const TextIn& cj) -> std::shared_ptr<MossCond> {
    const std::string key = cond_full_key(p, cj);
    const Cond& c = cj.c;
    for (auto& e : moss_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    std::shared_ptr<MossCond> mc;
    with_room("conditioning", &moss_.weights(), [&] {
      mc = std::make_shared<MossCond>();
      moss_.prepare_cond(demb.as<float>(), c.L, lh, lw, mode, refs, text_bias(cj), *mc, p.per_request(), c.weights);
    });
    moss_conds_.push_back({key, mc});
    return mc;
  };
  auto enter = [&](float sigma) {  // under the GPU lock
    if (own.swaps() && own.specs_at(sigma, mu) != in) {
      phase = Phase();
      in = own.specs_at(sigma, mu);
      weights();
    }
    Phase p = phase_at(sigma);
    if (p.key == phase.key) return;
    phase = Phase();
    prune(p);
    p.cin = moss_.in_channels_for(p.per_request());
    if (!snap.empty()) read_refs(own.at(sigma, mu), p.read_c, p.read_u);
    moss_.set_lites(lites.paths, p.per_request());
    if (iso) p.rkv = get_rkv(p);
    p.pc = get_cond(p, tc);
    if (use_cfg) p.pu = get_cond(p, tu);
    for (auto& r : tr) p.pr.push_back(get_cond(p, r));
    phase = std::move(p);
  };
  enter(sigmas[0]);
  std::vector<int> pr_rows;
  for (auto& r : tr) pr_rows.push_back(T + r.c.L + Rin);
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  t.reset();
  const int nsteps = (int)sigmas.size() - 1;
  std::set<int> uskip;
  for (auto& v : job.value("uncond_skip", std::vector<int>{22}))
    if (v >= 0 && v < moss_.layers()) uskip.insert(v);
  std::set<int> slg_layers;
  float slg_scale = 0.f, slg_start = 0.f, slg_stop = 1.f;
  if (job.contains("slg") && job["slg"].is_object()) {
    for (auto& v : job["slg"].value("layers", std::vector<int>{}))
      if (v >= 0 && v < moss_.layers()) slg_layers.insert(v);
    slg_scale = job["slg"].value("scale", 0.f);
    slg_start = job["slg"].value("start", 0.f);
    slg_stop = job["slg"].value("end", 1.f);
  }
  const bool use_slg = !slg_layers.empty() && slg_scale > 0.f;
  // control window in sigma (ComfyUI percent_to_sigma of a shift-s flow model)
  auto pct_sigma = [&](float p) {
    const double tt = 1.0 - p;
    return tt <= 0 ? 0.0 : shift * tt / (1 + (shift - 1) * tt);
  };
  const double ctrl_hi = pct_sigma(ctrl_start), ctrl_lo = pct_sigma(ctrl_end);

  SamplerParams smp;
  smp.sampler = job.value("sampler", "euler");
  smp.eta = job.value("eta", 1.f);
  uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> x((size_t)T * 128);
  rng.normal(x.data(), x.size());
  if (init.on) init.start(x, sigmas[0]);
  else
    for (auto& v : x) v *= sigmas[0];
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {  // inputs of the denoising loop, for the reference scripts
    auto wr = [&](const std::string& n, const std::vector<float>& v) {
      FILE* fp = fopen(strf("%s/%s", dd, n.c_str()).c_str(), "wb");
      fwrite(v.data(), 4, v.size(), fp);
      fclose(fp);
    };
    wr("moss_cond.f32", cond_c.emb);
    if (use_cfg) wr("moss_uncond.f32", cond_u.emb);
    for (size_t i = 0; i < ref_lat.size(); i++) wr(strf("moss_ref%zu_%dx%d.f32", i, ref_hw[i].first, ref_hw[i].second), ref_lat[i]);
    wr("moss_noise.f32", x);
    wr("moss_sigmas.f32", sigmas);
  }
  auto dx = std::make_unique<DBuf>((size_t)T * 128 * 4);
  auto dv = std::make_unique<DBuf>((size_t)T * 128 * 4);
  std::unique_ptr<DBuf> dvu, dvs, dctrl, dzero;
  if (use_cfg) dvu = std::make_unique<DBuf>((size_t)T * 128 * 4);
  if (use_slg) dvs = std::make_unique<DBuf>((size_t)T * 128 * 4);
  if (cin > 128) {
    if (have_ctrl) {
      std::vector<float> c2((size_t)T * (cin - 128), 0.f);
      for (int i = 0; i < T; i++)
        for (int c = 0; c < std::min(256, cin - 128); c++) c2[(size_t)i * (cin - 128) + c] = ctrl[(size_t)i * 256 + c];
      dctrl = std::make_unique<DBuf>(upload(c2));
    }
    dzero = std::make_unique<DBuf>((size_t)T * (cin - 128) * 4);
    dzero->zero();
  }
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("a=%s%s%s", act.name().c_str(), attn8 ? "|attn8" : "", dit_p.free ? "|free" : "");
  std::vector<float> v, vu, vs;
  double wait_ms = 0;
  const std::set<int> no_skip;
  AccelRun ac(accel, nsteps);
  cfg.fit(nsteps);
  Guidance guide = Guidance::of(job);
  RegionPasses<MossDiT::Item, MossCond> others{regions, sigmas, (size_t)T, 128, phase.pr, pr_rows};
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    if (phase_at(sigma).key != phase.key || (own.swaps() && own.specs_at(sigma, mu) != in)) {  // a LoRA comes or goes
      std::unique_lock<std::timed_mutex> lock(gpu_mu_);
      others.c.clear();
      enter(sigma);
      others.c = phase.pr;
      ac.cache.invalidate();
    }
    int step = 0;
    while (step < nsteps && sigmas[step] > sigma) step++;
    const AccelRun::Guide gm = ac.begin(step, use_cfg && cfg.on(step));
    const bool skip_active = slg_start <= (float)step / nsteps && (float)step / nsteps < slg_stop;
    const float* cptr = nullptr;
    if (phase.cin > 128) cptr = (have_ctrl && sigma <= ctrl_hi + 1e-6 && sigma >= ctrl_lo - 1e-6) ? dctrl->as<float>() : dzero->as<float>();
    EvalReq r;
    r.family = 1; r.key = bkey; r.free = dit_p.free; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>();
    MossDiT::Item it;
    it.x = dx->as<float>(); it.ctrl = cptr; it.h = lh; it.w = lw; it.sigma = sigma; it.c = phase.pc.get(); it.refs = &refs;
    it.rkv = phase.rkv.get(); it.strengths = phase.per_request(); it.lites = lites ? &lites.job : nullptr; it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    for (size_t k = 0; k < phase.read_c.size(); k++) it.reads.push_back({phase.read_c[k].get(), &phase.q[k], &phase.o[k]});
    r.moss.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows_c;
    others.add(r, r.moss, it, sigma);
    if (gm == AccelRun::Full) {
      MossDiT::Item u = it;
      u.c = phase.pu.get(); u.skip = skip_active ? uskip : no_skip; u.v_out = dvu->as<float>(); u.cache_pass = 1;
      u.reads.clear();
      for (size_t k = 0; k < phase.read_u.size(); k++) u.reads.push_back({phase.read_u[k].get(), &phase.q[k], &phase.o[k]});
      r.moss.push_back(u); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
      r.rows += rows_u;
    }
    const bool slg_now = use_slg && skip_active;
    if (slg_now) {
      MossDiT::Item sl = it;
      sl.skip = slg_layers; sl.v_out = dvs->as<float>(); sl.cache = nullptr;
      r.moss.push_back(sl); r.dv.push_back(dvs->as<float>()); r.v.push_back(&vs);
      r.rows += rows_c;
    }
    eval(r);
    wait_ms += r.wait_ms;
    others.mix(v);
    std::vector<float> vc;
    if (slg_now) vc = v;
    if (use_cfg) guide.combine(ac, gm, cfg[step], v, vu, xin.data(), sigma, AccelRun::step_of(sigmas, sigma), (int)(v.size() / T));
    if (slg_now) {
      if (!use_cfg) v = vs;
      for (size_t k = 0; k < v.size(); k++) v[k] += slg_scale * (vc[k] - vs[k]);
    }
    for (size_t k = 0; k < v.size(); k++) x0[k] = xin[k] - sigma * v[k];
  };
  Timer step_t;
  StepCallback cb = [&](int step, int tot, const std::vector<float>& x0) {
    json e = {{"event", "step"}, {"step", step}, {"total", tot}, {"ms", step_t.ms()}};
    step_t.reset();
    if (!preview_path.empty() && (step % preview_every == 0 || step == tot)) {
      auto rgb = preview_rgb_flux2(x0, lh, lw);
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
  refs.clear(); ref_dev.clear();
  dvu.reset(); dvs.reset(); dctrl.reset(); dzero.reset(); dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();

  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    FILE* fp = fopen(strf("%s/moss_final_latent.f32", dd).c_str(), "wb");
    fwrite(x.data(), 4, x.size(), fp);
    fclose(fp);
  }
  dx.reset();
  if (keep_latent) {  // "sample": the latent stays here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {"flux2", 128, lh, lw, std::move(x)});
    timings["total_ms"] = total.ms();
    if (!others_in_flight()) device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  int uh = lh, uw = lw, one = 1;  // the size it is decoded at
  if (job.contains("upscaler") && enlarge(job["upscaler"], "flux2", vae_path, x, one, uh, uw, ev, cancel, timings).empty()) { ev({{"event", "cancelled"}}); return; }

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = flux2_decode(g, vae_path, x, uh, uw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", 16 * uw}, {"height", 16 * uh}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
