// LTX-2.5: text rows -> audio-video DiT -> (latent upscaler -> DiT again) -> video VAE or diffusion decoder, mel decoder + vocoder, after Lightricks'
// pipelines (github.com/Lightricks/LTX-2, packages/ltx-pipelines) and diffusers' pipelines/ltx2. (LTX-2.3's files run the same way.)
// Job fields (besides the common ones, see engine.cpp). Pictures and videos: raw RGB8 frames {"path", "w", "h", "frames"} (one picture: RGBA8), at the finished video's size
// (guides: divided by their "space") or a whole number of times larger; sounds: raw fp32 {"path", "samples"}, two channels by turns at 16 kHz.
//   "models": {"dit", "vae" (encoder and convolution decoder), "decoder" (the diffusion decoder; without it the convolution one), "audio_vae",
//              "vocoder" (default: the audio_vae's file), "upscaler" (latents x 2: makes it a job of two stages),
//              "loras": [{path, strength, "sound": the strength on what makes the sound}],
//              "distilled_lora": {path, "strength" (1), "strength1": the first stage's (with guidance 0, else the same)}}
//   "cond" / "uncond": {"tokens": [...]}  the prompt for "te" (engine_ltx_text.cpp: also "te_proj"), or {"value": id}, or {"rows": <file>}: raw fp32, the video
//              stream's text rows [L][4096], then the sound's [L][2048], or {"embeddings": <safetensors>}: rows that come with a LoRA ("video_context" [1][L][4096]; its videos
//              have no sound)
//   "width", "height" (multiples of 32; two stages 64), "frames" (snapped up to 8 n + 1), "fps" (24), "rope_fps" (the same: the rate the model is told, without sound only)
//   "streams": "both" | "video" (no sound is made: IC-LoRAs for mattes) | "sound" (no pictures: "frames" / "fps" is its length)
//   ---- what the video goes by
//   "image": the first frame (= "keys" with "at" 0). (The official pipelines pass pictures through H.264 at a CRF of 18, as the training did: the caller's to do)
//   "keys": [{picture or clip, "at": frame (0), "strength" (1), "strength2" (the second stage's; the same), "guide": bool, "sound": {the clip's own, which stays with it}}]: in the video's own place (frame 0 or 1 + 8 k; a clip of 1 + 8 k frames, at 1 + 8 k: 8 k), or as a
//              guide beside it (any frame, before 0 and behind the end too). Default: at 0 and clips in place, pictures elsewhere as guides
//   "guides": [{picture or video, "strength" (1), "attention" (1), "space" (1), "every" (1), "at" (0), "hold": a still for so many frames, "mask": {"path": raw u8 [frames or 1][its H / 32][its W / 32]:
//              the part of "attention" each place has, 255 all of it, "frames": latent ones}, "slot": reference of this number of an
//              MSR LoRA, "twice": the second stage goes by it too, "own" (false): a picture at its own size (multiples of 32, 64 in two stages, 128 with "spatial" 2), else the video's / "space"}]: what an IC-LoRA works from ("space", "every": reference_downscale_factor, reference_temporal_scale_factor
//              in its metadata)
//   "source": {video, "sound": {sound}}: the video and sound the noise is laid over: with first sigmas under 1 ("denoise": this part of the schedule's steps, the last ones)
//              video to video; with "again" its other parts stay
//   "again": {"from", "to" (seconds), "video" (true), "sound" (true)}: only this span is made anew; a stream that is false stays altogether
//   "mask": {"path": raw u8 [frames or 1][H / 32][W / 32], "frames"}: 255 made anew, 0 stays ("source")
//   "sound": {sound, "still" (true)}: the video follows this sound, which stays as it is
//   "voices": [{sound, "strength", "gap" (0.04 s), "slot"}]: voices the sound is to have
//   "slots": n or [frames]: keyframes the model makes besides the video's own frames (more of a fast movement)
//   "decode_slots": bool (false; with "render" true): they stay through the second stage and the diffusion decoder goes by them (--decode-with-keyframes; the convolution decoder
//              cannot)
//   "render": {"rounds" (0), "spatial" (1)}: engine_ltx_render.cpp, the makers' path of the most detail (two stages, "models": "detailing_lora"), 1 or 2 times twice the frames
//              ("models": "time_upscaler"), and "spatial" 2: twice the size twice (multiples of 128)
//   "window": {"frames" (97), "carry" (25)}: long videos in windows, each going on from the last frames of the one before
//   ---- how it is sampled
//   "distilled": bool (default: no "uncond"): the 8 fixed sigmas, Euler ancestral, no guidance; else "steps" (30), the schedule shifted by "shift" (2.05, an exponent),
//              Euler; "sigmas", "sampler" as everywhere, also "res_2s", "euler_cfg_pp", "gradient_estimation"

//              ("distilled_lora", which it needs). The sound is the first stage's, given to the second as it is; "refine_audio": true: made anew there too
//   "guidance": {"cfg" 3, "audio_cfg" 7, "stg" 1, "stg_block" 28 or [blocks], "modality" 3, "rescale" 0.7, "audio_stg", "audio_stg_block", "audio_modality", "audio_rescale" (as the
//              picture's), "skip_step" (0: guided in every step; n: in one of n + 1)}, with "uncond" only; "identity" (0: off; "identity_start", "identity_end": guidance.h) also without: away from
//              a pass without the "voices"
//   "tile": {"height" (1024), "width" (1536), "overlap" (half of each)}: each step over tiles of the picture (pixels), for sizes the card has no room for at once
//   "accel": the step cache and the guidance's stretch (engine_util.h Accel), in each stage and window by itself; "skip_step" goes first
//   "sigmas2": the second stage's (0.909375, 0.725, 0.421875, 0); it runs without guidance
//   "tiles": false: the diffusion decoder over the whole clip whatever its size
//   "preview_path", "preview_every", "preview_vae"   a look at a step's result, by the tiny decoder (models/h3_tiny.h: taeltx2_3); the steps of all stages and windows count on
//   "output_deep": the frames as raw RGB of 16 bits as well (HDR; also of vae_decode)
//   "output_video": raw RGB8 frames, "output_audio": raw fp32 stereo; or "output_value": the latents stay here ("ltx", decoded by vae_decode). "sound_kept" in the done event: the
//              sound is the one that was given (nothing was written)
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "pipeline/guidance.h"
#include "pipeline/ltx_run.h"

namespace korat {

std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

void ltx_dump(const char* name, const std::vector<float>& v) {
  if (const char* dd = getenv("KORAT_DUMP_DIR"))
    std::ofstream(strf("%s/%s", dd, name), std::ios::binary).write((const char*)v.data(), v.size() * 4);
}

static json whole(float v) { return v == rintf(v) ? json((int)v) : json(v); }  // (24, not 24.0)

void Engine::ensure_ltx(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, int rows, size_t reserve, const std::vector<LoraSpec>& loras, bool sound_only) {
  dit_reserve_ = reserve;
  if (ltx_.dit.loaded() && ltx_.dit.path() == path && ltx_.dit.loras() == active_loras(loras) && ltx_.dit.sound_only() == sound_only && conv_serves(ltx_.dit.conv(), conv, ltx_.dit.weight_type(), ltx_.dit.native_act())) {
    vram_.fit(ltx_.dit.weights(), reserve + (ltx_.dit.weights().n_file() ? ltx_.dit.reread_room() : 0), "ltx", "LTX DiT");
  } else {
    if (ltx_.dit.loaded()) ltx_.dit.unload();
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      if (kv.first.find("transformer_blocks.") == std::string::npos || kv.first.find("connector") != std::string::npos) continue;
      if (sound_only && kv.first.find(".audio_attn") == std::string::npos && kv.first.find(".audio_ff") == std::string::npos) continue;
      const bool b16 = (t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.shape.size() == 2;
      need += b16 ? (size_t)t.numel() * conv.bits() / 8 : stored_gpu_bytes(probe, kv.first, t);
    }
    make_room(need + reserve, "ltx");
    ltx_.dit.load(path, conv, reserve, rows, loras, sound_only);
  }
  ltx_.dit.set_act({act ? *act : ltx_.dit.native_act(), conv.by});
  ltx_.dit.set_attn8(attn8);
}

// a frame from the middle of the video at a step's result, by the tiny decoder of LTX's latents, half the size this stage makes ("preview_path", "preview_every", "preview_vae")
void Engine::ltx_look(const json& job, json& e, const std::vector<float>& x0, const LtxState& s) {
  try {
    h3_tiny_.load(job["preview_vae"].get<std::string>());
    const LtxClip& c = s.clips().at(0);
    if (h3_tiny_.channels() != LtxState::ZC) FAIL("%s is the tiny decoder of other latents", h3_tiny_.path().c_str());
    const size_t one = (size_t)c.h * c.w * LtxState::ZC;
    const auto at = x0.begin() + (ptrdiff_t)(c.f / 2 * one);
    const std::vector<uint8_t> rgb = h3_tiny_.frame(std::vector<float>(at, at + (ptrdiff_t)one), c.h, c.w);
    const std::string p = job["preview_path"].get<std::string>() + strf(".%d", ++looks_);
    std::ofstream(p, std::ios::binary).write((const char*)rgb.data(), (std::streamsize)rgb.size());
    e["preview"] = p, e["preview_w"] = h3_tiny_.scale() * c.w, e["preview_h"] = h3_tiny_.scale() * c.h;
  } catch (std::exception& x) {  // (no reason to lose the video)
    LOGW("no look at this step: %s", x.what());
  }
}

// room for a stage of `work` bytes and its weights (bf16): in a file of its own, or the tensors named `part` of one that holds the whole model
void Engine::ltx_room(const std::string& path, bool loaded, size_t work, const char* what, std::initializer_list<const char*> part) {
  if (path.empty()) FAIL("this step needs LTX's %s", what);
  device_trim();
  size_t file = 0, mine = 0;
  if (!loaded) {
    SafeTensors probe(path);
    for (auto& kv : probe.all()) {
      if (kv.first.find("transformer_blocks") == std::string::npos) file += (size_t)kv.second.numel() * 2;
      for (const char* p : part)
        if (kv.first.rfind(p, 0) == 0) mine += (size_t)kv.second.numel() * 2;
    }
    if (mine) file = mine;  // (LTX-2.3 is published as one file: 8 GB besides the blocks, 0.8 of them the VAE's decoder)
  }
  if (!vram_.phase_room(file + work, "ltxvae", what)) make_room(file + work, "ltxvae");
}

// ---------------- a job ----------------
static uint64_t block_set(const json& j) {
  uint64_t s = 0;
  auto one = [&](int b) {
    if (b < 0 || b > 63) FAIL("there is no block %d", b);
    s |= uint64_t(1) << b;
  };
  if (j.is_array())
    for (const json& b : j) one(b.get<int>());
  else if (j.get<int>() >= 0) one(j.get<int>());
  return s;
}

static void read_inputs(LtxRun& r) {
  const json& job = r.job;
  auto list = [&](const char* k) { return job.contains(k) && job[k].is_array() ? job[k] : json::array(); };
  auto key = [&](const json& j) {
    LtxKey k;
    k.src = LtxFrames::of(j, "a key picture");
    k.at = j.value("at", 0);
    k.strength = j.value("strength", 1.f);
    k.strength2 = j.value("strength2", k.strength);
    if (j.contains("sound") && j["sound"].is_object()) k.sound = j["sound"].at("path").get<std::string>(), k.samples = j["sound"].at("samples").get<size_t>();
    k.guide = j.value("guide", k.at != 0 && k.src.n == 1);
    if (k.guide && k.src.n > 1 && k.src.n < 9) k.src.n = 1;
    if (!k.guide && (k.at < 0 || k.at >= r.F)) FAIL("frame %d is not in a video of %d", k.at, r.F);
    r.keys.push_back(k);
  };
  if (job.contains("image") && job["image"].is_object()) {
    json j = job["image"];
    j.erase("frames");
    key(j);
    if (r.keys[0].src.w != r.W || r.keys[0].src.h != r.H) FAIL("the first frame is %dx%d, the video %dx%d", r.keys[0].src.w, r.keys[0].src.h, r.W, r.H);
  }
  for (const json& j : list("keys")) key(j);
  for (const json& j : list("guides")) {
    LtxGuide g;
    g.src = LtxFrames::of(j, "a guide");
    g.strength = j.value("strength", 1.f);
    g.attention = j.value("attention", 1.f);
    g.space = j.value("space", 1);
    g.every = j.value("every", 1);
    g.at = j.value("at", 0);
    g.hold = j.value("hold", 0);
    g.slot = j.value("slot", 0);
    g.twice = j.value("twice", false);
    g.own = j.value("own", false);
    if (g.own && g.src.n != 1) FAIL("a guide of its own size is a picture");
    // (each stage halves it as it halves the video)
    if (const int c = 32 * r.stages * (job.contains("render") ? job["render"].value("spatial", 1) : 1); g.own && (g.src.w % c || g.src.h % c)) FAIL("a picture to go by of %d x %d: its sides are multiples of %d", g.src.w, g.src.h, c);
    if (j.contains("mask") && j["mask"].is_object()) g.seen = j["mask"].at("path").get<std::string>(), g.seen_f = j["mask"].value("frames", 1);
    if (g.hold < 0 || (g.hold && (g.hold - 1) % 8)) FAIL("a still held for %d frames (1 + 8 k)", g.hold);
    r.guides.push_back(g);
  }
  for (const json& j : list("voices")) {
    LtxVoice v;
    v.path = j.at("path").get<std::string>();
    v.samples = j.at("samples").get<size_t>();
    v.strength = j.value("strength", 1.f);
    v.gap = j.value("gap", 0.04f);
    v.slot = j.value("slot", 0);
    r.voices.push_back(v);
  }
}

// A stage of a window: noise is on the state already. The x of the state is what came out; false: cancelled
bool Engine::ltx_stage(LtxRun& r, LtxState& s, const LtxStage& g) {
  const int M = s.M(), N = s.N();
  const size_t nv = (size_t)M * LtxState::ZC, nn = (size_t)N * LtxState::ZC;
  std::vector<LtxDiT::Pass> ps(1);
  int neg = -1, stg = -1, alone = -1;
  if (g.guided) {
    const bool pp = g.sampler == "euler_cfg_pp";
    auto want = [&](bool on, int& at) { if (on) at = (int)ps.size(), ps.emplace_back(); };
    want((M && (r.cfgs.by.empty() ? r.gv.cfg != 1.f : r.cfgs.on())) || (N && !s.still_a && r.ga.cfg != 1.f) || pp, neg);
    want((M && r.gv.stg != 0.f && r.gv.blocks) || (N && !s.still_a && r.ga.stg != 0.f && r.ga.blocks), stg);
    want(M && N && (r.gv.modality != 1.f || (!s.still_a && r.ga.modality != 1.f)), alone);
  }
  const int passes = (int)ps.size();
  // fp32 residuals of every pass, one pass's scratch (q, k and v as tiles, the projection's rows, the attention's output, 8192 rows of the feed-forward)

  std::vector<LtxState::Cut> cuts;
  if (r.job.contains("tile") && r.job["tile"].is_object() && M) {
    const json& t = r.job["tile"];
    auto cells = [&](const char* k, int usual) { const int v = t.value(k, usual); if (v < 32 || v % 32) FAIL("a tile's %s is a multiple of 32, not %d", k, v); return v / 32; };
    const int th = cells("height", 1024), tw = cells("width", 1536);
    cuts = s.cuts(th, tw, t.contains("overlap") ? cells("overlap", 512) : th / 2, t.contains("overlap") ? cells("overlap", 512) : tw / 2);
  }
  if (g.tiles_h && M) cuts = s.cuts(g.tiles_h, g.tiles_w, 2, 2, true);
  if (cuts.size() == 1) cuts.clear();
  int most = M;
  if (!cuts.empty()) {
    most = 0;
    for (auto& c : cuts) most = std::max(most, (int)c.tokens.size());
  }
  const int W = M ? r.D : r.D / 2, rows = M ? most : N;
  // lossy acceleration ("accel", as every model has it: engine_util.h): a step cache for each grid the network runs on, the tiles' and those of the pass without the
  // voices; the guidance's stretch counts whatever is over a plain pass (CFG, STG, the other stream left out) as one
  const Accel accel = parse_accel(r.job);
  const bool voices = N && !s.still_a && s.sounds().size() > 1 && Identity::of(r.job).scale > 0;
  const size_t grids = std::max<size_t>(1, cuts.size()) * (voices ? 2 : 1);
  std::vector<std::unique_ptr<AccelRun>> acs;
  for (size_t k = 0; k < grids; k++) acs.push_back(std::make_unique<AccelRun>(accel, (int)g.sigmas.size() - 1));
  const size_t work = (size_t)rows * W * (8 * passes + 14);
  size_t cache_bytes = grids * (acs[0]->bytes(passes, rows, rows, W) + (accel.cache_on() && M ? (size_t)passes * accel.segments() * N * (r.D / 2) * 4 : 0));
  // (what is kept waits in RAM where it would take the card from the blocks: a copy each way a step. KORAT_CACHE_RAM=1: always, for tests)
  static const bool ram = getenv("KORAT_CACHE_RAM") && atoi(getenv("KORAT_CACHE_RAM")) != 0;
  if (accel.cache_on() && (ram || work + cache_bytes > dev().total_mem / 2)) {
    for (auto& a : acs) a->cache.host = true;
    cache_bytes = (size_t)passes * (accel.segments() * grids * StepCache::pass_bytes(rows, 0, W) + 2 * StepCache::transient_bytes(rows, W)) + (64ull << 20);
  }
  // (1.6 GiB at least with a LoRA: the times' and texts' small networks with its changes, 1.3 with the makers' distillation LoRA of rank 450)
  const size_t least = active_loras(r.loras[g.loras]).empty() ? 0 : size_t(1638) << 20;
  const size_t reserve = std::max<size_t>(least, cache_bytes + work + (size_t)std::min(rows, 8192) * W * 8 + (512ull << 20));  // (32640 + 126 rows: 2.06 GiB used with one pass, 5.02 with four, in blocks up to a quarter larger; VramGov::fit may leave 0.5 GiB of it out)
  Timer tl;
  r.ev({{"event", "stage"}, {"stage", "load_dit"}});
  const sched::FreeRounding rounds(r.prec.free);
  const LoraTimes lora_times{r.loras[g.loras], r.lora_when};
  constexpr double kMu = 2.37;  // (ComfyUI's shift of the model: where a part of the schedule lies, as identity guidance's)
  auto with_loras = [&](const std::vector<LoraSpec>& loras) {
    ensure_ltx(r.dit, r.conv, r.prec.a, r.prec.attn8, rows, reserve, loras, !M);
    if (const size_t more = ltx_.dit.tail_room(rows)) vram_.fit(ltx_.dit.weights(), reserve + more, "ltx", "LTX DiT");
  };
  with_loras(lora_times.at(g.sigmas[0], kMu));
  ltx_.dit.set_cross_own_time(true);  // (ltx-core since 2026-07: the scales between the streams go by a token's own time, 0 of a given frame's; diffusers: by the sound's)
  std::vector<float> times;
  {
    std::vector<float> levels(g.sigmas.begin(), g.sigmas.end() - 1);
    if (g.sampler == "res_2s") {  // (its middles and its last evaluation)
      for (size_t i = 0; i + 1 < g.sigmas.size(); i++) levels.push_back((float)sqrt((double)g.sigmas[i] * (g.sigmas[i + 1] == 0.f ? 0.0011f : g.sigmas[i + 1])));
      if (g.sigmas.back() == 0.f) levels.push_back(0.0011f);
    }
    const std::vector<float> ms = s.masks();
    for (float l : levels)
      for (float m : ms) times.push_back(m == 1.f ? l * 1000.f : m * (l * 1000.f));
    for (float l : levels) times.push_back(l * 1000.f);
    if (s.still_v || s.still_a) times.push_back(0.f);
  }
  LtxGrid grid, bare;
  std::vector<LtxGrid> parts, bare_parts;  // of the tiles
  // identity guidance: a pass more, without the voices, which stand behind the sound's own tokens
  const Identity identity = Identity::of(r.job);
  const bool heard = N && !s.still_a && s.sounds().size() > 1 && identity.scale > 0;
  LtxText txt, untxt;
  auto conditioned = [&] {
    txt = LtxText(), untxt = LtxText(), grid = LtxGrid(), bare = LtxGrid();
    parts.clear(), bare_parts.clear();
    ltx_.dit.prepare_times(times);
    ltx_.dit.prepare_text(M ? r.tc.video.data() : nullptr, r.tc.audio.data(), r.tc.L, txt);
    if (neg >= 0) ltx_.dit.prepare_text(M ? r.tu.video.data() : nullptr, r.tu.audio.data(), r.tu.L, untxt);
    if (cuts.empty()) ltx_.dit.prepare_grid(s.clips(), s.sounds(), grid);
    for (auto& c : cuts) ltx_.dit.prepare_grid(c.clips, s.sounds(), parts.emplace_back());
    if (heard) {
      const std::vector<LtxSound> own(s.sounds().begin(), s.sounds().begin() + 1);
      if (cuts.empty()) ltx_.dit.prepare_grid(s.clips(), own, bare);
      for (auto& c : cuts) ltx_.dit.prepare_grid(c.clips, own, bare_parts.emplace_back());
    }
  };
  with_room("conditioning", &ltx_.dit.weights(), conditioned);
  device_trim();  // (what made the times' vectors, 0.7 GB, is of no size a step asks for)
  r.timings["dit_mode"] = ltx_.dit.mode_desc();
  r.load_ms += tl.ms();
  json begin{{"event", "stage"}, {"stage", "sampling"}, {"sigmas", g.sigmas}, {"part", g.part}, {"parts", g.parts}};
  if (g.windows > 1) begin["window"] = g.window, begin["windows"] = g.windows;
  r.ev(begin);
  LOGI("LTX stage %d: %d + %d rows (%d + %d its own), %zu + %zu kinds, %d passes, %zu tiles of %d at most", g.part, M, N, s.own(), s.own_sound(), grid.runs.size(), grid.a_runs.size(), passes, std::max<size_t>(1, cuts.size()), most);
  DBuf dx(std::max<size_t>(nv, 1) * 4), da(std::max<size_t>(nn, 1) * 4);
  std::vector<DBuf> ov, oa;
  for (int p = 0; p < passes; p++) {
    ov.emplace_back(std::max<size_t>(nv, 1) * 4);
    oa.emplace_back(std::max<size_t>(nn, 1) * 4);
    ps[p].text = p == neg ? &untxt : &txt;
    if (M) ps[p].v = ov[p].as<float>();
    if (N) ps[p].a = oa[p].as<float>();
  }
  if (stg >= 0) {
    ps[stg].stg = r.gv.stg != 0.f ? r.gv.blocks : 0;
    ps[stg].stg_a = !s.still_a && r.ga.stg != 0.f ? r.ga.blocks : 0;
  }
  if (alone >= 0) ps[alone].cross = false;
  // the network's order of the rows <-> the tokens'
  auto to_net = [&](const std::vector<float>& x, std::vector<float>& o, const std::vector<int>& order, size_t at, size_t n) {
    o.resize(n);
    if (order.empty()) {
      memcpy(o.data(), x.data() + at, n * 4);
      return;
    }
    for (size_t t = 0; t < order.size(); t++) memcpy(o.data() + t * LtxState::ZC, x.data() + at + (size_t)order[t] * LtxState::ZC, LtxState::ZC * 4);
  };
  auto from_net = [&](const std::vector<float>& y, std::vector<float>& x, const std::vector<int>& order, size_t at) {
    if (order.empty()) memcpy(x.data() + at, y.data(), y.size() * 4);
    else
      for (size_t t = 0; t < order.size(); t++) memcpy(x.data() + at + (size_t)order[t] * LtxState::ZC, y.data() + t * LtxState::ZC, LtxState::ZC * 4);
  };
  const std::string tag = g.windows > 1 ? strf("%d_w%d", g.part, g.window) : strf("%d", g.part);
  int evals = 0, step_no = 0;
  std::vector<float> kept;  // (skip_step: the last guided step's)
  int tries = 0;
  LtxEval model = [&](const std::vector<float>& x, float sigma, std::vector<float>& x0, std::vector<float>* negative) {
    if (g.guided && r.skip_step && step_no % (r.skip_step + 1) && !kept.empty()) {
      x0 = kept;
      s.given(x0);
      return;
    }
    if (lora_times.timed())
      if (const std::vector<LoraSpec> now = lora_times.at(sigma, kMu); active_loras(now) != ltx_.dit.loras()) {
        with_loras(now);
        with_room("conditioning", &ltx_.dit.weights(), conditioned);
        for (auto& a : acs) a->cache.invalidate();
      }
    AccelRun& ac = *acs[0];
    const int step = std::min(AccelRun::step_of(g.sigmas, sigma), (int)g.sigmas.size() - 2);  // (res_2s looks once more behind the last one)
    const AccelRun::Guide gm = ac.begin(step, passes > 1);
    for (size_t k = 1; k < grids; k++) acs[k]->begin(step, false);
    std::vector<float> in = x, hv, ha;
    s.given_whole(in);
    std::vector<std::vector<float>> v(passes);
    // the network's predictions for all tokens, a pass each; sounds: how many of the sound's tokens it gets (the rest of a prediction: 0)
    auto predicted = [&](const LtxGrid& all, const std::vector<LtxGrid>& tiles, const std::vector<LtxDiT::Pass>& ps, size_t sounds, size_t cache0) {
      const size_t ns = sounds * LtxState::ZC;
      std::vector<std::vector<float>> raw(ps.size());
      for (size_t k = 0; k < std::max<size_t>(1, cuts.size()); k++) {
        const LtxState::Cut* c = cuts.empty() ? nullptr : &cuts[k];
        const LtxGrid& gr = c ? tiles[k] : all;
        const size_t cv = c ? c->tokens.size() * LtxState::ZC : nv;
        std::vector<float> own;
        if (c) {
          own.resize(cv);
          for (size_t t = 0; t < c->tokens.size(); t++) memcpy(&own[t * LtxState::ZC], &in[(size_t)c->tokens[t] * LtxState::ZC], LtxState::ZC * 4);
        }
        to_net(c ? own : in, hv, gr.order, 0, cv);
        to_net(in, ha, gr.a_order, nv, ns);
        if (M) h2d(dx.get(), hv.data(), cv * 4);
        if (N) h2d(da.get(), ha.data(), ns * 4);
        StepCache* const cache = acs[cache0 + k]->cache_ptr();
        tries = 0;
        with_room("sampling", &ltx_.dit.weights(), [&] {
          if (tries++ && cache) cache->invalidate();  // (what the aborted pass left in it)
          ltx_.dit.forward(dx.as<float>(), da.as<float>(), sigma * 1000.f, gr, ps, s.still_v, s.still_a, cache);
        });
        for (size_t p = 0; p < ps.size(); p++) {
          std::vector<float> out(cv + nn, 0.f);
          if (M) from_net(download<float>(ps[p].v, cv), out, gr.order, 0);
          if (N) from_net(download<float>(ps[p].a, ns), out, gr.a_order, cv);
          if (!c) {
            raw[p] = std::move(out);
            continue;
          }
          if (raw[p].empty()) raw[p].assign(nv + nn, 0.f);
          for (size_t t = 0; t < c->tokens.size(); t++)
            for (size_t z = 0; z < LtxState::ZC; z++) raw[p][(size_t)c->tokens[t] * LtxState::ZC + z] += c->weight[t] * out[t * LtxState::ZC + z];
          for (size_t z = 0; z < nn; z++) raw[p][nv + z] += out[cv + z] / (float)cuts.size();
        }
      }
      return raw;
    };
    const bool plain = passes == 1 || gm != AccelRun::Full;
    const std::vector<std::vector<float>> raw = predicted(grid, parts, plain ? std::vector<LtxDiT::Pass>{ps[0]} : ps, N, 0);
    for (size_t p = 0; p < raw.size(); p++) s.denoised(in, raw[p], sigma, v[p]);  // (a given token is its own x0)
    if (plain) {
      x0 = v[0];
      if (gm == AccelRun::Reuse)
        for (size_t k = 0; k < x0.size(); k++) x0[k] += ac.delta[k];
    } else {
      x0.resize(nv + nn);
      for (int a = 0; a < 2; a++) {
        const size_t b = a ? M : 0, e = a ? M + N : M;
        const LtxGuidance& q = a ? r.ga : r.gv;
        const float c1 = neg >= 0 ? (a || r.cfgs.by.empty() ? q.cfg : r.cfgs[step]) - 1.f : 0.f, c2 = stg >= 0 && q.blocks ? q.stg : 0.f, c3 = alone >= 0 ? q.modality - 1.f : 0.f;
        double m0 = 0, m1 = 0, q0 = 0, q1 = 0, n = 0;
        for (size_t t = b; t < e; t++) {
          const bool counts = s.sampled(t);
          for (size_t k = t * LtxState::ZC; k < (t + 1) * LtxState::ZC; k++) {
            const float c = v[0][k];
            float o = c;
            if (neg >= 0) o += c1 * (c - v[neg][k]);
            if (stg >= 0) o += c2 * (c - v[stg][k]);
            if (alone >= 0) o += c3 * (c - v[alone][k]);
            x0[k] = o;
            if (!counts) continue;
            m0 += c; q0 += (double)c * c;
            m1 += o; q1 += (double)o * o;
            n++;
          }
        }
        if (q.rescale == 0.f || n < 2) continue;
        const double s0 = sqrt(std::max(0.0, q0 / n - m0 / n * m0 / n)), sp = sqrt(std::max(1e-30, q1 / n - m1 / n * m1 / n));
        const float f = (float)(q.rescale * s0 / sp + 1.0 - q.rescale);
        for (size_t k = b * LtxState::ZC; k < e * LtxState::ZC; k++) x0[k] *= f;
      }
      if (ac.keeps_delta()) {
        ac.delta.resize(x0.size());
        for (size_t k = 0; k < x0.size(); k++) ac.delta[k] = x0[k] - v[0][k];
      }
    }
    if (heard && identity.on(sigma, 2.37)) {  // (behind the rest of the guidance: a sampler_post_cfg_function)
      std::vector<LtxDiT::Pass> one{ps[0]};
      std::vector<float> without;
      s.denoised(in, predicted(bare, bare_parts, one, s.own_sound(), grids / 2)[0], sigma, without);
      identity.add(x0.data(), v[0].data(), without.data(), nv);
      identity.add(x0.data() + nv, v[0].data() + nv, without.data() + nv, (size_t)s.own_sound() * LtxState::ZC);
    }
    if (negative) *negative = neg >= 0 && !plain ? v[neg] : v[0];
    if (g.guided && r.skip_step) kept = x0;
    s.given(x0);
    if (getenv("KORAT_DUMP_DIR")) {
      ltx_dump(strf("ltx_x%s_%d.f32", tag.c_str(), evals).c_str(), in);
      ltx_dump(strf("ltx_x0_%s_%d.f32", tag.c_str(), evals).c_str(), x0);
    }
    evals++;
  };
  SamplerParams smp;
  smp.sampler = g.sampler;
  smp.eta = g.eta ? *g.eta : r.job.value("eta", g.sampler == "res_2s" ? 0.5f : 1.f);
  smp.s_noise = r.job.value("s_noise", 1.f);
  Timer step_t;
  const bool ok = ltx_sample(smp, g.sigmas, s, r.rng, model, [&](int step, int tot, const std::vector<float>& x0) {
    step_no = step;
    json e{{"event", "step"}, {"step", step}, {"total", tot}, {"part", g.part}, {"ms", step_t.ms()}};
    if (s.own() && h3_looks(r.job, step, tot)) ltx_look(r.job, e, x0, s);
    if (g.windows > 1) e["window"] = g.window;
    r.ev(e);
    step_t.reset();
    return !r.cancel.load();
  });
  s.given_whole(s.x);
  if (accel.any()) r.timings["accel"].push_back(acs[0]->report());  // (one a stage and window)
  return ok;
}

// the latents (normalised) through a latent upscaler: twice the size, or twice the frame rate
LtxLatent Engine::ltx_upscale(LtxRun& r, const LtxLatent& in, bool in_time) {
  const std::string& path = in_time ? r.time_upscaler : r.upscaler;
  if (r.mean.empty()) {  // (its latents' statistics alone)
    ltx_room(r.vae, false, 0, "video VAE", {"vae."});
    ltx_.vae.load(r.vae, true, false);
    r.mean = ltx_.vae.mean(), r.sd = ltx_.vae.std();
  }
  const std::vector<float>&mean = r.mean, &sd = r.sd;
  std::vector<float> z = in.x;
  for (size_t k = 0; k < z.size(); k++) z[k] = z[k] * sd[k % 128] + mean[k % 128];
  if (!ltx_.up.loaded() || ltx_.up.path() != path) {
    ltx_.vae.unload();
    ltx_.up.unload();
    ltx_room(path, false, (size_t)in.f * in.h * in.w * 1024 * 2 * 24 + (256ull << 20), "latent upscaler");
  }
  with_room("latent upscaler", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] {
    ltx_.up.load(path);
    if (ltx_.up.temporal() != in_time) FAIL("%s doubles the %s, the job needs one that doubles the %s", path.c_str(), in_time ? "size" : "frames", in_time ? "frames" : "size");
    z = ltx_.up.run(z, in.f, in.h, in.w);
  });
  for (size_t k = 0; k < z.size(); k++) z[k] = (z[k] - mean[k % 128]) / sd[k % 128];
  return in_time ? LtxLatent{2 * in.f - 1, in.h, in.w, std::move(z)} : LtxLatent{in.f, 2 * in.h, 2 * in.w, std::move(z)};
}


static std::vector<int> slot_places(const json& j, int F, const std::vector<LtxWindow>& ws) {
  std::vector<int> o;
  if (j.is_array()) {
    for (const json& v : j) o.push_back(v.get<int>());
  } else if (const int n = j.get<int>(); n > 0) {
    for (size_t i = 0; i < ws.size(); i++) {
      const bool last = i + 1 == ws.size();
      const int a = ws[i].start + ws[i].carry, len = ws[i].start + ws[i].frames - a, m = last ? n : n - 1;
      if (len < m + 2) FAIL("%d keyframes in %d frames", n, len);
      for (int k = 1; k <= m; k++) o.push_back(a + (int)nearbyint((double)(len - 1) * k / (m + 1)));
      if (!last) o.push_back(a + len - 1);
    }
  }
  std::sort(o.begin(), o.end());
  o.erase(std::unique(o.begin(), o.end()), o.end());
  for (int v : o)
    if (v < 0 || v >= F) FAIL("a keyframe at %d of %d frames", v, F);
  return o;
}

void Engine::generate_ltx(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  const LtxRun::Ev ev = [&](json j) { j["id"] = id; emit(j); };
  json timings;
  looks_ = 0;
  LtxRun r{job, ev, cancel, timings};
  Timer t;
  const json& M = job.at("models");
  auto path = [&](const char* n) { return M.value(n, std::string()); };
  r.dit = M.at("dit").get<std::string>(); r.vae = path("vae"); r.pixels = path("decoder"); r.sound_vae = path("audio_vae"); r.upscaler = path("upscaler");
  r.time_upscaler = path("time_upscaler");
  auto lora = [](const json& j, const char* key, float strength) {
    LoraSpec l{j.at("path").get<std::string>(), j.value(key, strength)};
    for (auto& b : j.value("blocks", json::array())) l.blocks.push_back({b.at(0).get<int>(), b.at(1).get<int>(), b.at(2).get<float>()});
    if (j.contains("sound") && j["sound"].is_number()) l.sound = j["sound"].get<float>();
    return l;
  };
  const bool two = !r.upscaler.empty();
  r.stages = two ? 2 : 1;
  for (const json& l : M.value("loras", json::array())) {
    for (auto& s : r.loras) s.push_back(lora(l, "strength", 1.f));
    r.lora_when.push_back(Window::of(l));
  }
  const bool redistil = M.contains("distilled_lora") && M["distilled_lora"].is_object();
  const json P = job.value("precision", json::object()), G = job.value("guidance", json::object());
  r.prec = parse_stage(P, "dit", kAutoDefault);
  r.conv = r.prec.conv(WT::BF16);
  const std::string streams = job.value("streams", std::string("both"));
  if (streams != "both" && streams != "video" && streams != "sound") FAIL("unknown streams %s", streams.c_str());
  r.pictures = streams != "sound";
  r.sound = streams != "video";
  if (!r.pictures && two) FAIL("a sound alone has no second stage");

  // ---- sizes ----
  r.fps = job.value("fps", 24.f);
  r.rope = job.value("rope_fps", r.fps);
  if (r.rope != r.fps && (r.sound || job.contains("again") || job.contains("render"))) FAIL("\"rope_fps\" is for pictures without sound, in one or two plain stages");
  r.F = (std::max(1, job.value("frames", 121)) + 6) / 8 * 8 + 1;
  if (r.pictures) {
    const int unit = two ? 64 : 32;
    r.W = job.at("width").get<int>(), r.H = job.at("height").get<int>();
    if (r.W % unit || r.H % unit || r.W < unit || r.H < unit) FAIL("width/height must be multiples of %d", unit);
  }
  const int F = r.F, f = r.n_latents(), na = r.n_sound(F);

  // ---- what the model is, from its file ----
  bool v20 = false;
  {
    SafeTensors probe(r.dit);
    if (!LtxDiT::is_ltx(probe)) FAIL("%s is not an LTX-2 DiT", r.dit.c_str());
    for (auto& kv : probe.all()) {
      const std::string& k = kv.first;
      auto ends = [&](const char* s) { return k.size() >= strlen(s) && k.compare(k.size() - strlen(s), std::string::npos, s) == 0; };
      if ((ends("transformer_blocks.0.attn1.to_q.weight") || ends("transformer_blocks.0.attn1.to_q._weight_qdata")) && k.find("connector") == std::string::npos) r.D = linear_nk(probe, k.substr(0, k.rfind('.'))).first;
      if (ends("caption_projection.linear_1.weight")) v20 = true;
      if (ends("keyframes_abs_pos_embedding")) r.v25 = true;
      if (ends("caption_projection.linear_1.weight") && k.find("audio_") == std::string::npos) r.td = (int)kv.second.shape[1];
    }
    if (!v20) r.td = r.D, r.ta = r.D / 2;
    else r.ta = r.td;
  }
  read_inputs(r);

  // ---- text ----
  const StagePrec te_p = parse_stage(P, "te", kTeDefault);
  Timer tt;
  r.tc = ltx_text(job.at("cond"), M, te_p, r.td, r.ta, ev, timings);
  r.guided = job.contains("uncond") && !job["uncond"].is_null() && !job.value("distilled", false);
  if (r.guided && two && !redistil) FAIL("LTX: the second stage of the undistilled model runs on its distillation LoRA (models.distilled_lora): without it leave out \"uncond\", or the upscaler");
  if (redistil) {
    r.loras[1].push_back(lora(M["distilled_lora"], "strength", 1.f));
    r.loras[0].push_back(lora(M["distilled_lora"], "strength1", r.guided ? 0.f : r.loras[1].back().strength));
  }
  if (r.guided) {
    r.tu = ltx_text(job["uncond"], M, te_p, r.td, r.ta, ev, timings);
    const json block = v20 ? 29 : 28;
    r.gv = {G.value("cfg", 3.f), G.value("stg", 1.f), G.value("modality", 3.f), G.value("rescale", 0.7f), block_set(G.contains("stg_block") ? G["stg_block"] : block)};
    r.ga = {G.value("audio_cfg", 7.f), G.value("audio_stg", r.gv.stg), G.value("audio_modality", r.gv.modality), G.value("audio_rescale", r.gv.rescale),
            G.contains("audio_stg_block") ? block_set(G["audio_stg_block"]) : r.gv.blocks};
    r.skip_step = std::max(0, G.value("skip_step", 0));
    r.cfgs = parse_cfg(job, 1.f, false);  // (the picture's, step by step, instead of the guidance's one)
  }
  release_streamed_te();
  timings["text_encoder_ms"] = tt.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- schedules ----
  const std::vector<float> fixed{1.f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.f};
  const int s1 = r.stages, h1 = r.H / 32 / s1, w1 = r.W / 32 / s1;
  std::vector<float> sigmas = job_sigmas(job, [&] {
    if (!r.guided && !job.contains("steps")) return fixed;
    ScheduleParams sp;  // Lightricks' pipelines: shifted as for 4096 tokens whatever the clip's size, the last sigma stretched to 0.1
    sp.scheduler = job.value("scheduler", std::string("flowmatch"));
    sp.steps = std::max(1, job.value("steps", v20 ? 40 : 30));
    sp.mu = job.value("shift", 2.05f);
    sp.shift_terminal = 0.1f;
    return make_sigmas(sp, std::max(1, f * h1 * w1));
  });
  if (const double part = job.value("denoise", 1.0); part < 1.0 && !(job.contains("sigmas") && job["sigmas"].is_array() && !job["sigmas"].empty())) {  // (ComfyUI's SplitSigmasDenoise)
    if (!job.contains("source")) FAIL("\"denoise\" needs the source video");
    const int all = (int)sigmas.size() - 1, n = std::max(1, (int)nearbyint(all * part));
    if (n < all) sigmas.erase(sigmas.begin(), sigmas.end() - (n + 1));
  }
  r.cfgs.fit((int)sigmas.size() - 1);
  std::vector<float> sigmas2{0.909375f, 0.725f, 0.421875f, 0.f};
  if (job.contains("sigmas2")) sigmas2 = job["sigmas2"].get<std::vector<float>>();
  if (two && (sigmas2.size() < 2 || sigmas2[0] <= 0.f || sigmas2[0] > 1.f)) FAIL("sigmas2 needs a step from at most 1 down");
  const std::string sampler = job.value("sampler", std::string(r.v25 && !r.guided ? "euler_ancestral" : "euler"));

  // ---- windows, keyframe slots ----
  {
    const json w = job.value("window", json::object());
    r.windows = ltx_windows(F, w.is_object() && !w.empty() ? w.value("frames", 97) : 0, w.is_object() ? w.value("carry", 25) : 25);
  }
  const int nw = (int)r.windows.size();
  if (nw > 1 && !r.pictures) FAIL("a sound alone is made in one piece");
  const std::vector<int> slots = job.contains("slots") && r.pictures ? slot_places(job["slots"], F, r.windows) : std::vector<int>();
  if (!slots.empty() && !r.v25) FAIL("this LTX model has not learnt to make keyframes (LTX-2.5 has)");

  // ---- the video and the sound the noise is laid over ----
  LtxLatent from;
  std::vector<float> heard;
  const json S = job.value("source", json::object()), A = job.value("again", json::object()), given = job.value("sound", json::object());
  bool still_video = false, still_sound = false;
  if (S.is_object() && S.contains("path")) {
    LtxFrames src = LtxFrames::of(S, "the source video");
    if (two && !A.empty()) FAIL("a part made anew runs in one stage: leave the upscaler out");
    if (!r.pictures) FAIL("a sound alone has no source video");
    const int n = (std::min(src.n, F) - 1) / 8 * 8 + 1;
    from = ltx_encode(r, src, [](int i) { return i; }, n, r.W / s1, r.H / s1, false);
    if (from.f < f) from.x.resize((size_t)f * h1 * w1 * 128, 0.f), from.f = f;
  }
  auto hear = [&](const json& j) {
    const size_t samples = j.at("samples").get<size_t>(), at = (size_t)llrint(j.value("from", 0.0) * 16000.0);
    std::vector<float> z = ltx_encode_sound(r, j.at("path").get<std::string>(), samples, at, samples);
    z.resize((size_t)na * 128, 0.f);
    return z;
  };
  if (r.sound && S.is_object() && S.contains("sound") && S["sound"].is_object()) heard = hear(S["sound"]);
  if (given.is_object() && given.contains("path")) {
    if (!r.sound) FAIL("a video without sound follows none");
    if (!heard.empty()) FAIL("two sounds: the source's and \"sound\"");
    heard = hear(given);
    still_sound = given.value("still", true);
  }
  if (!heard.empty()) ltx_dump("ltx_sound.f32", heard);
  const bool again = A.is_object() && !A.empty();
  if (again) {
    if (r.pictures && !from) FAIL("\"again\" needs the source video");
    still_video = r.pictures && !A.value("video", true);
    if (r.sound && !heard.empty() && !A.value("sound", true)) still_sound = true;
  }
  std::vector<float> mask;
  if (job.contains("mask") && job["mask"].is_object()) {
    if (!from) FAIL("a mask needs the source video");
    if (two) FAIL("a masked video runs in one stage: leave the upscaler out");
    const json& j = job["mask"];
    const int n = j.value("frames", 1);
    if (n != 1 && n != f) FAIL("a mask of %d latent frames for %d", n, f);
    std::vector<uint8_t> b((size_t)n * h1 * w1);
    std::ifstream file(j.at("path").get<std::string>(), std::ios::binary);
    file.read((char*)b.data(), (std::streamsize)b.size());
    if (!file) FAIL("the mask is not there, or not %d x %d x %d", n, h1, w1);
    for (int i = 0; i < f * h1 * w1; i++) mask.push_back(b[n == 1 ? i % (h1 * w1) : i] / 255.f);
  }

  // ---- stages, each over all windows ----
  r.seed = job.value("seed", (uint64_t)0);
  r.rng = Rng(r.seed);
  std::vector<LtxLatent> videos(nw), made(nw);
  std::vector<std::vector<float>> sounds(nw);
  std::vector<std::vector<int>> made_at(nw);  // of the window
  scratch_peak_reset();
  double sampling = 0, upscaling = 0, encoding = 0;
  LtxLatent z;
  std::vector<float> a;
  const bool render = job.contains("render") && job["render"].is_object(), by_keys = job.value("decode_slots", render);
  LtxKeyframes keys;  // what the decoder goes by besides
  if (render) {
    if (again || from || !mask.empty()) FAIL("\"render\" makes a video from words, pictures and sounds");
    if (still_sound) r.given_sound = heard;
    std::vector<int> at;
    LtxLatent made_there;
    Timer ts;
    const bool ok = ltx_render(r, sigmas, sigmas2, sampler, z, a, at, made_there);
    if (!ok) { ev({{"event", "cancelled"}}); return; }
    sampling = ts.ms() - r.load_ms - timings.value("upscale_ms", 0.0) - timings.value("keyframes_ms", 0.0);
    if (by_keys) keys.at = std::move(at), keys.lat = std::move(made_there.x);
  }
  for (int no = 0; no < s1 && !render; no++) {
    const int k = s1 >> no, h = r.H / 32 / k, w = r.W / 32 / k;
    const std::vector<float>& sg = no ? sigmas2 : sigmas;
    if (no) {
      Timer tu;
      ev({{"event", "stage"}, {"stage", "upscale"}});
      for (int i = 0; i < nw; i++) {
        videos[i] = ltx_upscale(r, videos[i], false);
        if (made[i]) made[i] = ltx_upscale(r, made[i], false);
        if (!i) ltx_dump("ltx_up.f32", videos[i].x), ltx_dump("ltx_up_slots.f32", made[i].x);
      }
      ltx_.up.unload();
      upscaling = tu.ms();
    }
    // the second stage of a guided job keeps the first one's sound; of any other makes it anew, unless told otherwise (a sound that is given stays)
    const bool keep = no ? (r.guided || still_sound ? !job.value("refine_audio", false) : !job.value("refine_audio", true)) : still_sound;
    // (what every window goes by first: the encoders go before the DiT comes)
    std::vector<LtxState> states;
    Timer te;
    for (int i = 0; i < nw; i++) {
      const LtxWindow& win = r.windows[i];
      const int lat = r.pictures ? win.latents() : 0, a0 = r.sound ? LtxDiT::audio_tokens(win.start, r.fps) : 0, an = r.n_sound(win.frames);
      LtxLatent z = no ? std::move(videos[i]) : from ? from.cut(win.start / 8, lat) : LtxLatent();
      std::vector<float> a = no ? sounds[i] : std::vector<float>();
      if (!no && !heard.empty()) {
        a.assign((size_t)an * 128, 0.f);
        const size_t b = (size_t)a0 * 128, n = b < heard.size() ? std::min(a.size(), heard.size() - b) : 0;
        std::copy_n(heard.begin() + b, n, a.begin());
      }
      LtxState s(lat, h, w, r.rope, an, z, a);
      if (keep) s.still_sound();
      if (still_video) s.still_video();
      if (again) s.region(!still_video && r.pictures, !still_sound && !heard.empty(), A.value("from", 0.f) - win.start / r.fps, A.value("to", 1e9f) - win.start / r.fps);
      if (!mask.empty()) s.region(std::vector<float>(mask.begin() + (size_t)win.start / 8 * h1 * w1, mask.begin() + (size_t)(win.start / 8 + lat) * h1 * w1));
      if (r.pictures) ltx_conditions(r, s, win, 32 * w, 32 * h, no);
      else if (!r.voices.empty()) ltx_conditions(r, s, win, 32, 32, no);
      std::vector<int> at;
      for (int p : slots)
        if (p >= win.start + win.carry && p < win.start + win.frames) at.push_back(p - win.start);
      if (!at.empty() && (!no || job.value("decode_slots", false))) s.slots(at, no ? made[i] : LtxLatent());
      states.push_back(std::move(s));
      if (cancel) { ev({{"event", "cancelled"}}); return; }
    }
    if (!no) {  // the later stages' too: the encoders go before the DiT comes
      for (int k2 = 1; k2 < s1; k2++)
        for (int i = 0; i < nw && r.pictures; i++) {
          const int q = s1 >> k2, h2 = r.H / 32 / q, w2 = r.W / 32 / q;
          LtxState s(r.windows[i].latents(), h2, w2, r.fps, 1);
          ltx_conditions(r, s, r.windows[i], 32 * w2, 32 * h2, k2);
        }
      ltx_.ears.unload();
      ltx_.vae.unload();
    }
    encoding += te.ms();
    if (!no && (!r.keys.empty() || !r.guides.empty() || from || !heard.empty())) timings["vae_encode_ms"] = te.ms();
    for (int i = 0; i < nw; i++) {
      const LtxWindow& win = r.windows[i];
      LtxState& s = states[i];
      if (i) {
        const LtxLatent& b = videos[i - 1];
        s.replace(b.cut(b.f - win.carried(), win.carried()), 1.f, 0);
        if (r.sound && !keep) {
          const std::vector<float>& q = sounds[i - 1];
          const int n = std::min({std::max(1, LtxDiT::audio_tokens(win.carry, r.fps)), (int)(q.size() / 128), s.own_sound()});
          s.replace_sound(q.data() + q.size() - (size_t)n * 128, n, 1.f, 0);
        }

        for (size_t j = 0; j < made_at[i - 1].size(); j++) {
          const int p = made_at[i - 1][j] + r.windows[i - 1].start - win.start;
          if (p >= 0 && p < win.carry) s.guide(made[i - 1].cut((int)j, 1), 1.f, p);
        }
      }
      s.noise(r.rng, sg[0], sg[0]);
      if (!no && !i) ltx_dump("ltx_noise.f32", s.x);
      LtxStage g;
      g.sigmas = sg; g.loras = no; g.guided = r.guided && !no; g.part = no; g.parts = s1; g.window = i; g.windows = nw;
      g.sampler = no && (sampler == "res_2s" || sampler == "euler_cfg_pp" || sampler == "gradient_estimation") ? (sampler == "res_2s" ? "res_2s" : "euler") : sampler;
      Timer ts;
      const double l0 = r.load_ms;
      if (!ltx_stage(r, s, g)) { ev({{"event", "cancelled"}}); return; }
      sampling += ts.ms() - (r.load_ms - l0);
      videos[i] = s.video();
      sounds[i] = s.sound();
      if (!s.made_at().empty()) made[i] = s.made(), made_at[i] = s.made_at();
      s = LtxState(0, 0, 0, r.fps, 1);
    }
  }
  if (s1 == 2 && !render) timings["upscale_ms"] = upscaling;
  timings["sampling_ms"] = sampling;
  timings["dit_load_ms"] = r.load_ms;
  (void)encoding;

  // ---- one video of the windows: their latents behind what they were given (the places of all windows are the whole video's) ----
  if (!render) z = videos[0], a = sounds[0];
  for (int i = 0; i < nw && !render && by_keys; i++)
    for (size_t j = 0; j < made_at[i].size(); j++) {
      keys.at.push_back(made_at[i][j] + r.windows[i].start);
      const LtxLatent one = made[i].cut((int)j, 1);
      keys.lat.insert(keys.lat.end(), one.x.begin(), one.x.end());
    }
  if (keys) ltx_dump("ltx_keys.f32", keys.lat);
  for (int i = 1; i < nw && !render; i++) {
    const LtxWindow& win = r.windows[i];
    z = LtxLatent::joined({z, videos[i].cut(win.carried(), videos[i].f - win.carried())});
    const size_t have = a.size() / 128, first = LtxDiT::audio_tokens(win.start, r.fps), skip = have > first ? have - first : 0;
    if (skip * 128 < sounds[i].size()) a.insert(a.end(), sounds[i].begin() + skip * 128, sounds[i].end());
  }
  const int tokens = render ? (int)(a.size() / 128) : na;
  if (r.sound) a.resize((size_t)tokens * 128, 0.f);
  LOGI("LTX: %d + %d tokens, scratch peak %.2f GiB", z.f * z.h * z.w, (int)(a.size() / 128), scratch_peak_reset() / 1073741824.0);
  std::vector<float> x = z.x;
  x.insert(x.end(), a.begin(), a.end());
  ltx_dump("ltx_final_latent.f32", x);
  // the sound that was given is the video's, not what the decoder would make of its latents
  const bool sound_kept = still_sound && (!two || !job.value("refine_audio", false));

  if (job.contains("output_value")) {  // the graph's next node decodes it
    const std::string vid = job["output_value"].get<std::string>();
    LatentVal v{"ltx", 128, z.h, z.w, z.x};
    v.T = z.f; v.frames = r.pictures ? r.F : 0; v.Ta = tokens; v.xa = a; v.fps = (int)lrintf(r.fps); v.seed = r.seed;
    v.keys_at = keys.at; v.keys = keys.lat;
    put_latent(vid, std::move(v));
    timings["total_ms"] = r.total.ms();
    device_trim();
    json done{{"event", "done"}, {"value", vid}, {"width", r.W}, {"height", r.H}, {"frames", r.F}, {"fps", whole(r.fps)}, {"seed", r.seed}, {"timings", timings}};
    if (sound_kept) done["sound_kept"] = true;
    ev(done);
    return;
  }
  json j = job;
  if (sound_kept) j.erase("output_audio");
  json done = ltx_decode(j, x, z.f, z.h, z.w, tokens, r.fps, r.seed, ev, cancel, timings, keys);
  if (done.is_null()) { ev({{"event", "cancelled"}}); return; }
  if (sound_kept) done["sound_kept"] = true;
  timings["total_ms"] = r.total.ms();
  device_trim();
  done["timings"] = timings;
  ev(done);
}

namespace {
// The pictures of pieces of a clip, latent frames [a, b) of it each, laid into one another as they come: a piece takes over from the one before it from its ninth picture on
// (its first ones have seen nothing before them) up to the last one both have
template <class T>
struct Joined {
  static constexpr int kLate = 8;
  const std::vector<std::pair<int, int>>& pieces;
  size_t px;
  std::function<void(const T*)> write;
  size_t at = 0;
  int local = 0;
  std::vector<T> held = {}, next = {}, mix = {};
  void give(const T* v, int m) {
    const int base = 8 * pieces[at].first, from = at ? base + kLate : 0, met = at ? 8 * (pieces[at - 1].second - 1) : -1;
    const int hold = at + 1 < pieces.size() ? 8 * pieces[at + 1].first + kLate : INT_MAX;
    for (int i = 0; i < m; i++, local++) {
      const int g = base + local;
      const T* y = v + (size_t)i * px;
      if (g < from) continue;
      if (g <= met) {
        const float q = (float)(g - from + 1) / (float)(met - from + 2);
        const T* p = &held[(size_t)(g - from) * px];
        mix.resize(px);
        for (size_t c = 0; c < px; c++) {
          const float u = (float)p[c] * (1.f - q) + (float)y[c] * q;
          if constexpr (std::is_same_v<T, uint8_t>) mix[c] = (uint8_t)lrintf(u);
          else mix[c] = u;
        }
        y = mix.data();
      }
      if (g < hold) write(y);
      else next.insert(next.end(), y, y + px);
    }
  }
  void end() { at++, local = 0, held.swap(next), next.clear(); }
};
}  // namespace

// The latents x (rows of f x h x w places, then the sound's na) as frames and samples in the job's files -> the "done" event (null: cancelled)
json Engine::ltx_decode(const json& job, const std::vector<float>& x, int f, int h, int w, int na, float fps, uint64_t seed, const std::function<void(json)>& ev,
                        const std::atomic<bool>& cancel, json& timings, const LtxKeyframes& keys) {
  const json& M = job.at("models");
  auto path = [&](const char* n) { return M.value(n, std::string()); };
  const std::string vae_path = path("vae"), pix_path = path("decoder"), aud_path = path("audio_vae"), voc_path = M.value("vocoder", aud_path);
  const int W = 32 * w, H = 32 * h, F = f ? 8 * (f - 1) + 1 : 0;
  const size_t nv = (size_t)f * h * w * 128;
  // ---- pictures ----
  Timer t;
  const std::string out = f ? job.at("output_video").get<std::string>() : std::string();
  int frames = 0;
  if (f) {  // (0: a sound alone)
    ev({{"event", "stage"}, {"stage", "vae_decode"}});
    LtxDiffVAE::Tiles tl;
    tl.on = job.value("tiles", true);
    const bool pix = !pix_path.empty();
    const std::vector<float> z(x.begin(), x.begin() + nv);
    // The diffusion decoder holds its first stages' rows of the whole clip: a clip too long for the card goes in pieces that share kLap latent frames, and over the later
    // pictures of what they share one goes over into the other (the makers decode a long video's windows each by itself: chunks/)
    constexpr int kLap = 4;
    std::vector<std::pair<int, int>> pieces{{0, f}};
    // (a piece's own keyframes, by the frames of the whole video: DecodeKeyframes.for_frame_span)
    auto near = [&](int a, int b) { return pix ? LtxDiffVAE::keys_near(keys.at, 8 * a, 8 * (b - 1)) : std::vector<int>(); };
    if (pix) {
      ltx_room(pix_path, ltx_.pix.loaded() && ltx_.pix.path() == pix_path, size_t(1) << 30, "diffusion decoder");
      ltx_.pix.load(pix_path);
      const size_t room = dev().total_mem - std::min<size_t>(dev().total_mem / 4, size_t(2) << 30);
      int n = f;
      const int beside = (int)keys.at.size();
      while (n > 12 && ltx_.pix.decode_bytes(n, h, w, tl, beside) > room) n--;
      n = job.value("decode_piece", n);  // (tests)
      if (n < f) {
        pieces.clear();
        const int step = std::max(1, n - kLap), k = (f - n + step - 1) / step + 1;  // evenly
        for (int i = 0; i < k; i++) {
          const int a = i + 1 == k ? f - n : (int)((int64_t)(f - n) * i / (k - 1));
          pieces.push_back({a, a + n});
        }
        LOGI("LTX: %d latent frames decoded in %d pieces of %d", f, k, n);
      }
      // (a small card: what is left of it beside the weights and a desktop's share)
      const size_t taken = ltx_.pix.bytes() + std::max<size_t>(dev().total_mem / 16, size_t(768) << 20);
      const LtxDiffVAE::Tiles fit = ltx_.pix.fitting(std::min(n, f), h, w, beside, job.contains("output_deep"), dev().total_mem - std::min(dev().total_mem, taken));
      if (tl.on && fit.t * fit.h < tl.t * tl.h) {
        LOGI("LTX: diffusion decoder in tiles of %d x %d x %d: the card has no room for %d x %d x %d", fit.t, fit.h, fit.w, tl.t, tl.h, tl.w);
        tl = fit;
      }
      ltx_room(pix_path, true, ltx_.pix.decode_bytes(std::min(n, f), h, w, tl, beside), "diffusion decoder");
    } else {
      ltx_room(vae_path, false, LtxVideoVAE::decode_bytes(h, w), "video VAE", {"vae.decoder.", "vae.per_channel_statistics."});
      ltx_.vae.load(vae_path, false, true);
    }
    // "output_deep": the frames in 16 bits a colour as well (HDR: what a network of log values makes loses its shadows in 8)
    const std::string deep = job.value("output_deep", std::string());
    struct Off { LtxDiffVAE& a; LtxVideoVAE& b; ~Off() { a.on_values = nullptr, b.on_values = nullptr; } } off{ltx_.pix, ltx_.vae};
    with_room("video decode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] {
      std::ofstream o(out + ".tmp", std::ios::binary), od;
      if (!deep.empty()) od.open(deep, std::ios::binary);
      if (!o || (!deep.empty() && !od)) FAIL("cannot write %s", out.c_str());
      frames = 0;
      const size_t px = (size_t)W * H * 3;
      std::vector<uint16_t> u16(deep.empty() ? 0 : px);
      Joined<uint8_t> rgb{pieces, px, [&](const uint8_t* v) {
        o.write((const char*)v, (std::streamsize)px);
        frames++;
        ev({{"event", "decode_frame"}, {"frame", frames}, {"total", F}});
      }};
      Joined<float> values{pieces, px, [&](const float* v) {
        for (size_t i = 0; i < px; i++) u16[i] = (uint16_t)lrintf((v[i] + 1.f) * 32767.5f);
        od.write((const char*)u16.data(), (std::streamsize)px * 2);
      }};
      const std::function<void(const uint8_t*, int)> give = [&](const uint8_t* v, int m) { rgb.give(v, m); };
      if (!deep.empty()) (pix ? ltx_.pix.on_values : ltx_.vae.on_values) = [&](const float* v, int m) { values.give(v, m); };
      for (size_t k = 0; k < pieces.size(); k++) {
        const auto [a, b] = pieces[k];
        LtxKeyframes here;
        here.start = 8 * a;
        for (int i : near(a, b)) {
          here.at.push_back(keys.at[i]);
          here.lat.insert(here.lat.end(), keys.lat.begin() + (size_t)i * h * w * 128, keys.lat.begin() + (size_t)(i + 1) * h * w * 128);
        }
        if (pix) ltx_.pix.decode_rgb(z.data() + (size_t)a * h * w * 128, b - a, h, w, seed + 0x51ED270Bull * k, tl, give, nullptr, {}, here);
        else ltx_.vae.decode_rgb(z.data(), f, h, w, give);
        rgb.end(), values.end();
      }
      if (!o || (!deep.empty() && !od)) FAIL("cannot write %s", out.c_str());
    });
    std::rename((out + ".tmp").c_str(), out.c_str());
    ltx_.vae.unload();
    ltx_.pix.unload();
  }
  timings["vae_decode_ms"] = t.ms();
  json done{{"event", "done"}, {"frames", frames}, {"fps", whole(fps)}, {"seed", seed}};
  if (f) done["output_video"] = out, done["width"] = W, done["height"] = H;
  if (cancel) return nullptr;

  // ---- sound ----
  if (job.contains("output_audio") && !aud_path.empty() && na) {
    t.reset();
    ev({{"event", "stage"}, {"stage", "audio_decode"}});
    ltx_room(aud_path, ltx_.audio.loaded(), 768ull << 20, "audio VAE", {"audio_vae.", "vocoder."});
    std::vector<float> s;
    with_room("audio decode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] {
      ltx_.audio.load(aud_path, voc_path);
      s = ltx_.audio.decode(x.data() + nv, na);
    });
    const std::string ap = job.at("output_audio").get<std::string>();
    std::ofstream o(ap + ".tmp", std::ios::binary);
    o.write((const char*)s.data(), s.size() * 4);
    o.close();
    if (!o) FAIL("cannot write %s", ap.c_str());
    std::rename((ap + ".tmp").c_str(), ap.c_str());
    done["output_audio"] = ap;
    done["audio_samples"] = s.size() / 2;
    done["sample_rate"] = ltx_.audio.rate();
    ltx_.audio.unload();
    timings["audio_decode_ms"] = t.ms();
  }
  return done;
}

}  // namespace korat
