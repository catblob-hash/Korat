
// their places in it. Made from Wan 2.1's picture-to-video transformer (14B, umT5-XXL, OpenCLIP ViT-H/14's picture half, the Wan2.1 VAE). The driving video at half the size
// and the pictures are tokens of every pass; masks in flat colours say whose is whose. A long video is made in segments that go on from the one before, or in
// windows that are denoised together.
//
// Job fields:
//   "models": {"dit", "te" (umT5), "vae" (Wan 2.1), "clip" (ViT-H/14), "loras": [{path, strength}]}
//   "cond" / "uncond": {"tokens"}     umT5 ids with </s>, at most 512. "prompts": [{"from": frame, "tokens"}, ..]: other words from a frame on: a segment has those of its first
//                                     new frame, a window those of its middle
//   "width", "height"                 multiples of 32 (the makers: 896x512, 1280x704, either way round)
//   "image": {path, w, h}, "mask": {path, w, h}       the picture with every figure, RGBA of the video's size, and its colours
//   "more": [{"image", "mask"} ..]    further pictures (another view of a figure, the background): zero-shot, says its README
//   "video", "mask_video": {path, w, h, frames}       the driving video and its colours, raw RGB8 of the video's size, at the output's frame rate (any number of frames)
//   "replace": true                   replacement mode (the figures in the driving video's scene), else animation mode
//   "before": {path, w, h, frames}    raw RGB8: a video that is gone on from: its last "overlap" frames. "lead" (0): so many frames of the driving video belong to it; without
//                                     them the driving video runs backwards into its first frame there (ComfyUI-WanAnimatePlus, transition_video)
//   "from": {path, w, h, frames}      raw RGB8 of the new video's size and frames: a video that is made over instead of one out of noise. "denoise" (1): how much of it, the last
//                                     "steps" steps of a schedule that much longer (the second pass over a face, plugins/official/picture-and-video/src/scail_face.rs)
//   "pose": {"strength" 1, "start" 0, "end" 1}        the driving video's latents times that; its tokens only in these steps, as fractions of all (ComfyUI, WanSCAILToVideo)
//   "segment" (81), "overlap" (5)     frames of a segment, of it those known from the one before. "whole_segments": true: a last piece shorter than a segment is left out (the makers)
//   "windows": {"overlap" (28)}       instead: windows of a segment's length over the whole video, so many frames shared, joined in every step with weights that rise to a
//                                     window's middle, noise as FreeNoise has it ("free_noise": false: not) (ComfyUI's context windows)
//   "join": "none" | "mean" | "lab"   a segment's new frames brought to the colours of the one before: the step in the mean colour taken back, or mean and spread in Lab
//   "anchor": {"steps", "first", "then"}   how firmly the known frames are held, in the first so many steps and in the others: 1 as they are, 0 not at all; two values: of the first
//                                     and the last known latent frame (ComfyUI-Scail2-Sampler-Helper, WanAnimatePlus' two phases: 3 of 6 steps, 0.5, then 1)
//   "cfg" (5), "steps" (40), "shift" (3), "sampler" ("unipc"), "scheduler" ("flowmatch": Wan's), "sigmas", "eta", "seed", "accel", "guidance" (guidance.h), "precision": {"dit", "te", "clip"}
//       with a step-distilled LoRA (lightx2v): 8 steps, shift 1 (the makers) or 6 steps, "euler", "simple", shift 5, LoRA at 0.8 (Comfy-Org), both without guidance
//   "output_video": raw RGB8 frames, as many as the driving video has; "fps" passed through (16)
//   "preview_path": the middle frame of what is being made, a file a step
//   Events: stage, segment, step (over all segments), decode_frame, done
//
// What the backend does before (scail.rs): everything resized to cover the size (bicubic) and cut to its middle. Masks are pictures of flat colours: a figure blue, red, green,
// magenta, cyan, yellow, the same one in every picture and in the video; animation mode: the picture's background white (to be seen), the driving video's black (not); replacement mode
// the other way round, and the picture's own background made black. SAM 3 finds the figures (engine_segment.cpp). No negative prompt.
#include <map>
#include <mutex>
#include "pipeline/dit_controls.h"
#include "pipeline/guidance.h"
#include "pipeline/scail.h"
#include "pipeline/wan_run.h"

namespace korat {

namespace {

// how firmly the known latent frames are held in a step
struct Hold {
  int steps = 0;
  float first[2] = {1, 1}, then[2] = {1, 1};
  explicit Hold(const json& j) {
    if (!j.is_object()) return;
    auto two = [&](const char* k, float* v) {
      if (!j.contains(k)) return;
      const json& a = j[k];
      if (a.is_array() ? a.size() != 2 : !a.is_number()) FAIL("anchor.%s: a number, or two", k);
      for (int i = 0; i < 2; i++)
        if (v[i] = (a.is_array() ? a[i] : a).get<float>(); !(v[i] >= 0.f && v[i] <= 1.f)) FAIL("anchor.%s: 0 to 1", k);
    };
    steps = j.value("steps", 0);
    two("first", first);
    two("then", then);
  }
  std::vector<float> at(int step, int frames) const {
    const float* v = step < steps ? first : then;
    std::vector<float> h(frames);
    for (int i = 0; i < frames; i++) h[i] = frames < 2 ? v[1] : v[0] + (v[1] - v[0]) * (float)i / (float)(frames - 1);
    return h;
  }
};

}  // namespace

void Engine::generate_scail(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  const std::string dit_path = M.at("dit").get<std::string>(), vae_path = M.value("vae", std::string()), clip_path = M.value("clip", std::string());
  const json PR = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(PR, "te", kTeDefault), dit_p = parse_stage(PR, "dit", kAutoDefault), clip_p = parse_stage(PR, "clip", kAutoDefault);
  const WanInfo I = wan_info(dit_path);
  if (!I.sees || I.cout != 16 || I.cin != 20 || I.mask != 28) FAIL("%s is not SCAIL-2", dit_path.c_str());
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>(), h = H / 8, w = W / 8, hw = h / 2 * (w / 2);
  if (W % 32 || H % 32 || W < 32 || H < 32) FAIL("width/height must be multiples of 32");
  RawVideo drive(job.at("video")), drive_colours(job.at("mask_video"));
  if (drive.W != W || drive.H != H) FAIL("the driving video is %dx%d, the output %dx%d", drive.W, drive.H, W, H);
  if (drive_colours.W != W || drive_colours.H != H || drive_colours.n != drive.n)
    FAIL("the driving video's masks are %d frames of %dx%d, it is %d of %dx%d", drive_colours.n, drive_colours.W, drive_colours.H, drive.n, W, H);
  const int len = job.value("segment", 81), over = job.value("overlap", 5);
  if (len % 4 != 1 || len < 9 || over % 4 != 1 || over < 1 || over > len - 4) FAIL("segments of %d frames, %d of them known: both are 4 n + 1", len, over);
  // ---- which frames
  const bool on = job.contains("before") && job["before"].is_object();
  const int lead = on ? std::clamp(job.value("lead", 0), 0, drive.n - 1) : 0, frames = drive.n - lead;  // new frames
  const int back = on ? (over - 1) / 4 + 1 : 0;
  auto driven = [&](int i) { return i < 0 && lead ? std::max(0, lead + i) : lead + scail::driven(i, frames); };
  const bool windowed = job.contains("windows") && job["windows"].is_object() && frames + (on ? over : 0) > len;
  const int LT = (len - 1) / 4 + 1, OT = windowed ? job["windows"].value("overlap", 28) / 4 : 0;
  if (windowed && (OT < 1 || OT > LT - 1)) FAIL("windows of %d frames share 4 to %d", len, len - 1);
  std::vector<scail::Piece> pieces = scail::pieces(frames, len, over, !job.value("whole_segments", false), on);
  if (windowed) pieces = {{on ? -over : 0, (frames + (on ? over : 0) - 1) / 4 * 4 + 1}};
  // a video that is made over
  std::unique_ptr<RawVideo> old_one;
  if (job.contains("from") && job["from"].is_object()) {
    old_one = std::make_unique<RawVideo>(job["from"]);
    if (old_one->W != W || old_one->H != H || old_one->n != frames) FAIL("the video to be made over is %d frames of %dx%d, the new one %d of %dx%d", old_one->n, old_one->W, old_one->H, frames, W, H);
  }
  const double part = job.value("denoise", 1.0);
  if (!(part > 0.0 && part <= 1.0)) FAIL("denoise lies above 0 and up to 1");
  if (part < 1.0 && !old_one) FAIL("denoise is for a video that is made over (\"from\")");
  const bool replace = job.value("replace", false);
  const json pose = job.value("pose", json::object());
  const float pose_strength = pose.value("strength", 1.f);
  const double pose_from = pose.value("start", 0.0), pose_to = pose.value("end", 1.0);
  const Hold hold(job.value("anchor", json()));
  const std::string join_name = job.value("join", std::string("none"));
  if (join_name != "none" && join_name != "mean" && join_name != "lab") FAIL("join is none, mean or lab");
  const scail::Join join = join_name == "mean" ? scail::Join::Mean : join_name == "lab" ? scail::Join::Lab : scail::Join::None;
  const StepCfg cfg = parse_cfg(job, 5.f, true);
  const float shift = job.value("shift", 3.f);
  const Accel accel = parse_accel(job);
  const std::string out = job.at("output_video").get<std::string>(), preview = job.value("preview_path", std::string());
  const bool dumping = getenv("KORAT_DUMP_DIR") != nullptr;
  auto stop = [&] {
    if (!cancel) return false;
    ev({{"event", "cancelled"}});
    return true;
  };

  // ---- text ----
  Timer t;
  auto text = [&](const json& c) -> std::pair<std::string, Cond> {
    if (is_value(c)) { auto v = cond_value(c, "wan"); return {v->key, v->c}; }
    return wan_text(M.value("te", std::string()), te_p, c.at("tokens").get<std::vector<int>>(), ev, timings);
  };
  std::vector<std::pair<int, std::pair<std::string, Cond>>> words{{INT32_MIN, text(job.at("cond"))}};  // by the frame they hold from
  for (auto& p : job.value("prompts", json::array())) words.push_back({p.at("from").get<int>(), text(p)});
  std::stable_sort(words.begin(), words.end(), [](auto& a, auto& b) { return a.first < b.first; });
  const bool use_cfg = cfg.on() && job.contains("uncond") && !job["uncond"].is_null();
  const std::pair<std::string, Cond> tu = use_cfg ? text(job["uncond"]) : std::pair<std::string, Cond>();
  while (cond_cache_.size() > 16 + words.size()) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (stop()) return;
  wan_dump("motion_text_c.f32", words[0].second.second.emb);
  if (use_cfg) wan_dump("motion_text_u.f32", tu.second.emb);

  // ---- what CLIP sees ----
  auto picture = [&](const json& j) {
    RGBAImage im = wan_picture(j);
    if (im.w != W || im.h != H) FAIL("%s is %dx%d, the video %dx%d", j.at("path").get<std::string>().c_str(), im.w, im.h, W, H);
    return im;
  };
  const RGBAImage im = picture(job.at("image"));
  const std::vector<float> seen = wan_clip(clip_path, clip_p, wan_rgb(im).data(), W, H, ev, timings);
  wan_eye_.unload();
  if (stop()) return;

  // ---- latents of everything that is given ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_encode"}});
  auto encode = [&](const std::function<const float*(int)>& frame, int F, int eh, int ew) {
    ensure_wanvae(vae_path, true, false, wan_vae_work(false, true, ew, eh));
    if (!wanvae_.wan21()) FAIL("%s is the Wan2.2 VAE, this model takes the Wan2.1 one", vae_path.c_str());
    std::vector<float> z;
    with_room("VAE encode", wan_.loaded() ? &wan_.weights() : nullptr, [&] { z = wanvae_.encode_whole(frame, F, eh, ew); });
    return z;
  };
  // the pictures, further ones first, and their colours
  int more = 0;
  std::vector<float> pic_rows, pic_mask;
  auto add = [&](const RGBAImage& p, const json& mask, const char* dump) {
    const std::string lk = "wan|" + vae_path + "|" + hex(fnv(p.px.data(), p.px.size(), W * 31 + H)) + "|1";
    if (!lat_cache_.count(lk)) {
      const std::vector<float> px = wan_pixels(p);
      lat_cache_[lk] = encode([&](int) { return px.data(); }, 1, H, W);
    }
    const std::vector<float>& z = lat_cache_.at(lk);
    if (z.size() != (size_t)h * w * 16) FAIL("%s is not the Wan2.1 VAE", vae_path.c_str());
    if (dump) wan_dump(dump, z);
    const std::vector<uint8_t> u = wan_rgb(picture(mask));
    std::vector<float> planes((size_t)h * w * 7);
    scail::colour_planes(std::vector<float>(u.begin(), u.end()).data(), W, H, planes.data());
    const std::vector<float> a = wan_to_rows(scail::with_mask(z, 1.f), 1, h, w, 20), b = wan_to_rows(scail::stack_planes(planes, 1, h, w), 1, h, w, 28);
    pic_rows.insert(pic_rows.end(), a.begin(), a.end());
    pic_mask.insert(pic_mask.end(), b.begin(), b.end());
  };
  for (auto& m : job.value("more", json::array())) add(picture(m.at("image")), m.at("mask"), nullptr), more++;
  add(im, job.at("mask"), "motion_picture.f32");
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  // the driving video at half the size and its colours, a piece at a time
  std::vector<std::vector<float>> pose_rows, pose_mask, old_rows;
  for (auto& p : pieces) {
    const int T = (p.n - 1) / 4 + 1;
    if (old_one) {
      std::vector<float> px((size_t)W * H * 3);
      old_rows.push_back(wan_to_rows(encode([&](int f) {
        const std::vector<uint8_t> u = old_one->at(std::clamp(p.at + f, 0, frames - 1));
        for (size_t i = 0; i < u.size(); i++) px[i] = u[i] / 127.5f - 1.f;
        return px.data();
      }, p.n, H, W), T, h, w, 16));
      wan_dump(strf("scail_%zu_old.f32", old_rows.size() - 1).c_str(), old_rows.back());
    }
    std::vector<float> px;
    std::vector<float> z = encode([&](int f) {
      px = scail::half_size(drive.at(driven(p.at + f)), W, H);
      for (float& v : px) v = v / 127.5f - 1.f;
      return px.data();
    }, p.n, H / 2, W / 2);
    if (pose_rows.empty()) wan_dump("motion_drive.f32", z);
    if (pose_strength != 1.f)
      for (float& v : z) v *= pose_strength;
    pose_rows.push_back(wan_to_rows(scail::with_mask(z, 1.f), T, h / 2, w / 2, 20));
    const size_t one = (size_t)(h / 2) * (w / 2) * 7;
    std::vector<float> planes(one * p.n);
    std::mutex reading;  // (one file)
    each_range(p.n, 1, [&](size_t a, size_t b) {
      for (size_t f = a; f < b; f++) {
        std::vector<uint8_t> u;
        {
          std::lock_guard<std::mutex> lk(reading);
          u = drive_colours.at(driven(p.at + (int)f));
        }
        scail::colour_planes(scail::half_size(u, W, H).data(), W / 2, H / 2, planes.data() + one * f);
      }
    });
    pose_mask.push_back(wan_to_rows(scail::stack_planes(planes, p.n, h / 2, w / 2), T, h / 2, w / 2, 28));
    if (stop()) return;
  }
  // what the first piece goes on from
  std::vector<float> tail;  // the last `over` frames of what is there, [over][H][W][3]
  if (on) {
    RawVideo v(job["before"]);
    if (v.W != W || v.H != H) FAIL("the video before is %dx%d, the new one %dx%d", v.W, v.H, W, H);
    for (int i = 0; i < over; i++) {
      const std::vector<uint8_t> u = v.at(std::max(0, v.n - over + i));
      for (uint8_t c : u) tail.push_back(c / 127.5f - 1.f);
    }
  }
  timings["vae_encode_ms"] = t.ms();
  if (stop()) return;
  wanvae_.unload();

  // ---- schedule ----
  SamplerParams smp;
  smp.sampler = job.value("sampler", std::string("unipc"));
  smp.eta = job.value("eta", 1.f);
  smp.shift = shift;
  const std::string sched_name = job.value("scheduler", std::string("flowmatch"));
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    const int asked = std::max(1, job.value("steps", 40)), n = std::max(asked, (int)std::lround(asked / part));
    std::vector<float> g;
    if (sched_name == "flowmatch") {
      g = wan_sigmas(n, shift, wan_grid_from(smp.sampler));
    } else {
      ScheduleParams sp;
      sp.scheduler = sched_name; sp.steps = n; sp.mu = logf(shift); sp.shift_terminal = 0.f;
      g = make_sigmas(sp, ((pieces[0].n - 1) / 4 + 1) * hw);
    }
    if ((int)g.size() > asked + 1) g.erase(g.begin(), g.end() - (asked + 1));
    return g;
  });
  const bool official = sched_name == "flowmatch" && !job.contains("sigmas");
  auto time_of = [&](float sigma) { return official ? floorf(sigma * 1000.f) : sigma * 1000.f; };
  const int steps = (int)sigmas.size() - 1;
  auto driving = [&](int step) { const double p = (double)step / steps; return p >= pose_from - 1e-9 && p < pose_to - 1e-9; };
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);

  // ---- room ----
  const int T1 = windowed ? LT + 1 : (pieces[0].n - 1) / 4 + 1;  // latent frames of a pass
  const int rows1 = (more + 1 + T1) * hw + T1 * hw / 4;
  size_t reserve = wan_pass_work(I, rows1) + wan_kv_bytes(I, 512) * (words.size() + use_cfg) + wan_kv_bytes(I, 257) + (size_t)((more + 1) * hw + T1 * hw / 4) * I.D * 4;
  reserve += wan_tail_work(I, rows1, wan_loras(M, "loras"), dit_path);
  const bool cached = accel.cache_on();
  const size_t caches = windowed ? scail::windows((pieces[0].n - 1) / 4 + 1, LT, OT).size() : 1;  // (a window has one of its own)
  const size_t cache_bytes = cached ? caches * AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T1 * hw, rows1, I.D) : 0;
  static const bool ram = getenv("KORAT_CACHE_RAM") && atoi(getenv("KORAT_CACHE_RAM")) != 0;  // (always, for tests)
  const bool in_ram = cached && (ram || reserve + cache_bytes > dev().total_mem / 3 * 2);  // (the residuals: a copy each way a step, 0.1 s of 60)
  if (cached) reserve += in_ram ? caches * accel.segments() * StepCache::pass_bytes(T1 * hw, 0, I.D) * (use_cfg ? 2 : 1) + 2 * StepCache::transient_bytes(T1 * hw, I.D) : cache_bytes;
  // (WanDiT::Pass::First: 1% of a guided step, for one more state in VRAM)
  const bool shared = use_cfg && reserve + (size_t)rows1 * I.D * 4 < dev().total_mem / 4 * 3;
  if (shared) reserve += (size_t)rows1 * I.D * 4;

  std::ofstream file(out + ".tmp", std::ios::binary);
  if (!file) FAIL("cannot write %s", out.c_str());
  int written = 0, done_steps = 0;
  const int want = pieces.back().at + pieces.back().n;
  double sampling_ms = 0, load_ms = 0, embed_ms = 0, decode_ms = 0;
  json accel_report = json::array();
  const size_t fv = (size_t)W * H * 3;
  scail::Joiner joiner(join, (size_t)W * H, [](int n, const std::function<void(int)>& f) {
    each_range((size_t)n, 1, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) f((int)i); });
  });

  // ---- the DiT, the prompts' K / V, the pictures' tokens ----
  std::vector<std::unique_ptr<WanCond>> pc;
  WanCond pu;
  std::map<std::pair<int, bool>, WanCond> places;  // by latent frames of a pass, with the driving video or without
  DBuf pics;
  auto place = [&](int T, bool with_pose) -> const WanCond& {
    auto [it, fresh] = places.try_emplace({T, with_pose});
    if (fresh) {
      const double at = (replace ? 0 : 1) + more;
      std::vector<WanGrid> g;
      if (more) g.push_back({more, h / 2, w / 2, 0, replace ? 120. : 0.});
      g.push_back({1, h / 2, w / 2, (double)more, replace ? 120. : 0.});
      g.push_back({T, h / 2, w / 2, at});
      if (with_pose) g.push_back({T, h / 4, w / 4, at, 0, 120, true});
      wan_.prepare_places(g, it->second);
    }
    return it->second;
  };
  const LoraTimes lora_times = LoraTimes::of(M);
  std::vector<LoraSpec> loras = lora_times.first();
  auto load = [&] {
    const sched::FreeRounding rounds(dit_p.free);
    ensure_wan(dit_path, dit_p.conv(WT::BF16), dit_p.a, dit_p.attn8, rows1, reserve, loras);
    if (!pc.empty()) return;
    timings["dit_mode"] = wan_.mode_desc();
    scratch_peak_reset();
    wan_conds_.clear();
    std::shared_ptr<WanKV> img;
    with_room("conditioning", &wan_.weights(), [&] { img = wan_.prepare_image(upload(seen).as<float>(), 257); });
    auto cond = [&](const std::pair<std::string, Cond>& c, WanCond& o) {
      if (c.second.L < 1 || (int)(c.second.emb.size() / c.second.L) != wan_.text_dim()) FAIL("the text encoder's width does not match: Wan takes umT5-XXL");
      std::vector<float> e = c.second.emb;
      e.resize((size_t)512 * wan_.text_dim(), 0.f);
      const DBuf d = upload(e);
      with_room("conditioning", &wan_.weights(), [&] { wan_.prepare_cond(d.as<float>(), 512, {{T1, h / 2, w / 2}}, img, o); });
    };
    for (auto& x : words) pc.push_back(std::make_unique<WanCond>()), cond(x.second, *pc.back());
    if (use_cfg) cond(tu, pu);
  };
  auto embedded = [&](const std::vector<float>& tok, const std::vector<float>& mask, WanDiT::Patches k, DBuf& to) {
    const int n = (int)(tok.size() / 80);
    if (!to) to = DBuf((size_t)n * I.D * 4);
    with_room("driving video", &wan_.weights(), [&] {
      const DBuf a = upload(tok), b = upload(mask);
      wan_.embed(k, a.as<float>(), n, to.as<float>(), false);
      wan_.embed(WanDiT::Mask, b.as<float>(), n, to.as<float>(), true);
      sync();
    });
  };

  // ---- segments (windows: one with all of them) ----
  for (size_t s = 0; s < pieces.size(); s++) {
    const scail::Piece& p = pieces[s];
    const int F = p.n, T = (F - 1) / 4 + 1;
    const std::vector<scail::Window> win = windowed ? scail::windows(T, LT, OT) : std::vector<scail::Window>{{0, T, 0}};
    ev({{"event", "segment"}, {"segment", s + 1}, {"total", pieces.size()}});
    // ---- the frames known of the one before ----
    t.reset();
    std::vector<float> given;
    const int known = s ? (over - 1) / 4 + 1 : back;
    if (known) {
      given = wan_to_rows(encode([&](int f) { return tail.data() + (size_t)f * fv; }, over, H, W), known, h, w, 16);
      wan_dump(strf("scail_%zu_given.f32", s).c_str(), given);
      wan_dump(strf("scail_%zu_tail.f32", s).c_str(), tail);
      joiner.after(tail.data(), over);
    }
    if (wanvae_.loaded()) wanvae_.unload();
    timings["vae_encode_ms"] = timings.value("vae_encode_ms", 0.0) + t.ms();
    if (stop()) return;

    t.reset();
    if (!s) ev({{"event", "stage"}, {"stage", "load_dit"}});
    load();
    load_ms += t.ms();
    t.reset();
    if (!pics) embedded(pic_rows, pic_mask, WanDiT::Video, pics);
    DBuf pose_d;  // the driving video's tokens of a pass
    const size_t pt = (size_t)hw / 4;
    auto pose_of = [&](const scail::Window& v) {
      const auto cut = [&](const std::vector<float>& a, int C) { return std::vector<float>(a.begin() + v.at * pt * C, a.begin() + (v.at + v.n) * pt * C); };
      if (win.size() == 1) embedded(pose_rows[s], pose_mask[s], WanDiT::Pose, pose_d);
      else embedded(cut(pose_rows[s], 80), cut(pose_mask[s], 112), WanDiT::Pose, pose_d = DBuf());
    };
    if (win.size() == 1) pose_of(win[0]);
    embed_ms += t.ms();
    if (stop()) return;

    // ---- sampling ----
    ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
    t.reset();
    const size_t one = (size_t)hw * 64;  // values of a latent frame
    std::vector<float> x((size_t)T * one);
    rng.normal(x.data(), x.size());
    if (windowed && job["windows"].value("free_noise", true))
      scail::free_noise(x, one, T, LT, OT, [&](int n) {
        std::vector<float> r(n);
        std::vector<int> o(n);
        rng.normal(r.data(), n);
        for (int i = 0; i < n; i++) o[i] = i;
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return r[a] < r[b]; });
        return o;
      });
    wan_dump(strf("motion_noise%zu.f32", s).c_str(), x);
    if (old_one) {
      const std::vector<float>& o = old_rows[s];
      const float a = sigmas[0];
      for (size_t i = 0; i < x.size(); i++) x[i] = a * x[i] + (1.f - a) * o[i];
    }
    auto pin = [&](std::vector<float>& v, const std::vector<float>& how) {
      for (int f = 0; f < known; f++) {
        float* a = v.data() + f * one;
        const float* b = given.data() + f * one;
        if (how[f] >= 1.f) memcpy(a, b, one * 4);
        else
          for (size_t k = 0; k < one; k++) a[k] = how[f] * b[k] + (1.f - how[f]) * a[k];
      }
    };
    const std::vector<float> whole(known, 1.f);
    pin(x, whole);
    const int Tw = win[0].n + (win.size() > 1);
    std::vector<float> in((size_t)Tw * hw * 80);
    DBuf dx(in.size() * 4), dv((size_t)Tw * one * 4);
    AccelRun ac(accel, steps);
    cfg.fit(steps);
    std::vector<std::unique_ptr<AccelRun>> others;  // the other windows' caches
    for (size_t k = 1; k < win.size() && cached; k++) others.push_back(std::make_unique<AccelRun>(accel, steps)), others.back()->cache.host = in_ram;
    ac.cache.host = in_ram;
    Guidance guide = Guidance::of(job);
    int evals = 0;
    std::vector<float> v, vu;
    WanDiT::Pass::First first;
    Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
      const int step = AccelRun::step_of(sigmas, sigma);
      if (lora_times.timed())
        if (std::vector<LoraSpec> now = lora_times.at(sigma, std::log((double)shift)); active_loras(now) != active_loras(loras)) {
          loras = std::move(now);  // (what the network made of the words, the pictures and the driving video goes with them)
          pc.clear(), places.clear();
          pu = WanCond();
          pics.reset();
          load();
          embedded(pic_rows, pic_mask, WanDiT::Video, pics);
          if (win.size() == 1) pose_of(win[0]);
          ac.cache.invalidate();
          for (auto& m : others) m->cache.invalidate();
        }
      const AccelRun::Guide gm = ac.begin(step, use_cfg && cfg.on(step));
      for (auto& m : others) m->begin(step, false);
      const std::vector<float> how = hold.at(step, known);
      std::vector<float> now = xin;
      pin(now, how);
      const bool with_pose = driving(step);
      std::vector<float> sum(win.size() > 1 ? (size_t)T : 0);
      if (win.size() > 1) v.assign(x.size(), 0.f), vu.assign(gm == AccelRun::Full ? x.size() : 0, 0.f);
      for (auto& wd : win) {
        if (cancel) break;
        AccelRun& own = &wd == &win[0] || others.empty() ? ac : *others[&wd - &win[0] - 1];
        // 16 channels of the latent, 4 that say what is known
        each_range((size_t)wd.n * hw * 4, 4096, [&](size_t a, size_t b) {
          for (size_t i = a; i < b; i++) {
            const size_t f = wd.at + i / ((size_t)hw * 4);
            memcpy(in.data() + i * 20, now.data() + (wd.at * (size_t)hw * 4 + i) * 16, 16 * 4);
            std::fill_n(in.data() + i * 20 + 16, 4, f < (size_t)known ? how[f] : 0.f);
          }
        });
        h2d(dx.get(), in.data(), (size_t)wd.n * hw * 80 * 4);
        if (win.size() > 1 && with_pose) pose_of(wd);
        WanDiT::Pass a;
        a.x = dx.as<float>(); a.t = time_of(sigma); a.v_out = dv.as<float>(); a.plain_mask = true;
        a.places = &place(wd.n, with_pose);
        a.fixed.push_back({0, (more + 1) * hw, pics.as<float>()});
        first.ready = false;
        if (shared && gm == AccelRun::Full) a.first = &first;
        if (with_pose) a.fixed.push_back({(more + 1 + wd.n) * hw, (int)(wd.n * pt), pose_d.as<float>()});
        if (cached) a.cache = own.cache_ptr();
        auto pass = [&](const WanCond& c, int slot, std::vector<float>& to) {
          a.c = &c; a.cache_pass = slot;
          const std::string dump = strf("scail_%zu_%d_%d_%d", s, evals, wd.at, slot);
          if (dumping) wan_dump((dump + "_in.f32").c_str(), std::vector<float>(in.begin(), in.begin() + (size_t)wd.n * hw * 80));
          int tries = 0;
          with_room("sampling", &wan_.weights(), [&] {
            if (tries++) own.cache.invalidate(), first.ready = false;
            wan_.forward(a);
          });
          const std::vector<float> r = download<float>(dv.get(), (size_t)wd.n * one);
          wan_dump((dump + "_v.f32").c_str(), r);
          if (win.size() == 1) { to = r; return; }
          each_range(wd.n, 1, [&](size_t f0, size_t f1) {
            for (size_t f = f0; f < f1; f++) {
              const float g = scail::weight(wd, (int)f);
              float* o = to.data() + (wd.at + f) * one;
              for (size_t k = 0; k < one; k++) o[k] += g * r[f * one + k];
            }
          });
        };
        size_t say = 0;
        const int mid = p.at + (windowed ? 4 * (wd.at + wd.n / 2) : known ? over : 0);
        while (say + 1 < words.size() && words[say + 1].first <= mid) say++;
        pass(*pc[say], 0, v);
        if (gm == AccelRun::Full && !cancel) pass(pu, 1, vu);
        if (win.size() > 1)
          for (int f = 0; f < wd.n; f++) sum[wd.at + f] += scail::weight(wd, f);
      }
      if (cancel) { x0 = now; return; }
      if (win.size() > 1)
        for (auto* o : {&v, &vu})
          for (size_t k = 0; k < o->size(); k++) (*o)[k] /= sum[k / one];
      if (gm != AccelRun::None) guide.combine(ac, gm, cfg[step], v, vu, now.data(), sigma, step, 16);
      if (!s) wan_dump(strf("motion_v%d.f32", evals).c_str(), v);
      evals++;
      each_range(v.size(), 4096, [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) x0[k] = now[k] - sigma * v[k]; });
      pin(x0, how);
    };
    Timer step_t;
    std::optional<sched::FreeRounding> rounds_dit(std::in_place, dit_p.free);
    const bool ok = sample(smp, sigmas, x, rng, model, [&](int, int, const std::vector<float>& x0) {
      json e = {{"event", "step"}, {"step", ++done_steps}, {"total", steps * (int)pieces.size()}, {"ms", step_t.ms()}};
      step_t.reset();
      if (!preview.empty()) {
        std::vector<float> f(one);  // (the preview reads a patch's values as (channel, row, column))
        const float* a = x0.data() + (size_t)(T / 2) * one;
        for (size_t i = 0; i < (size_t)hw; i++)
          for (int q = 0; q < 4; q++)
            for (int c = 0; c < 16; c++) f[i * 64 + c * 4 + q] = a[i * 64 + q * 16 + c];
        const std::vector<uint8_t> rgb = preview_rgb_wan21(f, h / 2, w / 2);
        const std::string to = preview + strf(".%d", done_steps);
        std::ofstream(to, std::ios::binary).write((const char*)rgb.data(), (std::streamsize)rgb.size());
        e["preview"] = to; e["preview_w"] = w; e["preview_h"] = h;
      }
      ev(e);
      return !cancel.load();
    });
    ac.cache.release();
    json hits = json::array();
    for (auto& m : others) hits.push_back(m->cache.hits());
    others.clear();
    first.x.reset();
    if (!ok || cancel) { ev({{"event", "cancelled"}}); return; }
    pin(x, hold.at(steps - 1, known));
    if (accel.any()) {
      accel_report.push_back(ac.report());
      if (!hits.empty()) accel_report.back()["windows"] = hits;  // (the other windows'; the first one's: cache_hits)
    }
    rounds_dit.reset();
    sampling_ms += t.ms();
    LOGI("SCAIL-2: %d rows a pass, scratch peak %.2f GiB, %.2f GiB reserved", rows1, scratch_peak_reset() / 1073741824.0, reserve / 1073741824.0);

    // ---- frames ----
    t.reset();
    const std::vector<float> z = wan_from_rows(x, T, h, w, 16);
    wan_dump(strf("motion_latent%zu.f32", s).c_str(), z);
    wan_dump(strf("scail_%zu_x.f32", s).c_str(), x);
    if (win.size() == 1) wan_dump(strf("scail_%zu_pose.f32", s).c_str(), pose_rows[s]);
    ev({{"event", "stage"}, {"stage", "vae_decode"}});
    const bool goes_on = s + 1 < pieces.size();
    if (!goes_on) pc.clear(), pu = WanCond(), pics.reset();
    dx.reset(); dv.reset(); pose_d.reset();
    ensure_wanvae(vae_path, false, true, wan_vae_work(false, false, W, H));
    const int old = known ? over : 0;                                                   // frames that are there already
    const int keep_t = goes_on ? std::min(T - 1, (over + 3) / 4) : 0;                   // latent frames whose pixels the next segment needs as they are
    int got = 0;
    auto write = [&](const uint8_t* rgb, int m) {
      for (int i = 0; i < m; i++, got++)
        if (got >= old && written < want) file.write((const char*)rgb + i * fv, (std::streamsize)fv), written++;
      ev({{"event", "decode_frame"}, {"frame", written}, {"total", want}});
    };
    auto bytes = [](const float* f, size_t n) {
      std::vector<uint8_t> u(n);
      each_range(n, 4096, [&](size_t a, size_t b) { for (size_t i = a; i < b; i++) u[i] = (uint8_t)std::clamp(rintf((f[i] + 1.f) * 127.5f), 0.f, 255.f); });
      return u;
    };
    with_room("VAE decode", &wan_.weights(), [&] {
      got = 0;
      const int before = written;
      const auto place_ = file.tellp();
      try {
        const size_t lz = (size_t)h * w * 16;
        wanvae_.decode_begin();
        if (known && join != scail::Join::None) {  // all of its frames at once: their colours follow from the first ones
          std::vector<float> all;
          wanvae_.decode_chunk(z.data(), T, h, w, all);
          wan_dump(strf("scail_%zu_frames.f32", s).c_str(), all);
          joiner.match(all.data() + old * fv, F - old);
          write(bytes(all.data(), all.size()).data(), F);
          if (goes_on) tail.assign(all.end() - fv * over, all.end());
        } else {
          if (T > keep_t) wanvae_.decode_rgb(z.data(), T - keep_t, h, w, write);
          if (keep_t) {
            std::vector<float> last;
            const int m = wanvae_.decode_chunk(z.data() + (T - keep_t) * lz, keep_t, h, w, last);
            write(bytes(last.data(), last.size()).data(), m);
            tail.assign(last.end() - fv * over, last.end());
          }
        }
        wanvae_.decode_end();
      } catch (...) {
        written = before;
        file.seekp(place_);
        throw;
      }
    });
    if (!file) FAIL("cannot write %s", out.c_str());
    decode_ms += t.ms();
    if (stop()) return;
  }
  file.close();
  std::rename((out + ".tmp").c_str(), out.c_str());
  timings["dit_load_ms"] = load_ms;
  timings["embed_ms"] = embed_ms;
  timings["sampling_ms"] = sampling_ms;
  timings["vae_decode_ms"] = decode_ms;
  if (!accel_report.empty()) timings["accel"] = accel_report.size() == 1 ? accel_report[0] : accel_report;
  timings["total_ms"] = total.ms();
  device_trim();
  ev({{"event", "done"}, {"output_video", out}, {"width", W}, {"height", H}, {"frames", written}, {"fps", job.value("fps", 16)}, {"segments", pieces.size()}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
