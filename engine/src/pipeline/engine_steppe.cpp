// Latents made larger by Steppe (models/steppe.h), straight for the VAE: no second pass of the model that made them, no prompt.
//  latent_upscale: {"model": file, "latent": {"value": id}, "format": the latent's, "value": the new one's id, "scale": 2 | 4 (two passes; 1: the frame rate alone), "frames": twice the frame rate,
//                   "vae": file (ideogram: FLUX.2's own statistics lie in it), "precision": {"upscaler": {w, a}},
//                   "sharpness": 0 .. 1 (left out: 0.9 for FLUX.2's latents, the model's own choice for the others; below 0: that), "guidance": 1, "negative": sharpness guided away from, "steps", "shift",
//                   "noise", "seed": 0, "window": source frames at a time, "context"} -> done {"value", "latent_w", "latent_h", "format"}
//    MiniMax H3's videos (format h3av; models/steppe_film.h): the sound goes along as it is; "latent" may be {"video": {path, w, h, frames}, "sound": {path, samples}} too, a video
//    to be encoded ("vae", "audio_vae"; both raw as generate's "init"); "frames": 48 pictures a second in place of 24; "window": in latent frames (whole groups of five are taken)
//  formats: flux2 (MOSS-Image), ideogram (the same VAE, other statistics), krea (Krea 2, Anima: Wan 2.1's), wan21 (clips), h3 (MiniMax H3-Image: comes back as flux2, for FLUX.2's VAE)
//  A generate job of a picture model: "upscaler": the same keys but for latent, format, value: between the last step and the VAE.
#include "models/flux2_vae.h"
#include "models/steppe_film.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/h3_rows.h"
#include "pipeline/latent_orders.h"
#include "pipeline/torch_rng.h"

namespace korat {

void Engine::register_steppe() {
  steppe_ = std::make_shared<Steppe>();
  vram_.add(datapath::VramGov::Model{"steppe", "Steppe", [m = steppe_] { return m->loaded(); }, [m = steppe_] { return m->bytes(); }, nullptr, false, nullptr, [m = steppe_] { m->unload(); }});
  steppe_film_ = std::make_shared<SteppeFilm>();
  vram_.add(datapath::VramGov::Model{"steppe_film", "Steppe (video)", [m = steppe_film_] { return m->loaded(); }, [m = steppe_film_] { return m->bytes(); }, nullptr, false, nullptr, [m = steppe_film_] { m->unload(); }});
}
void Engine::unload_steppe() { steppe_->unload(); steppe_film_->unload(); }

static Steppe::Settings steppe_settings(const json& job, float sharpness) {
  Steppe::Settings s;
  s.sharpness = job.value("sharpness", sharpness);
  s.guidance = job.value("guidance", 1.f);
  s.negative = job.value("negative", -1.f);
  s.steps = job.value("steps", 0); s.shift = job.value("shift", 0.f); s.noise = job.value("noise", -1.f);
  s.window = job.value("window", 0); s.context = job.value("context", 2);
  if (s.steps < 0 || s.steps > 200 || s.shift < 0 || s.guidance < 0 || s.guidance > 20) FAIL("steps 0 to 200, a shift and a guidance from 0 on");
  return s;
}

bool Engine::enlarge_film(const json& job, std::vector<float>& z, int& T, int& h, int& w, const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings) {
  Timer t;
  const std::string path = job.contains("model") ? job["model"].get<std::string>() : job.at("path").get<std::string>();
  const bool frames = job.value("frames", false);
  const int scale = job.value("scale", 2), rounds = scale == 4 ? 2 : 1;
  if (scale != 1 && scale != 2 && scale != 4) FAIL("a latent is made 2 or 4 times as large (scale %d)", scale);
  if (scale == 1 && !frames) FAIL("neither the size nor the frame rate is to grow");
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "upscaler", StagePrec{});
  SteppeFilm& m = *steppe_film_;
  if (!(m.loaded() && m.path() == path)) {
    ev({{"event", "stage"}, {"stage", "load_upscaler"}});
    make_room(size_t(700) << 20, "steppe_film");
  }
  m.load(path, prec);
  Steppe::Settings s = steppe_settings(job, -1.f);
  const uint64_t seed = job.value("seed", (uint64_t)0);
  ev({{"event", "stage"}, {"stage", "upscale"}});
  for (int r = 0; r < rounds; r++) {
    s.space = scale > 1;
    s.time = frames && r == 0;
    make_room(m.work_bytes(T, h, w, s), "steppe_film");
    Timer one;
    Steppe::Out o;
    with_room("latent upscaler", h3_.loaded() ? &h3_.weights() : nullptr, [&] {
      TorchCpuGen gen(seed + r);
      o = m.run(z, T, h, w, s, [&](float* d, size_t n) { gen.randn(d, n); }, [&](int i, int n) {
        ev({{"event", "step"}, {"step", r * n + i}, {"total", rounds * n}, {"ms", one.ms()}});
        one.reset();
      }, cancel);
    });
    if (o.z.empty()) return false;
    z = std::move(o.z); T = o.T; h = o.h; w = o.w;
  }
  timings["upscale_ms"] = t.ms();
  timings["upscaler_mode"] = m.mode_desc();
  return true;
}

std::string Engine::enlarge(const json& job, const std::string& format, const std::string& vae, std::vector<float>& x, int& T, int& h, int& w, const std::function<void(json)>& ev,
                            const std::atomic<bool>& cancel, json& timings) {
  Timer t;
  const std::string path = job.at("model").get<std::string>();
  const bool frames = job.value("frames", false), clip = format == "wan21";
  const int scale = job.value("scale", 2);
  if (scale != 1 && scale != 2 && scale != 4) FAIL("a latent is made 2 or 4 times as large (scale %d)", scale);
  if (scale == 1 && !frames) FAIL("neither the size nor the frame rate is to grow");
  const std::string space = format == "flux2" || format == "ideogram" ? "flux_2" : format == "krea" || format == "wan21" ? "wan_2_1" : format == "h3" ? "h3_image" : "";
  if (space.empty()) FAIL("there is no Steppe upscaler for %s latents", format.c_str());
  {
    const SafeTensors st(path);
    if (!Steppe::is(st)) FAIL("%s is no Steppe upscaler", path.c_str());
  }
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "upscaler", StagePrec{});
  if (!(steppe_->loaded() && steppe_->path() == path)) {
    ev({{"event", "stage"}, {"stage", "load_upscaler"}});
    make_room(size_t(700) << 20, "steppe");
  }
  steppe_->load(path, prec);
  Steppe& m = *steppe_;
  if (m.from() != space) FAIL("%s takes %s latents, this one is %s", path.c_str(), m.from().c_str(), format.c_str());
  const bool turns = m.from() != m.to();
  if (turns && scale != 2) FAIL("%s makes FLUX.2 latents of H3's, once", path.c_str());
  Steppe::Settings s = steppe_settings(job, space == "flux_2" ? 0.9f : -1.f);
  const uint64_t seed = job.value("seed", (uint64_t)0);
  const int C = m.in_channels();
  std::vector<float> z = clip ? std::move(x) : open_up(x, h, w, C, format == "ideogram");
  int H = clip ? h : 2 * h, W = clip ? w : 2 * w;
  std::vector<float> mean, sd;
  if (format == "ideogram") Flux2VAE::bn_stats(vae, mean, sd), between(z, W, mean, sd, false);
  ev({{"event", "stage"}, {"stage", "upscale"}});
  const int rounds = scale == 4 ? 2 : 1;
  for (int r = 0; r < rounds; r++) {
    s.space = scale > 1;
    s.time = frames && r == 0;                                   // (twice the frame rate once)
    make_room(m.work_bytes(T, H, W, s), "steppe");
    TorchCpuGen gen(seed + r);
    Timer one;
    Steppe::Out o;
    with_room("latent upscaler", nullptr, [&] {
      gen = TorchCpuGen(seed + r);
      o = m.run(z, T, H, W, s, [&](float* d, size_t n) { gen.randn(d, n); }, [&](int i, int n) {
        ev({{"event", "step"}, {"step", r * n + i}, {"total", rounds * n}, {"ms", one.ms()}});
        one.reset();
      }, cancel);
    });
    if (o.z.empty()) return "";
    z = std::move(o.z); T = o.T; H = o.h; W = o.w;
  }
  if (format == "ideogram") between(z, W, mean, sd, true);
  const std::string out = turns ? "flux2" : format;
  x = clip ? std::move(z) : fold(z, H / 2, W / 2, turns ? 32 : C, format == "ideogram");
  h = clip ? H : H / 2; w = clip ? W : W / 2;
  timings["upscale_ms"] = t.ms();
  timings["upscaler_mode"] = m.mode_desc();
  return out;
}

void Engine::latent_upscale(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", ""), format = job.value("format", ""), vid = job.at("value").get<std::string>();
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  LatentVal v;
  if (format == "h3av") {
    Exclusive ex(*this);
    v = is_value(job.at("latent")) ? *latent_value(job.at("latent"), "h3av") : h3_latent_of(job.at("latent"), job.value("vae", std::string()), job.value("audio_vae", std::string()));
    std::vector<float> z = h3_open(v.x, v.T, v.h, v.w);
    int T = v.T, h = 2 * v.h, w = 2 * v.w;
    if (!enlarge_film(job, z, T, h, w, ev, cancel, timings)) { ev({{"event", "cancelled"}}); return; }
    if (T != v.T) v.fps = 2 * (v.fps ? v.fps : 24), v.frames = 5 + (T - 2) / 5 * 17;
    v.T = T; v.h = h / 2; v.w = w / 2;
    v.x = h3_fold(z, T, v.h, v.w);
    h3_dump("h3_larger.f32", v.x), h3_dump("h3_larger_a.f32", v.xa);
  } else {
    v = *latent_value(job.at("latent"), format.c_str());
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    int T = std::max(1, v.T);
    const int before = T;
    v.format = enlarge(job, format, job.value("vae", std::string()), v.x, T, v.h, v.w, ev, cancel, timings);
    if (v.format.empty()) { ev({{"event", "cancelled"}}); return; }
    if (format == "wan21") {
      v.T = T;
      v.frames = 4 * (T - 1) + 1;
      if (T != before) v.fps *= 2;
    }
    v.C = (int)(v.x.size() / ((size_t)T * v.h * v.w));
  }
  const int lw = v.w, lh = v.h, T = v.T, fps = v.fps, pictures = v.frames;
  const std::string to = v.format;
  put_latent(vid, std::move(v));
  if (!others_in_flight()) device_trim();
  timings["total_ms"] = total.ms();
  ev({{"event", "done"}, {"value", vid}, {"format", to}, {"latent_w", lw}, {"latent_h", lh}, {"frames", to == "h3av" ? pictures : T}, {"fps", fps}, {"timings", timings}});
}

}  // namespace korat
