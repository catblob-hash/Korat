// Graph execution, one node at a time: the values nodes hand on (text conditionings, latents) and the commands that
// make and use them besides "sample" (= generate with values, see engine.h). A value lives here, in host memory,
// under an id the caller picked, until the caller frees it; reading one shares it (a job holds what it reads even
// when it is freed meanwhile). Every stage runs the same code as the whole-pipeline job, so a graph of text ->
// sample -> decode gives the pictures that one generate job gives.
#include <algorithm>
#include "models/ltx_duration.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/ideogram_latent_norm.inc"

namespace korat {

std::shared_ptr<const Engine::CondVal> Engine::cond_value(const json& ref, const char* family) {
  const std::string id = ref.at("value").get<std::string>();
  std::lock_guard<std::mutex> lk(val_mu_);
  auto it = cond_vals_.find(id);
  if (it == cond_vals_.end()) FAIL("no conditioning %s here (freed, or the engine restarted)", id.c_str());
  if (it->second->family != family) FAIL("conditioning %s is for %s, this model is %s", id.c_str(), it->second->family.c_str(), family);
  return it->second;
}

std::shared_ptr<const Engine::LatentVal> Engine::latent_value(const json& ref, const char* format) {
  const std::string id = ref.at("value").get<std::string>();
  std::lock_guard<std::mutex> lk(val_mu_);
  auto it = latent_vals_.find(id);
  if (it == latent_vals_.end()) FAIL("no latent %s here (freed, or the engine restarted)", id.c_str());
  if (it->second->format != format)
    FAIL("latent %s is a %s latent, this model takes %s latents", id.c_str(), it->second->format.c_str(), format);
  return it->second;
}

void Engine::put_latent(const std::string& id, LatentVal v) {
  if (id.empty()) FAIL("a value needs an id");
  auto p = std::make_shared<const LatentVal>(std::move(v));
  std::lock_guard<std::mutex> lk(val_mu_);
  latent_vals_[id] = std::move(p);
}

void Engine::free_values(const json& job) {
  std::lock_guard<std::mutex> lk(val_mu_);
  if (job.value("all", false)) {
    cond_vals_.clear();
    latent_vals_.clear();
    return;
  }
  for (auto& v : job.value("values", json::array())) {
    const std::string id = v.get<std::string>();
    cond_vals_.erase(id);
    latent_vals_.erase(id);
  }
}

// GPU memory back to the system after a stage, when no job is in flight
static void trim_if_idle(std::mutex& mu, const int& inflight) {
  bool idle;
  {
    std::lock_guard<std::mutex> lk(mu);
    idle = inflight == 0;
  }
  if (idle) device_trim();
}

static std::vector<RGBAImage> pictures(const json& job, const char* key, std::string& hkey) {
  std::vector<RGBAImage> out;
  for (auto& im : job.value(key, json::array())) {
    out.push_back(load_rgba(im.at("path").get<std::string>(), im.at("w").get<int>(), im.at("h").get<int>()));
    const RGBAImage& b = out.back();
    hkey += hex(fnv(b.px.data(), b.px.size(), b.w * 31 + b.h)) + ",";
  }
  return out;
}

void Engine::text(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  const std::string family = job.value("family", "");
  const std::string vid = job.at("value").get<std::string>();
  const std::string te_path = job.at("te").get<std::string>();
  const json P = job.value("precision", json::object());
  const std::vector<int> ids = job.at("tokens").get<std::vector<int>>();
  json timings;
  Timer total;
  auto v = std::make_shared<CondVal>();
  v->family = family;
  v->tokens = ids;
  const StagePrec te_p = parse_stage(P, "te", kTeDefault), vis_p = parse_stage(P, "vision", kAutoDefault);
  std::pair<std::string, Cond> r;
  double seconds = 0;
  if (family == "moss" || family == "qwen") {
    std::string te_key;
    const std::vector<RGBAImage> te_imgs = pictures(job, "te_images", te_key);
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    if (family == "moss") r = moss_text(te_path, te_p, vis_p, ids, te_imgs, te_key, ev, timings);
    else r = qwen_text(te_path, te_p, vis_p, json{{"tokens", ids}, {"drop", job.value("drop", 0)}, {"weights", job.value("weights", json::array())}}, te_imgs, te_key, ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
    v->te_images = !te_imgs.empty();
    if (family == "moss") r.second.weights = token_weights(job, ids.size());
  } else if (family == "krea" || family == "ideogram") {
    const std::vector<int> taps = job.value("te_taps", family == "krea" ? std::vector<int>{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}
                                                                         : std::vector<int>{1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36});
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    if (family == "krea") r = krea_text(te_path, te_p, vis_p, taps, json{{"tokens", ids}, {"drop", job.value("drop", 0)}, {"te_images", job.value("te_images", json::array())}, {"weights", job.value("weights", json::array())}}, ev, timings);
    else r = ideo_text(te_path, te_p, taps, ids, ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
    v->taps = (int)taps.size();
  } else if (family == "anima") {
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    json c{{"tokens", ids}, {"t5", job.value("t5", std::vector<int>())}, {"t5_weights", job.value("t5_weights", std::vector<float>())}, {"negpip", job.value("negpip", false)}};
    if (job.contains("second")) c["second"] = job["second"];
    r = anima_text(te_path, te_p, c, ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
  } else if (family == "zimage") {
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    r = zimage_text(te_path, te_p, job, ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
  } else if (family == "wan") {
    Exclusive ex(*this);
    r = wan_text(te_path, te_p, ids, ev, timings);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
  } else if (family == "ltx") {
    Exclusive ex(*this);
    r = ltx_cond(job, te_p, ids, ev, timings);  // ("te", "te_proj" and "dit" stand in the command itself)
    if (const std::string head = job.value("duration_head", std::string()); !head.empty()) {  // how long what the words say is
      const Cond& c = r.second;
      const size_t w = c.emb.size() / c.L / 3 * 2;
      seconds = ltx_duration(head, {c.emb.begin(), c.emb.begin() + (size_t)c.L * w}, {c.emb.begin() + (size_t)c.L * w, c.emb.end()});
    }
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
    release_streamed_te();
  } else if (family == "h3") {
    v->tags = job.value("tags", std::vector<int>());
    if (!v->tags.empty() && v->tags.size() != ids.size()) FAIL("tags must match tokens");
    Exclusive ex(*this);  // (the 32B text encoder streams through what the GPU has)
    r = h3_text(te_path, te_p, ids, ev, timings, job.value("seen", json::array()), job.value("embeds", json::array()));
    r.second.weights = token_weights(job, ids.size());
    release_streamed_te();
  } else {
    FAIL("no text encoding for %s", family.c_str());
  }
  v->key = std::move(r.first);
  v->c = std::move(r.second);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  const int L = v->c.L;
  {
    std::lock_guard<std::mutex> lk(val_mu_);
    cond_vals_[vid] = std::move(v);
  }
  trim_if_idle(st_mu_, inflight_);
  timings["total_ms"] = total.ms();
  json done{{"event", "done"}, {"value", vid}, {"tokens", L}, {"timings", timings}};
  if (seconds > 0) done["seconds"] = seconds;
  ev(done);
}

std::vector<float> Engine::image_latent(const std::string& format, const std::string& vae_path, const RGBAImage& im,
                                        const std::function<void(json)>& ev) {
  if (format == "flux2") return flux2_encode(vae_path, im, ev);
  if (format == "flux1") return flux1_latent(vae_path, im, ev);
  if (format == "qwen") return qwen_latent(vae_path, im, ev);
  if (format == "krea") return krea_latent(vae_path, im, ev);
  if (format == "ideogram") return ideo_latent(vae_path, im, 2, ev);
  if (format == "h3") {
    if (im.w % 32 || im.h % 32) FAIL("a picture of %d x %d: sides are multiples of 32", im.w, im.h);
    return h3_picture_latent(vae_path, im);
  }
  FAIL("no latent format %s", format.c_str());
}

std::vector<uint8_t> Engine::latent_image(std::unique_lock<std::timed_mutex>& g, const std::string& format, const std::string& vae_path,
                                          const json& precision, const std::vector<float>& x, int lh, int lw) {
  if (format == "flux2") return flux2_decode(g, vae_path, x, lh, lw);
  if (format == "flux1") return flux1_image(g, vae_path, x, lh, lw);
  if (format == "qwen") {
    DBuf d = upload(x);
    return qwen_image(g, vae_path, d.as<float>(), lh, lw);
  }
  if (format == "krea") return krea_image(g, vae_path, x, lh, lw);
  if (format == "ideogram") return ideo_image(g, vae_path, x, lh, lw);
  if (format == "h3") return h3_image(vae_path, parse_stage(precision, "vae", kH3VaeDefault), x, 2 * lh, 2 * lw, nullptr);
  FAIL("no latent format %s", format.c_str());
}

static const std::atomic<bool>& cancel_never() {
  static const std::atomic<bool> no{false};
  return no;
}

// pixels per latent token of a format
static int token_px(const std::string& format) { return format == "h3" ? 32 : 16; }

void Engine::vae_encode(const json& job, const Emit& emit) {
  const VaeRounds rounds(job);
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  const std::string format = job.value("format", "");
  const std::string vid = job.at("value").get<std::string>();
  const std::string vae_path = job.at("vae").get<std::string>();
  const json& I = job.at("image");
  RGBAImage im = load_rgba(I.at("path").get<std::string>(), I.at("w").get<int>(), I.at("h").get<int>());
  Timer total;
  LatentVal v;
  v.format = format;
  {
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    v.x = image_latent(format, vae_path, im, ev);
    while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  }
  const int px = token_px(format);
  v.h = im.h / px;
  v.w = im.w / px;
  v.C = (int)(v.x.size() / ((size_t)v.h * v.w));
  const int lw = v.w, lh = v.h;
  put_latent(vid, std::move(v));
  trim_if_idle(st_mu_, inflight_);
  ev({{"event", "done"}, {"value", vid}, {"latent_w", lw}, {"latent_h", lh}, {"timings", {{"total_ms", total.ms()}}}});
}

void Engine::vae_decode(const json& job, const Emit& emit) {
  const VaeRounds rounds(job);
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  const std::string format = job.value("format", "");
  // (no "output": the sound of a video's latent alone, without its pictures and their VAE)
  const bool alone = (format == "h3av" || format == "ltx") && !job.contains("output");
  const std::string vae_path = alone ? std::string() : job.at("vae").get<std::string>();
  const std::string out = alone ? std::string() : job.at("output").get<std::string>();
  Timer total;
  auto v = latent_value(job.at("latent"), format.c_str());
  if (format == "h3av") {  // MiniMax H3 audio-video: frames (raw RGB8) and, with an audio VAE, the sound (f32 stereo)
    json timings;
    std::pair<int, int64_t> r;
    int up = 1;  // (an X2 decoder: 2)
    {
      Exclusive ex(*this);  // (the video VAE's ~5 GB)
      r = h3_av_decode(vae_path, parse_stage(job.value("precision", json::object()), "vae", kH3VaeDefault), job.value("audio_vae", std::string()),
                       v->x, v->xa, v->T, 2 * v->h, 2 * v->w, v->frames, v->Ta, out, job.value("output_audio", std::string()), ev, timings);
      if (!alone) up = h3vvae_.up();
    }
    device_trim();
    timings["total_ms"] = total.ms();
    ev({{"event", "done"}, {"output_video", out}, {"width", 32 * v->w * up}, {"height", 32 * v->h * up}, {"frames", r.first}, {"fps", v->fps ? v->fps : 24},
        {"audio_samples", r.second}, {"sample_rate", 32000}, {"timings", timings}});
    return;
  }
  if (format == "ltx") {  // LTX: raw RGB8 frames and, with an audio VAE, the sound (f32 stereo)
    json timings, done;
    json j = job;  // (as generate_ltx's: the files under "models")
    j["models"] = {{"vae", vae_path}};
    for (const char* k : {"decoder", "audio_vae", "vocoder"})
      if (job.contains(k)) j["models"][k] = job[k];
    if (!alone) j["output_video"] = out;
    {
      Exclusive ex(*this);
      std::vector<float> x = alone ? std::vector<float>() : v->x;
      x.insert(x.end(), v->xa.begin(), v->xa.end());
      done = ltx_decode(j, x, alone ? 0 : v->T, v->h, v->w, v->Ta, (float)v->fps, v->seed, ev, cancel_never(), timings, LtxKeyframes{v->keys_at, v->keys});
    }
    device_trim();
    timings["total_ms"] = total.ms();
    done["timings"] = timings;
    ev(done);
    return;
  }
  {
    std::unique_lock<std::timed_mutex> g(gpu_mu_);
    ev({{"event", "stage"}, {"stage", "vae_decode"}});
    save_rgba(out, latent_image(g, format, vae_path, job.value("precision", json::object()), v->x, v->h, v->w));
  }
  const int W = v->w * token_px(format), H = v->h * token_px(format);
  trim_if_idle(st_mu_, inflight_);
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"timings", {{"total_ms", total.ms()}}}});
}

void Engine::latent_convert(const json& job, const Emit& emit) {
  const std::string id = job.value("id", "");
  const std::string to = job.at("format").get<std::string>();
  const std::string vid = job.at("value").get<std::string>();
  const std::string src_id = job.at("latent").at("value").get<std::string>();
  std::shared_ptr<const LatentVal> v;
  {
    std::lock_guard<std::mutex> lk(val_mu_);
    auto it = latent_vals_.find(src_id);
    if (it == latent_vals_.end()) FAIL("no latent %s here (freed, or the engine restarted)", src_id.c_str());
    v = it->second;
  }
  LatentVal o{to, v->C, v->h, v->w, {}};
  if (v->format == to) {
    o.x = v->x;
  } else if ((v->format == "flux2" && to == "ideogram") || (v->format == "ideogram" && to == "flux2")) {
    // one 16x16 token = the raw latent's 2x2 cells of 32 channels: MOSS-Image packs them (c, dy, dx) normalised by
    // the VAE's batch-norm statistics, Ideogram (dy, dx, c) by its own per-slot shift / scale
    std::vector<float> mean, sd;
    Flux2VAE::bn_stats(job.at("vae").get<std::string>(), mean, sd);
    if (v->C != 128) FAIL("latent %s has %d channels, a FLUX.2 latent 128", src_id.c_str(), v->C);
    o.x.resize(v->x.size());
    const bool to_ideo = to == "ideogram";
    for (size_t t = 0; t < (size_t)v->h * v->w; t++)
      for (int c = 0; c < 32; c++)
        for (int q = 0; q < 4; q++) {  // q = dy * 2 + dx
          const int ch = c * 4 + q, k = q * 32 + c;
          const float* in = v->x.data() + t * 128;
          float* out = o.x.data() + t * 128;
          if (to_ideo) out[k] = (in[ch] * sd[ch] + mean[ch] - kIdeoShift[k]) / kIdeoScale[k];
          else out[ch] = (in[k] * kIdeoScale[k] + kIdeoShift[k] - mean[ch]) / sd[ch];
        }
  } else {
    FAIL("a %s latent cannot become a %s latent (another VAE: decode it to a picture and encode that)", v->format.c_str(), to.c_str());
  }
  const int lw = o.w, lh = o.h;
  put_latent(vid, std::move(o));
  emit({{"id", id}, {"event", "done"}, {"value", vid}, {"latent_w", lw}, {"latent_h", lh}});
}

}  // namespace korat
