// Ideogram 4.6 generation: Qwen3-VL-8B (13 layer-output taps) -> Ideogram 4.6 DiT -> FLUX.2 VAE (raw latents with
// the official per-slot shift / scale). CFG-free, one DiT pass per step (official pipeline_ideogram4_6.py).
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
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

#include "pipeline/ideogram_latent_norm.inc"

std::string strengths_key(const std::vector<float>& s);
bool is_oom(const std::exception& e);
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

// preview at 1/8 resolution: ComfyUI's FLUX.2 linear map on the slot-normalised channels (approximate)
static std::vector<uint8_t> preview_ideo(const std::vector<float>& x0, int h, int w) {
  static const float kRgb[32][3] = {
      {0.0058, 0.0113, 0.0073},   {0.0495, 0.0443, 0.0836},  {-0.0099, 0.0096, 0.0644},  {0.2144, 0.3009, 0.3652},
      {0.0166, -0.0039, -0.0054}, {0.0157, 0.0103, -0.0160}, {-0.0398, 0.0902, -0.0235}, {-0.0052, 0.0095, 0.0109},
      {-0.3527, -0.2712, -0.1666}, {-0.0301, -0.0356, -0.0180}, {-0.0107, 0.0078, 0.0013}, {0.0746, 0.0090, -0.0941},
      {0.0156, 0.0169, 0.0070},   {-0.0034, -0.0040, -0.0114}, {0.0032, 0.0181, 0.0080},  {-0.0939, -0.0008, 0.0186},
      {0.0018, 0.0043, 0.0104},   {0.0284, 0.0056, -0.0127},  {-0.0024, -0.0022, -0.0030}, {0.1207, -0.0026, 0.0065},
      {0.0128, 0.0101, 0.0142},   {0.0137, -0.0072, -0.0007}, {0.0095, 0.0092, -0.0059},  {0.0000, -0.0077, -0.0049},
      {-0.0465, -0.0204, -0.0312}, {0.0095, 0.0012, -0.0066}, {0.0290, -0.0034, 0.0025},  {0.0220, 0.0169, -0.0048},
      {-0.0332, -0.0457, -0.0468}, {-0.0085, 0.0389, 0.0609}, {-0.0076, 0.0003, -0.0043}, {-0.0111, -0.0460, -0.0614}};
  static const float kBias[3] = {-0.0329f, -0.0718f, -0.0851f};
  const int W2 = 2 * w;
  std::vector<uint8_t> rgb((size_t)4 * h * w * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
          const float* t = x0.data() + ((size_t)y * w + x) * 128 + (dy * 2 + dx) * 32;
          for (int c = 0; c < 3; c++) {
            float v = kBias[c];
            for (int k = 0; k < 32; k++) v += t[k] * kRgb[k][c];
            v = std::min(1.f, std::max(-1.f, v));
            rgb[(((size_t)(2 * y + dy)) * W2 + 2 * x + dx) * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
          }
        }
  return rgb;
}

void Engine::ensure_ideogram(const std::string& path, const WConv& conv, std::optional<WT> act,
                             const std::vector<IdeogramDiT::LoraSpec>& loras, size_t reserve) {
  dit_reserve_ = reserve;
  bool load = !(ideo_.loaded() && ideo_.path() == path && ideo_.conv() == conv);
  if (!load && ideo_.lora_needs_reload(loras, lora_dynamic_)) {
    LOGI("Ideogram DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(ideo_.weights(), reserve, "ideogram", "Ideogram DiT");
  }
  if (load) {
    if (ideo_.loaded()) { ideo_.unload(); ideo_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("layers.") != std::string::npos && kv.first.find("adaln_modulation") == std::string::npos)
        n = (size_t)t.numel() * kern::dt_bits(conv.to) / 8;
      need += n;
    }
    drop_ideo_caches();
    make_room(need + reserve, "ideogram");
    ideo_.load(path, conv, reserve);
  }
  ideo_.set_act(act ? *act : ideo_.native_act());
  ideo_.set_loras(loras, lora_dynamic_);
  std::string key = path + "|" + wconv_name(conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) key += strf("|%s@%g", l.path.c_str(), l.strength);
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
  std::string tk;
  for (int v : taps) tk += strf("%d,", v);
  if (ids.empty()) FAIL("empty prompt");
  const std::string ck = "ideogram|" + te_path + "|" + stage_key(te_p) + "|" + tk + "|" + hex(fnv(ids.data(), ids.size() * 4));
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te(te_path, te_p, StagePrec{}, false);
    if (te_.cfg().hybrid) LOGW("Ideogram 4.6 expects the Qwen3-VL-8B text encoder; %s is a Qwen3.5 checkpoint", te_path.c_str());
    DBuf hb = te_.encode_taps(ids, taps);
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
  if (p == 4 && (im.w % 32 || im.h % 32)) FAIL("reference image %dx%d: sides must be multiples of 32", im.w, im.h);
  if (im.w % (8 * p) || im.h % (8 * p)) FAIL("image size %dx%d must be a multiple of %d", im.w, im.h, 8 * p);
  const std::string k = "ideo|" + vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + (p == 4 ? "" : strf("|%d", p));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_fvae(vae_path);
    if (fvae_.zc() != 32) FAIL("Ideogram 4.6 needs the FLUX.2 VAE (32 latent channels); %s has %d", vae_path.c_str(), fvae_.zc());
    const std::vector<float> rgb = rgb_m11(im);
    lat_cache_[k] = ideo_pack(fvae_.encode_raw(rgb.data(), im.h, im.w), im.h / 8, im.w / 8, p);
  }
  return lat_cache_.at(k);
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
  std::vector<float> rgb;
  for (int attempt = 1;; attempt++) {
    try {
      rgb = fvae_.decode_raw(dl.as<float>(), 2 * lh, 2 * lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, (size_t)W * H * kFlux2DecodePerPixel, "fvae");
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
  std::vector<IdeogramDiT::LoraSpec> loras;
  std::vector<float> strengths;
  if (M.contains("loras"))
    for (auto& l : M["loras"]) {
      const float sv = l.value("strength", 1.f);
      loras.push_back({l.at("path").get<std::string>(), lora_dynamic_ ? 1.f : sv});
      strengths.push_back(sv);
    }
  if (!lora_dynamic_) strengths.clear();
  const std::vector<float>* sp_ptr = strengths.empty() ? nullptr : &strengths;
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const std::vector<int> taps = job.value("te_taps", std::vector<int>{1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36});

  std::string wkey = "ideogram|" + dit_path + "|" + wconv_name(dit_conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) wkey += strf("|%s@%g", l.path.c_str(), l.strength);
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
        rkey += "ideo|" + vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + ";";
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
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const size_t per_row = 150000;  // stacked-pass scratch per row (estimate; KORAT_BATCH_MEM=1 measures)
  const int R = (int)(refs.size() / IdeogramDiT::CREF);
  const int rows = T + cond_c.L + R;
  const Accel accel = parse_accel(job);
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(1, T, rows, D); };
  {
    size_t reserve = std::max((size_t)rows * per_row, (size_t)W * H * kFlux2DecodePerPixel) +
                     (size_t)cond_c.L * 53248 * 10 + cache_bytes(ideo_.loaded() ? ideo_.dim() : 4608) + (1536ull << 20);
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, (size_t)max_batch_rows_ * per_row + (1536ull << 20));
    ensure_ideogram(dit_path, dit_conv, dit_p.a, loras, reserve);
  }
  if (ntaps * (te_hidden ? te_hidden : ideo_.text_features() / ntaps) != ideo_.text_features())
    FAIL("%d taps of %d features, the DiT takes %d text features", ntaps, te_hidden, ideo_.text_features());
  if (cond_c.emb.size() != (size_t)cond_c.L * ideo_.text_features())
    FAIL("text features %zu per token, the DiT takes %d", cond_c.emb.size() / cond_c.L, ideo_.text_features());
  const WT act = ideo_.act();
  timings["dit_mode"] = ideo_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  const std::string mk = ideo_key_ + "|a=" + kern::dt_name(act) + "|s=" + strengths_key(strengths);
  const std::string kc = mk + "#" + ck + "#" + rkey + strf("#%dx%d", lw, lh);
  ideo_conds_.remove_if([&](const IdeoCondEntry& e) { return e.c.use_count() == 1 && e.key != kc; });
  {
    const size_t resident = (size_t)(cond_c.L + R) * ideo_.dim() * 4 + (size_t)rows * 512 + (size_t)T * 128 * 4 * 8 +
                            cache_bytes(ideo_.dim());
    wait_vram(g, resident, rows, per_row, (size_t)W * H * kFlux2DecodePerPixel);
    job_rows = rows;
  }
  ideo_.set_act(act);
  std::shared_ptr<IdeoCond> pc;
  for (auto& e : ideo_conds_)
    if (e.key == kc) pc = e.c;
  if (!pc) {
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(cond_c.emb);
    DBuf drefs = R ? upload(refs) : DBuf();
    pc = std::make_shared<IdeoCond>();
    ideo_.prepare_cond(demb.as<float>(), cond_c.L, ntaps, R ? drefs.as<float>() : nullptr, ref_grids, lh, lw, *pc,
                       sp_ptr);
    ideo_conds_.push_back({kc, pc});
  }
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- schedule: sigma = 1 - t (t = 0 noise, 1 clean) ----
  t.reset();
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
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("a=%s", kern::dt_name(act));
  std::vector<float> v;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    ac.begin(AccelRun::step_of(sigmas, sigma), false);
    EvalReq r;
    r.family = 3; r.key = bkey; r.act = act; r.x = &xin; r.dx = dx->as<float>();
    IdeogramDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.t = time_of(sigma); it.c = pc.get(); it.strengths = sp_ptr;
    it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.ideo.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows;
    eval(r);
    wait_ms += r.wait_ms;
    for (size_t k = 0; k < v.size(); k++) x0[k] = xin[k] + sigma * v[k];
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
  pc.reset();
  dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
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
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = ideo_image(g, vae_path, x, lh, lw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
