// Krea 2 generation: Qwen3-VL-4B (12 hidden-state taps) -> Krea 2 DiT -> Qwen-Image (Wan2.1) VAE.
// Job fields (besides the common ones, see engine.cpp):
//   "model": "krea"
//   "cond" / "uncond": {"tokens": [...], "drop": 34}   template token ids [system prefix | prompt | assistant suffix]
//                       without padding; the first `drop` rows (the system prefix) are not text conditioning
//   "te_taps": [2, 5, ..., 35]  Qwen3-VL hidden_states indices fed to the text fusion (official default)
//   "cfg": standard CFG scale, v = u + cfg (c - u) (Krea's guidance_scale g is cfg = g + 1); <= 1: no uncond pass
//   "mu": time-shift (default: 1.15 when "distilled" is set, else resolution dependent 0.5 .. 1.15)
//   "scheduler": "krea" (official) or an engine scheduler; "steps"; "sampler"; img2img / inpainting as MOSS-Image.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

std::string strengths_key(const std::vector<float>& s);
bool is_oom(const std::exception& e);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

// ComfyUI's Wan 2.1 / Qwen-Image latent preview factors (normalised latents)
static const float kWan21Rgb[16][3] = {
    {-0.1299f, -0.1692f, 0.2932f}, {0.0671f, 0.0406f, 0.0442f},   {0.3568f, 0.2548f, 0.1747f},  {0.0372f, 0.2344f, 0.1420f},
    {0.0313f, 0.0189f, -0.0328f},  {0.0296f, -0.0956f, -0.0665f}, {-0.3477f, -0.4059f, -0.2925f}, {0.0166f, 0.1902f, 0.1975f},
    {-0.0412f, 0.0267f, -0.1364f}, {-0.1293f, 0.0740f, 0.1636f},  {0.0680f, 0.3019f, 0.1128f},  {0.0032f, 0.0581f, 0.0639f},
    {-0.1251f, 0.0927f, 0.1699f},  {0.0060f, -0.0633f, 0.0005f},  {0.3477f, 0.2275f, 0.2950f},  {0.1984f, 0.0913f, 0.1861f}};
static const float kWan21RgbBias[3] = {-0.1835f, -0.0868f, -0.3360f};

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
                         const std::vector<KreaDiT::LoraSpec>& loras, size_t reserve) {
  dit_reserve_ = reserve;
  bool load = !(krea_.loaded() && krea_.path() == path && krea_.conv() == conv);
  if (!load && krea_.lora_needs_reload(loras, lora_dynamic_)) {
    LOGI("Krea DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(krea_.weights(), reserve, "krea", "Krea DiT");
  }
  if (load) {
    if (krea_.loaded()) { krea_.unload(); krea_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("blocks.") != std::string::npos && kv.first.find("txtfusion") == std::string::npos)
        n = (size_t)t.numel() * kern::dt_bits(conv.to) / 8;
      need += n;
    }
    drop_krea_caches();
    make_room(need + reserve, "krea");
    krea_.load(path, conv, reserve);
  }
  krea_.set_act(act ? *act : krea_.native_act());
  krea_.set_attn8(attn8);
  krea_.set_loras(loras, lora_dynamic_);
  std::string key = path + "|" + wconv_name(conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) key += strf("|%s@%g", l.path.c_str(), l.strength);
  if (key != krea_key_) drop_krea_caches();
  krea_key_ = key;
}

std::pair<std::string, Engine::Cond> Engine::krea_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& taps,
                                                       const json& c, const std::function<void(json)>& ev, json& timings) {
  std::string tk;
  for (int v : taps) tk += strf("%d,", v);
  const std::vector<int> ids = c.at("tokens").get<std::vector<int>>();
  const int drop = c.value("drop", 0);
  const std::string ck =
      "krea|" + te_path + "|" + stage_key(te_p) + "|" + tk + "|" + strf("%d|", drop) + hex(fnv(ids.data(), ids.size() * 4));
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    if ((int)ids.size() <= drop) FAIL("token list shorter than the dropped prefix");
    ensure_te(te_path, te_p, StagePrec{}, false);
    if (te_.cfg().hybrid) LOGW("Krea 2 expects the Qwen3-VL-4B text encoder; %s is a Qwen3.5 checkpoint", te_path.c_str());
    DBuf hb = te_.encode_taps(ids, taps);
    const int Hd = te_.cfg().hidden;
    const size_t row = (size_t)taps.size() * Hd;
    Cond out;
    out.L = (int)ids.size() - drop;
    out.emb.resize((size_t)out.L * row);
    d2h(out.emb.data(), hb.as<float>() + (size_t)drop * row, out.emb.size() * 4);
    cond_cache_[ck] = std::move(out);
    timings["te_mode"] = te_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<float> Engine::krea_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev) {
  const std::string k = vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_vae(vae_path);
    if (!vae_.wan21()) FAIL("Krea 2 needs the Qwen-Image (Wan2.1, 16 channel) VAE; %s is another VAE", vae_path.c_str());
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    const int lh = im.h / 16, lw = im.w / 16;
    DBuf l = vae_.encode(im.px.data(), im.h, im.w);
    lat_cache_[k] = patchify16(download<float>(l.get(), (size_t)lh * lw * 64), lh, lw);
  }
  return lat_cache_.at(k);
}

std::vector<uint8_t> Engine::krea_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x,
                                        int lh, int lw) {
  const int W = lw * 16, H = lh * 16;
  ensure_vae(vae_path);
  if (!vae_.wan21()) FAIL("Krea 2 needs the Qwen-Image (Wan2.1, 16 channel) VAE; %s is another VAE", vae_path.c_str());
  const std::vector<float> lat = unpatchify16(x, lh, lw);
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    FILE* fp = fopen(strf("%s/krea_final_latent.f32", dd).c_str(), "wb");
    fwrite(lat.data(), 4, lat.size(), fp);
    fclose(fp);
  }
  DBuf dl = upload(lat);
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  const size_t mbase = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
  std::vector<uint8_t> img;
  for (int attempt = 1;; attempt++) {
    try {
      img = vae_.decode(dl.as<float>(), 2 * lh, 2 * lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, (size_t)W * H * kWan21DecodePerPixel, "vae");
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
  std::vector<KreaDiT::LoraSpec> loras;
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
  const float cfg = job.value("cfg", 1.f);
  const std::vector<int> taps = job.value("te_taps", std::vector<int>{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35});

  std::string wkey = "krea|" + dit_path + "|" + wconv_name(dit_conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) wkey += strf("|%s@%g", l.path.c_str(), l.strength);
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
    return krea_text(te_path, te_p, taps, cj, ev, timings);
  };
  const std::pair<std::string, Cond> tc = text_in(job.at("cond"));
  const bool has_uncond = job.contains("uncond") && !job["uncond"].is_null();
  const bool use_cfg = cfg > 1.f && has_uncond;
  const std::pair<std::string, Cond> tu = use_cfg ? text_in(job.at("uncond")) : std::pair<std::string, Cond>();
  const std::string& ck = tc.first;
  const std::string& uk = tu.first;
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
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const size_t per_row = 170000;  // stacked-pass scratch per row (estimate; KORAT_BATCH_MEM=1 measures)
  const int rows_c = T + cond_c.L, rows_u = use_cfg ? T + cond_u.L : 0;
  const int rows = rows_c + rows_u;
  const Accel accel = parse_accel(job);
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, std::max(rows_c, rows_u), D); };
  {
    const int Mrows = std::max(rows_c, rows_u);
    size_t reserve = std::max((size_t)Mrows * per_row, (size_t)W * H * kWan21DecodePerPixel) +
                     cache_bytes(krea_.loaded() ? krea_.dim() : 6144) + (1536ull << 20);
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, (size_t)max_batch_rows_ * per_row + (1536ull << 20));
    ensure_krea(dit_path, dit_conv, dit_p.a, dit_p.attn8, loras, reserve);
  }
  if (te_hidden && te_hidden != krea_.text_dim()) FAIL("text encoder hidden size %d, Krea 2 needs %d", te_hidden, krea_.text_dim());
  if (ntaps != krea_.text_taps()) FAIL("%d hidden-state taps, the DiT fuses %d", ntaps, krea_.text_taps());
  const WT act = krea_.act();
  const bool attn8 = dit_p.attn8;
  timings["dit_mode"] = krea_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  const std::string mk = krea_key_ + "|a=" + kern::dt_name(act) + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(strengths);
  const std::string kc = mk + "#" + ck + strf("#%dx%d", lw, lh), ku = use_cfg ? mk + "#" + uk + strf("#%dx%d", lw, lh) : "";
  krea_conds_.remove_if([&](const KreaCondEntry& e) { return e.c.use_count() == 1 && e.key != kc && e.key != ku; });
  {
    const size_t resident = (size_t)(cond_c.L + cond_u.L) * krea_.dim() * 4 + (size_t)rows * 64 * 4 * 8 + cache_bytes(krea_.dim());
    wait_vram(g, resident, rows, per_row, (size_t)W * H * kWan21DecodePerPixel);
    job_rows = rows;
  }
  krea_.set_act(act);
  krea_.set_attn8(attn8);
  auto get_cond = [&](const std::string& key, const Cond& c) -> std::shared_ptr<KreaCond> {
    for (auto& e : krea_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    auto kc2 = std::make_shared<KreaCond>();
    krea_.prepare_cond(demb.as<float>(), c.L, lh, lw, *kc2, sp_ptr);
    krea_conds_.push_back({key, kc2});
    return kc2;
  };
  std::shared_ptr<KreaCond> pc = get_cond(kc, cond_c);
  std::shared_ptr<KreaCond> pu = use_cfg ? get_cond(ku, cond_u) : nullptr;
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- schedule ----
  t.reset();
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
  const int nsteps = (int)sigmas.size() - 1;
  (void)nsteps;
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
  const std::string bkey = strf("a=%s%s", kern::dt_name(act), attn8 ? "|attn8" : "");
  std::vector<float> v, vu;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg);
    EvalReq r;
    r.family = 2; r.key = bkey; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>();
    KreaDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.sigma = sigma; it.c = pc.get(); it.strengths = sp_ptr;
    it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.krea.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows_c;
    if (gm == AccelRun::Full) {
      KreaDiT::Item u = it;
      u.c = pu.get(); u.v_out = dvu->as<float>(); u.cache_pass = 1;
      r.krea.push_back(u); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
      r.rows += rows_u;
    }
    eval(r);
    wait_ms += r.wait_ms;
    if (use_cfg) ac.combine(gm, cfg, v, vu);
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
  pc.reset(); pu.reset();
  dvu.reset(); dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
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

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = krea_image(g, vae_path, x, lh, lw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
