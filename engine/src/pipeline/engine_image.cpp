#include "pipeline/engine_image.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "pipeline/dit_controls.h"
#include "pipeline/guidance.h"
#include "pipeline/regions.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace korat {

std::string strengths_key(const std::vector<float>& s);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

std::vector<float> shifted_sigmas(int n, double shift) {
  std::vector<float> s;
  for (int i = 0; i < n; i++) {
    const float t = n == 1 ? 1.f : (float)(1.0 + (1.0 / n - 1.0) * i / (n - 1));
    s.push_back((float)(shift * t / (1.0 + (shift - 1.0) * t)));
  }
  s.push_back(0.f);
  return s;
}

void Engine::ensure_image(const ImageRun& R, const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                          const std::vector<ImageDiT::LoraSpec>& loras, bool dynamic, int rows, size_t reserve, size_t ahead) {
  dit_reserve_ = reserve + ahead;  // what the job keeps free when it starts (the text encoder leaves it)
  if (!idit_ || strcmp(idit_->family(), R.family)) {
    drop_image_caches();
    idit_key_.clear();
    idit_ = R.make();
  }
  ImageDiT& d = *idit_;
  bool load = !(d.loaded() && d.path() == path && conv_serves(d.conv(), conv, d.weight_type(), d.native_act()));
  if (!load && d.lora_needs_reload(loras, dynamic)) {
    LOGI("%s: LoRAs changed and the old ones are merged into the weights, reloading", d.title());
    load = true;
  }
  auto fit = [&] {  // the block placement for this job's working memory (blocks to RAM, or back)
    for (auto* s : d.stacks()) vram_.fit(s->ws(), reserve, "image", "image DiT", ahead);
  };
  if (!load) fit();
  if (load) {
    if (d.loaded()) { d.unload(); idit_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.shape.size() == 2 && t.numel() > (1 << 22))
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    drop_image_caches();
    make_room(need + reserve + ahead, "image");
    d.expect_loras(loras);
    d.load(path, conv, reserve + ahead, rows);  // (not into the decode's room: as fit)
    fit();                                      // the VAE decode's room from the text encoder
  }
  d.set_act({act ? *act : d.native_act(), conv.by});
  d.set_attn8(attn8);
  d.set_loras(loras, dynamic);
  std::string key = std::string(R.family) + "|" + path + "|" + wconv_name(conv) + (dynamic ? "|dyn" : "");
  for (auto& l : loras) key += lora_key(l);
  if (key != idit_key_) drop_image_caches();
  idit_key_ = key;
}

std::vector<ImageDiT*> Engine::ensure_image_nets(const ImageRun& R, const std::vector<std::string>& paths, const WConv& conv, int rows, size_t reserve) {
  if (paths.size() > idit_nets_.size()) FAIL("%zu ControlNets at once, %zu at most", paths.size(), idit_nets_.size());
  for (auto& n : idit_nets_)
    if (n && std::find(paths.begin(), paths.end(), n->path()) == paths.end()) n.reset();
  std::vector<ImageDiT*> out;
  for (const std::string& p : paths) {
    ImageDiT* at = nullptr;
    for (auto& n : idit_nets_)
      if (n && n->path() == p && conv_serves(n->conv(), conv, n->weight_type(), n->native_act())) at = n.get();
    if (at) {
      for (auto* s : at->stacks()) vram_.fit(s->ws(), reserve, "image", at->title());
    } else {
      std::unique_ptr<ImageDiT>* slot = nullptr;
      for (auto& n : idit_nets_)
        if (!slot && (!n || n->path() == p)) slot = &n;
      slot->reset();
      make_room(pak::bytes_of(p) + reserve, "image");
      std::unique_ptr<ImageDiT> n = R.make_net();
      n->load(p, conv, reserve, rows);
      *slot = std::move(n);
      at = slot->get();
    }
    out.push_back(at);
  }
  return out;
}

void Engine::run_image(const json& job, ImageRun& R, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  const std::string dit_path = M.at("dit").get<std::string>();
  const bool keep_latent = job.contains("output_value");
  const TimedLoras loras = timed_loras(M, lora_dynamic_);
  const json P = job.value("precision", json::object());
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % R.px || H % R.px || W <= 0 || H <= 0) FAIL("width/height must be multiples of %d", R.px);
  const int lh = H / R.px, lw = W / R.px, T = lh * lw;
  const StepCfg cfg = parse_cfg(job, 1.f, true);
  const std::vector<ControlJob> ctl = parse_controls(job, W, H);
  if (!ctl.empty() && !R.make_net) FAIL("%s takes no ControlNet", R.family);
  std::vector<std::string> ctl_paths;
  for (auto& c : ctl)
    if (std::find(ctl_paths.begin(), ctl_paths.end(), c.path) == ctl_paths.end()) ctl_paths.push_back(c.path);
  auto net_at = [&](const ControlJob& c) { return std::find(ctl_paths.begin(), ctl_paths.end(), c.path) - ctl_paths.begin(); };

  std::string wkey = std::string(R.family) + "|" + dit_path + "|" + wconv_name(dit_conv) + loras.key + alone(loras.swaps());
  for (auto& p : ctl_paths) wkey += "|c " + p;
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // ---- text ----
  Timer t;
  auto text_in = [&](const json& cj, bool un) -> ImageRun::Text {
    if (is_value(cj)) {
      auto v = cond_value(cj, R.family);
      return {v->key, v->c};
    }
    return R.text(cj, un, ev, timings);
  };
  const ImageRun::Text tc = text_in(job.at("cond"), false);
  const bool use_cfg = cfg.on() && job.contains("uncond") && !job["uncond"].is_null();
  const ImageRun::Text tu = use_cfg ? text_in(job.at("uncond"), true) : ImageRun::Text();
  const Regions regions = Regions::of(job, lh, lw, false);
  std::vector<ImageRun::Text> tr;
  for (auto& r : regions.all) tr.push_back(text_in(r.cond, false));
  while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- reference pictures, img2img / inpainting ----
  t.reset();
  if (R.pictures) R.pictures(ev);
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    if (is_value(J)) {
      auto v = latent_value(J, R.format);
      if (v->w != lw || v->h != lh) FAIL("init latent is %dx%d, the output is %dx%d", v->w * R.px, v->h * R.px, W, H);
      init.x0 = v->x;
    } else {
      if (!R.encode) FAIL("%s has no img2img", R.family);
      const RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = R.encode(im, ev);
    }
    init.C = (int)(init.x0.size() / T);

    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw, lh);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  std::vector<std::vector<float>> given;  // what each ControlNet is given a token
  for (auto& c : ctl) {
    const SafeTensors st(c.path);
    given.push_back(R.given(c, R.net_values(st), ev));
  }
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  // the passes of a step run one after the other: the longer one's rows
  int rows = std::max(R.rows(tc.second, false), use_cfg ? R.rows(tu.second, true) : 0), kept_rows = 0;  // (kept_rows: of the regions' prompts)
  for (auto& r : tr) rows = std::max(rows, R.rows(r.second, false)), kept_rows += R.rows(r.second, false) - T;
  Accel accel = parse_accel(job);
  if (accel.cache_on() && !R.cache) {
    LOGW("no step cache for %s: the job runs without", R.family);
    accel.no_cache();
  }
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, rows, D) + (size_t)rows * D * 16 * ctl.size(); };
  std::vector<ImageDiT*> nets;
  std::vector<LoraSpec> in = loras.specs_first();  // the weights' LoRAs now
  std::function<void()> weights;
  const size_t dec = R.vae && !keep_latent ? decode_room(*R.vae, W, H) : 0;
  {
    // the sampling phase's; the VAE decode's beyond its passes' made ahead from the text encoder (as in generate_qwen)
    const size_t pass = (size_t)rows * R.per_row, reserve = pass + cache_bytes(4096) + (1536ull << 20);
    const size_t full = reserve - pass + std::max(pass, dec);
    nets = ensure_image_nets(R, ctl_paths, dit_conv.whole(), rows, reserve);
    rounds_dit.emplace(dit_p.free);
    weights = [&, reserve, full] { ensure_image(R, dit_path, dit_conv, dit_p.a, dit_p.attn8, in, loras.dynamic, rows, reserve, full > reserve ? full - reserve : 0); };
    weights();
  }
  ImageDiT& dit = *idit_;
  const int C = dit.channels();
  if (init.on && init.C != C) FAIL("init latent of %d values a token, the model takes %d", init.C, C);
  const BlockActs act = dit.act();
  const bool attn8 = dit_p.attn8;
  timings["dit_mode"] = dit.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // ---- the schedule ----
  const std::string sched = job.value("scheduler", std::string("official"));
  const float mu = job.contains("mu") && job["mu"].is_number() ? job["mu"].get<float>() : R.mu;
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    return denoise_tail(job.value("steps", R.steps), init.on ? init.denoise : 1.f, [&](int n) {
      if (sched == "official" && R.sigmas && !job.contains("mu")) return R.sigmas(n);
      ScheduleParams q;
      q.scheduler = sched == "official" ? "flowmatch" : sched;
      q.steps = n;
      q.mu = mu;
      q.shift_terminal = 0.f;
      return make_sigmas(q, T);
    });
  });
  // ---- its parts: which LoRAs and ControlNets work in a step ----
  struct Phase {
    std::string key, text;                     // of all, of what the conditionings depend on
    std::vector<float> strengths;
    std::vector<ImageDiT::ControlUse> use, use_u;
    std::vector<size_t> which;                 // use[i] is ctl[which[i]]
    std::shared_ptr<ImageDiT::Cond> pc, pu;
    std::vector<std::shared_ptr<ImageDiT::Cond>> pr;          // the regions' prompts
    std::vector<std::vector<ImageDiT::ControlUse>> use_r;
  } phase;
  auto phase_at = [&](float sigma) {
    Phase p;
    p.strengths = loras.at(sigma, mu);
    p.text = idit_key_ + "|a=" + act.name() + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(p.strengths) + "|" + R.pictures_key + strf("#%dx%d#", lw, lh);
    p.key = p.text;
    for (size_t i = 0; i < ctl.size(); i++)
      if (ctl[i].when.has(sigma, mu)) p.which.push_back(i), p.key += strf("|c%zu", i);
    return p;
  };
  auto cond_key = [&](const Phase& p, bool un) { return p.text + (un ? "u|" + tu.first : tc.first); };
  auto prune = [&](const Phase& p) {
    const std::string kc = cond_key(p, false), ku = use_cfg ? cond_key(p, true) : "";
    std::vector<std::string> kr;
    for (auto& r : tr) kr.push_back(p.text + r.first);
    idit_conds_.remove_if([&](const ImageCondEntry& e) { return e.c.use_count() == 1 && e.key != kc && e.key != ku && !region_key(kr, e.key); });
  };
  prune(phase_at(sigmas[0]));
  {
    const size_t resident = (size_t)((use_cfg ? 2 : 1) + tr.size()) * rows * (ImageDiT::HD * 4 + 1024) + (size_t)(rows - T) * dit.dim() * 8 + (size_t)kept_rows * dit.dim() * 4 +
                            (size_t)rows * dit.dim() * 4 * ctl.size() * tr.size() + cache_bytes(dit.dim());
    wait_vram(g, resident, rows, R.per_row, dec);
    job_rows = rows;
  }
  dit.set_act(act);
  dit.set_attn8(attn8);
  std::vector<DBuf> crow((2 + tr.size()) * ctl.size());  // the ControlNets' rows, behind the conditional pass's text, the other's, the regions'
  auto get_cond = [&](const Phase& p, const std::string& key, const Cond& c, bool un) -> std::shared_ptr<ImageDiT::Cond> {
    for (auto& e : idit_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    std::shared_ptr<ImageDiT::Cond> o;
    with_room("conditioning", &dit.stacks().back()->ws(), [&] { o = R.prepare(dit, c, un, p.strengths.empty() ? nullptr : &p.strengths); });
    idit_conds_.push_back({key, o});
    return o;
  };
  auto enter = [&](float sigma) {  // under the GPU lock
    if (loras.swaps() && loras.specs_at(sigma, mu) != in) {
      phase = Phase();
      in = loras.specs_at(sigma, mu);
      weights();
    }
    Phase p = phase_at(sigma);
    if (p.key == phase.key) return;
    phase = Phase();
    prune(p);
    p.pc = get_cond(p, cond_key(p, false), tc.second, false);
    if (use_cfg) p.pu = get_cond(p, cond_key(p, true), tu.second, true);
    for (auto& r : tr) p.pr.push_back(get_cond(p, p.text + r.first, r.second, false));
    p.use_r.resize(tr.size());
    const size_t ways = 2 + tr.size();
    for (size_t k = 0; k < ways; k++)
      for (size_t i : p.which) {
        if (k == 1 && !use_cfg) continue;
        const ImageDiT::Cond& c = k == 0 ? *p.pc : k == 1 ? *p.pu : *p.pr[k - 2];
        DBuf& r = crow[ways * i + k];
        ImageDiT& net = *nets[net_at(ctl[i])];
        if (!r) {
          DBuf d = upload(given[i]);
          with_room("ControlNet", &dit.stacks().back()->ws(), [&] { r = dit.control_rows(net, d.as<float>(), c); sync(); });
        }
        (k == 0 ? p.use : k == 1 ? p.use_u : p.use_r[k - 2]).push_back({&net, &r, ctl[i].strength});
      }
    phase = std::move(p);
  };
  enter(sigmas[0]);
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- sampling ----
  t.reset();
  dit.times(sigmas, phase.strengths.empty() ? nullptr : &phase.strengths);
  SamplerParams smp;
  smp.sampler = job.value("sampler", "official");
  const bool own_sampler = smp.sampler == "official" && R.sampler;
  if (smp.sampler == "official") smp.sampler = "euler";
  smp.eta = job.value("eta", 1.f);
  smp.shift = expf(mu);
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> x((size_t)T * C);
  rng.normal(x.data(), x.size());
  if (R.noise != 1.f)
    for (auto& v : x) v *= R.noise;
  if (const char* nf = getenv("KORAT_NOISE")) {  // tests: the reference's own noise, tokens as the DiT takes them
    std::ifstream f(nf, std::ios::binary);
    f.read((char*)x.data(), x.size() * 4);
    if ((size_t)f.gcount() != x.size() * 4) FAIL("%s: not %zu values", nf, x.size());
  }
  if (init.on) init.start(x, sigmas[0]);
  else
    for (auto& v : x) v *= sigmas[0];
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
  auto dump = [&](const char* n, const std::vector<float>& v) {
    const char* dd = getenv("KORAT_DUMP_DIR");
    if (!dd) return;
    std::ofstream(strf("%s/%s_%s.f32", dd, R.family, n), std::ios::binary).write((const char*)v.data(), v.size() * 4);
  };
  dump("cond", tc.second.emb);
  if (use_cfg) dump("uncond", tu.second.emb);
  if (init.on) dump("init", init.x0);
  dump("noise", x);
  dump("sigmas", sigmas);
  const size_t xb = x.size() * 4;
  auto dx = std::make_unique<DBuf>(xb), dv = std::make_unique<DBuf>(xb);
  std::unique_ptr<DBuf> dvu;
  if (use_cfg) dvu = std::make_unique<DBuf>(xb);
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("%s|a=%s%s%s", R.family, act.name().c_str(), attn8 ? "|attn8" : "", dit_p.free ? "|free" : "");
  std::vector<float> v, vu, vc;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  cfg.fit((int)sigmas.size() - 1);
  Guidance guide = Guidance::of(job);
  RegionPasses<ImageDiT::Item, ImageDiT::Cond> others{regions, sigmas, (size_t)T, (size_t)C, phase.pr, std::vector<int>(tr.size(), 0)};  // (one after the other)
  others.dress = [&](ImageDiT::Item& it, size_t i) { it.controls = phase.use_r[i]; };
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    if (phase_at(sigma).key != phase.key || (loras.swaps() && loras.specs_at(sigma, mu) != in)) {  // a LoRA or a ControlNet comes or goes
      std::unique_lock<std::timed_mutex> own(gpu_mu_);
      others.c.clear();
      enter(sigma);
      others.c = phase.pr;
      ac.cache.invalidate();
    }
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg && cfg.on(AccelRun::step_of(sigmas, sigma)) && (!R.guided || R.guided(sigma)));
    EvalReq r;
    r.family = 6; r.key = bkey; r.free = dit_p.free; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>(); r.rows = rows;
    ImageDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.sigma = R.time ? R.time(sigma) : sigma; it.c = phase.pc.get(); it.controls = phase.use;
    it.strengths = phase.strengths.empty() ? nullptr : &phase.strengths; it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.image.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    others.add(r, r.image, it, sigma);
    if (gm == AccelRun::Full) {
      it.c = phase.pu.get(); it.controls = phase.use_u; it.v_out = dvu->as<float>(); it.cache_pass = 1;
      r.image.push_back(it); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
    }
    eval(r);
    wait_ms += r.wait_ms;
    others.mix(v);
    if (gm != AccelRun::None) {
      if (R.post) vc = v;
      guide.combine(ac, gm, cfg[AccelRun::step_of(sigmas, sigma)], v, vu, xin.data(), sigma, AccelRun::step_of(sigmas, sigma), (int)(v.size() / T));
      if (R.post) R.post(v, vc, cfg[AccelRun::step_of(sigmas, sigma)], sigma);
    }
    each_range(v.size(), 16, [&](size_t a, size_t b) {
      for (size_t k = a; k < b; k++) x0[k] = xin[k] - sigma * v[k];
    });
  };
  Timer step_t;
  StepCallback cb = [&](int step, int tot, const std::vector<float>& x0) {
    json e = {{"event", "step"}, {"step", step}, {"total", tot}, {"ms", step_t.ms()}};
    step_t.reset();
    if (R.preview && !preview_path.empty() && (step % preview_every == 0 || step == tot)) {
      int pw = 0, ph = 0;
      const std::vector<uint8_t> rgb = R.preview(x0, lh, lw, pw, ph);
      const std::string p = preview_path + strf(".%d", step);
      std::ofstream(p, std::ios::binary).write((const char*)rgb.data(), rgb.size());
      e["preview"] = p;
      e["preview_w"] = pw;
      e["preview_h"] = ph;
    }
    ev(e);
    return !cancel.load();
  };
  Denoiser masked;
  if (init.masked()) masked = masked_denoiser(model, init);
  const Denoiser& den = init.masked() ? masked : model;
  bool ok;
  g.unlock();
  {
    SamplingScope sc(*this);
    ok = own_sampler ? R.sampler(sigmas, x, rng, den, cb) : sample(smp, sigmas, x, rng, den, cb);
  }
  g.lock();
  ac.cache.release();
  others.c.clear(); others.out.clear();
  phase = Phase();
  crow.clear();
  dvu.reset(); dv.reset(); dx.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();
  dump("final_latent", x);

  if (keep_latent) {  // "sample": the latent stays here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {R.format, C, lh, lw, std::move(x)});
    timings["total_ms"] = total.ms();
    if (!others_in_flight()) device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  const std::vector<uint8_t> img = R.decode(g, x, lh, lw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

// ---------------- FLUX.1's VAE (Z-Image) ----------------
// a picture (transparent parts over white) -> 2x2-patch tokens [h/16 * w/16, 64], features (dy, dx, c), (z - 0.1159) * 0.3611
static constexpr float kFlux1Scale = 0.3611f, kFlux1Shift = 0.1159f;

std::vector<float> Engine::flux1_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev, const uint8_t* grey) {
  const std::string k = "flux1|" + vae_key(vae_path) + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + (grey ? "|" + hex(fnv(grey, (size_t)im.w * im.h)) : "");
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_fvae(vae_path);
    if (!fvae_.flux1() || fvae_.zc() != 16) FAIL("this model needs the FLUX.1 (16 channel) VAE; %s is another VAE", vae_path.c_str());
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    std::vector<float> rgb((size_t)im.w * im.h * 3);
    for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
      const int a = im.px[i * 4 + 3];
      for (int c = 0; c < 3; c++) rgb[i * 3 + c] = grey && grey[i] ? 0.f : ((im.px[i * 4 + c] * a + 255 * (255 - a) + 127) / 255) / 127.5f - 1.f;
    }
    std::vector<float> z;
    with_room("VAE encode", nullptr, [&] { z = fvae_.encode_raw(rgb.data(), im.h, im.w); });
    const int lh = im.h / 16, lw = im.w / 16;
    std::vector<float> x((size_t)lh * lw * 64);
    for (int r = 0; r < 2 * lh; r++)
      for (int q = 0; q < 2 * lw; q++)
        for (int c = 0; c < 16; c++)
          x[(((size_t)(r / 2) * lw + q / 2) * 4 + (r % 2) * 2 + q % 2) * 16 + c] = (z[((size_t)r * 2 * lw + q) * 16 + c] - kFlux1Shift) * kFlux1Scale;
    lat_cache_[k] = std::move(x);
  }
  return lat_cache_.at(k);
}

#include "pipeline/preview_flux1.inc"

// preview at 1/8 resolution
std::vector<uint8_t> Engine::preview_rgb_flux1(const std::vector<float>& x, int h, int w, int& pw, int& ph) {
  pw = 2 * w; ph = 2 * h;
  std::vector<uint8_t> rgb((size_t)pw * ph * 3);
  for (int y = 0; y < ph; y++)
    for (int q = 0; q < pw; q++) {
      const float* z = x.data() + (((size_t)(y / 2) * w + q / 2) * 4 + (y % 2) * 2 + q % 2) * 16;
      for (int c = 0; c < 3; c++) {
        float v = kFlux1RgbBias[c];
        for (int k = 0; k < 16; k++) v += z[k] * kFlux1Rgb[k][c];
        rgb[((size_t)y * pw + q) * 3 + c] = (uint8_t)lrintf((std::min(1.f, std::max(-1.f, v)) + 1.f) * 127.5f);
      }
    }
  return rgb;
}

std::vector<uint8_t> Engine::flux1_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw) {
  ensure_fvae(vae_path);
  if (!fvae_.flux1() || fvae_.zc() != 16) FAIL("this model needs the FLUX.1 (16 channel) VAE; %s is another VAE", vae_path.c_str());
  const int W = lw * 16, H = lh * 16;
  std::vector<float> z((size_t)lh * lw * 64);
  for (int r = 0; r < 2 * lh; r++)
    for (int q = 0; q < 2 * lw; q++)
      for (int c = 0; c < 16; c++)
        z[((size_t)r * 2 * lw + q) * 16 + c] = x[(((size_t)(r / 2) * lw + q / 2) * 4 + (r % 2) * 2 + q % 2) * 16 + c] / kFlux1Scale + kFlux1Shift;
  DBuf dz = upload(z);
  // a phase of its own: its room was made ahead (ensure_*'s `ahead`); short of it, from the weights not running now
  vram_.phase_room(decode_room(kFlux2Decode, W, H), "fvae", "VAE decode");
  std::vector<float> rgb;
  for (int attempt = 1;; attempt++) {
    try {
      std::optional<RoomScope> room;
      if (attempt <= 2) room.emplace();  // then with whatever the driver hands out
      const sched::PeakTight tight(attempt);
      rgb = fvae_.decode_raw(dz.as<float>(), 2 * lh, 2 * lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, decode_room(kFlux2Decode, W, H), "fvae");
    }
  }
  std::vector<uint8_t> px((size_t)W * H * 4, 255);
  for (size_t i = 0; i < (size_t)W * H; i++)
    for (int c = 0; c < 3; c++) px[i * 4 + c] = (uint8_t)lrintf((rgb[i * 3 + c] + 1.f) * 127.5f);
  return px;
}

}  // namespace korat
