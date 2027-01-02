// Anima (CircleStone Labs / Comfy Org; Cosmos-Predict2 MiniTrainDIT + LLM adapter): Qwen3-0.6B base (final hidden
// states) + T5 token ids -> LLM adapter -> DiT -> Qwen-Image (Wan2.1) VAE. The reference is ComfyUI (comfy/ldm/anima,

// Job fields (besides the common ones, see engine.cpp):
//   "model": "anima"
//   "cond" / "uncond": {"tokens": [...], "t5": [...], "t5_weights": [...]}
//       tokens: Qwen2.5-tokenizer ids of the prompt (no template, no special tokens; an empty prompt is one pad 151643);
//       t5: T5 tokenizer ids with the closing </s> (1); t5_weights: ComfyUI prompt weights of the T5 tokens
//   "cfg": v = u + cfg (c - u); <= 1: no uncond pass
//   "shift": flow shift of the sigma table (ModelSamplingDiscreteFlow; default 3)
//   "scheduler": an engine scheduler over that table (official: "simple"); "steps"; "sampler" (official: "er_sde")
//   "snapref": {"path", "mode": cs | char | style | duo | char_duo, "refs": [{path, w, h} | latent values], "strength" (1), "fidelity" (1), "empty": the conditioning of no words}
//     mode "mix": every picture in a mode of its own: "role" (cs | char | style) and "strength" (1) of each of "refs"; "two": the characters are two different ones
//      reference pictures by a SnapRef adapter (0ppxnhximxr's; anima_ref_kv/1): LoRAs that read them, others for the picture while it sees them
//   "controls": ControlNet-LLLite files (pipeline/controls.h)
//   img2img / inpainting as Krea 2 (the same latent format, "krea").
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

namespace korat {

std::string strengths_key(const std::vector<float>& s);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

static constexpr float kAnimaTheta = 1000000.f;  // Qwen3-0.6B RoPE theta (its checkpoint does not say)

void Engine::ensure_anima(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                          const std::vector<AnimaDiT::LoraSpec>& loras, size_t reserve, size_t ahead, bool lites, bool dyn) {
  dyn |= lora_dynamic_;
  dit_reserve_ = reserve + ahead;  // what the job keeps free when it starts (the text encoder leaves it)
  bool load = !(anima_.loaded() && anima_.path() == path &&
                conv_serves(anima_.conv(), conv, anima_.weight_type(), anima_.native_act()));
  if (!load && anima_.lora_needs_reload(loras, dyn)) {
    LOGI("Anima DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) vram_.fit(anima_.weights(), reserve, "anima", "Anima DiT", ahead);
  if (load) {
    if (anima_.loaded()) { anima_.unload(); anima_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 20) &&
          kv.first.find("blocks.") != std::string::npos && kv.first.find("llm_adapter") == std::string::npos &&
          kv.first.find("adaln_modulation") == std::string::npos)
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    anima_.expect_loras(loras);
    drop_anima_caches();
    make_room(need + reserve + ahead, "anima");
    anima_.load(path, conv, reserve + ahead);  // (not into the decode's room: as fit)
    vram_.fit(anima_.weights(), reserve, "anima", "Anima DiT", ahead);  // the VAE decode's room from the text encoder
  }
  anima_.set_act({act ? *act : anima_.native_act(), conv.by});
  anima_.set_attn8(attn8);
  anima_.set_loras(loras, dyn, lites);
  std::string key = path + "|" + wconv_name(conv) + (dyn ? "|dyn" : "");
  for (auto& l : loras) key += lora_key(l);
  if (key != anima_key_) drop_anima_caches();
  anima_key_ = key;
}

std::pair<std::string, Engine::Cond> Engine::anima_text(const std::string& te_path, const StagePrec& te_p, const json& c,
                                                        const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  std::vector<int> ids = c.at("tokens").get<std::vector<int>>();
  if (ids.empty()) ids.push_back(151643);  // (ComfyUI: min_length 1, padded with the pad token)
  const std::vector<int> t5 = c.at("t5").get<std::vector<int>>();
  const std::vector<float> t5w = c.value("t5_weights", std::vector<float>(t5.size(), 1.f));
  if (t5.empty()) FAIL("no T5 tokens");
  if (t5w.size() != t5.size()) FAIL("%zu T5 token weights for %zu tokens", t5w.size(), t5.size());
  const bool minus = c.value("negpip", false) && std::any_of(t5w.begin(), t5w.end(), [](float w) { return w < 0.f; });
  // "second": {"te": Qwen3.5-4B's file, "tokens"}: the prompt as it stands, for a model with a connector (Anima 3.8B)
  const bool two = c.contains("second") && c["second"].is_object();
  std::vector<int> ids2;
  if (two) ids2 = c["second"].at("tokens").get<std::vector<int>>();
  if (two && ids2.empty()) ids2.push_back(151643);
  const std::string ck = "anima|" + te_path + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4)) + "|" +
                         hex(fnv(t5.data(), t5.size() * 4)) + "|" + hex(fnv(t5w.data(), t5w.size() * 4)) + (minus ? "|minus" : "") + (two ? "|" + c["second"]["te"].get<std::string>() + "|" + hex(fnv(ids2.data(), ids2.size() * 4)) : "");
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te(te_path, te_p, StagePrec{}, false, false, kAnimaTheta);
    if (te_.cfg().hybrid) LOGW("Anima expects the Qwen3-0.6B base text encoder; %s is a Qwen3.5 checkpoint", te_path.c_str());
    DBuf hb;
    with_room("text encoder", &te_.weights(), [&] { hb = te_.encode(ids, {}, true); });
    const int Hd = te_.cfg().hidden;
    Cond out;
    out.L = (int)ids.size();
    out.emb.resize((size_t)out.L * Hd);
    d2h(out.emb.data(), hb.as<float>(), out.emb.size() * 4);
    out.t5 = t5;
    out.t5w = t5w;
    out.minus = minus;
    if (two) {
      ensure_te(c["second"]["te"].get<std::string>(), te_p, StagePrec{}, false, false, 0.f);
      if (!te_.cfg().hybrid || te_.cfg().hidden != 2560) FAIL("Anima 3.8B's second text encoder is Qwen3.5-4B, not %s", c["second"]["te"].get<std::string>().c_str());
      const std::vector<int> taps(AnimaConnector::kTaps, AnimaConnector::kTaps + AnimaConnector::kLayers);
      DBuf d;
      with_room("text encoder", &te_.weights(), [&] { d = te_.encode_taps(ids2, taps); });
      out.Ls = (int)ids2.size();
      const size_t H2 = te_.cfg().hidden, nt = taps.size();
      const std::vector<float> v = download<float>(d.get(), (size_t)out.Ls * nt * H2);  // [Ls][taps][hidden]
      out.sem.resize(v.size());
      for (size_t i = 0; i < (size_t)out.Ls; i++)
        for (size_t j = 0; j < nt; j++) std::copy_n(&v[(i * nt + j) * H2], H2, &out.sem[(j * out.Ls + i) * H2]);
    }
    cond_cache_[ck] = std::move(out);
    timings["te_mode"] = te_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

void Engine::generate_anima(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  std::optional<SnapFile> snap;
  std::optional<SnapMix> mix;
  if (job.contains("snapref") && job["snapref"].is_object() && job["snapref"].contains("refs") && !job["snapref"]["refs"].empty())
{
    const json& S = job["snapref"];
    const std::string file = S.at("path").get<std::string>(), mode = S.value("mode", "cs");
    if (mode == "mix") {
      std::vector<std::string> roles;
      std::vector<float> weight;
      for (auto& r : S["refs"]) roles.push_back(r.value("role", roles.empty() ? "char" : "style")), weight.push_back(r.value("strength", 1.f));
      mix = snap_mix(file, roles, weight, S.value("two", false));
      snap = mix->all;
    } else {
      snap = snap_file(file, mode);
    }
  }
  // control pictures behind the patch embedding: their files' LoRAs come with them, at the same strength and in the same part of the schedule
  std::vector<json> embeds;
  std::vector<ControlJob> with;
  json branch;
  size_t branch_bytes = 0;
  if (job.contains("controls") && job["controls"].is_array())
    for (auto& c : job["controls"]) {
      const std::string p = c.at("path").get<std::string>();
      const SafeTensors st(p);
      if (AnimaDiT::is_branch(st)) {            // (blocks of its own beside the model's: VACE)
        if (!branch.is_null()) FAIL("one control branch a picture");
        branch = c;
        for (auto& kv : st.all()) branch_bytes += (size_t)kv.second.numel() * 2;
        continue;
      }
      if (!std::any_of(st.all().begin(), st.all().end(), [](auto& e) { return e.first.find("control_embedder.proj.weight") != std::string::npos; })) continue;
      embeds.push_back(c);
      ControlJob j;
      j.path = p, j.strength = c.value("strength", 1.f), j.when = Window::of(c);
      with.push_back(std::move(j));
    }
  // (an adapter's LoRAs are on for some passes and off for others: every LoRA is a branch then)
  const TimedLoras own = timed_loras(M, lora_dynamic_ || snap, with);
  // "connector": {"path", "strength"}: the first version's file of Anima 3.8B (the second one is in the DiT's file)
  const json CN = job.contains("connector") && job["connector"].is_object() ? job["connector"] : json::object();
  const float conn_share = CN.value("strength", 1.f);
  const std::string conn_path = conn_share != 0.f ? CN.value("path", "") : "", conn_key = conn_path.empty() ? "" : "|c=" + conn_path + strf("*%g", conn_share);
  // fidelity: how much of the pictures the negative pass does without (1: it sees nothing of them); strength: their weight among the keys
  const float fidelity = snap ? std::min(1.f, std::max(0.f, job["snapref"].value("fidelity", 1.f))) : 1.f, ref_strength = snap ? job["snapref"].value("strength", 1.f) : 1.f;
  if (snap && !(ref_strength > 0.f)) FAIL("snapref: a strength above 0");
  const bool blind = snap && fidelity >= 1.f;
  // what the model holds: the job's own and what the adapter draws with
  auto all_loras = [&](std::vector<LoraSpec> l) {
    if (snap) l.insert(l.end(), snap->draws.begin(), snap->draws.end());
    return l;
  };
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const StepCfg cfg = parse_cfg(job, 1.f, true);
  const float shift = job.value("shift", 3.f);
  if (!(shift > 0.f)) FAIL("shift must be positive");

  std::string wkey = "anima|" + dit_path + "|" + wconv_name(dit_conv) + own.key + alone(own.swaps()) + lites_key(job) + (snap ? "|snap:" + snap->key : "") + (branch.is_null() ? "" : "|branch:" + branch.at("path").get<std::string>());
  if (has_lites(job)) wkey += "|s=" + strengths_key(own.strengths);  // (their part of the products holds the LoRAs)
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // ---- text encoder: Qwen3 final hidden states [L, 1024] and the T5 ids / weights (or text values) ----
  Timer t;
  auto text_in = [&](const json& cj) -> std::pair<std::string, Cond> {
    if (is_value(cj)) {
      auto v = cond_value(cj, "anima");
      return {v->key, v->c};
    }
    return anima_text(te_path, te_p, cj, ev, timings);
  };
  const std::pair<std::string, Cond> tc = text_in(job.at("cond"));
  const bool has_uncond = job.contains("uncond") && !job["uncond"].is_null();
  const bool use_cfg = cfg.on() && has_uncond;
  const std::pair<std::string, Cond> tu = use_cfg ? text_in(job.at("uncond")) : std::pair<std::string, Cond>();
  const std::string& ck = tc.first;
  const std::string& uk = tu.first;
  const Cond& cond_c = tc.second;
  const Cond& cond_u = tu.second;
  const Regions regions = Regions::of(job, lh, lw, true);
  std::vector<std::pair<std::string, Cond>> tr;
  for (auto& r : regions.all) tr.push_back(text_in(r.cond));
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
  const size_t per_row = 72000;  // stacked-pass scratch per row (estimate; KORAT_BATCH_MEM=1 measures)
  const int rows_c = T * (regions && !regions.attention ? 1 + (int)regions.all.size() : 1), rows_u = use_cfg ? T : 0;  // (a pass a prompt, or one that asks them all)
  const int rows = rows_c + rows_u;
  const Accel accel = parse_accel(job);
  auto cache_bytes = [&](int D) { return AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, T, D); };
  std::vector<LoraSpec> in = own.specs_first();  // the weights' LoRAs now
  std::function<void()> weights;
  {
    // the sampling phase's; the VAE decode's beyond its passes' made ahead from the text encoder (as in generate_qwen)
    const size_t pass = (size_t)T * per_row;
    size_t reserve = pass + cache_bytes(anima_.loaded() ? anima_.dim() : 2048) + (1536ull << 20);
    const size_t full = reserve - pass + std::max(pass, decode_room(kWan21Decode, W, H));
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, pass_work(max_batch_rows_, per_row) + (1536ull << 20));
    const std::string branch_file = branch.is_null() ? "" : branch.at("path").get<std::string>();
    if (anima_.branch() != branch_file) reserve += branch_bytes;
    rounds_dit.emplace(dit_p.free);
    weights = [&, reserve, full, branch_file] {
      ensure_anima(dit_path, dit_conv, dit_p.a, dit_p.attn8, all_loras(in), reserve, full > reserve ? full - reserve : 0, has_lites(job), own.dynamic);
      anima_.load_connector(conn_path);
      anima_.load_branch(branch_file);
    };
    weights();
  }
  // ---- reference pictures: read once with the adapter's reading LoRAs, kept for the next request ----
  std::vector<std::vector<float>> ref_lat;
  std::vector<std::pair<int, int>> ref_size;
  std::string ref_key;
  std::pair<std::string, Cond> none;
  size_t ref_rows = 0;
  if (snap) {
    const json& S = job["snapref"];
    for (auto& r : S["refs"]) {
      if (is_value(r)) {
        auto v = latent_value(r, "krea");
        ref_lat.push_back(v->x), ref_size.push_back({v->h, v->w});
      } else {
        const RGBAImage im = load_rgba(r.at("path").get<std::string>(), r.at("w").get<int>(), r.at("h").get<int>());
        ref_lat.push_back(krea_latent(vae_path, im, ev)), ref_size.push_back({im.h / 16, im.w / 16});
      }
      ref_key += "|" + hex(fnv(ref_lat.back().data(), ref_lat.back().size() * 4, ref_size.back().first));
      ref_rows += (size_t)ref_size.back().first * ref_size.back().second;
    }
    none = text_in(S.at("empty"));
    ref_key += "|" + none.first;
  }
  auto read_refs = [&](const std::vector<float>& mine) -> std::shared_ptr<AnimaRef> {
    const std::string rk = anima_key_ + conn_key + "|" + snap->key + "|" + strengths_key(mine) + strf("|%dx%d|%s|%d", lw, lh, anima_.act().name().c_str(), (int)dit_p.attn8) + ref_key;
    for (auto& e : anima_refs_)
      if (e.first == rk) return e.second;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    std::vector<LoraSpec> rl = in;
    std::vector<float> rs = mine;
    for (auto& l : snap->reads) rl.push_back(l), rs.push_back(1.f);
    anima_.set_loras(rl, true);
    std::shared_ptr<AnimaRef> ref;
    with_room("reference pictures", &anima_.weights(), [&] {
      AnimaCond empty;
      DBuf demb = upload(none.second.emb);
      anima_.prepare_cond(demb.as<float>(), none.second.L, none.second.t5, none.second.t5w, 1, 1, empty, &rs, {&none.second.sem, none.second.Ls, conn_share});
      std::vector<DBuf> dev;
      std::vector<AnimaDiT::RefIn> in;
      std::vector<std::vector<float>> each(ref_lat.size());
      for (size_t i = 0; i < ref_lat.size(); i++) {
        dev.push_back(upload(ref_lat[i])), in.push_back({dev.back().as<float>(), ref_size[i].first, ref_size[i].second});
        if (!mix) continue;
        each[i] = mix->strengths(i, mine);
        in.back().strengths = &each[i]; in.back().mode = &mix->modes[mix->of[i]].row; in.back().first = mix->first(i, anima_.layers());
      }
      ref = std::make_shared<AnimaRef>();
      anima_.build_ref(in, lh, lw, snap->ref_t, snap->row, empty, &rs, *ref);
    });
    anima_.set_loras(all_loras(in), true, has_lites(job));
    anima_refs_.push_front({rk, ref});
    while (anima_refs_.size() > 1 && anima_refs_.back().second.use_count() == 1) anima_refs_.pop_back();  // (0.9 GB for 1024 x 1024)
    return ref;
  };
  AnimaCtrl ctrl;
  struct Until { float from, to; bool on(float s) const { return s <= from && s >= to; } } ctrl_at{1e9f, -1.f}, hints_at{1e9f, -1.f};
  auto control_latent = [&](const json& c) {
    const json& I = c.at("image");
    const RGBAImage im = load_rgba(I.at("path").get<std::string>(), I.at("w").get<int>(), I.at("h").get<int>());
    if (im.w != W || im.h != H) FAIL("a control picture of %dx%d for one of %dx%d", im.w, im.h, W, H);
    return krea_latent(vae_path, im, ev);
  };
  auto when = [&](const json& c) {
    auto sig = [&](double p) { const double t = 1 - std::min(1., std::max(0., p)); return (float)(shift * t / (1 + (shift - 1) * t)); };
    return Until{sig(c.value("start", 0.0)) + 1e-6f, sig(c.value("end", 1.0)) - 1e-6f};
  };
  for (auto& c : embeds) ctrl.all.push_back(anima_.control(c.at("path").get<std::string>(), control_latent(c), c.value("strength", 1.f))), ctrl_at = when(c);
  AnimaHints hints;
  DBuf hint_latent;
  if (!branch.is_null()) {
    hint_latent = upload(control_latent(branch));
    hints = {hint_latent.as<float>(), branch.value("strength", 1.f)}, hints_at = when(branch);
  }
  const LiteInputs lites = lite_inputs(job, W, H, shift);
  if (cond_c.L > 0 && (int)(cond_c.emb.size() / cond_c.L) != anima_.text_dim())
    FAIL("text encoder hidden size %zu, Anima needs %d", cond_c.emb.size() / cond_c.L, anima_.text_dim());
  const BlockActs act = anima_.act();
  const bool attn8 = dit_p.attn8;
  timings["dit_mode"] = anima_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // ---- schedule: ComfyUI's discrete flow table sigma(t) = shift t / (1 + (shift - 1) t), t = i / 1000 ----
  const float mu = logf(shift);
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    const int steps = job.value("steps", 30);
    std::string sched = job.value("scheduler", std::string("simple"));
    if (sched == "anima") sched = "simple";
    return denoise_tail(steps, init.on ? init.denoise : 1.f, [&](int n) {
      ScheduleParams sp;
      sp.scheduler = sched;
      sp.steps = n;
      sp.mu = mu;
      sp.shift_terminal = 0.f;
      return make_sigmas(sp, T);
    });
  });
  // ---- its parts: which LoRAs work in a step ----
  struct Phase {
    std::string key;
    std::vector<float> strengths, strengths_u;  // (of all the model holds; _u: the negative pass')
    std::shared_ptr<AnimaCond> pc, pu;
    std::vector<std::shared_ptr<AnimaCond>> pr;  // the regions' prompts
    std::shared_ptr<AnimaRef> ref;
    const std::vector<float>* c() const { return strengths.empty() ? nullptr : &strengths; }
    const std::vector<float>* u() const { return strengths_u.empty() ? nullptr : &strengths_u; }
  } phase;
  auto phase_at = [&](float sigma) {
    Phase p;
    p.strengths = own.at(sigma, mu);
    const size_t mine = p.strengths.size();
    if (snap) p.strengths.resize(mine + snap->draws.size(), 1.f);
    p.strengths_u = p.strengths;
    if (blind)
      for (size_t i = mine + 1; i < p.strengths_u.size(); i++) p.strengths_u[i] = 0.f;  // (branches run where the pictures are seen)
    p.key = anima_key_ + "|a=" + act.name() + (attn8 ? "|attn8" : "") + conn_key + "|s=" + strengths_key(p.strengths);
    return p;
  };
  auto cond_key = [&](const Phase& p, const std::string& text, bool un) { return p.key + "#" + text + strf("#%dx%d%s", lw, lh, un && snap ? "#u" : ""); };
  auto prune = [&](const Phase& p) {
    std::vector<std::string> keep{cond_key(p, ck, false), use_cfg ? cond_key(p, uk, true) : std::string()};
    for (auto& r : tr) keep.push_back(cond_key(p, r.first, false));
    anima_conds_.remove_if([&](const AnimaCondEntry& e) { return e.c.use_count() == 1 && !region_key(keep, e.key); });
  };
  prune(phase_at(sigmas[0]));
  {
    // conditionings: adapter rows + per-block cross K / V^T (bf16) + RoPE table
    auto cb = [&](const Cond& c) {
      const size_t Lc = std::max<size_t>(512, c.t5.size());
      return Lc * 1024 * 2 + (size_t)anima_.layers() * Lc * anima_.dim() * 4 + (size_t)T * 128 * 4;
    };
    size_t more = 0;
    for (auto& r : tr) more += cb(r.second) + (regions.attention ? (size_t)T * anima_.dim() * 2 : 0);
    const size_t resident = more + cb(cond_c) + (use_cfg ? cb(cond_u) : 0) + (size_t)rows * 64 * 4 * 8 + cache_bytes(anima_.dim()) + lites.bytes + ref_rows * anima_.layers() * anima_.dim() * 4;
    wait_vram(g, resident, rows, per_row, decode_room(kWan21Decode, W, H));
    job_rows = rows;
  }
  anima_.set_act(act);
  anima_.set_attn8(attn8);
  auto get_cond = [&](const std::string& key, const Cond& c, const std::vector<float>* sp) -> std::shared_ptr<AnimaCond> {
    for (auto& e : anima_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    std::shared_ptr<AnimaCond> ac2;
    with_room("conditioning", &anima_.weights(), [&] {
      ac2 = std::make_shared<AnimaCond>();
      if (anima_.connector().loaded() && !c.Ls) FAIL("this Anima reads the prompt by Qwen3.5-4B too: its second text encoder is missing");
      anima_.prepare_cond(demb.as<float>(), c.L, c.t5, c.t5w, lh, lw, *ac2, sp, {&c.sem, c.Ls, conn_share}, c.minus);
    });
    anima_conds_.push_back({key, ac2});
    return ac2;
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
    if (snap) p.ref = read_refs(own.at(sigma, mu)), timings["reference_tokens"] = p.ref->R;
    anima_.set_lites(lites.paths, p.c());
    p.pc = get_cond(cond_key(p, ck, false), cond_c, p.c());
    if (use_cfg) p.pu = get_cond(cond_key(p, uk, true), cond_u, p.u());
    for (auto& r : tr) p.pr.push_back(get_cond(cond_key(p, r.first, false), r.second, p.c()));
    phase = std::move(p);
  };
  enter(sigmas[0]);
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  t.reset();

  SamplerParams smp;
  smp.sampler = job.value("sampler", "er_sde");
  smp.eta = job.value("eta", 1.f);
  smp.shift = shift;
  smp.s_noise = job.value("s_noise", 1.f);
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
    wr("anima_cond.f32", cond_c.emb);
    if (use_cfg) wr("anima_uncond.f32", cond_u.emb);
    wr("anima_noise.f32", x);
    wr("anima_sigmas.f32", sigmas);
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
  RegionPasses<AnimaDiT::Item, AnimaCond> others{regions, sigmas, (size_t)T, 64, phase.pr, std::vector<int>(tr.size(), T)};
  std::map<uint32_t, std::unique_ptr<AnimaRegions>> shared;  // mode attention: one for each set of regions that takes part at the same steps
  auto shared_at = [&](float sigma) -> const AnimaRegions* {
    const uint32_t on = regions.attention ? others.taking_part(sigma) : 0;
    if (!on) return nullptr;
    auto& s = shared[on];
    if (!s) {
      std::vector<const AnimaCond*> c;
      for (size_t i = 0; i < phase.pr.size(); i++) if (on >> i & 1) c.push_back(phase.pr[i].get());
      s = std::make_unique<AnimaRegions>(std::move(c), regions.weights(on, T), T);
    }
    return s.get();
  };
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    if (phase_at(sigma).key != phase.key || (own.swaps() && own.specs_at(sigma, mu) != in)) {  // a LoRA comes or goes
      std::unique_lock<std::timed_mutex> lock(gpu_mu_);
      others.c.clear();
      shared.clear();
      enter(sigma);
      others.c = phase.pr;
      ac.cache.invalidate();
    }
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg && cfg.on(AccelRun::step_of(sigmas, sigma)));
    EvalReq r;
    r.family = 4; r.key = bkey; r.free = dit_p.free; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>();
    AnimaDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.sigma = sigma; it.c = phase.pc.get(); it.strengths = phase.c();
    it.v_out = dv->as<float>();
    it.lites = lites ? &lites.job : nullptr;
    if (!ctrl.all.empty() && ctrl_at.on(sigma)) it.ctrl = &ctrl;
    if (hints.latent && hints_at.on(sigma)) it.hints = &hints;
    if (phase.ref) it.ref = phase.ref.get(), it.ref_bias = logf(ref_strength), it.pic_bias = mix ? &mix->bias : nullptr;
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    it.regions = shared_at(sigma);
    r.anima.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = T;
    others.add(r, r.anima, it, sigma);
    if (gm == AccelRun::Full) {
      AnimaDiT::Item u = it;
      u.c = phase.pu.get(); u.v_out = dvu->as<float>(); u.cache_pass = 1; u.strengths = phase.u();
      u.regions = nullptr;                     // (the parts' prompts are the positive's)
      if (blind) u.ref = nullptr;
      else if (phase.ref) u.ref_bias = logf(ref_strength) + logf(std::max(1.f - fidelity, 1e-6f));
      r.anima.push_back(u); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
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
  shared.clear(); others.c.clear(); others.out.clear();
  phase = Phase();
  dvu.reset(); dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();

  dx.reset();
  if (keep_latent) {  // "sample": the latent stays here for the next node (Krea 2's format: the same VAE and layout)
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
