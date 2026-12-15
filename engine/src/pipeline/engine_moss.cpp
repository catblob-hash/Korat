// MOSS-Image generation: Qwen3.5 text encoder -> MOSS DiT (optional reference images / colour-depth control)
// -> FLUX.2 VAE. Job fields (besides the common ones, see engine.cpp):
//   "cond" / "uncond": {"tokens": [...]}  full chat-template token ids (vision pads included for te_images)
//   "te_images": [{path, w, h}]           images seen by the text encoder's vision tower (ai-toolkit edit LoRAs)
//   "images": [{path, w, h}]              reference images for the VAE (edit LoRAs), already sized by the server
//   "ref_mode": none | isolated | isolated_text_start | in_sequence
//   "image_strength": attention multiplier of the text encoder's image tokens (1 = unchanged)
//   "control": {"color": {path,w,h}, "depth": {...}, "strength", "start", "end"}  colour / depth adapter maps
//   "shift" (5), "scheduler" ("moss" = official grid), "cfg", "uncond_skip" ([22]), "slg": {layers, scale, start, end}
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

static const float kFlux2Rgb[32][3] = {
    {0.0058, 0.0113, 0.0073},   {0.0495, 0.0443, 0.0836},  {-0.0099, 0.0096, 0.0644},  {0.2144, 0.3009, 0.3652},
    {0.0166, -0.0039, -0.0054}, {0.0157, 0.0103, -0.0160}, {-0.0398, 0.0902, -0.0235}, {-0.0052, 0.0095, 0.0109},
    {-0.3527, -0.2712, -0.1666}, {-0.0301, -0.0356, -0.0180}, {-0.0107, 0.0078, 0.0013}, {0.0746, 0.0090, -0.0941},
    {0.0156, 0.0169, 0.0070},   {-0.0034, -0.0040, -0.0114}, {0.0032, 0.0181, 0.0080},  {-0.0939, -0.0008, 0.0186},
    {0.0018, 0.0043, 0.0104},   {0.0284, 0.0056, -0.0127},  {-0.0024, -0.0022, -0.0030}, {0.1207, -0.0026, 0.0065},
    {0.0128, 0.0101, 0.0142},   {0.0137, -0.0072, -0.0007}, {0.0095, 0.0092, -0.0059},  {0.0000, -0.0077, -0.0049},
    {-0.0465, -0.0204, -0.0312}, {0.0095, 0.0012, -0.0066}, {0.0290, -0.0034, 0.0025},  {0.0220, 0.0169, -0.0048},
    {-0.0332, -0.0457, -0.0468}, {-0.0085, 0.0389, 0.0609}, {-0.0076, 0.0003, -0.0043}, {-0.0111, -0.0460, -0.0614}};
static const float kFlux2RgbBias[3] = {-0.0329f, -0.0718f, -0.0851f};

// preview at 1/8 resolution: packed (c, dy, dx) channels unpacked, ComfyUI's linear map
std::vector<uint8_t> Engine::preview_rgb_flux2(const std::vector<float>& x0, int h, int w) {
  const int W2 = 2 * w;
  std::vector<uint8_t> rgb((size_t)4 * h * w * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
          const float* t = x0.data() + ((size_t)y * w + x) * 128;
          for (int c = 0; c < 3; c++) {
            float v = kFlux2RgbBias[c];
            for (int k = 0; k < 32; k++) v += t[k * 4 + dy * 2 + dx] * kFlux2Rgb[k][c];
            v = std::min(1.f, std::max(-1.f, v));
            rgb[(((size_t)(2 * y + dy)) * W2 + 2 * x + dx) * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
          }
        }
  return rgb;
}

std::string strengths_key(const std::vector<float>& s);
bool is_oom(const std::exception& e);
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);

void Engine::ensure_fvae(const std::string& path) {
  if (fvae_.loaded() && fvae_.path() == path) return;
  make_room(900ull << 20, "fvae");
  fvae_.load(path);
}

std::pair<std::string, Engine::Cond> Engine::moss_text(const std::string& te_path, const StagePrec& te_p,
                                                       const StagePrec& vis_p, const std::vector<int>& ids,
                                                       const std::vector<RGBAImage>& te_imgs, const std::string& te_key,
                                                       const std::function<void(json)>& ev, json& timings) {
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
    DBuf hbuf = te_.encode(ids, vl, true);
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
  const std::string k = vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_fvae(vae_path);
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    DBuf l = fvae_.encode(im.px.data(), im.h, im.w);
    lat_cache_[k] = download<float>(l.get(), (size_t)(im.h / 16) * (im.w / 16) * 128);
  }
  return lat_cache_.at(k);
}

std::vector<uint8_t> Engine::flux2_decode(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path,
                                          const std::vector<float>& x, int lh, int lw) {
  ensure_fvae(vae_path);
  DBuf dx((size_t)lh * lw * 128 * 4);
  h2d(dx.get(), x.data(), x.size() * 4);
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  const size_t mbase = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
  std::vector<uint8_t> img;
  for (int attempt = 1;; attempt++) {
    try {
      img = fvae_.decode(dx.as<float>(), lh, lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, (size_t)lw * 16 * lh * 16 * kFlux2DecodePerPixel, "fvae");
    }
  }
  if (mem_log) {
    const size_t pk = scratch_peak_reset() - mbase;
    LOGI("vae decode %dx%d: scratch peak %.0f MiB (%.0f B / pixel)", lw * 16, lh * 16, pk / 1048576.0, (double)pk / ((double)lw * 16 * lh * 16));
  }
  return img;
}

void Engine::ensure_moss(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                         const std::vector<MossDiT::LoraSpec>& loras, size_t reserve) {
  dit_reserve_ = reserve;
  bool load = !(moss_.loaded() && moss_.path() == path && moss_.conv() == conv);
  if (!load && moss_.lora_needs_reload(loras, lora_dynamic_)) {
    LOGI("MOSS DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(moss_.weights(), reserve, "moss", "MOSS DiT");
  }
  if (load) {
    if (moss_.loaded()) { moss_.unload(); moss_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) &&
          kv.first.find("layers.") != std::string::npos)
        n = (size_t)t.numel() * kern::dt_bits(conv.to) / 8;
      need += n;
    }
    drop_moss_caches();
    make_room(need + reserve, "moss");
    moss_.load(path, conv, reserve);
  }
  moss_.set_act(act ? *act : moss_.native_act());
  moss_.set_attn8(attn8);
  moss_.set_loras(loras, lora_dynamic_);
  std::string key = path + "|" + wconv_name(conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) key += strf("|%s@%g", l.path.c_str(), l.strength);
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
  std::vector<MossDiT::LoraSpec> loras;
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
  const StagePrec te_p = parse_stage(P, "te", kTeDefault), vis_p = parse_stage(P, "vision", kAutoDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const float cfg = job.value("cfg", 3.f);
  const float shift = job.value("shift", 5.f);
  const std::string mode_s = job.value("ref_mode", std::string("none"));
  MossDiT::RefMode mode = MossDiT::RefMode::None;
  if (mode_s == "isolated") mode = MossDiT::RefMode::Isolated;
  else if (mode_s == "isolated_text_start") mode = MossDiT::RefMode::IsolatedTextStart;
  else if (mode_s == "in_sequence") mode = MossDiT::RefMode::InSequence;
  else if (mode_s != "none") FAIL("unknown ref_mode %s", mode_s.c_str());
  const float image_strength = job.value("image_strength", 1.f);

  std::string wkey = "moss|" + dit_path + "|" + wconv_name(dit_conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) wkey += strf("|%s@%g", l.path.c_str(), l.strength);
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
    return {r.first, std::move(r.second), std::move(ids), !te_imgs.empty()};
  };
  const TextIn tc = text_in(job.at("cond"));
  const bool has_uncond = job.contains("uncond") && !job["uncond"].is_null();
  const bool use_cfg = cfg != 1.f && has_uncond;
  const TextIn tu = use_cfg ? text_in(job.at("uncond")) : TextIn();
  const std::string& ck = tc.key;
  const std::string& uk = tu.key;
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
  {
    const int Mrows = std::max(rows_c, rows_u);
    size_t reserve = std::max((size_t)Mrows * per_row, (size_t)W * H * kFlux2DecodePerPixel) +
                     (iso ? (size_t)R * (kv_row + per_row) : 0) + cache_bytes + (1536ull << 20);
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, (size_t)max_batch_rows_ * per_row + (1536ull << 20));
    ensure_moss(dit_path, dit_conv, dit_p.a, dit_p.attn8, loras, reserve);
  }
  const WT act = moss_.act();
  const bool attn8 = dit_p.attn8;
  const int cin = moss_.in_channels_for(sp_ptr);
  if (have_ctrl && cin == MossDiT::CIN)
    FAIL("colour / depth maps need the MOSS-Image colour-depth control LoRA (it widens the latent input)");
  timings["dit_mode"] = moss_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  const std::string mk = moss_key_ + "|a=" + kern::dt_name(act) + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(strengths);
  const std::string rk = iso ? mk + "#" + ref_key : std::string();
  auto cond_full_key = [&](const std::string& ckey, const TextIn& cj) {
    const std::vector<float> bias = text_bias(cj);
    return mk + "#" + ckey + strf("#%dx%d#%s#%s#%g", lw, lh, mode_s.c_str(), ref_key.c_str(), bias.empty() ? 1.f : image_strength);
  };
  const std::string kc = cond_full_key(ck, tc), ku = use_cfg ? cond_full_key(uk, tu) : std::string();
  prune_moss({kc, ku}, rk);
  {
    size_t resident = (size_t)(cond_c.L + cond_u.L) * MossDiT::D * 4 + (size_t)rows * 128 * 4 * 8;
    if (iso) resident += (size_t)R * kv_row;
    resident += (size_t)R * 128 * 4 + cache_bytes;
    wait_vram(g, resident, rows, per_row, (size_t)W * H * kFlux2DecodePerPixel);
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
  std::shared_ptr<MossRefKV> rkv;
  if (iso) {
    for (auto& e : moss_rkv_)
      if (e.key == rk) rkv = e.kv;
    if (!rkv) {
      ev({{"event", "stage"}, {"stage", "prefix"}});
      if (te_.loaded() && device_free_mem() < (size_t)R * MossDiT::D * 4 * 42 + (2ull << 30)) {
        LOGI("unloading text encoder to fit the reference K/V");
        te_.unload();
        device_trim();
      }
      rkv = std::make_shared<MossRefKV>();
      moss_.build_ref_kv(refs, *rkv, sp_ptr);
      moss_rkv_.push_back({rk, rkv});
    }
  }
  // prepared conditionings
  auto get_cond = [&](const std::string& key, const Cond& c, const TextIn& cj) -> std::shared_ptr<MossCond> {
    for (auto& e : moss_conds_)
      if (e.key == key) return e.c;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    auto mc = std::make_shared<MossCond>();
    moss_.prepare_cond(demb.as<float>(), c.L, lh, lw, mode, refs, text_bias(cj), *mc, sp_ptr);
    moss_conds_.push_back({key, mc});
    return mc;
  };
  std::shared_ptr<MossCond> pc = get_cond(kc, cond_c, tc);
  std::shared_ptr<MossCond> pu = use_cfg ? get_cond(ku, cond_u, tu) : nullptr;
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- schedule ----
  t.reset();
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
  const std::string bkey = strf("a=%s%s", kern::dt_name(act), attn8 ? "|attn8" : "");
  std::vector<float> v, vu, vs;
  double wait_ms = 0;
  const std::set<int> no_skip;
  AccelRun ac(accel, nsteps);
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    int step = 0;
    while (step < nsteps && sigmas[step] > sigma) step++;
    const AccelRun::Guide gm = ac.begin(step, use_cfg);
    const bool skip_active = slg_start <= (float)step / nsteps && (float)step / nsteps < slg_stop;
    const float* cptr = nullptr;
    if (cin > 128) cptr = (have_ctrl && sigma <= ctrl_hi + 1e-6 && sigma >= ctrl_lo - 1e-6) ? dctrl->as<float>() : dzero->as<float>();
    EvalReq r;
    r.family = 1; r.key = bkey; r.act = act; r.attn8 = attn8; r.x = &xin; r.dx = dx->as<float>();
    MossDiT::Item it;
    it.x = dx->as<float>(); it.ctrl = cptr; it.h = lh; it.w = lw; it.sigma = sigma; it.c = pc.get(); it.refs = &refs;
    it.rkv = rkv.get(); it.strengths = sp_ptr; it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.moss.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    r.rows = rows_c;
    if (gm == AccelRun::Full) {
      MossDiT::Item u = it;
      u.c = pu.get(); u.skip = skip_active ? uskip : no_skip; u.v_out = dvu->as<float>(); u.cache_pass = 1;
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
    std::vector<float> vc;
    if (slg_now) vc = v;
    if (use_cfg) ac.combine(gm, cfg, v, vu);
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
  pc.reset(); pu.reset(); rkv.reset();
  refs.clear(); ref_dev.clear();
  dvu.reset(); dvs.reset(); dctrl.reset(); dzero.reset(); dv.reset();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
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

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = flux2_decode(g, vae_path, x, lh, lw);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
