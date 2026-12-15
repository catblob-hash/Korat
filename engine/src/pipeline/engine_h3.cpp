// MiniMax H3 generation (official diffusers pipeline, see ~/korat-ref/h3/*.md):
//   MiniMax-H3-Image text-to-image: Qwen3-VL-32B hidden_states[50] of the raw prompt tokens (no chat template, no
//   special tokens) -> H3 DiT over [text | image] on the checkpoint's fixed PDD grid (one output head per step,
//   guidance-distilled: no CFG), Euler in velocity form -> tiled ViT VAE decode.
// Job fields (besides models / precision / seed / output as the other pipelines):
//   "cond": {"tokens": [...], "tags": [...]}  raw prompt token ids; per-token modality tags (0 inside a vision block,
//                                            default all 1 = text)
//   "width", "height": generation canvas, multiples of 32
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

namespace {
// [24][lh][lw] -> rows [(lh/2)(lw/2)][96], column c*4 + py*2 + px (official patchify_video_latents, patch 1x2x2)
std::vector<float> patchify(const std::vector<float>& z, int lh, int lw) {
  const int ph = lh / 2, pw = lw / 2;
  std::vector<float> r((size_t)ph * pw * 96);
  for (int y = 0; y < ph; y++)
    for (int x = 0; x < pw; x++)
      for (int c = 0; c < 24; c++)
        for (int py = 0; py < 2; py++)
          for (int px = 0; px < 2; px++)
            r[((size_t)y * pw + x) * 96 + c * 4 + py * 2 + px] = z[((size_t)c * lh + 2 * y + py) * lw + 2 * x + px];
  return r;
}
std::vector<float> unpatchify(const std::vector<float>& r, int lh, int lw) {
  const int ph = lh / 2, pw = lw / 2;
  std::vector<float> z((size_t)24 * lh * lw);
  for (int y = 0; y < ph; y++)
    for (int x = 0; x < pw; x++)
      for (int c = 0; c < 24; c++)
        for (int py = 0; py < 2; py++)
          for (int px = 0; px < 2; px++)
            z[((size_t)c * lh + 2 * y + py) * lw + 2 * x + px] = r[((size_t)y * pw + x) * 96 + c * 4 + py * 2 + px];
  return z;
}
void dump(const char* name, const std::vector<float>& v) {
  if (const char* dd = getenv("KORAT_DUMP_DIR"))
    std::ofstream(strf("%s/%s", dd, name), std::ios::binary).write((const char*)v.data(), v.size() * 4);
}
}  // namespace

void Engine::ensure_te_streamed(const std::string& path, const StagePrec& lm) {
  // MiniMax H3's 50-layer Qwen3-VL-32B (24 GB of int8 layers) runs fully streamed from the file: it encodes once
  // per prompt, keeping layers resident would only save the same file read once, and streaming needs just two
  // layers in flight (~0.55 GB each), so the loaded DiT stays where it is (measured before the parallel reader:
  // all-streamed 9.9 s vs 13.7 s with 27 resident layers, which also evicted the DiT and cost a 30 s reload)
  const WConv conv = lm.conv(WT::I8);
  te_.set_precision(lm);
  te_.set_max_layers(50);  // hidden_states[50]: a full 64-layer Qwen3-VL-32B serves as the truncation
  if (te_.loaded() && te_.path() == path && te_.conv() == conv && te_.layer_cap() == 50 &&
      te_.streamed_layers() == te_.cfg().layers)
    return;
  if (te_.loaded()) te_.unload();
  make_room(1536ull << 20, "te");
  te_.load(path, conv, false, 0);
}

void Engine::ensure_h3(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, size_t reserve) {
  dit_reserve_ = reserve;
  bool load = !(h3_.loaded() && h3_.path() == path && h3_.conv() == conv);
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(h3_.weights(), reserve, "h3", "H3 DiT");
  }
  if (load) {
    if (h3_.loaded()) { h3_.unload(); h3_key_.clear(); h3_txt_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      if (kv.first.find("adaln_proj") != std::string::npos || kv.first.find("token_refiner") != std::string::npos) continue;
      size_t n = stored_gpu_bytes(t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) && kv.first.find("blocks.") != std::string::npos)
        n = (size_t)t.numel() * kern::dt_bits(conv.to) / 8;
      need += n;
    }
    make_room(need + reserve, "h3");
    LOGI("H3 DiT: %.2f GiB free before loading, reserving %.2f GiB", device_free_mem() / 1073741824.0, reserve / 1073741824.0);
    h3_.load(path, conv, reserve);
    LOGI("H3 DiT: %.2f GiB free after loading", device_free_mem() / 1073741824.0);
  }
  h3_.set_act(act ? *act : h3_.native_act());
  h3_.set_attn8(attn8);
  const std::string key = path + "|" + wconv_name(conv) + "|a=" + kern::dt_name(h3_.act()) + (attn8 ? "|attn8" : "");
  if (key != h3_key_) h3_txt_.clear();
  h3_key_ = key;
}

std::pair<std::string, Engine::Cond> Engine::h3_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& ids,
                                                     const std::function<void(json)>& ev, json& timings) {
  if (ids.empty()) FAIL("empty token list");
  const int L = (int)ids.size();
  const std::string ck = "h3|" + te_path + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4));
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te_streamed(te_path, te_p);
    if (te_.cfg().hidden != H3DiT::TXT) FAIL("text encoder hidden size %d, MiniMax H3 needs %d", te_.cfg().hidden, H3DiT::TXT);
    DBuf hb = te_.encode(ids, {}, false);
    timings["te_mode"] = te_.mode_desc();
    Cond c;
    c.emb = download<float>(hb.get(), (size_t)L * H3DiT::TXT);
    dump("h3_txt.f32", c.emb);
    c.L = L;
    cond_cache_[ck] = std::move(c);
    while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<uint8_t> Engine::h3_image(const std::string& vae_path, const StagePrec& vae_p, const std::vector<float>& x, int lh, int lw,
                                      json* timings) {
  const int W = lw * 16, H = lh * 16;
  if (!(h3vae_.loaded() && h3vae_.path() == vae_path && h3vae_.prec().conv() == vae_p.conv()))
    make_room(384ull << 20, "h3vae");  // ~1.9 GB free with make_room's margin: weights 0.75 GB + tile batches
  h3vae_.load(vae_path, vae_p);
  if (timings) (*timings)["vae_mode"] = h3vae_.mode_desc();
  const auto rgb = h3vae_.decode(unpatchify(x, lh, lw), lh, lw);
  std::vector<uint8_t> img((size_t)W * H * 4);
  for (size_t p = 0; p < (size_t)W * H; p++) {
    img[p * 4] = rgb[p * 3]; img[p * 4 + 1] = rgb[p * 3 + 1]; img[p * 4 + 2] = rgb[p * 3 + 2]; img[p * 4 + 3] = 255;
  }
  return img;
}

void Engine::generate_h3(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  // (a "sample" job with its conditioning as a value needs no text encoder, and no VAE when it keeps its latent)
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault), vae_p = parse_stage(P, "vae", kH3VaeDefault);
  // 16-bit DiT checkpoints (the official 66 GB bf16 file) fit neither VRAM nor host memory at 16 bits: they are
  // converted to int8 when the stage leaves both weights and activations on auto
  const WConv dit_conv = dit_p.conv(WT::I8);
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 32 || H % 32 || W < 32 || H < 32) FAIL("width/height must be multiples of 32");
  const int lh = H / 16, lw = W / 16, T = (lh / 2) * (lw / 2);
  const json& cj = job.at("cond");

  // ---- text encoder: Qwen3-VL-32B truncated to 50 layers, output after layer 50 (no final norm) ----
  Timer t;
  std::vector<int> tags;
  std::pair<std::string, Cond> tc;
  if (is_value(cj)) {
    auto v = cond_value(cj, "h3");
    tags = v->tags;
    tc = {v->key, v->c};
  } else {
    const std::vector<int> ids = cj.at("tokens").get<std::vector<int>>();
    tags = cj.value("tags", std::vector<int>());
    if (!tags.empty() && tags.size() != ids.size()) FAIL("cond.tags must match cond.tokens");
    tc = h3_text(te_path, te_p, ids, ev, timings);
  }
  const std::string& ck = tc.first;
  const int L = tc.second.L;
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  {  // the H3 audio-video model (text-to-video+audio)
    SafeTensors probe(dit_path);
    bool av = false;
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""}) av |= probe.find(std::string(p) + "audio_patch_proj.weight") != nullptr;
    if (av) return generate_h3_av(job, ck, tc.second, tags, ev, cancel, timings, total);
  }

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const int Mrows = L + T;
  const Accel accel = parse_accel(job);
  const size_t reserve = (size_t)Mrows * 160000 + AccelRun(accel, 1).bytes(1, T, Mrows, H3DiT::D) + (2560ull << 20);
  ensure_h3(dit_path, dit_conv, dit_p.a, dit_p.attn8, reserve);
  timings["dit_mode"] = h3_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  if (h3_.has_audio()) FAIL("%s is the H3 audio-video model; image generation needs MiniMax-H3-Image", dit_path.c_str());
  if (h3_.pdd_steps() < 2) FAIL("%s has no PDD heads (MiniMax-H3-Image ships 6)", dit_path.c_str());
  const std::string tk = ck + "|" + h3_key_;
  if (!h3_txt_.count(tk)) {
    t.reset();
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf dtxt = upload(tc.second.emb);
    DBuf out;
    h3_.prepare_text(dtxt.as<float>(), L, out);
    if (h3_txt_.size() >= 4) h3_txt_.clear();
    h3_txt_[tk] = std::move(out);
    timings["prefix_ms"] = t.ms();
  }
  const DBuf& txt = h3_txt_.at(tk);

  // ---- layout [text | image]: text (i, 0, 0), image (L, h, w) ----
  std::vector<double> pos((size_t)Mrows * 3, 0.0);
  for (int i = 0; i < L; i++) pos[(size_t)i * 3] = i;
  {
    const auto g = h3_frame_grid(lh, lw);
    for (int r = 0; r < T; r++) {
      pos[((size_t)L + r) * 3] = L;
      pos[((size_t)L + r) * 3 + 1] = g[(size_t)r * 2];
      pos[((size_t)L + r) * 3 + 2] = g[(size_t)r * 2 + 1];
    }
  }
  DBuf dcs = upload(h3_.rope_table(pos));

  // ---- noise and the fixed grid ----
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> z((size_t)24 * lh * lw);
  rng.normal(z.data(), z.size());
  std::vector<float> x = patchify(z, lh, lw);
  dump("h3_noise.f32", x);
  const auto& grid = h3_.pdd_sigmas();
  const int steps = h3_.pdd_steps();
  std::vector<float> ts(steps), sg(steps + 1, 0.f);
  for (int i = 0; i < steps; i++) {
    ts[i] = (float)(1.0 - grid[i]);  // official: fp32 t = 1 - sigma, sigma re-derived as 1 - t
    sg[i] = 1.f - ts[i];
  }
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sg}});
  t.reset();
  DBuf dx((size_t)T * 96 * 4), dv((size_t)T * 96 * 4);
  Timer step_t;
  AccelRun ac(accel, steps);
  for (int i = 0; i < steps; i++) {
    h2d(dx.get(), x.data(), x.size() * 4);
    ac.begin(i, false);
    H3Packed pk;
    pk.txt = txt.as<float>();
    pk.L = L;
    pk.txt_tags = tags;
    pk.t_text = ts[i];
    pk.segs.push_back({0, dx.as<float>(), T, ts[i], true});
    pk.cs = dcs.as<float>();
    pk.cache = ac.cache_ptr();
    h3_.forward(pk, i, dv.as<float>(), nullptr);
    auto v = download<float>(dv.get(), x.size());
    if (i == 0) dump("h3_v0.f32", v);
    const float ds = sg[i] - sg[i + 1];
    for (size_t k = 0; k < x.size(); k++) x[k] += ds * v[k];  // velocity form, x0 = x + sigma v
    ev({{"event", "step"}, {"step", i + 1}, {"total", steps}, {"ms", step_t.ms()}});
    step_t.reset();
    if (cancel) { ev({{"event", "cancelled"}}); return; }
  }
  ac.cache.release();
  timings["sampling_ms"] = t.ms();
  if (accel.any()) timings["accel"] = ac.report();
  dump("h3_x0.f32", x);
  if (keep_latent) {  // "sample": the latent stays here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {"h3", 96, lh / 2, lw / 2, std::move(x)});
    timings["total_ms"] = total.ms();
    device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  std::vector<uint8_t> img = h3_image(vae_path, vae_p, x, lh, lw, &timings);
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

// ---------------- H3 audio-video (t2va) ----------------
// Official MiniMaxH3 pipeline with no references: [text | audio (2 x Ta rows, left then right) | video], text rows
// on the video timestep, two Euler schedules from one linspace(1, 0, NFE + 1) (video shift 12, audio shift 3) in the
// "blend" form, no CFG (every H3 checkpoint is guidance-distilled).
// Job fields: "frames" (snapped up to 17n + 5), "steps" (NFE, 8 for turbo merges), "shift" (12), "audio_shift" (3),
// "models": {"dit", "te", "vae" (video VAE), "audio_vae"}, "output_video" (raw RGB8 frames), "output_audio" (raw f32
// interleaved stereo at 32 kHz); or "output_value": the latents stay here ("h3av", decoded by vae_decode).
void Engine::generate_h3_av(const json& job, const std::string& ck, const Cond& cond, const std::vector<int>& tags,
                            const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings, Timer& total) {
  const json& Mj = job.at("models");
  const std::string dit_path = Mj.at("dit").get<std::string>();
  const std::string vae_path = Mj.value("vae", std::string());
  const std::string avae_path = Mj.value("audio_vae", std::string());
  const json P = job.value("precision", json::object());
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault), vae_p = parse_stage(P, "vae", kH3VaeDefault);
  const WConv dit_conv = dit_p.conv(WT::I8);
  const int Wd = job.at("width").get<int>(), Hd = job.at("height").get<int>();
  int F = job.value("frames", 124);
  while (F % 17 != 5) F++;
  const int T = (F - 5) / 17 * 5 + 2, lh = Hd / 16, lw = Wd / 16, ph = lh / 2, pw = lw / 2;
  const int Ta = (int)std::lround(F / 24.0 * 40.0);  // official int(round(F / 24 * 40))
  const int nsteps = std::max(1, job.value("steps", 8));
  const float shift_v = job.value("shift", 12.f), shift_a = job.value("audio_shift", 3.f);
  const int L = cond.L, Nv = T * ph * pw, Na = 2 * Ta, M = L + Na + Nv;

  // ---- DiT ----
  Timer t;
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const Accel accel = parse_accel(job);
  ensure_h3(dit_path, dit_conv, dit_p.a, dit_p.attn8,
            (size_t)M * 100000 + AccelRun(accel, 1).bytes(1, Nv, M, H3DiT::D) + (2560ull << 20));
  timings["dit_mode"] = h3_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  if (!h3_.has_audio()) FAIL("%s has no audio stream", dit_path.c_str());
  const std::string tk = ck + "|" + h3_key_;
  if (!h3_txt_.count(tk)) {
    t.reset();
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf dtxt = upload(cond.emb);
    DBuf out;
    h3_.prepare_text(dtxt.as<float>(), L, out);
    if (h3_txt_.size() >= 4) h3_txt_.clear();
    h3_txt_[tk] = std::move(out);
    timings["prefix_ms"] = t.ms();
  }
  const DBuf& txt = h3_txt_.at(tk);

  // ---- layout: positions (t, h, w) ----
  std::vector<double> pos((size_t)M * 3, 0.0);
  for (int i = 0; i < L; i++) pos[(size_t)i * 3] = i;
  const double sa = std::sqrt((double)lh * lw);
  const std::vector<double> wg = h3_axis(lw, 2, sa);
  for (int ch = 0; ch < 2; ch++)
    for (int j = 0; j < Ta; j++) {
      double* p = pos.data() + ((size_t)L + (size_t)ch * Ta + j) * 3;
      p[0] = (double)L + j;
      p[2] = ch == 0 ? wg.front() : wg.back();
    }
  {
    const auto fg = h3_frame_grid(lh, lw);
    static const int fpt[5] = {1, 4, 4, 4, 4};
    double tk0 = 0.0;
    for (int k = 0; k < T; k++) {
      for (int r = 0; r < ph * pw; r++) {
        double* p = pos.data() + ((size_t)L + Na + (size_t)k * ph * pw + r) * 3;
        p[0] = (double)L + tk0;
        p[1] = fg[(size_t)r * 2];
        p[2] = fg[(size_t)r * 2 + 1];
      }
      tk0 += 5.0 / 3.0 * fpt[k % 5];
    }
  }
  DBuf dcs = upload(h3_.rope_table(pos));

  // ---- noise (video [24][T][h][w] patchified t-major, then audio drawn directly as rows) ----
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> xv((size_t)Nv * 96), xa((size_t)Na * 32);
  {
    std::vector<float> z((size_t)24 * T * lh * lw);
    rng.normal(z.data(), z.size());
    for (int k = 0; k < T; k++)
      for (int y = 0; y < ph; y++)
        for (int x = 0; x < pw; x++)
          for (int c = 0; c < 24; c++)
            for (int py = 0; py < 2; py++)
              for (int px = 0; px < 2; px++)
                xv[(((size_t)k * ph + y) * pw + x) * 96 + c * 4 + py * 2 + px] = z[(((size_t)c * T + k) * lh + 2 * y + py) * lw + 2 * x + px];
    rng.normal(xa.data(), xa.size());
  }
  // ---- schedules: torch.linspace(1, 0, n) fp32, shifted, per modality ----
  const int n = nsteps + 1;
  std::vector<float> base(n);
  {
    const float step = (0.f - 1.f) / (float)(n - 1);
    for (int i = 0; i < n; i++) base[i] = i < n / 2 ? 1.f + step * (float)i : 0.f - step * (float)(n - 1 - i);
  }
  auto grid = [&](float s) {
    std::vector<float> g;
    for (float b : base) {
      const float v = s * b / (1.f + (s - 1.f) * b);
      if (g.empty() || g.back() != v) g.push_back(v);
    }
    return g;
  };
  const std::vector<float> sv = grid(shift_v), sgA = grid(shift_a);
  if (sv.size() != sgA.size()) FAIL("H3: video / audio schedules differ in length");
  const int steps = (int)sv.size() - 1;
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sv}, {"audio_sigmas", sgA}});
  t.reset();
  DBuf dxv((size_t)Nv * 96 * 4), dxa((size_t)Na * 32 * 4), dvv((size_t)Nv * 96 * 4), dva((size_t)Na * 32 * 4);
  Timer step_t;
  AccelRun ac(accel, steps);
  for (int i = 0; i < steps; i++) {
    const float tv = 1.f - sv[i], ta = 1.f - sgA[i];
    ac.begin(i, false);
    h2d(dxv.get(), xv.data(), xv.size() * 4);
    h2d(dxa.get(), xa.data(), xa.size() * 4);
    H3Packed pk;
    pk.txt = txt.as<float>();
    pk.L = L;
    pk.txt_tags = tags;
    pk.t_text = tv;
    pk.segs.push_back({1, dxa.as<float>(), Na, ta, true});
    pk.segs.push_back({0, dxv.as<float>(), Nv, tv, true});
    pk.cs = dcs.as<float>();
    pk.cache = ac.cache_ptr();
    h3_.forward(pk, 0, dvv.as<float>(), dva.as<float>());
    auto vv = download<float>(dvv.get(), xv.size()), va = download<float>(dva.get(), xa.size());
    auto blend = [](std::vector<float>& x, const std::vector<float>& v, float t, float s0, float s1) {
      const float sg = 1.f - t, r = s1 / s0;  // x0 = x + (1 - t) v ; x = r x + (1 - r) x0
      for (size_t k = 0; k < x.size(); k++) {
        const float x0 = x[k] + sg * v[k];
        x[k] = r * x[k] + (1.f - r) * x0;
      }
    };
    blend(xv, vv, tv, sv[i], sv[i + 1]);
    blend(xa, va, ta, sgA[i], sgA[i + 1]);
    ev({{"event", "step"}, {"step", i + 1}, {"total", steps}, {"ms", step_t.ms()}});
    step_t.reset();
    if (cancel) { ev({{"event", "cancelled"}}); return; }
  }
  ac.cache.release();
  timings["sampling_ms"] = t.ms();
  if (accel.any()) timings["accel"] = ac.report();
  dump("h3_xv.f32", xv);
  dump("h3_xa.f32", xa);
  if (job.contains("output_value")) {  // "sample": the latents stay here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    LatentVal v{"h3av", 96, ph, pw, std::move(xv)};
    v.T = T;
    v.frames = F;
    v.Ta = Ta;
    v.xa = std::move(xa);
    put_latent(vid, std::move(v));
    timings["total_ms"] = total.ms();
    device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", Wd}, {"height", Hd}, {"frames", F}, {"seed", seed}, {"timings", timings}});
    return;
  }
  const auto [nframes, samples] = h3_av_decode(vae_path, vae_p, avae_path, xv, xa, T, lh, lw, F, Ta, job.at("output_video").get<std::string>(),
                                               job.contains("output_audio") ? job.at("output_audio").get<std::string>() : std::string(), ev, timings);
  timings["total_ms"] = total.ms();
  device_trim();
  ev({{"event", "done"}, {"output_video", job.at("output_video")}, {"width", Wd}, {"height", Hd}, {"frames", nframes}, {"fps", 24},
      {"audio_samples", samples}, {"sample_rate", 32000}, {"seed", seed}, {"timings", timings}});
}

std::pair<int, int64_t> Engine::h3_av_decode(const std::string& vae_path, const StagePrec& vae_p, const std::string& avae_path,
                                             const std::vector<float>& xv, const std::vector<float>& xa, int T, int lh, int lw, int F, int Ta,
                                             const std::string& outv, const std::string& outa, const std::function<void(json)>& ev,
                                             json& timings) {
  const int ph = lh / 2, pw = lw / 2, Wd = lw * 16, Hd = lh * 16;
  if (vae_path.empty()) FAIL("decoding H3 video needs its video VAE");
  // ---- decode: video frames to a raw RGB8 file, audio to raw f32 stereo ----
  Timer t;
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  if (!(h3vvae_.loaded() && h3vvae_.path() == vae_path && h3vvae_.prec().conv() == vae_p.conv()))
    make_room(5ull << 30, "h3vvae");  // ~4.9 GB of fp16 weights + tile windows
  h3vvae_.load(vae_path, vae_p);
  timings["vae_mode"] = h3vvae_.mode_desc();
  std::vector<float> zv((size_t)24 * T * lh * lw);
  for (int k = 0; k < T; k++)
    for (int y = 0; y < ph; y++)
      for (int x = 0; x < pw; x++)
        for (int c = 0; c < 24; c++)
          for (int py = 0; py < 2; py++)
            for (int px = 0; px < 2; px++)
              zv[(((size_t)c * T + k) * lh + 2 * y + py) * lw + 2 * x + px] = xv[(((size_t)k * ph + y) * pw + x) * 96 + c * 4 + py * 2 + px];
  int nframes = 0;
  {
    std::ofstream f(outv + ".tmp", std::ios::binary);
    if (!f) FAIL("cannot write %s", outv.c_str());
    nframes = h3vvae_.decode(zv, T, lh, lw, [&](const uint8_t* rgb) {
      f.write((const char*)rgb, (std::streamsize)Wd * Hd * 3);
      ev({{"event", "decode_frame"}, {"frame", ++nframes}, {"total", F}});
    });
  }
  std::rename((outv + ".tmp").c_str(), outv.c_str());
  timings["vae_decode_ms"] = t.ms();
  int64_t samples = 0;
  if (!avae_path.empty() && !outa.empty()) {
    t.reset();
    if (!(h3avae_.loaded() && h3avae_.path() == avae_path)) {
      make_room(1ull << 30, "h3avae");
      h3avae_.load(avae_path);
    }
    std::vector<float> za((size_t)2 * 32 * Ta);
    for (int ch = 0; ch < 2; ch++)
      for (int j = 0; j < Ta; j++)
        for (int c = 0; c < 32; c++) za[((size_t)ch * 32 + c) * Ta + j] = xa[((size_t)ch * Ta + j) * 32 + c];
    std::vector<float> wav = h3avae_.decode(za, Ta);
    samples = (int64_t)(wav.size() / 2);
    std::ofstream(outa, std::ios::binary).write((const char*)wav.data(), (std::streamsize)wav.size() * 4);
    timings["audio_decode_ms"] = t.ms();
  }
  return {nframes, samples};
}

}  // namespace korat
