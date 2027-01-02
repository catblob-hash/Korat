// MiniMax H3 generation (official diffusers pipeline, see ~/korat-ref/h3/*.md):
//   MiniMax-H3-Image text-to-image: Qwen3-VL-32B hidden_states[50] of the raw prompt tokens (no chat template, no
//   special tokens) -> H3 DiT over [text | image] on the checkpoint's fixed PDD grid (one output head per step,
//   guidance-distilled: no CFG), Euler in velocity form -> tiled ViT VAE decode.
// Job fields (besides models / precision / seed / output as the other pipelines):
//   "cond": {"tokens": [...], "tags": [...]}  raw prompt token ids; per-token modality tags (0 inside a vision block,
//                                            default all 1 = text)
//                                            "embeds": [{path, at, n}]: a textual inversion's rows in place of the n tokens from `at` on
//                                            "seen": pictures {path, w, h} (RGBA) in the order of its vision blocks, as the video model's
//   "width", "height": generation canvas, multiples of 32
//   "models": "loras": [{path, strength, blocks}]   both models: files of any trainer (models/h3_lora.h); strengths may change from job to job
//                                            pictures alone: "start", "end", the part of the schedule one works in (pipeline/dit_controls.h Window, at the job's shift)
//   "regions": pipeline/regions.h (a pass a prompt; a mask's places are tokens of 32 pixels)
//   "steps", "shift", "sigmas"               another schedule than the checkpoint's own six: so many steps on its grid's curve, or evenly laid under a flow shift
//                                            (distilled LoRAs: 2 steps under 12), or the sigmas themselves (from 1 to 0). A step takes the mean of the output heads whose intervals it
//                                            spans, by their length (ComfyUI); "heads": "order": step i takes head i (diffusers)
//   "init": {"value": id} | {path, w, h}, "denoise", "mask": {path, w, h} (raw u8 a token, 32 pixels a side)   as the other families: from a picture's latent on, the last steps of a longer
//                                            schedule; a mask's tokens are made anew, the others follow the picture (ComfyUI's KSampler on this model)
//   "cfg", "uncond" (as "cond"), "guidance"  for LoRAs that undo the distillation (circlestone-labs' Undistill); "sampler": euler or another of pipeline/sampling.cpp
//   "refs": [{path, w, h}]                   an edit's pictures (RGBA, <Picture 1> .. of the prompt; "vae" encodes them). The makers (diffusers minimax_h3_image): each at its own size
//                                            where its short side is 1024 .. 2048, else scaled to the nearer bound, sides rounded to 32, LANCZOS; here cut to multiples of 32 from the
//                                            top left. The text encoder sees them with a short side of 1024; the tokens: "Picture i: " <|vision_start|> n x <|image_pad|> <|vision_end|>
//                                            each, then the prompt
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include "models/h3_video_enc.h"
#include "pipeline/dit_controls.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "pipeline/guidance.h"
#include "pipeline/h3_rows.h"
#include "pipeline/regions.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/wan_run.h"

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

void Engine::ensure_h3(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, size_t reserve, const std::vector<LoraSpec>& loras, int rows) {
  if (rows) {  // (H3 Flash's linears that are two: the rows between them)
    const int r = h3_.loaded() && h3_.path() == path ? h3_.pair_rank() : H3DiT::pair_rank_of(SafeTensors(path));
    reserve += (size_t)rows * r * 2;
  }
  size_t tails = 0;  // at most
  for (const LoraSpec& l : active_loras(loras)) {
    const size_t n = (size_t)pak::bytes_of(l.path);
    if (!n) FAIL("LoRA %s is not there", l.path.c_str());
    tails += n;
    reserve += 128ull << 20;  // their products with the rows
  }
  dit_reserve_ = reserve;
  bool load = !(h3_.loaded() && h3_.path() == path &&
                conv_serves(h3_.conv(), conv, h3_.weight_type(), h3_.native_act()));
  if (!load && active_loras(loras) != h3_.loras()) {
    vram_.fit(h3_.weights(), reserve + tails, "h3", "H3 DiT");
    h3_txt_.clear();
    load = !h3_.set_loras(loras, reserve);
    if (load) LOGI("H3 DiT: LoRAs in the weights change, loading %s again", path.c_str());
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(h3_.weights(), reserve, "h3", "H3 DiT");
    // short even with every block in RAM: what the job before left (the VAE, the text encoder's tower) goes
    if (device_free_mem() + vram_.unused_cache_bytes("h3") + (512ull << 20) < reserve) make_room(reserve, "h3");
  }
  if (load) {
    h3_.drop_nets();
    h3_ctl_.clear();
    if (h3_.loaded()) { h3_.unload(); h3_key_.clear(); h3_txt_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      if (kv.first.find("adaln_proj") != std::string::npos || kv.first.find("token_refiner") != std::string::npos) continue;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 22) && kv.first.find("blocks.") != std::string::npos)
        n = (size_t)t.numel() * conv.bits() / 8;
      else if (const size_t w = kv.first.rfind(".weight"); w != std::string::npos && w + 7 == kv.first.size() && weight_remade(probe, kv.first.substr(0, w)))
        n = n * conv.bits() / 16;  // (counted as the bf16 it is decoded to)
      need += n;
    }
    make_room(need + reserve + tails, "h3");
    LOGI("H3 DiT: %.2f GiB free before loading, reserving %.2f GiB", device_free_mem() / 1073741824.0, reserve / 1073741824.0);
    h3_.load(path, conv, reserve, loras);
    LOGI("H3 DiT: %.2f GiB free after loading", device_free_mem() / 1073741824.0);
  }
  h3_.set_act({act ? *act : h3_.native_act(), conv.by});
  h3_.set_attn8(attn8);
  std::string key = path + "|" + wconv_name(conv) + "|a=" + h3_.act().name() + (attn8 ? "|attn8" : "");
  for (const LoraSpec& l : h3_.loras()) key += "|" + l.path + strf("*%g", l.strength);
  if (key != h3_key_) h3_txt_.clear();
  h3_key_ = key;
}

std::pair<std::string, Engine::Cond> Engine::h3_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& ids,
                                                     const std::function<void(json)>& ev, json& timings, const json& seen, const json& embeds) {
  const sched::FreeRounding rounds(te_p.free);
  if (ids.empty()) FAIL("empty token list");
  const int L = (int)ids.size();
  // what the text encoder sees: pictures (RGBA), and videos (raw RGB8), two frames a block
  std::vector<VLImage> vl;
  std::string saw;
  for (const json& s : seen) {
    if (s.contains("frames")) {
      RawVideo v(s);
      if (v.n % 2) FAIL("a video for the text encoder has an even number of frames (the last one twice)");
      for (int i = 0; i < v.n; i += 2) {
        VLImage a;
        a.w = v.W; a.h = v.H; a.rgb = v.at(i); a.next = v.at(i + 1);
        vl.push_back(std::move(a));
      }
    } else {
      const RGBAImage im = wan_picture(s);
      VLImage a;
      a.w = im.w; a.h = im.h; a.rgb = wan_rgb(im);
      vl.push_back(std::move(a));
    }
  }
  for (const VLImage& v : vl) {
    saw += "|" + hex(fnv(v.rgb.data(), v.rgb.size(), v.w * 31 + v.h)) + (v.next.empty() ? "" : hex(fnv(v.next.data(), v.next.size())));
  }
  for (const json& e : embeds) saw += "|" + e.at("path").get<std::string>() + strf("@%d", e.at("at").get<int>());
  const std::string ck = "h3|" + te_path + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4)) + saw;
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te_streamed(te_path, te_p);
    if (te_.cfg().hidden != H3DiT::TXT) FAIL("text encoder hidden size %d, MiniMax H3 needs %d", te_.cfg().hidden, H3DiT::TXT);
    DBuf hb;
    std::vector<Qwen3VL::OwnRows> own;
    for (const json& e : embeds) {  // textual inversions (ComfyUI's embeddings/): rows in place of as many tokens
      const SafeTensors f(e.at("path").get<std::string>());
      const TInfo* t = f.find("qwen3vl_32b");
      for (auto& kv : f.all())
        if (!t && !kv.second.shape.empty() && kv.second.shape.size() <= 2 && kv.second.shape.back() == H3DiT::TXT) t = &kv.second;
      if (!t || t->shape.empty() || t->shape.size() > 2 || t->shape.back() != H3DiT::TXT) FAIL("%s is no embedding for MiniMax H3's text encoder", f.path().c_str());
      const long long rows = t->shape.size() == 2 ? (long long)t->shape[0] : 1;
      if (rows != e.at("n").get<int>()) FAIL("%s has %lld rows, the prompt leaves room for %d", f.path().c_str(), rows, e.at("n").get<int>());
      own.push_back({e.at("at").get<int>(), f.to_f32(t->name)});
    }
    if (!vl.empty()) make_room((1536ull << 20) + te_.vision_load_bytes() + te_.encode_bytes(L, vl), "te");
    with_room("text encoder", &te_.weights(), [&] { te_.put_rows(own); hb = te_.encode(ids, vl, false); });
    timings["te_mode"] = te_.mode_desc();
    Cond c;
    c.emb = download<float>(hb.get(), (size_t)L * H3DiT::TXT);
    h3_dump("h3_txt.f32", c.emb);
    c.L = L;
    cond_cache_[ck] = std::move(c);
    while (cond_cache_.size() > 16) {  // (they lie by their names: this one may be the first of them)
      auto it = cond_cache_.begin();
      cond_cache_.erase(it->first == ck ? std::next(it) : it);
    }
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

// ---- a look at a step's result ----
bool Engine::h3_looks(const json& job, int step, int total) {
  return !job.value("preview_path", std::string()).empty() && !job.value("preview_vae", std::string()).empty() && (step % std::max(1, job.value("preview_every", 1)) == 0 || step == total);
}
// x0: rows [T ph pw][96]; its frame in the middle, half the size it will be, beside the step's event
void Engine::h3_look(const json& job, json& e, int step, const std::vector<float>& x0, int T, int ph, int pw) {
  try {
    h3_tiny_.load(job["preview_vae"].get<std::string>());
    if (h3_tiny_.channels() != 24) FAIL("%s is the tiny decoder of other latents", h3_tiny_.path().c_str());
    const size_t at = (size_t)(T / 2) * ph * pw * 96;
    std::vector<float> z((size_t)4 * ph * pw * 24);
    for (int y = 0; y < 2 * ph; y++)
      for (int x = 0; x < 2 * pw; x++)
        for (int c = 0; c < 24; c++) z[((size_t)y * 2 * pw + x) * 24 + c] = x0[at + ((size_t)(y / 2) * pw + x / 2) * 96 + c * 4 + y % 2 * 2 + x % 2];
    const std::vector<uint8_t> rgb = h3_tiny_.frame(z, 2 * ph, 2 * pw);
    const std::string p = job["preview_path"].get<std::string>() + strf(".%d", step);
    std::ofstream(p, std::ios::binary).write((const char*)rgb.data(), (std::streamsize)rgb.size());
    e["preview"] = p, e["preview_w"] = 16 * pw, e["preview_h"] = 16 * ph;
  } catch (std::exception& x) {  // (no reason to lose the video: a file that is none, a card that is full)
    LOGW("no look at step %d: %s", step, x.what());
  }
}

std::vector<float> Engine::h3_picture_latent(const std::string& vae_path, const RGBAImage& im) {
  if (vae_path.empty()) FAIL("a picture to start from needs the VAE");
  const std::vector<uint8_t> px = wan_rgb(im);
  const std::string key = "start|" + vae_path + strf("|%dx%d|", im.h, im.w) + hex(fnv(px.data(), px.size()));
  if (!h3_given_.count(key)) {
    make_room((400ull << 20) + H3VideoEncoder::kWork, "h3enc");
    H3VideoEncoder eye;
    eye.load(vae_path);
    std::vector<float> m;
    with_room("VAE encode", h3_.loaded() ? &h3_.weights() : nullptr, [&] { m = eye.moments([&](int) { return px.data(); }, 1, im.h, im.w); });
    const size_t n = m.size() / 48;
    m.resize(24 * n);  // (the posterior's mean, as ComfyUI's VAE Encode)
    for (int c = 0; c < 24; c++)
      for (size_t i = 0; i < n; i++) m[c * n + i] = (m[c * n + i] - kH3LatMean[c]) / kH3LatStd[c];
    while (h3_given_.size() >= 32) h3_given_.erase(h3_given_.begin());
    h3_given_[key] = patchify_video(m, 1, im.h / 16, im.w / 16);
  }
  return h3_given_.at(key);
}

std::vector<Engine::H3Given> Engine::h3_pictures(const json& refs, const std::string& vae_path, Rng& rng, const std::function<void(json)>& ev, json& timings) {
  std::vector<H3Given> out;
  if (refs.empty()) return out;
  if (vae_path.empty()) FAIL("pictures to edit need the VAE");
  Timer t;
  ev({{"event", "stage"}, {"stage", "vae_encode"}});
  H3VideoEncoder eye;  // (the image VAE's encoder is the video VAE's, run on one frame)
  for (const json& r : refs) {
    const std::vector<uint8_t> px = wan_rgb(wan_picture(r));
    const int w = r.at("w").get<int>(), h = r.at("h").get<int>(), W = w / 16 * 16, H = h / 16 * 16;  // whole cells from the top left
    if (W < 32 || H < 32) FAIL("a picture to edit of %d x %d: 32 pixels a side at least", w, h);
    std::vector<uint8_t> cut((size_t)W * H * 3);
    for (int y = 0; y < H; y++) std::copy_n(px.begin() + (size_t)y * w * 3, (size_t)W * 3, cut.begin() + (size_t)y * W * 3);
    const std::string key = "image|" + vae_path + strf("|%dx%d|", H, W) + hex(fnv(cut.data(), cut.size()));
    if (!h3_given_.count(key)) {
      if (!eye.loaded()) {
        make_room((400ull << 20) + H3VideoEncoder::kWork, "h3enc");
        eye.load(vae_path);
      }
      std::vector<float> m;
      with_room("VAE encode", h3_.loaded() ? &h3_.weights() : nullptr, [&] { m = eye.moments([&](int) { return cut.data(); }, 1, H, W); });
      while (h3_given_.size() >= 32) h3_given_.erase(h3_given_.begin());
      h3_given_[key] = std::move(m);
    }
    const std::vector<float>& m = h3_given_.at(key);
    // a sample of the posterior, as fp16, cut to whole patches, normalised
    const int lh = H / 16, lw = W / 16, n = lh * lw;
    std::vector<float> e((size_t)24 * n);
    rng.normal(e.data(), e.size());
    H3Given g;
    g.T = 1;
    g.still = true;
    g.h = lh / 2 * 2; g.w = lw / 2 * 2;
    g.n = g.h / 2 * (g.w / 2);
    std::vector<float> z((size_t)24 * g.h * g.w);
    for (int c = 0; c < 24; c++)
      for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
          const size_t i = (size_t)c * n + y * lw + x;
          const float v = m[i] + std::exp(0.5f * std::clamp(m[(size_t)24 * n + i], -30.f, 20.f)) * e[i];
          z[((size_t)c * g.h + y) * g.w + x] = ((float)(_Float16)v - kH3LatMean[c]) / kH3LatStd[c];
        }
    h3_dump(strf("h3_posterior%zu.f32", out.size()).c_str(), e);
    g.rows = patchify_video(z, 1, g.h, g.w);
    out.push_back(std::move(g));
  }
  eye.unload();
  timings["vae_encode_ms"] = t.ms();
  return out;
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
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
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
    tc = h3_text(te_path, te_p, ids, ev, timings, cj.value("seen", json::array()), cj.value("embeds", json::array()));
    tc.second.weights = token_weights(cj, ids.size());
  }
  const std::string& ck = tc.first;
  const int L = tc.second.L;
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  {  // the H3 audio-video model (text-to-video+audio)
    SafeTensors probe(dit_path);
    bool av = false;
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", ""})
      for (const char* n : {"audio_patch_proj.weight", "audio_proj_in.weight"}) av |= probe.find(std::string(p) + n) != nullptr;  // (diffusers' name)
    if (av && !tc.second.weights.empty()) FAIL("words with weights are for MiniMax-H3-Image, not for the video model");
    if (av) return generate_h3_av(job, ck, tc.second, tags, ev, cancel, timings, total);
  }

  const StepCfg cfg = parse_cfg(job, 1.f, false);
  const bool guided = cfg.on() && job.contains("uncond");
  std::pair<std::string, Cond> un;
  std::vector<int> untags;
  if (guided) {
    const json& u = job.at("uncond");
    if (is_value(u)) {
      auto v = cond_value(u, "h3");
      un = {v->key, v->c}, untags = v->tags;
    } else {
      untags = u.value("tags", std::vector<int>());
      un = h3_text(te_path, te_p, u.at("tokens").get<std::vector<int>>(), ev, timings, u.value("seen", json::array()));
      un.second.weights = token_weights(u, un.second.L);
    }
  }
  const Regions regions = Regions::of(job, lh / 2, lw / 2, false);
  std::vector<std::pair<std::string, Cond>> tr;
  std::vector<std::vector<int>> trtags;
  for (auto& r : regions.all) {
    if (is_value(r.cond)) {
      auto v = cond_value(r.cond, "h3");
      tr.push_back({v->key, v->c}), trtags.push_back(v->tags);
    } else {
      trtags.push_back(r.cond.value("tags", std::vector<int>()));
      tr.push_back(h3_text(te_path, te_p, r.cond.at("tokens").get<std::vector<int>>(), ev, timings, json::array(), r.cond.value("embeds", json::array())));
      tr.back().second.weights = token_weights(r.cond, tr.back().second.L);
    }
  }
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    init.C = 96;
    if (is_value(J)) {
      auto v = latent_value(J, "h3");
      if (v->h != lh / 2 || v->w != lw / 2) FAIL("init latent is %dx%d, the output is %dx%d", v->w * 32, v->h * 32, W, H);
      init.x0 = v->x;
    } else {
      const RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = h3_picture_latent(vae_path, im);
    }
    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw / 2, lh / 2);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  const std::vector<H3Given> given = h3_pictures(job.value("refs", json::array()), vae_path, rng, ev, timings);
  int Mg = 0;
  for (const H3Given& g : given) Mg += g.n;
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- DiT ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  int longest = std::max(L, guided ? un.second.L : 0);
  for (auto& r : tr) longest = std::max(longest, r.second.L);
  const int Mrows = longest + Mg + T;
  const Accel accel = parse_accel(job);
  const size_t reserve = (size_t)Mrows * (Mg ? 100000 : 160000) + AccelRun(accel, 1).bytes(guided ? 2 : 1, T, Mrows, H3DiT::D) + (2560ull << 20);
  rounds_dit.emplace(dit_p.free);
  const LoraTimes lora_times = LoraTimes::of(M);
  const double mu = std::log(job.value("shift", 0.0) > 0.0 ? job.value("shift", 0.0) : 1.0);  // (the picture model has no shift of its own)
  auto with_loras = [&](const std::vector<LoraSpec>& loras) { ensure_h3(dit_path, dit_conv, dit_p.a, dit_p.attn8, reserve, loras, Mrows); };
  with_loras(lora_times.first());
  timings["dit_mode"] = h3_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  if (h3_.has_audio()) FAIL("%s is the H3 audio-video model; image generation needs MiniMax-H3-Image", dit_path.c_str());
  if (h3_.pdd_steps() < 2) FAIL("%s has no PDD heads (MiniMax-H3-Image ships 6)", dit_path.c_str());
  // the fixed grid, or another schedule
  std::vector<double> grid = h3_.pdd_sigmas();
  const double shift = job.value("shift", 0.0);
  const float part = init.on ? init.denoise : 1.f;  // (the last steps of a schedule so much longer)
  if (const int n = job.value("steps", 0); job.contains("sigmas")) {
    grid = job.at("sigmas").get<std::vector<double>>();
    bool ok = grid.size() > 1 && grid[0] <= 1.0 && grid.back() == 0.0;
    for (size_t i = 1; i < grid.size(); i++) ok &= grid[i] < grid[i - 1];
    if (!ok) FAIL("sigmas fall from 1 to 0");
  } else if (shift > 0.0 || (n > 0 && n != h3_.pdd_steps()) || part < 1.f) {
    const std::vector<double> own = grid;
    const int want = n > 0 ? n : h3_.pdd_steps(), k = std::max(want, (int)(want / part)), P = (int)own.size() - 1;
    grid.assign(k + 1, 0.0);
    for (int i = 0; i < k; i++) {
      const double b = 1.0 - (double)i / k, at = (double)i / k * P;
      const int j = std::min((int)at, P - 1);
      grid[i] = shift > 0.0 ? shift * b / (1.0 + (shift - 1.0) * b) : own[j] + (own[j + 1] - own[j]) * (at - j);
    }
    grid.erase(grid.begin(), grid.end() - (want + 1));
  }
  const int steps = (int)grid.size() - 1;
  std::vector<float> ts(steps), sg(steps + 1, 0.f);
  for (int i = 0; i < steps; i++) {
    ts[i] = (float)(1.0 - grid[i]);  // official: fp32 t = 1 - sigma, sigma re-derived as 1 - t
    sg[i] = 1.f - ts[i];
  }
  if (Mg) ts.push_back(kH3Held);
  auto plan = [&] {
    h3_.plan_heads(sg, 0.f, 0.f, job.value("heads", std::string()) == "order");
    h3_.plan_mods(ts);
  };
  if (lora_times.timed()) with_loras(lora_times.at(sg[0], mu));  // (a picture to start from: not from 1)
  plan();
  auto text = [&](const std::string& key, const Cond& c) -> const DBuf& {
    const std::string tk = key + "|" + h3_key_;
    if (!h3_txt_.count(tk)) {
      Timer tm;
      ev({{"event", "stage"}, {"stage", "prefix"}});
      DBuf dtxt = upload(c.emb);
      DBuf out;
      h3_.prepare_text(dtxt.as<float>(), c.L, out);
      if (h3_txt_.size() >= 4 + tr.size()) h3_txt_.clear();
      h3_txt_[tk] = std::move(out);
      timings["prefix_ms"] = tm.ms();
    }
    return h3_txt_.at(tk);
  };
  for (auto& r : tr) text(r.first, r.second);
  if (guided) text(un.first, un.second);
  text(ck, tc.second);

  // ---- layout [text | pictures given | image]: text (i, 0, 0), a picture (L + k, h, w), the image behind them ----
  auto places = [&](int L, bool show) {
    const int M = L + Mg + T;
    std::vector<double> pos((size_t)M * 3, 0.0);
    for (int i = 0; i < L; i++) pos[(size_t)i * 3] = i;
    size_t row = L;
    auto put = [&](double time, int h, int w) {
      const auto g = h3_frame_grid(h, w);
      for (size_t r = 0; r < g.size() / 2; r++, row++) {
        pos[row * 3] = time;
        pos[row * 3 + 1] = g[r * 2];
        pos[row * 3 + 2] = g[r * 2 + 1];
      }
    };
    for (size_t k = 0; k < given.size(); k++) put(L + (double)k, given[k].h, given[k].w);
    put(L + (double)given.size(), lh, lw);
    if (show) h3_dump("h3_pos.f32", std::vector<float>(pos.begin(), pos.end()));
    return upload(h3_.rope_table(pos));
  };
  // the passes of a step: the prompt's, the negative one's, the regions'
  struct Way {
    const std::string* key;
    const Cond* c;
    const std::vector<int>* tags;
    DBuf cs, bias;
    KeySigns minus;
  };
  std::vector<Way> ways;
  ways.push_back({&ck, &tc.second, &tags, places(L, true), {}, {}});
  ways.push_back({&un.first, &un.second, &untags, guided ? places(un.second.L, false) : DBuf(), {}, {}});
  for (size_t i = 0; i < tr.size(); i++) ways.push_back({&tr[i].first, &tr[i].second, &trtags[i], places(tr[i].second.L, false), {}, {}});
  for (Way& w : ways) {
    const WordWeights words = WordWeights::of(w.c->weights, w.c->L);
    const int M = w.c->L + Mg + T;
    if (!words.bias.empty()) {
      std::vector<float> b = words.bias;
      b.resize((size_t)M + 64, 0.f);
      w.bias = upload(b, false);
    }
    w.minus.set(words.minus, M);
  }

  // ---- noise ----
  std::vector<float> z((size_t)24 * lh * lw);
  rng.normal(z.data(), z.size());
  std::vector<float> x = patchify(z, lh, lw);
  h3_dump("h3_noise.f32", x);
  std::vector<DBuf> held;  // the pictures' latents a thousandth noise, drawn behind the image's own and kept for all steps
  for (const H3Given& g : given) {
    std::vector<float> e((size_t)24 * g.h * g.w);
    rng.normal(e.data(), e.size());
    std::vector<float> h = patchify_video(e, 1, g.h, g.w);
    for (size_t k = 0; k < h.size(); k++) h[k] = kH3Held * g.rows[k] + (1.f - kH3Held) * h[k];
    h3_dump(strf("h3_held%zu.f32", held.size()).c_str(), h);
    held.push_back(upload(h, false));
  }
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sg}});
  t.reset();
  DBuf dx((size_t)T * 96 * 4), dv((size_t)T * 96 * 4);
  Timer step_t;
  AccelRun ac(accel, steps);
  cfg.fit(steps);
  Guidance guide = Guidance::of(job);
  auto pass = [&](const std::vector<float>& x, float time, int step, size_t way) {
    h2d(dx.get(), x.data(), x.size() * 4);
    const Way& w = ways[way];
    H3Packed pk;
    pk.txt = text(*w.key, *w.c).as<float>();
    pk.L = w.c->L;
    pk.txt_tags = *w.tags;
    pk.t_text = time;
    for (size_t k = 0; k < given.size(); k++) pk.segs.push_back({0, held[k].as<float>(), given[k].n, kH3Held, false});
    pk.segs.push_back({0, dx.as<float>(), T, time, true});
    pk.cs = w.cs.as<float>();
    pk.cache = way < 2 ? ac.cache_ptr() : nullptr;
    pk.pass = way == 1;
    pk.words = {&w.bias, &w.minus, w.c->L + Mg, w.c->L + Mg + T, 0, w.c->L};
    bool again = false;
    with_room("sampling", &h3_.weights(), [&] {
      if (again) ac.cache.invalidate();  // (what the aborted pass left in it)
      again = true;
      h3_.forward(pk, step, dv.as<float>(), nullptr);
    });
    return download<float>(dv.get(), x.size());
  };
  auto velocity = [&](const std::vector<float>& x, float s, float time, int step) {
    if (lora_times.timed())  // a LoRA comes or goes: its tails, or the weights that hold it
      if (const std::vector<LoraSpec> now = lora_times.at(s, mu); active_loras(now) != h3_.loras()) {
        with_loras(now);
        plan();
        ac.cache.invalidate();
      }
    const AccelRun::Guide gm = ac.begin(step, guided && cfg.on(step));
    auto v = pass(x, time, step, 0);
    if (const uint32_t on = regions ? regions.at((float)step / steps) : 0) {
      std::vector<std::vector<float>> each{std::move(v)};
      for (size_t i = 0; i < tr.size(); i++)
        if (on >> i & 1) each.push_back(pass(x, time, step, 2 + i));
      mix_predictions(each, regions.weights(on, T), T);
      v = std::move(each[0]);
    }
    if (guided && gm != AccelRun::None) {
      const std::vector<float> u = gm == AccelRun::Full ? pass(x, time, step, 1) : std::vector<float>();
      guide.combine_onward(ac, gm, cfg[step], v, u, x.data(), s, step, 96);
    }
    if (step == 0 || job.contains("refs")) h3_dump(strf("h3_v%d.f32", step).c_str(), v), h3_dump(strf("h3_x%d_in.f32", step).c_str(), x);
    return v;
  };
  if (const std::string sampler = job.value("sampler", std::string("euler")); init.on || sampler != "euler") {
    if (init.on) init.start(x, sg[0]);
    SamplerParams sp;
    sp.sampler = sampler;
    sp.eta = job.value("eta", 1.f), sp.s_noise = job.value("s_noise", 1.f), sp.shift = 12.f;
    const Denoiser model = [&](const std::vector<float>& xin, float s, std::vector<float>& x0) {
      const int step = std::min(AccelRun::step_of(sg, s), steps - 1);
      const std::vector<float> v = velocity(xin, s, s == sg[step] ? ts[step] : 1.f - s, step);
      x0.resize(xin.size());
      for (size_t k = 0; k < xin.size(); k++) x0[k] = xin[k] + s * v[k];
    };
    const bool ok = sample(sp, sg, x, rng, init.masked() ? masked_denoiser(model, init) : model, [&](int step, int total, const std::vector<float>& x0) {
      json told = {{"event", "step"}, {"step", step}, {"total", total}, {"ms", step_t.ms()}};
      if (h3_looks(job, step, total)) h3_look(job, told, step, x0, 1, lh / 2, lw / 2);
      ev(told);
      step_t.reset();
      return !cancel.load();
    });
    if (!ok) { ev({{"event", "cancelled"}}); return; }
    init.finish(x);
  } else {
    for (int i = 0; i < steps; i++) {
      const std::vector<float> v = velocity(x, sg[i], ts[i], i);
      const float ds = sg[i] - sg[i + 1];
      json told = {{"event", "step"}, {"step", i + 1}, {"total", steps}};
      if (h3_looks(job, i + 1, steps)) {
        std::vector<float> x0(x);
        for (size_t k = 0; k < x.size(); k++) x0[k] += sg[i] * v[k];
        h3_look(job, told, i + 1, x0, 1, lh / 2, lw / 2);
      }
      for (size_t k = 0; k < x.size(); k++) x[k] += ds * v[k];  // velocity form, x0 = x + sigma v
      told["ms"] = step_t.ms();
      ev(told);
      step_t.reset();
      if (cancel) { ev({{"event", "cancelled"}}); return; }
    }
  }
  ac.cache.release();
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  if (accel.any()) timings["accel"] = ac.report();
  h3_dump("h3_x0.f32", x);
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

std::pair<int, int64_t> Engine::h3_av_decode(const std::string& vae_path, const StagePrec& vae_p, const std::string& avae_path,
                                             const std::vector<float>& xv, const std::vector<float>& xa, int T, int lh, int lw, int F, int Ta,
                                             const std::string& outv, const std::string& outa, const std::function<void(json)>& ev,
                                             json& timings) {
  const int ph = lh / 2, pw = lw / 2;
  // ---- decode: video frames to a raw RGB8 file (no file: the audio alone), audio to raw f32 stereo ----
  Timer t;
  int nframes = 0;
  if (!outv.empty()) {
    if (vae_path.empty()) FAIL("decoding H3 video needs its video VAE");
    ev({{"event", "stage"}, {"stage", "vae_decode"}});
    const bool there = h3vvae_.loaded() && h3vvae_.path() == vae_path && h3vvae_.prec().conv() == vae_p.conv();
    const bool whole = there ? h3vvae_.whole_clip() : SafeTensors(vae_path).has("decoder.blocks.0.norm1.weight");  // (Sol-H3-VAE)
    const bool twice = there ? h3vvae_.up() == 2 : H3VideoVAE::is_x2(SafeTensors(vae_path));
    const size_t work = whole ? H3VitDecoder::clip_bytes(T, lh, lw) : kH3VideoVaeWork + (twice ? H3VideoVAE::x2_bytes(lh, lw) : 0);
    if (there) vram_.fit(h3vvae_.weights(), work, "", "H3 video VAE");
    else make_room((4672ull << 20) + work, "h3vvae");  // ~4.55 GiB of fp16 weights + tile windows
    h3vvae_.load(vae_path, vae_p, work);
    timings["vae_mode"] = h3vvae_.mode_desc();
    std::vector<float> zv((size_t)24 * T * lh * lw);
    for (int k = 0; k < T; k++)
      for (int y = 0; y < ph; y++)
        for (int x = 0; x < pw; x++)
          for (int c = 0; c < 24; c++)
            for (int py = 0; py < 2; py++)
              for (int px = 0; px < 2; px++)
                zv[(((size_t)c * T + k) * lh + 2 * y + py) * lw + 2 * x + px] = xv[(((size_t)k * ph + y) * pw + x) * 96 + c * 4 + py * 2 + px];
    const size_t size = (size_t)256 * lh * lw * 3 * h3vvae_.up() * h3vvae_.up();
    {
      std::ofstream f(outv + ".tmp", std::ios::binary);
      if (!f) FAIL("cannot write %s", outv.c_str());
      nframes = h3vvae_.decode(zv, T, lh, lw, [&](const uint8_t* rgb) {
        f.write((const char*)rgb, (std::streamsize)size);
        ev({{"event", "decode_frame"}, {"frame", ++nframes}, {"total", F}});
      });
    }
    std::rename((outv + ".tmp").c_str(), outv.c_str());
    timings["vae_decode_ms"] = t.ms();
  }
  int64_t samples = 0;
  if (!avae_path.empty() && !outa.empty() && !xa.empty()) {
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
