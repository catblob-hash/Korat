// Z-Image (Turbo, Base): Qwen3-4B's second last hidden state -> Z-Image DiT -> FLUX.1 VAE. After diffusers' ZImagePipeline and
// ZImageImg2ImgPipeline.
// Job fields (besides the common ones, see engine.cpp):
//   "model": "zimage"
//   "cond" / "uncond": {"tokens": [...]}  <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n (Qwen3's template with
//                       thinking on), no padding, cut at 512 tokens; an empty negative prompt is the template around ""
//   "cfg": v = u + cfg (c - u); the official guidance_scale g is cfg = g + 1; <= 1: no uncond pass (Turbo; Base takes 4 to 6)
//   "cfg_norm": f > 0: the guided result no longer than f times the conditional one (the official cfg_normalization; default 0)
//   "cfg_truncation": guidance only while 1 - sigma <= it (default 1: always)
//   "shift": sigma = shift t / (1 + (shift - 1) t) over t = linspace(1, 1 / steps, steps) (default 3 with "distilled", else 6)
//   "distilled": Turbo; "steps" (default 8 distilled, else 50); "scheduler": "official" or an engine schedule over the same
//   shift; "sampler": "official" (Euler) or an engine sampler; "init" / "denoise" / "mask": img2img / inpainting as MOSS-Image
//   "controls": pipeline/dit_controls.h (alibaba-pai's Fun ControlNets)
//   "refs": [{path, w, h} (raw RGBA, multiples of 16) or {"value": id}]: reference pictures for models trained to read them (Z-Image itself was not), as ComfyUI's
//          ReferenceLatent gives them to this DiT: each a clean picture behind a run of the text's padding, in front of the prompt on the RoPE's first axis; both passes
//          see them. Beside no ControlNet
//   "regions": pipeline/regions.h (a pass a prompt)
//   "models": {"te", "dit", "vae", "loras": [{"path", "strength"}]}: LoRAs in peft, diffusers, kohya and ComfyUI names
#include <cmath>
#include "models/zimage_control.h"
#include "models/zimage_dit.h"
#include "pipeline/dit_controls.h"
#include "pipeline/engine_image.h"

namespace korat {

std::pair<std::string, Engine::Cond> Engine::zimage_text(const std::string& te_path, const StagePrec& te_p, const json& c,
                                                         const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  std::vector<int> ids = c.at("tokens").get<std::vector<int>>();
  if (ids.empty()) FAIL("empty token list");
  std::vector<float> weights = kept_weights(c, ids, 0);
  if (weights.size() > 512) weights.resize(512);
  if (ids.size() > 512) {
    LOGW("prompt of %zu tokens cut to the 512 the model reads", ids.size());
    ids.resize(512);
  }
  const std::string ck = "zimage|" + te_path + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4)) + strf("|%zu", ids.size());
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_te(te_path, te_p, StagePrec{}, false, false, 1e6f);
    if (te_.cfg().hybrid) FAIL("%s is a Qwen3.5 checkpoint; Z-Image takes Qwen3-4B", te_path.c_str());
    DBuf hb;
    with_room("text encoder", &te_.weights(), [&] { hb = te_.encode_taps(ids, {te_.cfg().layers - 1}); });
    Cond out;
    out.L = (int)ids.size();
    out.emb = download<float>(hb.get(), (size_t)out.L * te_.cfg().hidden);
    cond_cache_[ck] = std::move(out);
    timings["te_mode"] = te_.mode_desc();
  }
  Cond out = cond_cache_.at(ck);
  out.weights = std::move(weights);
  return {ck + out.worded(), std::move(out)};
}

void Engine::generate_zimage(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const json& M = job.at("models");
  const std::string te = M.value("te", std::string()), vae = M.value("vae", std::string());
  const StagePrec te_p = parse_stage(job.value("precision", json::object()), "te", kTeDefault);
  const bool distilled = job.value("distilled", false);
  const double shift = job.value("shift", distilled ? 3.0 : 6.0);
  const float norm = job.value("cfg_norm", 0.f), trunc = job.value("cfg_truncation", 1.f);
  const int lh = job.at("height").get<int>() / 16, lw = job.at("width").get<int>() / 16;
  ImageRun R;
  R.family = "zimage"; R.format = "flux1"; R.steps = distilled ? 8 : 50; R.cache = true; R.vae = &kFlux2Decode;
  R.make = [] { return std::unique_ptr<ImageDiT>(new ZImageDiT()); };
  R.text = [&](const json& c, bool, const ImageRun::Emitter& ev, json& timings) {
    return zimage_text(te, te_p, c, ev, timings);
  };
  struct Ref { std::vector<float> x; int h = 0, w = 0; };
  std::vector<Ref> refs;
  if (job.contains("refs") && job["refs"].is_array() && !job["refs"].empty()) {
    if (job.contains("controls") && job["controls"].is_array() && !job["controls"].empty()) FAIL("Z-Image: a ControlNet and reference pictures at once");
    R.pictures = [&](const ImageRun::Emitter& ev) {
      for (const json& j : job["refs"]) {
        Ref f;
        if (is_value(j)) {
          auto v = latent_value(j, "flux1");
          f.x = v->x; f.h = v->h; f.w = v->w;
        } else {
          const RGBAImage im = load_rgba(j.at("path").get<std::string>(), j.at("w").get<int>(), j.at("h").get<int>());
          f.x = flux1_latent(vae, im, ev); f.h = im.h / 16; f.w = im.w / 16;
        }
        R.pictures_key += strf("r%dx%d ", f.w, f.h) + hex(fnv(f.x.data(), f.x.size() * 4));
        refs.push_back(std::move(f));
      }
    };
  }
  R.rows = [&](const Cond& c, bool) {
    int n = (lh * lw + 31) / 32 * 32 + (c.L + 31) / 32 * 32;
    for (auto& f : refs) n += 32 + (f.h * f.w + 31) / 32 * 32;
    return n;
  };
  R.prepare = [&](ImageDiT& d, const Cond& c, bool, const std::vector<float>* sp) -> std::shared_ptr<ImageDiT::Cond> {
    ZImageDiT& z = static_cast<ZImageDiT&>(d);
    const int have = c.L > 0 ? (int)(c.emb.size() / c.L) : 0;
    if (have != z.text_dim()) FAIL("the text encoder gives %d values a token, this Z-Image takes %d: use Qwen3-4B", have, z.text_dim());
    if (z.channels() != 64) FAIL("%s is not a Z-Image model (%d values a token)", d.path().c_str(), z.channels());
    DBuf e = upload(c.emb);
    if (refs.empty()) return z.prepare(e.as<float>(), c.L, lh, lw, sp, c.weights);
    const int pad = z.options().pad;
    if (z.extra_dim() || pad == 1) FAIL("%s reads its reference pictures through a picture encoder as well: not there", d.path().c_str());

    std::vector<DBuf> dev;
    std::vector<ZImageDiT::Text> texts;
    std::vector<ZImageDiT::Picture> pics;
    int at = 0;
    for (auto& f : refs) {
      dev.push_back(upload(f.x));
      texts.push_back({nullptr, 0, at + 1, true});
      pics.push_back({dev.back().as<float>(), f.h, f.w, at + pad + 1, true});
      at += pad + 2;
    }
    texts.push_back({e.as<float>(), c.L, at + 1, false});
    pics.push_back({nullptr, lh, lw, at + (c.L + pad - 1) / pad * pad + 1, false});
    return z.prepare(texts, pics, {}, sp, c.weights);
  };
  R.sigmas = [shift](int n) { return shifted_sigmas(n, shift); };
  R.mu = (float)log(shift);
  if (trunc < 1.f) R.guided = [trunc](float s) { return 1.f - s <= trunc; };
  if (norm > 0.f)
    R.post = [norm](std::vector<float>& v, const std::vector<float>& c, float, float) {
      double a = 0, b = 0;
      for (size_t i = 0; i < v.size(); i++) a += (double)c[i] * c[i], b += (double)v[i] * v[i];
      const double most = sqrt(a) * norm, is = sqrt(b);
      if (is > most)
        for (float& x : v) x *= (float)(most / is);
    };
  R.encode = [&](const RGBAImage& im, const ImageRun::Emitter& ev) { return flux1_latent(vae, im, ev); };
  R.decode = [&](std::unique_lock<std::timed_mutex>& g, const std::vector<float>& x, int h, int w) { return flux1_image(g, vae, x, h, w); };
  R.preview = preview_rgb_flux1;
  R.make_net = [] { return std::unique_ptr<ImageDiT>(new ZImageControl()); };
  R.net_values = [](const SafeTensors& st) {
    if (!ZImageControl::is_control(st)) FAIL("%s is not a ControlNet for Z-Image", st.path().c_str());
    return st.info(key_prefix(st, "control_all_x_embedder.2-1.weight") + "control_all_x_embedder.2-1.weight").shape.at(1) == 64 ? 64 : ZImageControl::PADDED;
  };
  R.given = [&](const ControlJob& c, int values, const ImageRun::Emitter& ev) {
    // the VAE's cells row by row, then a token's four side by side as the DiT's own (dy, dx)
    const int each = values == 64 ? 16 : ZImageControl::WIDE / 4;
    const std::vector<float> g = control_cells(c, 16 * lw, 16 * lh, 8, 16, each, [&](const RGBAImage& im, const uint8_t* grey) {
      const std::vector<float> x = flux1_latent(vae, im, ev, grey);
      std::vector<float> z(x.size());
      for (int r = 0; r < 2 * lh; r++)
        for (int q = 0; q < 2 * lw; q++) std::copy_n(x.begin() + (((size_t)(r / 2) * lw + q / 2) * 4 + (r % 2) * 2 + q % 2) * 16, 16, z.begin() + ((size_t)r * 2 * lw + q) * 16);
      return z;
    });
    std::vector<float> out((size_t)lh * lw * values, 0.f);
    for (int r = 0; r < 2 * lh; r++)
      for (int q = 0; q < 2 * lw; q++)
        std::copy_n(g.begin() + ((size_t)r * 2 * lw + q) * each, each, out.begin() + ((size_t)(r / 2) * lw + q / 2) * values + ((r % 2) * 2 + q % 2) * each);
    return out;
  };
  run_image(job, R, emit, cancel);
}

}  // namespace korat
