// The common course of an image job for the DiTs behind models/image_dit.h: a family's file fills in an ImageRun, Engine::run_image
// does the rest (admission, stages and events, VRAM, schedule, guidance, step cache, previews, img2img / inpainting, values).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/image_dit.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

struct ImageRun {
  using Cond = Engine::Cond;
  using Text = std::pair<std::string, Cond>;                 // (its cache key, it)
  using Emitter = std::function<void(json)>;
  const char* family = "";                                   // the job's "model" and its text values' family
  const char* format = "";                                   // of its latents (LatentVal::format)
  int px = 16;                                               // pixels a token
  size_t per_row = 170000;                                   // scratch of a pass per row (estimate; KORAT_BATCH_MEM=1 measures)
  int steps = 28;                                            // when the job names none
  bool cache = false;                                        // the DiT runs step caches
  const struct DecodeMem* vae = nullptr;                     // its VAE's decode (null: none)
  std::function<std::unique_ptr<ImageDiT>()> make;
  // ---- in the order they are called, under the GPU lock ----
  std::function<Text(const json&, bool uncond, const Emitter&, json& timings)> text;
  std::function<void(const Emitter&)> pictures;              // reference pictures, before the DiT is there (null: none)
  std::string pictures_key;                                  // ... what `prepare` reads of them, set by `pictures`
  std::function<int(const Cond&, bool uncond)> rows;         // of a pass
  std::function<std::shared_ptr<ImageDiT::Cond>(ImageDiT&, const Cond&, bool uncond, const std::vector<float>* strengths)> prepare;
  // ---- sampling ----
  std::function<std::vector<float>(int steps)> sigmas;       // the official schedule, its final 0 included ("scheduler": "official")
  float mu = 0.f;                                            // the shift of the engine's other schedules: ln(shift)
  std::function<bool(float sigma)> guided;                   // whether a step runs the uncond pass (null: every one)
  std::function<void(std::vector<float>& v, const std::vector<float>& c, float cfg, float sigma)> post;  // after v = u + cfg (c - u); c: the cond result
  // ---- ControlNets (pipeline/dit_controls.h; null: none) ----
  std::function<std::unique_ptr<ImageDiT>()> make_net;
  std::function<int(const SafeTensors&)> net_values;         // the values a token such a file's net is given (its channels())
  std::function<std::vector<float>(const struct ControlJob&, int values, const Emitter&)> given;  // a net's tokens, `values` each (its channels())
  // instead of the engine's samplers, when the job's "sampler" is "official" (null: official = euler)
  std::function<bool(const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng, const Denoiser&, const StepCallback&)> sampler;
  float noise = 1.f;                                         // scale of the starting noise
  std::function<float(float sigma)> time;                    // the sigma the model is told (null: the schedule's)
  // ---- latents ----
  std::function<std::vector<float>(const RGBAImage&, const Emitter&)> encode;  // img2img: a picture's tokens (null: no img2img)
  std::function<std::vector<uint8_t>(std::unique_lock<std::timed_mutex>&, const std::vector<float>& x, int lh, int lw)> decode;  // RGBA8
  std::function<std::vector<uint8_t>(const std::vector<float>& x0, int lh, int lw, int& w, int& h)> preview;  // RGB8 and its size (null: none)
};

// FlowMatchEulerDiscreteScheduler with a fixed shift over sigmas linspace(1, 1 / n, n), then 0
std::vector<float> shifted_sigmas(int n, double shift);

}  // namespace korat
