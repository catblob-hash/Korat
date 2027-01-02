// What an LTX job is made of, between engine_ltx.cpp (the job and its stages), engine_ltx_inputs.cpp (pictures, videos and sounds as latents) and
// engine_ltx_render.cpp (the makers' path of highest quality: more frames, more pixels).
#pragma once
#include <fstream>
#include <map>
#include "pipeline/dit_controls.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/ltx_state.h"

namespace korat {

// Raw frames in a file, [n][h][w] RGB8 (RGBA8: alpha over white; "bits" 16: RGB of 16 bits), read one at a time
struct LtxFrames {
  std::string path;
  int w = 0, h = 0, n = 0, from = 0;
  bool alpha = false, deep = false;
  static LtxFrames of(const json& j, const char* what);  // {"path", "w", "h", "frames" (1), "from" (0: the file's frame that is the first), "alpha" (one frame: true, more: false)}
  // frame i in [-1, 1] at W x H: its own size or a whole number of times smaller (means)
  void read(int i, int W, int H, std::vector<float>& out);
  std::shared_ptr<std::ifstream> f;
};

// "keys": pictures and clips the video holds at a place of its own
struct LtxKey {
  LtxFrames src;
  int at = 0;                  // picture frame of the video
  float strength = 1.f, strength2 = 1.f;  // the second stage's
  bool guide = false;          // beside the video, not in its place
  std::string sound;           // a clip's own sound, which stays where the clip does: fp32 [samples][2] at 16 kHz
  size_t samples = 0;
};
// "guides": videos and pictures an IC-LoRA works from
struct LtxGuide {
  LtxFrames src;
  float strength = 1.f, attention = 1.f;
  int space = 1, every = 1, at = 0;
  int hold = 0;                // a still for this many frames (0: as many as it has)
  int slot = 0;                // the LoRA's learnt place for the reference of this number (from 1; 0: none)
  bool twice = false;          // the second stage goes by it as well
  bool own = false;            // a picture at its own size, not the video's: its tokens lie from the first place on, as far apart as those of one of the video's size ("space")
  std::string seen;            // raw u8 [seen_f][H / 32][W / 32] of the guide's own tokens: how much of `attention` each has
  int seen_f = 1;
  // its pixels in a stage whose video is W x H, that of the whole job WW x HH (the first of two stages is a half: so is the picture)
  std::pair<int, int> size(int W, int H, int WW) const {
    if (!own) return {W / space, H / space};
    const int k = std::max(1, WW / W);
    return {src.w / k, src.h / k};
  }
};
struct LtxVoice {
  std::string path;            // fp32 [samples][2] at 16 kHz
  size_t samples = 0;
  float strength = 1.f, gap = 0.04f;
  int slot = 0;
};
struct LtxGuidance {
  float cfg = 1.f, stg = 0.f, modality = 1.f, rescale = 0.f;
  uint64_t blocks = 0;
};

struct LtxRun {
  using Ev = std::function<void(json)>;
  const json& job;
  const Ev& ev;
  const std::atomic<bool>& cancel;
  json& timings;
  Timer total;
  std::string dit, vae, pixels, sound_vae, upscaler, time_upscaler;
  WConv conv;
  StagePrec prec;
  std::vector<LoraSpec> loras[2];                     // a stage's
  std::vector<Window> lora_when;                      // the part of a stage's schedule the first of them work in (the others: all of it)
  int W = 0, H = 0, F = 0, stages = 1;                // the finished video's size; frames of the first stage
  bool pictures = true, sound = true;
  float fps = 24.f;
  float rope = 24.f;                                  // the rate places in time are reckoned by ("rope_fps")
  uint64_t seed = 0;
  int D = 0, td = 0, ta = 0, blocks = 0;
  bool v25 = false;
  std::vector<LtxKey> keys;
  std::vector<LtxGuide> guides;
  std::vector<LtxVoice> voices;
  LtxGuidance gv, ga;
  int skip_step = 0;
  StepCfg cfgs;
  bool guided = false;
  LtxRows tc, tu;
  std::vector<LtxWindow> windows;
  Rng rng{0};
  double load_ms = 0;
  // what has been through the VAEs' encoders, by what it is: every stage's is made before the DiT comes
  std::map<std::string, LtxLatent> seen;
  std::map<std::string, std::vector<float>> heard;
  std::vector<float> mean, sd;                        // of the video's latents
  std::vector<float> given_sound;                     // the tokens of a sound the video follows
  int n_latents() const { return pictures ? (F - 1) / 8 + 1 : 0; }
  int n_sound(int frames) const { return sound ? std::max(1, LtxDiT::audio_tokens(frames, fps)) : 0; }
};

// a stage of a window as the sampler gets it
struct LtxStage {
  std::vector<float> sigmas;
  int loras = 0;
  bool guided = false;
  std::string sampler;
  int part = 0, parts = 1, window = 0, windows = 1;   // for the progress events and the dumps
  std::optional<float> eta;                           // the sampler's, not the job's
  int tiles_h = 0, tiles_w = 0;                       // each step over so many tiles of the picture that share two places (0: the job's "tile")
};

void ltx_dump(const char* name, const std::vector<float>& v);   // KORAT_DUMP_DIR
std::vector<float> read_f32(const std::string& path, size_t n);

}  // namespace korat
