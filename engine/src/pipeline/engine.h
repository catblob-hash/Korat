// Engine: owns the models, schedules VRAM between them, caches conditioning, and runs jobs.
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <optional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include "models/flux2_vae.h"
#include "models/umt5.h"
#include "models/clip_vision.h"
#include "models/wan_dit.h"
#include "models/h3_control.h"
#include "models/h3_tiny.h"
#include "models/h3_dit.h"
#include "models/h3_audio_vae.h"
#include "models/h3_vae.h"
#include "models/ideogram_dit.h"
#include "models/image_dit.h"
#include "models/krea_dit.h"
#include "models/anima_dit.h"
#include "models/ksr_dit.h"
#include "models/tiny_vae.h"
#include "models/higgs_encoder.h"
#include "models/moss_dit.h"
#include "models/omnivoice.h"
#include "models/qwen_tts.h"
#include "models/qwen3vl.h"
#include "models/qwen_control.h"
#include "models/qwen_dit.h"
#include "models/vae.h"
#include "models/wan_video_vae.h"
#include "models/zipenhancer.h"
#include "pipeline/engine_ltx.h"
#include "pipeline/ltx_state.h"
#include "pipeline/engine_song.h"
#include "runtime/datapath/vram.h"
#include "pipeline/sampling.h"

namespace korat {

using json = nlohmann::json;
using Emit = std::function<void(const json&)>;

struct RGBAImage {
  std::vector<uint8_t> px;
  int w = 0, h = 0;
};

struct ImageRun;  // engine_image.h
struct ImageRef {  // a reference picture as latent tokens [h * w, C]
  std::vector<float> x;
  int h = 0, w = 0;
};

// Jobs run on their own threads (main.cpp starts up to max_active generate jobs at once). All GPU work happens under
// one lock; the denoising steps of every job that is sampling go through one batcher, which runs the pending
// evaluations of all of them (cond / uncond / guidance passes included) as a single stacked DiT pass. Jobs whose
// DiT weights differ from the loaded ones wait until the jobs in flight are done; MiniMax H3, prompt enhancement and
// unload run alone.
class Engine {
 public:
  Engine();
  ~Engine();
  // {"lora_mode": "merge" | "dynamic", "max_batch_rows": n, "batch_wait_ms": ms, "pass_rows": n}
  //  merge (single-request deployments): LoRAs merged into 16-bit weights where possible, changing them reloads;
  //  dynamic (concurrent deployments): every LoRA of the job's list stays a runtime branch, its strength is per job
  //  (0 = off), so jobs with different LoRA choices share the weights and batch together.
  //  max_batch_rows: activation rows of one stacked pass (more run as further passes of the step)
  //  pass_rows: rows of one chunk of a stacked pass (sched::dit_pass_rows; 0 = the GPU's default)
  void configure(const json& opts);
  json options() const;
  // job entry points (thread-safe); `emit` sends protocol events; `cancel` is polled between steps/tokens
  void generate(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // {"cmd":"samples", "id", "jobs": [sample command, ...]}: the latents of one Sampler node as one command (one slot,
  // one cancel). Its jobs run at once and start sampling together, so every step of the batch is one stacked pass
  // (cut into chunks of sched::dit_pass_rows rows, each block's weights read once per pass). Progress events are those
  // of the first job still running; one "done" when all are ({"jobs": [each job's done]}); the first error cancels
  // the rest. Each latent is the one its job gives alone (batch invariance).
  void samples(const json& job, const Emit& emit, std::atomic<bool>& cancel);
  void prompt_enhance(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // {"cmd":"vision", "task": "segment", "model", ...}: the vision models (engine_vision.cpp)
  void vision(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // {"cmd":"speech", "model", "codec", "pieces", ...}: speech from tokens, in the voice of a recording (engine_speech.cpp)
  void speech(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // songs from lyrics, see engine_song.cpp
  void song(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void music_flash(const json& job, const Emit& emit, const std::atomic<bool>& cancel);  // ACE-Music V1 Flash (engine_music_flash.cpp)
  // the score or the codes of a recording, see engine_song_hear.cpp
  void song_hear(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void denoise(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // execution plans of models that plugins run, on the kernel library (engine_plan.cpp, pipeline/plan.h)
  void plans(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // the queue's next job, if it is a run of this model's plans: taken out of it (`over` is let go when it has ended; none: there is no such job)
  struct NextPlan { json job; Emit emit; const std::atomic<bool>* cancel = nullptr; std::shared_ptr<void> over; };
  std::function<NextPlan(const std::string& key)> next_plan;
  // {"cmd":"latent_upscale", "model", "latent", "format", "value", "scale", ...}: a latent made larger, for the VAE at once (engine_steppe.cpp)
  void latent_upscale(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  json status();
  void unload(const std::string& what);
  // Graph execution, one node at a time (main.cpp): the values nodes hand on (text conditionings, latents) stay here
  // by an id the caller picks, until "free". "sample" is "generate" reading its conditionings / init latent /
  // references from values and keeping its latent as a value instead of decoding it ("output_value").
  //   {"cmd":"text", "id", "family", "te", "precision", "tokens": [...], "te_images": [{path,w,h}], "value": id}
  //   {"cmd":"vae_encode", "id", "format", "vae", "image": {path,w,h}, "value": id}
  //   {"cmd":"vae_decode", "id", "format", "vae", "precision", "latent": id, "output": path}
  //   (a video's, "h3av" and "ltx": "audio_vae" and "output_audio" as well for its sound; without "output" and "vae" the sound alone)
  // Latent formats (each the layout its sampler works in): "flux2" (MOSS-Image, FLUX.2's VAE), "ideogram" (Ideogram 4.6, the same
  // VAE), "qwen" (Qwen-Image 2.1 VAE), "flux1" (Z-Image: FLUX.1's VAE), "krea" (Krea 2, Qwen-Image / Wan2.1 VAE), "h3" (MiniMax H3, decode only).
  //   {"cmd":"free", "values": [id, ...]}  ({"all": true}: every value)
  void text(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void vae_encode(const json& job, const Emit& emit);
  void vae_decode(const json& job, const Emit& emit);
  // a latent of one format as another of the same VAE (MOSS-Image <-> Ideogram: the FLUX.2 VAE's raw latent, packed
  // and normalised two ways)
  void latent_convert(const json& job, const Emit& emit);
  void free_values(const json& job);

 private:
  struct Cond {  // text-encoder output for the DiT
    std::vector<float> emb;  // [L, 4096] (host)
    int L = 0;
    std::vector<int> slots;
    std::vector<int> t5;     // Anima: the prompt's T5 ids and weights (the LLM adapter's input)
    std::vector<float> t5w;
    bool minus = false;      // Anima: words of a negative weight are subtracted (NegPiP)
    std::vector<float> weights;  // of every token the DiT is given (MOSS-Image: MossDiT::prepare_cond; the others: models/words.h); empty: 1 each
    std::string worded() const;  // ... in the keys of what is made with them
    std::vector<float> sem;  // Anima 3.8B: Qwen3.5-4B's four layers of the prompt [4][Ls][2560]
    int Ls = 0;
  };
  // a text conditioning kept as a value: the text encoder's output, the key the caches know it by, its tokens
  struct CondVal {
    std::string family;
    Cond c;
    std::string key;
    std::vector<int> tokens;
    bool te_images = false;  // the text encoder also saw pictures (their tokens take image_strength)
    int taps = 0;            // Krea 2 / Ideogram: hidden-state taps per token (emb is [L, taps, hidden])
    std::vector<int> tags;   // MiniMax H3: the tokens' tags
  };
  // a latent kept as a value: [h * w tokens, C] in the sampler's layout, of a VAE `format`; MiniMax H3 audio-video
  // ("h3av"): x = the video's T latent frames of h * w tokens, xa = the audio's two channels of Ta rows [2 Ta, 32],
  // `frames` the clip's frame count
  struct LatentVal {
    std::string format;
    int C = 0, h = 0, w = 0;
    std::vector<float> x;
    int T = 0, frames = 0, Ta = 0;
    std::vector<float> xa;
    int fps = 0;  // LTX ("ltx": x = [T][h][w][C], xa = [Ta][128]): the frame rate asked for
    uint64_t seed = 0;  // LTX: its diffusion decoder draws noise
    std::vector<int> keys_at;  // ... and goes by keyframes [keys_at.size()][h][w][128]
    std::vector<float> keys;
  };
  std::mutex val_mu_;
  std::map<std::string, std::shared_ptr<const CondVal>> cond_vals_;
  std::map<std::string, std::shared_ptr<const LatentVal>> latent_vals_;
  std::shared_ptr<const CondVal> cond_value(const json& ref, const char* family);
  std::shared_ptr<const LatentVal> latent_value(const json& ref, const char* format);
  void put_latent(const std::string& id, LatentVal v);
  static bool is_value(const json& j) { return j.is_object() && j.contains("value"); }
  struct MossCondEntry {
    std::string key;
    std::shared_ptr<MossCond> c;
  };
  struct PrefixEntry {
    std::string key;
    std::shared_ptr<DitPrefix> pre;
    std::vector<std::shared_ptr<DitPrefix>> nets;  // the ControlNets' own keys, one each
    size_t bytes() const {
      size_t n = pre->bytes();
      for (auto& p : nets) n += p->bytes();
      return n;
    }
  };
  struct RefKVEntry {
    std::string key;
    std::shared_ptr<MossRefKV> kv;
  };
  struct KreaCondEntry {
    std::string key;
    std::shared_ptr<KreaCond> c;
  };
  struct IdeoCondEntry {
    std::string key;
    std::shared_ptr<IdeoCond> c;
  };
  struct AnimaCondEntry {
    std::string key;
    std::shared_ptr<AnimaCond> c;
  };
  struct WanCondEntry {
    std::string key;
    std::shared_ptr<WanCond> c;
  };
  struct ImageCondEntry {
    std::string key;
    std::shared_ptr<ImageDiT::Cond> c;
  };
  // one denoiser evaluation of a job (its cond / uncond / guidance items), run by the batcher
  struct EvalReq {
    int family = 0;              // 0 Qwen-Image, 1 MOSS-Image, 2 Krea 2, 3 Ideogram 4.6, 4 Anima, 6 the models of image_dit.h
    std::string key;             // jobs batch together when equal (activation / attention types)
    BlockActs act;
    bool attn8 = false;
    bool free = false;           // sched::FreeRounding: the batcher's thread is not the job's (in the key too)
    int rows = 0;                // activation rows of all items
    const std::vector<float>* x = nullptr;  // host input, uploaded to dx
    float* dx = nullptr;
    std::vector<QwenImageDiT::Item> qwen;
    std::vector<MossDiT::Item> moss;
    std::vector<KreaDiT::Item> krea;
    std::vector<IdeogramDiT::Item> ideo;
    std::vector<AnimaDiT::Item> anima;
    std::vector<ImageDiT::Item> image;      // (one after the other: rows = the longest's)
    std::vector<float*> dv;                 // per item: device output ...
    std::vector<std::vector<float>*> v;     // ... downloaded here
    bool done = false;
    std::string err;
    double wait_ms = 0;
  };
  void eval(EvalReq& r);  // queue for the batcher and wait
  void batcher_loop();
  void run_batch(std::vector<EvalReq*>& reqs);
  // admission of a generate job that needs this DiT weight state (path, storage, LoRA setup): waits while jobs in
  // flight use another one. Leaves the job counted in flight; finish_job() ends it.
  void begin_job(const std::string& weights_key);
  void finish_job(int rows);
  // GPU memory a job will hold plus the batch working memory of all jobs in flight; waits (releasing the GPU lock)
  // while jobs in flight hold what it needs. `rows` = activation rows of one of its evaluations.
  // `transient`: the job's largest one-at-a-time working memory besides its stacked passes (VAE decode)
  void wait_vram(std::unique_lock<std::timed_mutex>& g, size_t resident, int rows, size_t per_row, size_t transient);
  bool others_in_flight();
  // after an out-of-memory error: drop unused caches and wait (GPU lock released) for a job in flight to finish
  void wait_for_memory(std::unique_lock<std::timed_mutex>& g, int attempt, size_t need, const std::string& keep);
  size_t work_reserved();  // working memory of the stacked passes of the admitted jobs
  // working memory of one stacked pass of `rows` rows (up to max_batch_rows): one chunk's scratch (per_row each) and
  // the residual rows of the others
  size_t pass_work(int rows, size_t per_row) const;
  static constexpr size_t kPassRowBytes = 24 << 10;  // a row past the first chunk: fp32 residual (D <= 4096) + RoPE
  // exclusive access: waits until no generate job is in flight, holds the GPU lock
  struct Exclusive {
    explicit Exclusive(Engine& e);
    ~Exclusive();
    Engine& e;
    std::unique_lock<std::timed_mutex> g;
  };

  // text encoder / PE language model with its vision tower, at the given stage precisions
  // (`vision`: pictures come with the tokens, the vision tower runs too)
  // rope_theta: the theta of a checkpoint whose files do not say it (Anima's Qwen3-0.6B; 0 = the detected one)
  // layers: only the first so many of the decoder (0: all; 1: for the vision tower alone)
  void ensure_te(const std::string& path, const StagePrec& lm, const StagePrec& vis, bool lm_head, bool vision = false,
                 float rope_theta = 0.f, int layers = 0, const std::vector<LoraSpec>& loras = {}, const std::string& head = "");
  void generate_qwen(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void release_streamed_te() { vram_.release_once(); }
  // `act`: requested GEMM activation type (nullopt = what the checkpoint was made for); `conv`: storage of
  // 16-bit checkpoint weights; `reserve`: VRAM the job needs besides the weights (streams blocks beyond it);
  // `ahead`: the VAE decode's room, made from the text encoder now (VramGov::fit). The same for the ensure_* below.
  void ensure_dit(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                  const std::vector<QwenImageDiT::LoraSpec>& loras, bool dynamic, size_t reserve, size_t ahead = 0);
  // the ControlNets of a Qwen-Image job (pipeline/dit_controls.h), one a path, in the same precision; the others go
  std::vector<QwenControl*> ensure_qwen_nets(const std::vector<std::string>& paths, const WConv& conv, size_t reserve);
  void prune_prefixes(const std::vector<std::string>& keep);
  void ensure_vae(const std::string& path);
  // the working memory an image VAE's decode to W x H takes on this card: of the VAE that is loaded, or an estimate
  size_t decode_room(const struct DecodeMem& m, int W, int H) const;
  // VRAM across the models: the data path's governor (runtime/datapath/vram.h), the models and caches registered in
  // eviction order by register_vram()
  datapath::VramGov vram_;
  void register_vram();
  void make_room(size_t bytes, const std::string& keep) { vram_.make_room(bytes, keep); }
  // Runs f, a step that can start over. Out of GPU memory: room is made without unloading anything (VramGov::relieve;
  // `ws`: the block stack f runs on, or null) and it runs again, while that frees memory; the last time with whatever the
  // driver hands out. The fallback for memory another program takes: a job's plan (make_room, fit) should not need it.
  template <class F>
  void with_room(const char* what, datapath::WeightStream* ws, F&& f) {
    for (int attempt = 1, last = 0;; attempt++) try {
        std::optional<RoomScope> room;
        if (!last) room.emplace();
        f();
        return;
      } catch (std::exception& e) {
        if (!is_oom(e) || last) throw;
        last = !relieve(what, ws, attempt, e.what());
      }
  }
  bool relieve(const char* what, datapath::WeightStream* ws, int attempt, const char* err);
  size_t dit_reserve_ = 0;  // the working memory of the last DiT job + the VAE decode room made ahead (its ensure_*)
  // MOSS-Image
  void generate_moss(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_moss(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                   const std::vector<MossDiT::LoraSpec>& loras, size_t reserve, size_t ahead = 0, bool lites = false, bool dyn = false);
  void prune_moss(const std::vector<std::string>& keep_conds, const std::string& keep_rkv);
  void ensure_fvae(const std::string& path);
  // MOSS text encoder: the conditioning of `ids` (+ pictures for the vision tower), cached; (its cache key, it)
  std::pair<std::string, Cond> moss_text(const std::string& te_path, const StagePrec& te_p, const StagePrec& vis_p,
                                         const std::vector<int>& ids, const std::vector<RGBAImage>& te_imgs,
                                         const std::string& te_key, const std::function<void(json)>& ev, json& timings);
  // FLUX.2 VAE: a picture's latent [h/16 * w/16, 128] (cached), a latent's picture (waits out a full GPU)
  std::vector<float> flux2_encode(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev);
  std::vector<uint8_t> flux2_decode(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path,
                                    const std::vector<float>& x, int lh, int lw);
  std::vector<uint8_t> preview_rgb_flux2(const std::vector<float>& x0, int h, int w);
  // Qwen-Image: the conditioning of {"tokens", "drop"} with `imgs` in the vision tower (cached); (its cache key, it)
  std::pair<std::string, Cond> qwen_text(const std::string& te_path, const StagePrec& te_p, const StagePrec& vis_p, const json& c,
                                         const std::vector<RGBAImage>& imgs, const std::string& img_key,
                                         const std::function<void(json)>& ev, json& timings);
  // Qwen-Image 2.1 VAE: a picture's latent [h/16 * w/16, 64] (cached), a latent's picture (waits out a full GPU)
  // (grey: VAE::encode's)
  std::vector<float> qwen_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev, const uint8_t* grey = nullptr);
  std::vector<uint8_t> qwen_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const float* dx, int lh, int lw);
  // a picture's latent in a format, a latent's picture (RGBA8)
  std::vector<float> image_latent(const std::string& format, const std::string& vae_path, const RGBAImage& im,
                                  const std::function<void(json)>& ev);
  std::vector<uint8_t> latent_image(std::unique_lock<std::timed_mutex>& g, const std::string& format, const std::string& vae_path,
                                    const json& precision, const std::vector<float>& x, int lh, int lw);
  // Krea 2
  void generate_krea(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_krea(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                   const std::vector<KreaDiT::LoraSpec>& loras, bool dynamic, bool lites, size_t reserve, size_t ahead = 0);
  void drop_krea_caches() { krea_conds_.clear(); }
  std::vector<uint8_t> preview_rgb_wan21(const std::vector<float>& x0, int h, int w);
  // (c: {"tokens", "drop", "te_images"})
  std::pair<std::string, Cond> krea_text(const std::string& te_path, const StagePrec& te_p, const StagePrec& vis_p, const std::vector<int>& taps, const json& c,
                                         const std::function<void(json)>& ev, json& timings);
  // Krea 2 (Wan2.1 VAE): a picture's latent [h/16 * w/16, 64] in 2x2 patches (cached), a latent's picture
  std::vector<float> krea_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev);
  std::vector<uint8_t> krea_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw);
  // Anima (Qwen3-0.6B + T5 ids -> LLM adapter -> DiT; Krea 2's VAE and latent format)
  void generate_anima(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_anima(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                    const std::vector<AnimaDiT::LoraSpec>& loras, size_t reserve, size_t ahead = 0, bool lites = false, bool dyn = false);
  void drop_anima_caches() { anima_conds_.clear(), anima_refs_.clear(); }
  std::list<std::pair<std::string, std::shared_ptr<AnimaRef>>> anima_refs_;  // SnapRef's pictures as keys and values, the last first
  std::pair<std::string, Cond> anima_text(const std::string& te_path, const StagePrec& te_p, const json& c,
                                          const std::function<void(json)>& ev, json& timings);
  // The image models behind models/image_dit.h (engine_image.h): one slot for whichever of them is loaded
  friend struct ImageRun;
  void run_image(const json& job, ImageRun& R, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_image(const ImageRun& R, const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                    const std::vector<ImageDiT::LoraSpec>& loras, bool dynamic, int rows, size_t reserve, size_t ahead);
  // its ControlNets (pipeline/dit_controls.h), one a path; the others go
  std::vector<ImageDiT*> ensure_image_nets(const ImageRun& R, const std::vector<std::string>& paths, const WConv& conv, int rows, size_t reserve);
  void drop_image_caches() { idit_conds_.clear(); }
  // FLUX.1 VAE (values format "flux1"): a picture's 2x2-patch tokens (cached), a latent's picture
  std::vector<float> flux1_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev, const uint8_t* grey = nullptr);
  std::vector<uint8_t> flux1_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw);
  static std::vector<uint8_t> preview_rgb_flux1(const std::vector<float>& x, int h, int w, int& pw, int& ph);
  void generate_zimage(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  std::pair<std::string, Cond> zimage_text(const std::string& te_path, const StagePrec& te_p, const json& c,
                                           const std::function<void(json)>& ev, json& timings);
  // SCAIL-2, on Wan 2.1's network (runs alone)
  void ensure_umt5(const std::string& path, const StagePrec& p);
  void ensure_wan(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, int rows, size_t reserve, const std::vector<LoraSpec>& loras = {});
  void generate_scail(const json& job, const Emit& emit, const std::atomic<bool>& cancel);  // SCAIL-2 (engine_scail.cpp)
  // the CLIP rows [257][1280] of a picture of any size (cached; wan_eye_ stays loaded until the caller unloads it)
  std::vector<float> wan_clip(const std::string& path, const StagePrec& p, const uint8_t* rgb, int W, int H, const std::function<void(json)>& ev, json& timings);
  void ensure_wanvae(const std::string& path, bool encoder, bool decoder, size_t work);
  std::pair<std::string, Cond> wan_text(const std::string& te_path, const StagePrec& te_p, std::vector<int> ids,
                                        const std::function<void(json)>& ev, json& timings);
  // LTX-2.5 (runs alone)
  void generate_ltx(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_ltx(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, int rows, size_t reserve, const std::vector<LoraSpec>& loras = {}, bool sound_only = false);
  void ltx_room(const std::string& path, bool loaded, size_t work, const char* what, std::initializer_list<const char*> part = {});
  void ensure_gemma(const std::string& path, const StagePrec& p, size_t tail);
  std::pair<std::string, Cond> ltx_cond(const json& models, const StagePrec& te_p, std::vector<int> ids, const std::function<void(json)>& ev, json& timings);
  LtxRows ltx_text(const json& cond, const json& models, const StagePrec& te_p, int dv, int da, const std::function<void(json)>& ev, json& timings);
  json ltx_decode(const json& job, const std::vector<float>& x, int f, int h, int w, int na, float fps, uint64_t seed, const std::function<void(json)>& ev,
                  const std::atomic<bool>& cancel, json& timings, const LtxKeyframes& keys = {});
  // (ltx_run.h: a job in pieces) pictures and sounds as latents; what a window goes by onto its state; a stage of it (false: cancelled); latents at twice the size or
  // the frame rate
  void ltx_encoder(struct LtxRun& r);
  std::vector<LtxLatent> ltx_stretch(LtxRun& r, const std::vector<LtxLatent>& in);
  LtxLatent ltx_encode(struct LtxRun& r, struct LtxFrames& s, const std::function<int(int)>& frame, int n, int W, int H, bool lead);
  std::vector<float> ltx_encode_sound(LtxRun& r, const std::string& path, size_t samples, size_t from, size_t n);
  void ltx_conditions(LtxRun& r, LtxState& s, const LtxWindow& w, int W, int H, int stage);
  bool ltx_stage(LtxRun& r, LtxState& s, const struct LtxStage& g);
  LtxLatent ltx_upscale(LtxRun& r, const LtxLatent& z, bool in_time);
  bool ltx_render(LtxRun& r, const std::vector<float>& sigmas, const std::vector<float>& sigmas2, const std::string& sampler, LtxLatent& z, std::vector<float>& a,
                  std::vector<int>& at, LtxLatent& slots);  // (engine_ltx_render.cpp)
  // Ideogram 4.6
  void generate_ideogram(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_ideogram(const std::string& path, const WConv& conv, std::optional<WT> act,
                       const std::vector<IdeogramDiT::LoraSpec>& loras, bool dynamic, size_t reserve, size_t ahead = 0);
  void drop_ideo_caches() { ideo_conds_.clear(); }
  std::pair<std::string, Cond> ideo_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& taps,
                                         const std::vector<int>& ids, const std::function<void(json)>& ev, json& timings);
  // Ideogram (FLUX.2 VAE, alpha dropped): a picture's normalised latent tokens of p x p patches (cached), a latent's
  // picture
  std::vector<float> ideo_guide(const std::string& vae_path, const RGBAImage& im, bool invert, const std::function<void(json)>& ev);
  std::vector<float> ideo_latent(const std::string& vae_path, const RGBAImage& im, int p, const std::function<void(json)>& ev);
  std::vector<uint8_t> ideo_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw);
  // Kandinsky ImageSR 2.0 (tiled one-step super-resolution; runs alone)
  void generate_ksr(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // vision models (a job runs alone; one model at a time): `work`: the working memory next to the weights
  void ensure_vision(const std::string& path, const StagePrec& prec, size_t work);
  void unload_vision();
  // OmniVoice (runs alone): the network with its codec's decoder; a recording's codes, its encoder loaded when one is new
  void ensure_speech(const std::string& path, const std::string& codec, const StagePrec& prec, const std::vector<LoraSpec>& loras, size_t work);
  // ACE-Music V1 Flash (engine_music_flash.cpp)
  void register_flash();
  void unload_flash();
  bool flash_loaded() const;
  std::string flash_path() const;
  std::vector<int> voice_codes(const std::string& codec, const std::string& file, int frames, const std::function<void(json)>& ev);
  void unload_speech();
  void unload_song();
  void register_song();
  void unload_song_hear();
  void register_song_hear();
  void register_steppe();
  void unload_steppe();
  // z [T][h][w][24], a video's latent of MiniMax H3's, in place, by the upscaler of `job` (models/steppe_film.h; the keys of latent_upscale). false: cancelled. gpu_mu_ held
  bool enlarge_film(const json& job, std::vector<float>& z, int& T, int& h, int& w, const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings);
  LatentVal h3_latent_of(const json& given, const std::string& vae, const std::string& avae);  // a video and its sound as pixels and samples -> "h3av" (engine_h3_film.cpp)
  // x [T][h][w][..] of `format` in place, by the upscaler of `job` -> its format now ("": cancelled). gpu_mu_ held
  std::string enlarge(const json& job, const std::string& format, const std::string& vae, std::vector<float>& x, int& T, int& h, int& w, const std::function<void(json)>& ev,
                      const std::atomic<bool>& cancel, json& timings);
  void vision_segment(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  bool vision_loaded() const;
  size_t vision_bytes() const;
  // Qwen3-TTS (engine_speech_qwen.cpp): the same command; its codec, and for a voice the codec's encoder and the speaker's
  void speech_qwen(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  const QwenTtsVoice& tts_voice(const std::string& path, const std::string& codec, const std::string& rest, const std::string& file, bool codes, const std::function<void(json)>& ev);
  void unload_tts();
  // Fish Audio Drama 3 (engine_speech_fish.cpp): the same command
  void speech_fish(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  static bool is_fish(const std::string& path);
  bool fish_loaded() const;
  std::string fish_path() const;
  void unload_fish();
  void register_fish();
  // VoxCPM2 (engine_speech_vox.cpp): the same command
  void speech_vox(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void register_vox();
  void unload_vox();
  bool vox_loaded() const;
  std::string vox_path() const;
  // Kokoro-82M (engine_speech_kokoro.cpp): the same command, phonemes for words
  void speech_kokoro(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void register_kokoro();
  void register_plans();
  void run_plans(const json& first, const Emit& emit, const std::atomic<bool>& cancel);
  void unload_plans();
  void unload_kokoro();
  bool kokoro_loaded() const;
  std::string kokoro_path() const;
  // Chatterbox (engine_speech_chatter.cpp): the same command
  void speech_chatter(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void register_chatter();
  void unload_chatter();
  bool chatter_loaded() const;
  std::string chatter_path() const;
  // MiniMax H3
  void generate_h3(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void generate_h3_av(const json& job, const std::string& cond_key, const Cond& cond, const std::vector<int>& tags,
                      const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings, Timer& total);
  // H3 audio-video latents -> raw RGB8 frames in `out_video` (`frames` of 16 lw x 16 lh) and, with an audio VAE, raw
  // f32 stereo at 32 kHz in `out_audio`; returns {frames written, audio samples}
  std::pair<int, int64_t> h3_av_decode(const std::string& vae_path, const StagePrec& vae_p, const std::string& avae_path,
                                       const std::vector<float>& xv, const std::vector<float>& xa, int T, int lh, int lw, int F, int Ta,
                                       const std::string& out_video, const std::string& out_audio, const std::function<void(json)>& ev,
                                       json& timings);
  void ensure_te_streamed(const std::string& path, const StagePrec& lm);
  std::pair<std::string, Cond> h3_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& ids,
                                       const std::function<void(json)>& ev, json& timings, const json& seen, const json& embeds = json::array());
  // MiniMax H3: what a video is made after: the rows of a picture (one latent frame), a video or a sound (engine_h3_film.cpp h3_given)
  struct H3Given {
    std::vector<float> rows;
    int n = 0, T = 0, h = 0, w = 0;    // rows; latent frames (a sound: values a channel), their sides
    bool audio = false, track = false, still = false;  // track: of the video behind it
    int anchor = 0, frame = 0;         // of the video itself: 1 its first frame, 2 its last, 3 from `frame` on
  };
  struct H3Senses;
  std::vector<H3Given> h3_given(const json& job, H3Senses& s, int W, int H, int F);
  std::vector<H3Control*> ensure_h3_controls(const std::vector<std::string>& paths, const WConv& conv, size_t reserve);
  // H3 image: a latent [h/32 * w/32, 96] (2x2 patches of the 16x latent) -> RGBA8
  std::vector<uint8_t> h3_image(const std::string& vae_path, const StagePrec& vae_p, const std::vector<float>& x, int lh, int lw, json* timings);
  void ensure_h3(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, size_t reserve, const std::vector<LoraSpec>& loras = {}, int rows = 0);
  static bool h3_looks(const json& job, int step, int total);
  void h3_look(const json& job, json& e, int step, const std::vector<float>& x0, int T, int ph, int pw);
  H3Tiny h3_tiny_;
  void ltx_look(const json& job, json& e, const std::vector<float>& x0, const LtxState& s);
  int looks_ = 0;  // of a job
  std::vector<float> h3_picture_latent(const std::string& vae_path, const RGBAImage& im);  // a picture as MiniMax-H3-Image's latent, [h / 32 * w / 32, 96]
  // the pictures an H3-Image edit is given: their latents, sampled off the request's own numbers
  std::vector<H3Given> h3_pictures(const json& refs, const std::string& vae_path, Rng& rng, const std::function<void(json)>& ev, json& timings);
  void drop_moss_caches();
  Cond encode_cond(const json& c, const std::vector<RGBAImage>& imgs, const StagePrec& te, const StagePrec& vis,
                   const std::string& te_path);
  std::vector<uint8_t> preview_rgb(const std::vector<float>& x0, int h, int w);

  Qwen3VL te_;
  QwenImageDiT dit_;
  std::array<QwenControl, 3> qwen_nets_;  // its ControlNets
  VAE vae_;
  MossDiT moss_;
  Flux2VAE fvae_;
  KreaDiT krea_;
  std::string krea_key_;
  std::list<KreaCondEntry> krea_conds_;
  IdeogramDiT ideo_, ideo_net_;  // (the second: a control net beside the first)
  std::string ideo_key_;
  std::list<IdeoCondEntry> ideo_conds_;
  AnimaDiT anima_;
  std::string anima_key_;
  std::list<AnimaCondEntry> anima_conds_;
  std::unique_ptr<ImageDiT> idit_;  // image_dit.h: made for the family of the last such job
  std::array<std::unique_ptr<ImageDiT>, 3> idit_nets_;  // its ControlNets
  std::string idit_key_;
  std::list<ImageCondEntry> idit_conds_;
  WanDiT wan_;
  Umt5Encoder umt5_;
  WanVideoVAE wanvae_;
  ClipVision wan_eye_;
  std::map<std::string, std::vector<float>> h3_given_;   // what H3's encoders made of references
  std::map<std::string, std::vector<float>> wan_clips_;  // pictures' CLIP rows
  std::list<WanCondEntry> wan_conds_;
  LtxModels ltx_;
  SongModels song_;
  std::shared_ptr<struct FlashModels> flash_;
  KsrDiT ksr_;
  TinyVae tiny_;  // in place of FLUX.1's VAE (ImageSR)
  FMap ksr_decode(const std::vector<float>& x0, int h, int w);
  std::vector<float> ksr_encode(FMap x);
  std::vector<uint8_t> ksr_flash(const RGBAImage& src, int scale, float t, int ti, float overlap, bool free, const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings);
  H3DiT h3_;
  std::map<std::string, std::unique_ptr<H3Control>> h3_ctl_;  // the last job's control networks, by file
  H3ImageVAE h3vae_;
  H3VideoVAE h3vvae_;
  H3AudioVAE h3avae_;
  std::string h3_key_;
  std::shared_ptr<struct VisionModels> vision_;  // vision_io.h
  std::string vision_key_;   // path + precision
  std::shared_ptr<class Steppe> steppe_;         // engine_steppe.cpp
  std::shared_ptr<class SteppeFilm> steppe_film_;
  OmniVoice speech_;
  HiggsAudioEncoder voice_;
  QwenTts tts_;
  QwenTtsDecoder tts_codec_;
  QwenTtsEncoder tts_enc_;
  QwenTtsSpeaker tts_spk_;
  std::string tts_key_, tts_enc_key_, tts_spk_key_;                  // path + codec + precision; the encoders' paths
  std::shared_ptr<struct VoxModels> vox_;
  std::shared_ptr<struct FishModel> fish_;
  std::shared_ptr<struct KokoroModels> kokoro_;
  std::shared_ptr<struct Plans> plans_;
  std::shared_ptr<struct ChatterModels> chatter_;
  std::list<std::pair<std::string, QwenTtsVoice>> tts_voices_;      // the last recordings
  std::string speech_key_, voice_key_;                              // path + codec + precision, the encoder's path
  ZipEnhancer cleaner_;                                             // (what takes the noise out of a recording: engine_denoise.cpp)
  std::string cleaner_key_;
  std::list<std::pair<std::string, std::vector<int>>> voices_;      // codes of the last recordings
  std::map<std::string, DBuf> h3_txt_;  // refined text rows per conditioning (for the loaded H3 DiT)
  std::string dit_key_;  // path + precision + loras
  std::string moss_key_;
  std::list<MossCondEntry> moss_conds_;  // prepared conditionings (shared with the jobs using them)
  std::list<RefKVEntry> moss_rkv_;       // isolated reference K/V
  std::list<std::pair<std::string, std::shared_ptr<MossRead>>> moss_reads_;  // SnapRef's
  // caches
  std::map<std::string, Cond> cond_cache_;
  std::map<std::string, std::vector<float>> lat_cache_;
  std::list<PrefixEntry> prefix_cache_;  // entries no job uses are dropped when another job prepares

  // ---- options ----
  bool lora_dynamic_ = false;
  int max_batch_rows_ = 24576;
  int max_batch_rows_once_ = 0;  // a smaller cap for the next pass (after one ran out of memory)
  double batch_wait_ms_ = 30;
  // ---- concurrency ----
  std::timed_mutex gpu_mu_;              // all GPU work and model / cache state
  std::mutex st_mu_;                     // job counters, batch queue
  std::condition_variable st_cv_;        // job finished / admitted
  std::condition_variable batch_cv_;     // evaluation queued, sampler joined / left
  std::condition_variable done_cv_;      // evaluations done
  int inflight_ = 0;                     // generate jobs admitted and not finished
  int inflight_rows_ = 0;                // evaluation rows of the admitted jobs (batch working memory)
  int admitted_ = 0;                     // jobs past wait_vram (holding their conditionings / caches)
  size_t work_per_row_ = 160000;         // stacked-pass scratch per activation row (of the admitted jobs' model)
  size_t max_transient_ = 0;             // largest VAE decode working memory of the admitted jobs
  int sampling_ = 0;                     // jobs inside their sampler loop
  int exclusive_wait_ = 0;               // exclusive jobs waiting: no new admissions
  std::string weights_key_;              // DiT weight state of the jobs in flight
  std::deque<EvalReq*> pending_;
  bool quit_ = false;
  std::thread batcher_;
  // stats
  int64_t batches_ = 0, batched_evals_ = 0, batched_items_ = 0;
  friend struct SamplingScope;
};

RGBAImage load_rgba(const std::string& path, int w, int h);
void save_rgba(const std::string& path, const std::vector<uint8_t>& px);

}  // namespace korat
