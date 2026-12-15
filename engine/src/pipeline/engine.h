// Engine: owns the models, schedules VRAM between them, caches conditioning, and runs jobs.
#pragma once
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
#include "models/h3_dit.h"
#include "models/h3_audio_vae.h"
#include "models/h3_vae.h"
#include "models/ideogram_dit.h"
#include "models/krea_dit.h"
#include "models/ksr_dit.h"
#include "models/moss_dit.h"
#include "models/qwen3vl.h"
#include "models/qwen_dit.h"
#include "models/t5gemma.h"
#include "models/vae.h"
#include "models/vidu_audio.h"
#include "models/vidu_mini.h"
#include "models/vidu_pro.h"
#include "models/vidu_refiner.h"
#include "models/wan_video_vae.h"
#include "runtime/datapath/vram.h"
#include "pipeline/sampling.h"

namespace korat {

using json = nlohmann::json;
using Emit = std::function<void(const json&)>;

struct RGBAImage {
  std::vector<uint8_t> px;
  int w = 0, h = 0;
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
  // {"lora_mode": "merge" | "dynamic", "max_batch_rows": n, "batch_wait_ms": ms, "group_rows": n}
  //  merge (single-request deployments): LoRAs merged into 16-bit weights where possible, changing them reloads;
  //  dynamic (concurrent deployments): every LoRA of the job's list stays a runtime branch, its strength is per job
  //  (0 = off), so jobs with different LoRA choices share the weights and batch together.
  //  group_rows: how many rows the jobs of one "samples" command that run at once fill (see samples)
  void configure(const json& opts);
  json options() const;
  // job entry points (thread-safe); `emit` sends protocol events; `cancel` is polled between steps/tokens
  void generate(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // {"cmd":"samples", "id", "jobs": [sample command, ...]}: the latents of one Sampler node as one command (one slot,
  // one cancel). Its jobs run concurrently, so their steps are stacked passes like requests in flight, as many at once
  // as fill a pass of group_rows rows (one that alone fills it gains nothing from stacking, while the stacked pass's
  // scratch takes VRAM the weights could keep), the next starting as one ends. Progress events are those of the
  // first job still running; one "done" when all are ({"jobs": [each job's done]}); the first error cancels the rest.
  // Each latent is the one its job gives alone (batch invariance).
  void samples(const json& job, const Emit& emit, std::atomic<bool>& cancel);
  void prompt_enhance(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  json status();
  void unload(const std::string& what);
  // Graph execution, one node at a time (main.cpp): the values nodes hand on (text conditionings, latents) stay here
  // by an id the caller picks, until "free". "sample" is "generate" reading its conditionings / init latent /
  // references from values and keeping its latent as a value instead of decoding it ("output_value").
  //   {"cmd":"text", "id", "family", "te", "precision", "tokens": [...], "te_images": [{path,w,h}], "value": id}
  //   {"cmd":"vae_encode", "id", "format", "vae", "image": {path,w,h}, "value": id}
  //   {"cmd":"vae_decode", "id", "format", "vae", "precision", "latent": id, "output": path}
  // Latent formats (each the layout its sampler works in): "flux2" (MOSS-Image), "ideogram" (Ideogram 4.6, FLUX.2
  // VAE), "qwen" (Qwen-Image 2.1 VAE), "krea" (Krea 2, Qwen-Image / Wan2.1 VAE), "h3" (MiniMax H3, decode only).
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
  // one denoiser evaluation of a job (its cond / uncond / guidance items), run by the batcher
  struct EvalReq {
    int family = 0;              // 0 Qwen-Image, 1 MOSS-Image, 2 Krea 2, 3 Ideogram 4.6
    std::string key;             // jobs batch together when equal (activation / attention types)
    WT act = WT::BF16;
    bool attn8 = false;
    int rows = 0;                // activation rows of all items
    const std::vector<float>* x = nullptr;  // host input, uploaded to dx
    float* dx = nullptr;
    std::vector<QwenImageDiT::Item> qwen;
    std::vector<MossDiT::Item> moss;
    std::vector<KreaDiT::Item> krea;
    std::vector<IdeogramDiT::Item> ideo;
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
  // exclusive access: waits until no generate job is in flight, holds the GPU lock
  struct Exclusive {
    explicit Exclusive(Engine& e);
    ~Exclusive();
    Engine& e;
    std::unique_lock<std::timed_mutex> g;
  };

  // text encoder / PE language model with its vision tower, at the given stage precisions
  // (`vision`: pictures come with the tokens, the vision tower runs too)
  void ensure_te(const std::string& path, const StagePrec& lm, const StagePrec& vis, bool lm_head, bool vision = false);
  void generate_qwen(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void release_streamed_te() { vram_.release_once(); }
  // `act`: requested GEMM activation type (nullopt = what the checkpoint was made for); `conv`: storage of
  // 16-bit checkpoint weights; `reserve`: VRAM the job needs besides the weights (streams blocks beyond it).
  void ensure_dit(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                  const std::vector<QwenImageDiT::LoraSpec>& loras, size_t reserve);
  void prune_prefixes(const std::vector<std::string>& keep);
  void ensure_vae(const std::string& path);
  // VRAM across the models: the data path's governor (runtime/datapath/vram.h), the models and caches registered in
  // eviction order by register_vram()
  datapath::VramGov vram_;
  void register_vram();
  void make_room(size_t bytes, const std::string& keep) { vram_.make_room(bytes, keep); }
  size_t dit_reserve_ = 0;  // the working memory of the last DiT job (its ensure_*)
  // MOSS-Image
  void generate_moss(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_moss(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                   const std::vector<MossDiT::LoraSpec>& loras, size_t reserve);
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
  std::vector<float> qwen_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev);
  std::vector<uint8_t> qwen_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const float* dx, int lh, int lw);
  // a picture's latent in a format, a latent's picture (RGBA8)
  std::vector<float> image_latent(const std::string& format, const std::string& vae_path, const RGBAImage& im,
                                  const std::function<void(json)>& ev);
  std::vector<uint8_t> latent_image(std::unique_lock<std::timed_mutex>& g, const std::string& format, const std::string& vae_path,
                                    const json& precision, const std::vector<float>& x, int lh, int lw);
  // Krea 2
  void generate_krea(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_krea(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                   const std::vector<KreaDiT::LoraSpec>& loras, size_t reserve);
  void drop_krea_caches() { krea_conds_.clear(); }
  std::vector<uint8_t> preview_rgb_wan21(const std::vector<float>& x0, int h, int w);
  std::pair<std::string, Cond> krea_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& taps, const json& c,
                                         const std::function<void(json)>& ev, json& timings);
  // Krea 2 (Wan2.1 VAE): a picture's latent [h/16 * w/16, 64] in 2x2 patches (cached), a latent's picture
  std::vector<float> krea_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev);
  std::vector<uint8_t> krea_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw);
  // Ideogram 4.6
  void generate_ideogram(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void ensure_ideogram(const std::string& path, const WConv& conv, std::optional<WT> act,
                       const std::vector<IdeogramDiT::LoraSpec>& loras, size_t reserve);
  void drop_ideo_caches() { ideo_conds_.clear(); }
  std::pair<std::string, Cond> ideo_text(const std::string& te_path, const StagePrec& te_p, const std::vector<int>& taps,
                                         const std::vector<int>& ids, const std::function<void(json)>& ev, json& timings);
  // Ideogram (FLUX.2 VAE, alpha dropped): a picture's normalised latent tokens of p x p patches (cached), a latent's
  // picture
  std::vector<float> ideo_latent(const std::string& vae_path, const RGBAImage& im, int p, const std::function<void(json)>& ev);
  std::vector<uint8_t> ideo_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const std::vector<float>& x, int lh, int lw);
  // Kandinsky ImageSR 2.0 (tiled one-step super-resolution; runs alone)
  void generate_ksr(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  // Vidu S3 (Avatar / Editing, Mini / Pro; runs alone, stage after stage)
  void generate_vidu(const json& job, const Emit& emit, const std::atomic<bool>& cancel);
  void unload_vidu(const std::string& keep);  // unloads the Vidu models whose names are not in `keep`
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
                                       const std::function<void(json)>& ev, json& timings);
  // H3 image: a latent [h/32 * w/32, 96] (2x2 patches of the 16x latent) -> RGBA8
  std::vector<uint8_t> h3_image(const std::string& vae_path, const StagePrec& vae_p, const std::vector<float>& x, int lh, int lw, json* timings);
  void ensure_h3(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, size_t reserve);
  void drop_moss_caches();
  Cond encode_cond(const json& c, const std::vector<RGBAImage>& imgs, const StagePrec& te, const StagePrec& vis,
                   const std::string& te_path);
  std::vector<uint8_t> preview_rgb(const std::vector<float>& x0, int h, int w);

  Qwen3VL te_;
  QwenImageDiT dit_;
  VAE vae_;
  MossDiT moss_;
  Flux2VAE fvae_;
  KreaDiT krea_;
  std::string krea_key_;
  std::list<KreaCondEntry> krea_conds_;
  IdeogramDiT ideo_;
  std::string ideo_key_;
  std::list<IdeoCondEntry> ideo_conds_;
  KsrDiT ksr_;
  H3DiT h3_;
  H3ImageVAE h3vae_;
  H3VideoVAE h3vvae_;
  H3AudioVAE h3avae_;
  std::string h3_key_;
  ViduMini vmini_;
  ViduPro vpro_;
  ViduRefiner vref_;
  WanVideoVAE wvae_;
  T5GemmaEncoder t5_;
  DacEncoder vdac_;
  Wav2Vec2 vw2v_;
  std::map<std::string, DBuf> h3_txt_;  // refined text rows per conditioning (for the loaded H3 DiT)
  std::string dit_key_;  // path + precision + loras
  std::string moss_key_;
  std::list<MossCondEntry> moss_conds_;  // prepared conditionings (shared with the jobs using them)
  std::list<RefKVEntry> moss_rkv_;       // isolated reference K/V
  // caches
  std::map<std::string, Cond> cond_cache_;
  std::map<std::string, std::vector<float>> lat_cache_;
  std::list<PrefixEntry> prefix_cache_;  // entries no job uses are dropped when another job prepares

  // ---- options ----
  bool lora_dynamic_ = false;
  int max_batch_rows_ = 24576;
  int max_batch_rows_once_ = 0;  // a smaller cap for the next pass (after one ran out of memory)
  double batch_wait_ms_ = 30;
  // ~ the rows where one stacked pass stops gaining (gfx1201, 12-14: 4 x 1024 rows +26% when weights stream, 4 x 4096
  // rows -3..+1%)
  std::atomic<int> group_rows_{4096};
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
