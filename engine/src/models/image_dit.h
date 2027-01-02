// What the engine needs of an image DiT whatever its graph: Z-Image derives
// from it, so that one slot of the engine, one branch of the batcher and one VRAM entry serve them all. The base also holds what
// their graphs share: the attention of rows among themselves behind a fused QKV projection, LoRAs, small linears, dumps.
#pragma once
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"
#include "models/step_cache.h"
#include "models/words.h"

namespace korat {

class ImageDiT {
 public:
  static constexpr int HD = 128;  // the attention's head dim (narrower heads are padded to it)

  // One conditioning prepared for a target grid: everything that does not change from step to step
  struct Cond {
    virtual ~Cond() = default;
    virtual size_t bytes() const = 0;
    int rows = 0;  // rows of a pass
    int T = 0;     // of them the target's tokens
  };
  // a ControlNet made of the DiT's own blocks at work in an evaluation: its rows (control_rows), what its skips are multiplied by
  struct ControlUse {
    ImageDiT* net = nullptr;
    const DBuf* rows = nullptr;
    float strength = 1.f;
  };
  struct Item {  // one velocity evaluation
    const float* x = nullptr;  // the target's tokens [T, channels()] fp32 device
    int h = 0, w = 0;          // its grid
    float sigma = 0.f;         // 1 = noise; the result is noise - x0 whatever the model itself predicts
    const Cond* c = nullptr;
    const std::vector<float>* strengths = nullptr;  // a dynamic LoRA setup's (set_loras)
    float* v_out = nullptr;                         // [T, channels()] fp32 device
    StepCache* cache = nullptr;
    int cache_pass = 0;
    std::vector<ControlUse> controls;
  };
  using LoraSpec = korat::LoraSpec;

  virtual ~ImageDiT() = default;
  virtual const char* family() const = 0;  // the "model" of its jobs
  virtual const char* title() const = 0;
  // `conv`: storage of 16-bit checkpoint weights of the blocks; `reserve`: VRAM to keep free (blocks beyond it are streamed);
  // rows: of the pass ahead (plan_blocks)
  virtual void load(const std::string& path, const WConv& conv, size_t reserve, int rows) = 0;
  virtual void unload();
  virtual void forward(const Item& it) = 0;
  // what a ControlNet makes of what it is given of a target (pipeline/dit_controls.h control_cells, a token's cells side by side), the same in every step
  virtual DBuf control_rows(ImageDiT&, const float*, const Cond&) { FAIL("%s takes no ControlNet", title()); }
  // the sigmas the evaluations to come will ask for (a model whose modulation weights are too large to stay on the card makes all of
  // them at once; others: nothing)
  virtual void times(const std::vector<float>&, const std::vector<float>*) {}
  virtual int channels() const = 0;  // values of a target token
  virtual int dim() const = 0;
  virtual int layers() const = 0;
  // the block stacks, those run least often first (they lend their VRAM first)
  virtual std::vector<datapath::UnitStack*> stacks() = 0;
  virtual WT weight_type() const = 0;
  virtual WT native_act() const { return act_for(weight_type(), weight_type()); }

  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  int streamed_blocks() const;
  std::string mode_desc() const;

  // LoRAs (lora_A / B, lora_down / up, .alpha; peft, diffusers, kohya and ComfyUI prefixes), merged into 16-bit weights or kept
  // as runtime branches; dynamic: always branches, a strength per request
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before a load: those that go into the weights as they are read
  const std::vector<LoraSpec>& loras() const { return lora_.specs(); }

 protected:
  using LoraTarget = LoraPlace;  // where a LoRA module's rows go
  // a module by the name the model's checkpoint gives it (split q / k / v: to_q ...); false: not one a LoRA can sit on
  virtual bool lora_target(const std::string&, LoraTarget&) { return false; }
  virtual std::vector<Linear*> lora_linears() { return {}; }
  // a module name with the trainers' prefixes stripped -> the names lora_target knows (kohya's underscores)
  virtual std::string lora_module(std::string k) const;
  // a module's place in the checkpoint, for LoRAs of the kinds that go into the weights as these are read (LoraState::load in the model's own load); {}: none
  virtual std::vector<LoraRows> lora_at(const SafeTensors&, const std::string&) const { return {}; }
  LoraNames lora_names() const;
  virtual void load_small(const SafeTensors&) {}  // its norms and what else is small and no linear, once more (LoraState::small_change)
  virtual void mods_changed() {}  // LoRAs on the modulation: drop what was computed from it
  std::vector<float> strengths_of(const std::vector<float>* s) const { return lora_.strengths_of(s); }
  static std::unique_ptr<LoraRun> uniform_run(const std::vector<float>& strengths, int rows);

  // ---- one block's attention ----
  struct Work {  // scratch of one pass
    QAct qa, qb;
    DBuf q, sq, o, h, y;     // queries (int8: their scales), attention output, MLP hidden, a linear's output rows
    DBuf kt, sk, vt;         // K / V^T as plain matrices, where the QKV epilogue does not write the ring's tiles
    DBuf ls;                 // LoRA scratch
    const WordRows* words = nullptr;  // words with weights, for passes over all rows
    static void fit(DBuf& b, size_t n) { if (b.size() < n) b = DBuf(n); }
  };
  struct QkvRows {  // the rows one QKV linear projects
    const Linear* lin;
    const QAct* qa;
    const DBuf *qn, *kn;
    int r0, n;
    const GemmExtra* ex = nullptr;
  };
  struct Heads {
    int q = 0, kv = 0;       // heads
    float eps = 1e-6f;       // of the q / k norms
    int width = HD;          // the model's own head dim (its last HD - width columns are zeros here)
    bool two_angles = false; // the pairs (i, i + 64) turn by an angle for each member (arch/ernie.h); cs in that table's order
    int H() const { return q; }
    int HK() const { return kv ? kv : q; }
  };
  // Attention of rows [0, M) among themselves, their [q | k | v] by one linear or two; the result goes to the first q * HD
  // columns of o's rows of ldo values, in layout fo. cs: RoPE rows (cos, sin) [M][HD], pairs interleaved
  // Gap: the rows [at, to) are keys to nobody: they fill the first rows up to whole tiles (`to` a multiple of 64), so that a second weight set behind them
  // starts on one and both streams' keys come out of the projection as the ring's tiles, two segments of one buffer. {0, 0}: none
  struct Gap { int at = 0, to = 0; };
  void attend(Work& w, int M, const Heads& H, const std::vector<QkvRows>& qs, const float* cs, const DBuf& o, int64_t ldo, kern::Layout fo, Gap gap);
  void attend(Work& w, int M, const Heads& H, const std::vector<QkvRows>& qs, const float* cs, const DBuf& o, int64_t ldo, kern::Layout fo) {
    attend(w, M, H, qs, cs, o, ldo, fo, Gap());
  }
  void attend_split(Work& w, int M, const Heads& H, const std::vector<QkvRows>& qs, const float* cs, kern::AttnArgs at, Gap gap);
  static void embed(const Linear& lin, const float* x, int n, float* out);  // tokens -> width, fp32 rows
  static void negate(Linear& lin);  // a 16- or 8-bit linear's weights and bias
  // a small bf16 linear's weights as the assembly GEMMs read them, where the loader left them in rows (rows under 256 bytes: a patch of 64
  // values; matrices put together on the host)
  static void as_frags(Linear& lin);
  static void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o);  // bf16 rows, a LoRA as a tail
  static void copy_rows(void* dst, const void* src, size_t bytes);
  void dump(const std::string& name, const void* x, size_t n) const;  // fp32 values to $KORAT_DUMP_DIR/<family>_<name>.f32
  static bool dumps();
  void finish_load(const std::string& path, const WConv& conv) { path_ = path; conv_ = conv; loaded_ = true; }

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0, reserve_ = 0;
  WConv conv_;
  BlockActs act_ = WT::BF16;
  bool attn8_ = false;
  LoraState lora_;
};

// cos | sin of t (already scaled) at frequencies exp(-ln(max_period) i / half), [dim]
std::vector<float> time_sinusoid(double t, int dim, bool cos_first = true, double max_period = 10000.0);
// RoPE rows of HD / 2 (cos, sin) pairs over several axes: dims[a] values of a head turn with pos[a], frequencies theta^(-2i / dims[a])
struct RopeAxes {
  std::vector<int> dims;
  double theta;
  std::vector<double> om;  // by pair
  std::vector<int> axis;
  RopeAxes(std::vector<int> d, double th);
  // pairs beyond the axes' (a padded head) do not turn
  void row(const double* pos, float* cs) const;
};
// the prefix of a checkpoint's keys under which `key` exists ("?": none)
std::string key_prefix(const SafeTensors& st, const std::string& key);

}  // namespace korat
