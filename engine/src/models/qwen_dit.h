// Qwen-Image 2.1 single-stream DiT (32 blocks, 4096 dim) in any weight / activation precision:
// weights bf16 | fp16 | int8 | fp8 | int4 (as stored, or converted from a 16-bit checkpoint at load),
// GEMM activations bf16 | fp16 | int8 | fp8 | int4 (per layer, see act_for).
// Blocks that do not fit in VRAM are kept in pinned host memory and streamed in ahead of use.
//
// Follows the official diffusers QwenImage21Transformer2DModel:
//  * one shared modulation [scale1, gate1, scale2, gate2] (no shift), gates through tanh;
//  * causal_condition: text and reference-image tokens modulate from t = 0, so their K/V are
//    step-independent and computed once (prefix pass, block-causal attention);
//  * every denoising step runs only the target tokens, attending to [prefix K/V ; target K/V];
//  * 3-axis RoPE (16, 56, 56): text advances one position on all axes, an image block freezes the
//    frame axis and lays its tokens on a zero-centred integer grid, then advances by max(h, w).
#pragma once
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"
#include "models/step_cache.h"
#include "models/words.h"

namespace korat {

struct QwenBlock {
  Linear qkv, out, gate_up, down;
  DBuf qn, kn;   // q / k RMSNorm weights [128] fp32
  Linear after;  // a ControlNet's: its skip into the model's rows
};
// Blocks of this transformer in a file: the model's own, or those of a ControlNet made from copies of them
struct QwenBlocks {
  std::vector<QwenBlock> b;
  datapath::UnitStack stack;  // placed and moved by the data path
  explicit QwenBlocks(const char* title) : title_(title), stack(title) {}
  // blocks `prefix`<i>. for i < n next to `reserve` bytes of VRAM kept free; `after`: each with its after_proj
  void load(const std::shared_ptr<SafeTensors>& st, const std::string& prefix, int n, const WConv& conv, size_t reserve, const std::shared_ptr<GgTune>& tune, bool after);
  void clear() { stack.clear(); b.clear(); }
  size_t bytes() const;

 private:
  const char* title_;
};
class QwenControl;

struct DitRef {          // a reference image as latent tokens
  const float* lat;      // [h*w, 64] fp32, device
  int h, w;
};

struct DitPrefix {       // K/V cache of the text + reference prefix for one conditioning
  std::vector<DBuf> k, v;  // per layer: k [P, 4096] bf16 (or int8, see k8); v transposed per head [32][128][vpad] bf16
  std::vector<DBuf> sk;    // int8 K: per layer scales [P, 32]
  std::vector<KVTiles> t;  // `tiled`: instead of k / v / sk, per layer the K / V^T as tiles of the attention ring
  bool k8 = false, tiled = false;
  int P = 0, vpad = 0;     // vpad = P rounded up to 64 (zero padded)
  int pos_after = 0;       // RoPE frame position where the target block starts
  DBuf bias;               // words with weights (models/words.h): what the target's rows add to their scores of a key [P + target], from bias_lo to P (null: nothing)
  int bias_lo = 0;
  size_t bytes() const {
    size_t n = 0;
    for (auto& b : k) n += b.size();
    for (auto& b : v) n += b.size();
    for (auto& b : sk) n += b.size();
    for (auto& b : t) n += b.t.size();
    return n;
  }
};

class QwenImageDiT {
 public:
  static constexpr int kD = 4096, kL = 32, HD = 128, CIN = 64;  // the published width and depth
  int D = kD, H = kD / HD, FF = 3 * kD, L = kL;                  // as the file loaded has them

  // `conv`: storage of 16-bit checkpoint weights of the transformer blocks; `reserve`: VRAM to keep free
  // for activations and prefix caches (blocks beyond it are streamed).
  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }   // resident GPU bytes
  int streamed_blocks() const { return net_.stack.n_streamed(); }
  datapath::WeightStream& weights() { return net_.stack.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return net_.b.empty() ? WT::BF16 : net_.b[0].gate_up.wt; }
  // activation type the checkpoint was made for (int8 for int8 weights, int4 for convrot_w4a4, ...)
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  // attention Q.K^T in int8 (per token and head scales, SageAttention-style); P.V stays bf16
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;  // e.g. "W int8+rot256 / A int8, 0/32 blocks streamed"
  const BlockActs& act() const { return act_; }

  // LoRA management: strength-weighted list (zero strengths are ignored), any linear of the model, changes of its norms too. On bf16 / fp16 weights the LoRAs
  // are merged into the weights (resident blocks on the GPU, streamed blocks in their pinned host copy), in
  // fp32 with one rounding; on quantised weights they run as a runtime low-rank branch. KORAT_LORA_MERGE=0
  // forces the runtime branch. Merged weights cannot be un-merged exactly, so changing the LoRAs afterwards
  // reloads the checkpoint (set_loras does it itself; callers managing VRAM check lora_needs_reload first).
  using LoraSpec = korat::LoraSpec;
  // `dynamic`: no merging, every LoRA a runtime branch whose strength each request chooses (strengths vectors of
  // build_prefix / Item, indexed like `loras`; null = the strengths given here). Changing the set reloads nothing.
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false);
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before a load: those that go into the weights as they are read
  const std::vector<LoraSpec>& loras() const { return lora_.specs(); }
  bool lora_dynamic() const { return lora_.dynamic(); }
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);

  // A ControlNet at work in a pass (models/qwen_control.h): its rows of the target (QwenControl::embed) and, in a step, its own keys of the prefix
  struct ControlUse {
    QwenControl* net = nullptr;
    const DBuf* rows = nullptr;
    float strength = 1.f;
    const DitPrefix* pre = nullptr;
  };
  // Build the prefix cache from text embeddings ([Lt, 4096] fp32, device), the token positions at
  // which each reference image is spliced in (`slots`, ascending, <= Lt), and the reference latents.
  void build_prefix(const float* txt, int Lt, const std::vector<int>& slots, const std::vector<DitRef>& refs,
                    int target_h, int target_w, DitPrefix& out, const std::vector<float>* strengths = nullptr,
                    const std::vector<ControlUse>& controls = {}, const std::vector<DitPrefix*>& cout = {},  // cout: the ControlNets' keys, one each
                    const std::vector<float>& weights = {});  // a word each; the ControlNets read the prompt without them
  // One velocity evaluation: target latent tokens x [h*w, 64] fp32 (device) at sigma; v_out [h*w, 64] fp32.
  struct Item {
    const float* x = nullptr;
    int h = 0, w = 0;
    float sigma = 0.f;
    const DitPrefix* pre = nullptr;
    const std::vector<float>* strengths = nullptr;
    float* v_out = nullptr;
    StepCache* cache = nullptr;  // the job's step cache (null: every block runs)
    int cache_pass = 0;          // its pass slot (cond / uncond)
    std::vector<ControlUse> controls;  // (such an item runs in a pass of its own)
  };
  // several evaluations in one pass (rows stacked for the GEMMs, attention per item); same results as one by one
  void forward_batch(const std::vector<Item>& items);
  void forward(const float* x, int h, int w, float sigma, const DitPrefix& pre, float* v_out);

 private:
  struct Mod {  // per-timestep modulation vectors, fp32 device [4096] each
    DBuf s1, g1, s2, g2, sout;
  };
  struct Seg {  // rows sharing a modulation
    int r0, n;
    const Mod* m;
  };
  struct AttItem {  // rows [r0, r0 + n) query the item's prefix + themselves; nq = rows incl. alignment padding
    int r0 = 0, n = 0, nq = 0;
    const DitPrefix* pre = nullptr;
  };
  // one chunk of a stacked pass laid out alone: rows x [M, D] fp32, `segs` / `items` / RoPE rows `cs` relative to x;
  // set_run: the chunk's LoRA strengths (`run`, null = none) are made current while it runs (else the caller's stay)
  struct Part {
    float* x = nullptr;
    int M = 0;
    const std::vector<Seg>* segs = nullptr;
    const float* cs = nullptr;
    const std::vector<AttItem>* items = nullptr;
    const LoraRun* run = nullptr;
    bool set_run = false;
  };
  void modulation(float sigma, Mod& m, const std::vector<float>& strengths);
  bool lora_place(const std::string& module, LoraPlace& t);
  DBuf* norm_of(const std::string& module);
  void set_vec(DBuf& at, const std::vector<float>& v);  // (what was there comes back with the next set of LoRAs)
  bool read_heads(const SafeTensors& st, float strength);
  // blocks [l0, l1) of `net`, each on every part before the next. keys: of a prefix being filled the last block's rows are wanted by nobody
  void load_small(const SafeTensors& st, const std::string& prefix);
  void run_blocks(QwenBlocks& net, const std::vector<Part>& parts, DitPrefix* fill, const int* kv_hi, int l0, int l1, bool keys);
  // blocks [l0, l1) of the model on one part with ControlNets: each net's rows c start as the model's plus its own, go through its block n, whose
  // skip joins the model's rows behind their block n * layers / blocks. c: kept from call to call of a step
  struct Stream {
    const ControlUse* use;
    DitPrefix* fill = nullptr;
    DBuf c, gate;
    int next = 0;  // its block that runs next
  };
  void run_controlled(const Part& part, std::vector<Stream>& nets, DitPrefix* fill, const int* kv_hi, int l0, int l1);
  void forward_controlled(const Item& it);
  void finish(const float* x, int T, const Mod& m, float sigma, const std::vector<float>& strengths, float* v_out);
  // RoPE rows of an h x w target block starting at frame position pos (cached: they repeat every step)
  const std::vector<float>& rope_rows(int pos, int h, int w);
  std::map<std::tuple<int, int, int>, std::vector<float>> rope_;

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0;
  Linear img_in, txt_in1, txt_in2, t1, t2, mod_lin, norm_out_lin, proj_out;
  DBuf txt_norm;  // zero-centred RMSNorm weight (stored scale-1) as fp32
  QwenBlocks net_{"Qwen-Image DiT"};
  std::vector<std::pair<DBuf*, std::vector<float>>> plain_;  // vectors LoRAs changed, as the file has them
  // output layers of a parallel-decoding LoRA (alibaba-pai Fun-Acc), one a step of its schedule [n][64][4096]: proj_out for the steps from sigma_[i] on
  std::vector<Linear> heads_;
  std::vector<float> head_sigma_;
  LoraState lora_;
  size_t reserve_ = 0;        // `reserve` of the last load (for reloads)
  WConv conv_;
  BlockActs act_ = WT::I8;
  bool attn8_ = false;
};

// 3-axis RoPE table (cos, sin) for given per-token positions [n][3] -> [n][64] float2
std::vector<float> dit_rope_table(const std::vector<float>& pos3);

}  // namespace korat
