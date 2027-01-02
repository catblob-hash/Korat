// Krea 2 single-stream DiT (28 blocks, 6144 dim, 48 query / 12 key-value heads of 128, SwiGLU 16384) in any
// weight / activation precision, with the same formats, block streaming and LoRA handling as the MOSS-Image DiT.
//

//  * text: 12 hidden states of Qwen3-VL-4B per token (layers 2, 5, ..., 35) go through a text-fusion transformer:
//    2 blocks attending across each token's 12 layer states, a 12 -> 1 projection, 2 refiner blocks over the
//    tokens; then RMSNorm -> Linear -> GELU(tanh) -> Linear to the model width. All of it depends only on the
//    prompt, so it runs once per conditioning (prepare_cond);
//  * sequence [image ; text] (the official order is [text ; image]: attention is joint and text sits at RoPE
//    position 0, so the order does not matter); padding / masked text tokens are simply left out;
//  * blocks: RMSNorm (1 + w) modulated as (1 + scale) * norm + shift, gated residuals; the per-block modulation is
//    tproj(GELU(t)) + the block's own bias vector; attention with per-head q / k RMSNorm (1 + w, eps 1e-5),
//    interleaved-pair RoPE (theta 1000, head dims 32 / 48 / 48 on positions (0, h, w); text at (0, 0, 0)),
//    a sigmoid output gate (gate = Linear(x)) before wo;
//  * timestep t = sigma rounded to bf16 (the official pipelines feed it in the model dtype), x1000, cos | sin
//    (256) -> Linear -> GELU(tanh) -> Linear; final layer (1 + scale) * norm + shift with scale / shift = t + bias;
//  * output: velocity v = noise - x0 on 2x2-patchified 16-channel latent tokens (64 features, (c, dy, dx)).
#pragma once
#include <map>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/words.h"
#include "models/lllite.h"
#include "models/lora_files.h"
#include "models/step_cache.h"

namespace korat {

// A reference picture as latent tokens, for the adapters (LoRAs) trained to read them. The token in row r, column c of its grid sits at the RoPE position
// (frame, y + r dy, x + c dx); the target's at (0, r, c).
struct KreaRef {
  const float* lat = nullptr;  // [h * w, 64] fp32 device
  int h = 0, w = 0;
  double frame = 1, y = 0, x = 0, dy = 1, dx = 1;
  float boost = 1.f;           // what the target's attention to it is multiplied by
  std::vector<uint8_t> where;  // ... to these of its tokens alone [h * w] (empty: all)
};
enum class KreaRefs {
  Joint,  // behind the target and the text, clean (modulated as time 0), everything sees everything (ostris' edit LoRAs: style reference, pose ..)
  Kept,   // they see each other alone, so their keys and values are kept over the steps (LoRAs trained with ai-toolkit's kv_cache: AnyPaint, ReID, outpaint ..)
  Source  // as Joint at the step's own time (conradlocke's identity / general edit)
};
struct KreaKV {  // the keys of references that see each other alone, by block: ring tiles, or K rows and V^T
  std::vector<KVTiles> t;
  std::vector<DBuf> k, v, sk;
  int P = 0, vpad = 0;
  bool k8 = false, tiled = false;
  size_t bytes() const {
    size_t n = 0;
    for (auto* l : {&k, &v, &sk})
      for (auto& b : *l) n += b.size();
    for (auto& b : t) n += b.t.size();
    return n;
  }
};
struct KreaCond {  // one conditioning prepared for a target size: rows [image ; text ; references]
  DBuf txt;        // fused text tokens [L, D] fp32
  DBuf cs;         // RoPE table of the rows: [T + L + R][64] (cos, sin)
  DBuf ref;        // the references' embedded rows [R, D] fp32 (Joint, Source)
  bool clean = false;                  // ... at time 0
  int L = 0, T = 0, R = 0;
  std::shared_ptr<const KreaKV> kv;    // Kept: their keys
  DBuf bias;                           // fp32, a number for each key ([kept ; T + L + R]): what the target's rows add to their scores of it (null: nothing)
  int bias_lo = 0;                     // ... those before it have 0
  KeySigns minus;                      // words of a negative weight, among the rows' own keys
  bool alone() const { return kv || bias || minus; }  // runs in a pass of its own
  size_t bytes() const { return txt.size() + cs.size() + ref.size() + bias.size() + (kv ? kv->bytes() : 0); }
};

class KreaDiT {
 public:
  static constexpr int HD = 128, CIN = 64;

  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int dim() const { return D_; }
  int layers() const { return L_; }
  int text_dim() const { return TD_; }
  int text_taps() const { return NTAP_; }
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;
  static bool is_krea(const SafeTensors& st);

  // LoRAs (official `blocks.N.attn.wq` or diffusers `transformer_blocks.N.attn.to_q` module names, lora_A/B or
  // lora_down/up), merged into 16-bit weights or kept as runtime branches as MossDiT::set_loras.
  using LoraSpec = korat::LoraSpec;
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false, bool keep = false);  // keep: LLLite files come onto them
  // ControlNet-LLLite files (tile) in front of the blocks' q, k, v, after set_loras; strengths: the request's LoRAs (they are part of what these layers are)
  void set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths = nullptr);
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before a load: those that go into the weights as they are read

  // Text fusion + RoPE for one conditioning: `taps` [L, text_taps(), text_dim()] fp32 device (the text encoder's
  // selected hidden states of the kept tokens), target latent grid h x w (in 2x2 patches), reference pictures.
  void prepare_cond(const float* taps, int L, int h, int w, KreaCond& out, const std::vector<float>* strengths = nullptr,
                    const std::vector<KreaRef>& refs = {}, KreaRefs how = KreaRefs::Joint, const std::vector<float>& weights = {});  // weights: a word each (models/words.h)
  // A LoRA that widens the input layer (Krea 2 control LoRAs: `first.weight` [D, 128], `first.bias`; the pairs of its blocks are set_loras'): its layer in
  // place of the model's, the control picture's part of it as rows of the target. ctl [T, 64] fp32 device
  struct Wide {
    Linear first;  // the noisy half of it
    DBuf rows;     // [T, D] bf16
  };
  static bool is_control_lora(const SafeTensors& st);
  void widen(const SafeTensors& st, const float* ctl, int T, Wide& out) const;
  // One velocity evaluation: patch tokens x [h*w, 64] fp32 device at sigma -> v_out [h*w, 64] fp32 device.
  struct Item {
    const float* x = nullptr;
    int h = 0, w = 0;
    float sigma = 0.f;
    const KreaCond* c = nullptr;
    const std::vector<float>* strengths = nullptr;
    float* v_out = nullptr;
    StepCache* cache = nullptr;  // the job's step cache (null: every block runs)
    int cache_pass = 0;          // its pass slot (cond / uncond)
    const Wide* wide = nullptr;  // a control LoRA at work
    const LiteJob* lites = nullptr;  // its conditions for set_lites' files
  };
  // Several evaluations in one pass (rows stacked for every GEMM, attention per item); each item's result is what
  // it gets alone.
  void forward_batch(const std::vector<Item>& items);
  static int item_rows(const KreaCond& c) { return c.T + c.L + c.R; }

 private:
  struct Block {
    Linear qkvg, out, gate_up, down;  // qkvg rows [q | k | v | gate]; gate_up rows [16 gate | 16 up]
    DBuf qn, kn;                      // q / k norm weights (1 + w) fp32
  };
  struct TBlock {  // text-fusion block (no modulation, no RoPE)
    Linear qkvg, out, gate_up, down;
    DBuf n1, n2, qn, kn;              // (1 + w) fp32
  };
  struct Mod {  // modulation of one timestep for every block, fp32 device
    DBuf a1, b1, g1, a2, b2, g2;  // [L][D]: (1 + norm w) * (1 + scale), shift, gate
    DBuf af, bf;                  // final layer [D]
  };
  struct Seg {  // rows sharing a modulation
    int r0, n;
    const Mod* m;
    int item = 0;
  };
  struct AttItem {
    int r0 = 0, n = 0, nq = 0;
    const KreaKV* kv = nullptr;    // further keys (references')
    const KreaCond* own = nullptr; // whose first T queries' scores get a bias, or find words turned
    int T = 0, R = 0;              // its target's rows, its references' (the last)
    const LiteJob* lites = nullptr;
    float sigma = 0.f;
  };
  void modulation(float sigma, Mod& m, const std::vector<float>& strengths);
  bool lora_place(const std::string& module, LoraPlace& t);
  void small_ends(const SafeTensors& st, const std::string& prefix);
  void small_text(const SafeTensors& st, const std::string& block, TBlock& B);
  void small_block(const SafeTensors& st, const std::string& block, Block& B);
  void load_small(SafeTensors& st);
  DBuf projection(const std::vector<float>& strengths) const;
  const Mod& mod_for(float sigma, const std::vector<float>& strengths);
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
  // blocks [l0, l1) (l1 < 0: to the last), each on every part before the next
  // fill: one part, whose rows see themselves: their keys go there, the last block's rows are wanted by nobody
  void run_blocks(const std::vector<Part>& parts, int l0 = 0, int l1 = -1, KreaKV* fill = nullptr);
  void room(KreaKV& o, int P, int rows) const;
  // a text-fusion block over M rows; `group` > 0: each row attends only to the rows of its group of `group`
  void text_block(const TBlock& B, DBuf& x, int M, int group);

  // ---- block streaming (as MossDiT) ----
  void acquire(int l);
  void release(int l);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0, reserve_ = 0;
  int D_ = 6144, H_ = 48, HKV_ = 12, L_ = 28, F_ = 16384;
  int TD_ = 2560, TH_ = 20, TF_ = 6912, NTAP_ = 12, TDIM_ = 256;
  Linear first, t1, t2, tproj, txt1, txt2, last_lin;
  DBuf txt_norm;                          // txtmlp.0 (1 + w)
  std::vector<float> proj_w_;             // txtfusion.projector [NTAP] (LoRA merged on the host)
  std::vector<float> n1h_, n2h_, modh_;   // host: block norm weights (1 + w) [L][D], block modulation bias [L][6D]
  std::vector<float> lastn_, lastmod_;    // final norm (1 + w) [D], final modulation bias [2][D]
  std::vector<Block> blocks;
  std::vector<TBlock> tblocks;            // layerwise 0, 1, refiner 0, 1
  int n_layerwise_ = 2;
  LoraState lora_;
  LiteSet lites_;
  std::vector<std::pair<int, std::vector<float>>> proj_lora_;  // changes of the projection: (LoRA, [NTAP] at strength 1)
  WConv conv_;
  BlockActs act_ = WT::I8;
  bool attn8_ = false;
  datapath::UnitStack stack_{"Krea DiT"};  // the blocks: placed and moved by the data path
  std::map<std::string, Mod> mods_;
};

// Krea 2 sigma schedule: linspace(1, 1/n, n) time-shifted by exp(mu) / (exp(mu) + 1/s - 1), then 0. mu < 0: the
// resolution-dependent shift of the base checkpoint (0.5 at 256 tokens .. 1.15 at 6400 tokens, linear); the
// distilled Turbo checkpoint uses a fixed mu = 1.15.
std::vector<float> krea_sigmas(int steps, float mu, int image_tokens);
float krea_mu(int image_tokens);

}  // namespace korat
