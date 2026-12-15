// Krea 2 single-stream DiT (28 blocks, 6144 dim, 48 query / 12 key-value heads of 128, SwiGLU 16384) in any
// weight / activation precision, with the same formats, block streaming and LoRA handling as the MOSS-Image DiT.
//
// Follows the official code (github krea-ai/krea-2 mmdit.py / sampling.py; diffusers Krea2Transformer2DModel):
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
#include "models/step_cache.h"

namespace korat {

struct KreaCond {  // one conditioning prepared for a target size
  DBuf txt;        // fused text tokens [L, D] fp32
  DBuf cs;         // RoPE table of [image ; text] rows: [T + L][64] (cos, sin)
  int L = 0, T = 0;
  size_t bytes() const { return txt.size() + cs.size(); }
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
  void set_act(WT a) { act_ = a; }
  WT act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;
  static bool is_krea(const SafeTensors& st);

  // LoRAs (official `blocks.N.attn.wq` or diffusers `transformer_blocks.N.attn.to_q` module names, lora_A/B or
  // lora_down/up), merged into 16-bit weights or kept as runtime branches as MossDiT::set_loras.
  struct LoraSpec {
    std::string path;
    float strength;
    bool operator==(const LoraSpec&) const = default;
  };
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false) const;
  bool lora_dynamic() const { return lora_dynamic_; }

  // Text fusion + RoPE for one conditioning: `taps` [L, text_taps(), text_dim()] fp32 device (the text encoder's
  // selected hidden states of the kept tokens), target latent grid h x w (in 2x2 patches).
  void prepare_cond(const float* taps, int L, int h, int w, KreaCond& out, const std::vector<float>* strengths = nullptr);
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
  };
  // Several evaluations in one pass (rows stacked for every GEMM, attention per item); each item's result is what
  // it gets alone.
  void forward_batch(const std::vector<Item>& items);
  static int item_rows(const KreaCond& c) { return c.T + c.L; }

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
  };
  void modulation(float sigma, Mod& m, const std::vector<float>& strengths);
  const Mod& mod_for(float sigma, const std::vector<float>& strengths);
  std::vector<float> strengths_of(const std::vector<float>* s) const;
  // blocks [l0, l1) (l1 < 0: to the last)
  void run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, const std::vector<AttItem>& items,
                  int l0 = 0, int l1 = -1);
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
  std::vector<float> proj_w0_;            // as loaded
  DBuf proj_w;
  std::vector<float> n1h_, n2h_, modh_;   // host: block norm weights (1 + w) [L][D], block modulation bias [L][6D]
  std::vector<float> lastn_, lastmod_;    // final norm (1 + w) [D], final modulation bias [2][D]
  std::vector<Block> blocks;
  std::vector<TBlock> tblocks;            // layerwise 0, 1, refiner 0, 1
  int n_layerwise_ = 2;
  std::vector<LoraSpec> lora_specs_;
  bool lora_merged_ = false;
  bool lora_dynamic_ = false;
  WConv conv_;
  WT act_ = WT::I8;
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
