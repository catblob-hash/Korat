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
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/step_cache.h"

namespace korat {

struct DitRef {          // a reference image as latent tokens
  const float* lat;      // [h*w, 64] fp32, device
  int h, w;
};

struct DitPrefix {       // K/V cache of the text + reference prefix for one conditioning
  std::vector<DBuf> k, v;  // per layer: k [P, 4096] bf16 (or int8, see k8); v transposed per head [32][128][vpad] bf16
  std::vector<DBuf> sk;    // int8 K: per layer scales [P, 32]
  bool k8 = false;
  int P = 0, vpad = 0;     // vpad = P rounded up to 64 (zero padded)
  int pos_after = 0;       // RoPE frame position where the target block starts
  size_t bytes() const {
    size_t n = 0;
    for (auto& b : k) n += b.size();
    for (auto& b : v) n += b.size();
    for (auto& b : sk) n += b.size();
    return n;
  }
};

class QwenImageDiT {
 public:
  static constexpr int D = 4096, H = 32, HD = 128, FF = 12288, CIN = 64, L = 32;

  // `conv`: storage of 16-bit checkpoint weights of the transformer blocks; `reserve`: VRAM to keep free
  // for activations and prefix caches (blocks beyond it are streamed).
  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }   // resident GPU bytes
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  // activation type the checkpoint was made for (int8 for int8 weights, int4 for convrot_w4a4, ...)
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(WT a) { act_ = a; }
  // attention Q.K^T in int8 (per token and head scales, SageAttention-style); P.V stays bf16
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;  // e.g. "W int8+rot256 / A int8, 0/32 blocks streamed"
  WT act() const { return act_; }

  // LoRA management: strength-weighted list (zero strengths are ignored). On bf16 / fp16 weights the LoRAs
  // are merged into the weights (resident blocks on the GPU, streamed blocks in their pinned host copy), in
  // fp32 with one rounding; on quantised weights they run as a runtime low-rank branch. KORAT_LORA_MERGE=0
  // forces the runtime branch. Merged weights cannot be un-merged exactly, so changing the LoRAs afterwards
  // reloads the checkpoint (set_loras does it itself; callers managing VRAM check lora_needs_reload first).
  struct LoraSpec {
    std::string path;
    float strength;
    bool operator==(const LoraSpec&) const = default;
  };
  // `dynamic`: no merging, every LoRA a runtime branch whose strength each request chooses (strengths vectors of
  // build_prefix / Item, indexed like `loras`; null = the strengths given here). Changing the set reloads nothing.
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false);
  const std::vector<LoraSpec>& loras() const { return lora_specs_; }
  bool lora_merged() const { return lora_merged_; }
  bool lora_dynamic() const { return lora_dynamic_; }
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false) const;

  // Build the prefix cache from text embeddings ([Lt, 4096] fp32, device), the token positions at
  // which each reference image is spliced in (`slots`, ascending, <= Lt), and the reference latents.
  void build_prefix(const float* txt, int Lt, const std::vector<int>& slots, const std::vector<DitRef>& refs,
                    int target_h, int target_w, DitPrefix& out, const std::vector<float>* strengths = nullptr);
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
  };
  // several evaluations in one pass (rows stacked for the GEMMs, attention per item); same results as one by one
  void forward_batch(const std::vector<Item>& items);
  void forward(const float* x, int h, int w, float sigma, const DitPrefix& pre, float* v_out);

 private:
  struct Block {
    Linear qkv, out, gate_up, down;
    DBuf qn, kn;  // q/k RMSNorm weights [128] fp32
  };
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
  void modulation(float sigma, Mod& m);
  std::vector<float> strengths_of(const std::vector<float>* s) const;
  // blocks [l0, l1) (l1 < 0: to the last)
  void run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, const std::vector<AttItem>& items,
                  DitPrefix* fill, const int* kv_hi, int l0 = 0, int l1 = -1);

  // ---- block streaming ----
  void acquire(int l);          // make block l's weights usable on st_main
  void release(int l);          // block l's slot may be overwritten once st_main passes this point
  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0;
  Linear img_in, txt_in1, txt_in2, t1, t2, mod_lin, norm_out_lin, proj_out;
  DBuf txt_norm;  // zero-centred RMSNorm weight (stored scale-1) as fp32
  std::vector<Block> blocks;
  std::vector<LoraSpec> lora_specs_;
  bool lora_merged_ = false;  // some 16-bit weights carry merged LoRA deltas
  bool lora_dynamic_ = false;
  size_t reserve_ = 0;        // `reserve` of the last load (for reloads)
  WConv conv_;
  WT act_ = WT::I8;
  bool attn8_ = false;
  datapath::UnitStack stack_{"Qwen-Image DiT"};  // the blocks: placed and moved by the data path
};

// 3-axis RoPE table (cos, sin) for given per-token positions [n][3] -> [n][64] float2
std::vector<float> dit_rope_table(const std::vector<float>& pos3);

}  // namespace korat
