// Ideogram 4.6 dev single-stream DiT (34 blocks, 4608 dim, 18 heads of 256, SwiGLU 12288, adaLN 512) in any weight /
// activation precision: bf16, the official weight-only fp8 (e4m3, fp32 scale per row) and bitsandbytes nf4
// checkpoints, ComfyUI int8_convrot, GGUF, and every StagePrec conversion; block streaming and LoRA as the Krea 2 DiT.
//

//  * one sequence of text tokens (13 Qwen3-VL-8B layer outputs per token, 53248 features h * 13 + tap ->
//    RMSNorm(eps 1e-6) -> Linear), reference-image latent tokens (4x4 latent patches, 512 -> Linear) and output
//    image tokens (2x2 patches, 128 -> Linear); each gets embed_image_indicator[is_output] +
//    reference_latent_indicator[is_reference]. The engine orders it [image ; text ; references] (the official order is
//    [text ; references ; image]: attention is full and positions are explicit, so the order does not matter);
//  * blocks: x += tanh(g_msa) * RMSNorm2(attn(RMSNorm1(x) * (1 + s_msa))), the same for the SwiGLU MLP (sandwich
//    norms, eps 1e-5, no shift); modulation = adaln_modulation_l(silu(adaln_proj(t_emb))) (512 -> 4 x 4608), chunks
//    scale_msa, gate_msa, scale_mlp, gate_mlp;
//  * attention: fused qkv, per-head q / k RMSNorm (eps 1e-5), rotate-half RoPE over all 256 dims with interleaved
//    MRoPE (theta 5e6, sections 24 / 20 / 20: frequency j % 3 == 1 (j < 60) from h, == 2 from w, else t). Positions:
//    text (i, i, i); references Qwen-VL style per image, after the text; output (0, h, w) + 65536. fp32 frequencies,
//    cos / sin rounded to bf16 as the official model does;
//  * timestep t (0 = noise, 1 = clean) in the model dtype (bf16), 1e4 * t -> [sin | cos] (4608) -> Linear -> SiLU
//    -> Linear; final layer LayerNorm(no affine, eps 1e-6) * (1 + Linear(silu(adaln_input))) -> Linear(4608 -> 128);
//  * output: velocity v = x0 - noise on packed normalised latent tokens (128 = (patch row, patch col, channel)).
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"
#include "models/step_cache.h"

namespace korat {

struct IdeoCond {  // one conditioning (prompt + references) prepared for a target grid
  DBuf rows;       // text then reference token embeddings [L + R, D] fp32 (indicator embeddings included)
  DBuf cs;         // RoPE table of the [image ; text ; references] rows: [T + L + R][128] (cos, sin)
  int L = 0, R = 0, T = 0;
  size_t bytes() const { return rows.size() + cs.size(); }
};

class IdeogramDiT;
// A net beside the model that leads it by a picture (gili123123/ideogram-4.6-qr-controlnet, klinter007's ComfyUI-IdeogramQR): copies of all the model's blocks, an IdeogramDiT of that file. Its
// stream starts as the model's rows with the guide's tokens added, runs along with it block by block, once with the guide and once with an empty one; what differs, through a matrix a block,
// is added to the model's picture rows in front of that block
struct IdeoNet {
  IdeogramDiT* net = nullptr;
  const float* guide = nullptr;  // [T][129] fp32, device: the guide's latent tokens, each with what it counts, and that number
  float strength = 1.f;
};

class IdeogramDiT {
 public:
  static constexpr int HD = 256, CIN = 128, CREF = 512, ADA = 512;

  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int dim() const { return D_; }
  int layers() const { return L_; }
  int text_features() const { return TF_; }  // taps x text-encoder hidden size (53248)
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  // the checkpoint's own WxAx: Ideogram's fp8 checkpoints are weight-only (the official Fp8Linear dequantises to
  // bf16 and runs a bf16 matmul), so W fp8 / A bf16; fp8 activations stay available as an explicit choice
  WT native_act() const {
    const WT w = weight_type();
    return w == WT::FP8 ? WT::BF16 : act_for(w, w);
  }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  std::string mode_desc() const;
  static bool is_ideogram(const SafeTensors& st);
  static bool is_net(const SafeTensors& st);   // an IdeoNet's file: load() takes it too
  static constexpr int CNET = 129;

  // LoRAs (official `layers.N.attention.qkv` / diffusers `layers.N.attention.to_q` module names, lora_A/B or
  // lora_down/up), merged into 16-bit weights or kept as runtime branches as KreaDiT::set_loras.
  using LoraSpec = korat::LoraSpec;
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before load(): what they change of the weights is done on the way
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_dynamic() const { return lora_.dynamic(); }

  // One conditioning: `taps` [L, ntaps, hidden] fp32 device (the text encoder's layer outputs of the prompt tokens,
  // ntaps * hidden = text_features()); `refs` [R, 512] fp32 device, the normalised 4x4-patch latent tokens of the
  // reference images in order, `ref_grids` their (rows, cols) of patches; target grid h x w (2x2 patches).
  void prepare_cond(const float* taps, int L, int ntaps, const float* refs, const std::vector<std::pair<int, int>>& ref_grids,
                    int h, int w, IdeoCond& out, const std::vector<float>* strengths = nullptr);
  // One velocity evaluation: tokens x [h*w, 128] fp32 device at time t -> v_out [h*w, 128] fp32 device.
  struct Item {
    const float* x = nullptr;
    int h = 0, w = 0;
    float t = 0.f;
    const IdeoCond* c = nullptr;
    const std::vector<float>* strengths = nullptr;
    float* v_out = nullptr;
    StepCache* cache = nullptr;
    int cache_pass = 0;
    const IdeoNet* net = nullptr;   // (a step with one runs every block: no cache)
  };
  // Several evaluations in one pass (rows stacked for every GEMM, attention per item); each item's result is what
  // it gets alone.
  void forward_batch(const std::vector<Item>& items);
  static int item_rows(const IdeoCond& c) { return c.T + c.L + c.R; }

 private:
  friend struct LoraProbe;  // tools/lora_test.cpp
  struct Block {
    Linear qkv, out, gate_up, down;  // qkv rows [q | k | v]; gate_up rows [16 w1 | 16 w3]
    DBuf qn, kn;                     // q / k norm weights fp32
    Linear head;                     // a net's: what its stream gives the model
  };
  struct Mod {                       // modulation of one timestep for every block, fp32 device [L][D]
    DBuf a1, g1, a2, g2;             // norm1 w * (1 + scale), tanh(gate) * norm2 w (attention, MLP)
    DBuf af;                         // final layer (1 + scale) [D]
    std::vector<uint16_t> in;        // what the blocks' numbers are made of [ADA] bf16
  };
  struct Seg {  // rows sharing a modulation
    int r0, n;
    const Mod* m;
    int item = 0;
  };
  struct AttItem {
    int r0 = 0, n = 0;
  };
  void modulation(float t, Mod& m, const std::vector<float>& strengths);
  void block_mods(const std::vector<uint16_t>& in, Mod& m);
  const Mod& mod_for(float t, const std::vector<float>& strengths);
  std::vector<float> strengths_of(const std::vector<float>* s) const { return lora_.strengths_of(s); }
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
  // blocks [l0, l1) (l1 < 0: to the last), each on every part before the next; `after`: behind each, its weights still there
  void run_blocks(const std::vector<Part>& parts, int l0 = 0, int l1 = -1, const std::function<void(int)>& after = nullptr);
  // a net's two streams beside one item of the model's pass
  struct Side {
    IdeogramDiT* m = nullptr;
    int T = 0, n1 = 0;               // picture rows; rows of a stream, whole sixteens
    float strength = 0.f;
    float* to = nullptr;             // the model's picture rows
    DBuf x, cs;
    std::vector<Seg> segs;
    std::vector<AttItem> items;
    std::vector<Part> parts;
  };
  void start_net(Side& s, const IdeoNet& n, const IdeoCond& c, const Mod& m, float* x, int rows);

  // ---- block streaming (as KreaDiT) ----
  void acquire(int l);
  void release(int l);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0, reserve_ = 0;
  int D_ = 4608, H_ = 18, L_ = 34, F_ = 12288, TF_ = 53248;
  // small layers: input_proj, ref_latent_proj, llm_cond_proj, t_embedding.mlp_in, .mlp_out, adaln_proj,
  // final_layer.linear, final_layer.adaln_modulation
  Linear in_proj, ref_proj, txt_proj, t_in, t_out, ada_proj, fin_lin, fin_mod;
  Linear ada;                       // every block's adaln_modulation stacked: rows [l * 4D, (l + 1) * 4D)
  DBuf txt_norm;                    // llm_cond_norm weight
  std::vector<float> img_add_, txt_add_, ref_add_;  // indicator embedding sums per token kind (host)
  DBuf img_add, txt_add, ref_add;
  std::vector<float> n1h_, n2h_, n3h_, n4h_;  // attention_norm1 / 2, ffn_norm1 / 2 [L][D] (host)
  std::vector<Block> blocks;
  LoraState lora_;
  WConv conv_;
  BlockActs act_ = WT::BF16;
  datapath::UnitStack stack_{"Ideogram DiT"};  // the blocks: placed and moved by the data path
  std::map<std::string, Mod> mods_;
};


// 0.25): times t_i = sched(i / steps) in float64 -> float32, sched(u) = clamp(1 - expit(mean + std * ndtri(u)),
// 1 / (1 + e^9), 1 / (1 + e^-7.5)), mean = mu + alpha * ln(H * W / 512^2). Returned in sampling order (t ascending:
// noise first), steps + 1 values.
std::vector<float> ideogram_times(int steps, int H, int W, double mu = 1.25, double std_ = 2.25, double alpha = 0.25);

}  // namespace korat
