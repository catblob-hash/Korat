// Anima (CircleStone Labs / Comfy Org; NVIDIA Cosmos-Predict2 MiniTrainDIT + an LLM adapter) in any weight /
// activation precision, with the same formats, block streaming and LoRA handling as the other DiTs.
//

//  * text: Qwen3-0.6B base's last hidden states (after the final norm) and the prompt's T5 token ids go through the
//    LLM adapter: an embedding of the T5 ids (32128 x 1024), 6 blocks of [RMSNorm -> self-attention over the T5 tokens,
//    RMSNorm -> cross-attention to the Qwen states, RMSNorm -> MLP (GELU)], each attention with per-head q / k RMSNorm
//    and rotate-half RoPE (theta 1e4; queries at the T5 positions, cross-attention keys at the Qwen positions), no
//    masks; then out_proj and RMSNorm. The rows are scaled by the T5 tokens' prompt weights and zero-padded to 512.
//    All of it depends only on the prompt, so it runs once per conditioning (prepare_cond);
//  * blocks (28 in the 2B model; the count comes from the file): [LayerNorm (no affine) * (1 + scale) + shift ->
//    self-attention (q / k RMSNorm, then split-half 3D RoPE) | -> cross-attention to the adapter rows (q / k RMSNorm,
//    no RoPE) | -> MLP (GELU erf)], each with a gated residual. shift / scale / gate of each part come from
//    SiLU(t) -> Linear(D -> 256) -> Linear(256 -> 3D) plus the shared AdaLN-LoRA term;
//  * timestep t = sigma (fp32): cos | sin sinusoid (D) in the model dtype; the AdaLN-LoRA term is
//    Linear(SiLU(Linear(sinusoid))) (3D), the conditioning vector t = RMSNorm(sinusoid);
//  * RoPE: head dims t 44 / h 42 / w 42 (pairs (i, i + 64)), theta 1e4 for t and 1e4 * 4^(42/40) for h / w, image
//    positions (0, y, x);
//  * input / output: 2x2-patchified 16-channel latent tokens (64 features, (c, dy, dx)), Wan2.1-normalised (the Krea 2
//    layout); the padding-mask input channel (always zero) is dropped, the output projection's rows are reordered from
//    (dy, dx, c) to (c, dy, dx) at load. Output: velocity v (x0 = x - sigma v).
// The residual stream is fp32 (ComfyUI keeps it in the model dtype).
#pragma once
#include <map>
#include <list>
#include <string>
#include <vector>
#include "models/anima_connector.h"
#include "models/layers.h"
#include "models/lllite.h"
#include "models/lora_files.h"
#include "models/step_cache.h"

namespace korat {

struct AnimaCond {  // one conditioning prepared for a target size
  DBuf ctx;         // adapter rows [Lc, 1024] bf16 (prompt-weighted, zero rows up to 512)
  DBuf cs;          // RoPE table of the image rows [T][64] (cos, sin)
  int Lc = 0, T = 0;
  // each block's cross-attention keys / values of ctx, made by the block's first pass over this conditioning (with its
  // LoRA strengths): K [Lc, D] (bf16, or int8 + a scale per (row, head) with attn8), V^T per head [D][ldv]; as the attention's
  // tiles (ct) where the assembly reads them, and then alone
  mutable std::vector<DBuf> ck, cks, cvt;
  mutable std::vector<KVTiles> ct;
  mutable bool k8 = false;
  int ldv = 0;
  std::vector<float> st;  // the LoRA strengths it was prepared with (per-request LoRAs)
  std::vector<int> minus; // rows whose values count negative: words of a negative weight taken off the picture (NegPiP)
  // what ctx is made of, kept where a connector makes it anew at every noise level (Anima 3.8B)
  struct Words {
    std::vector<float> xe, w;  // [Lt][AD] embedded T5 ids, their weights
    DBuf qwen, cst, csq;       // [Lq][SD] bf16, the RoPE tables
    int Lt = 0, Lq = 0;
    bool minus = false;        // negative weights: AnimaCond::minus
    std::shared_ptr<AnimaConnector::Prompt> second;
    float strength = 1.f;  // of the connector
    // ctx and the blocks' keys and values for the last noise levels (requests with the same words may stand at different ones)
    std::list<std::pair<float, std::shared_ptr<AnimaCond>>> levels;
  };
  std::shared_ptr<Words> words;
  size_t bytes() const {
    size_t n = ctx.size() + cs.size() + (words && words->second ? words->second->bytes() : 0);
    for (auto& b : ck) n += b.size();
    for (auto& b : cks) n += b.size();
    for (auto& b : cvt) n += b.size();
    for (auto& b : ct) n += b.t.size();
    return n;
  }
};

// The keys and values of reference pictures, by block (SnapRef: read at t = 0 by LoRAs of their own; every block's self-attention then sees them beside the picture's own)
struct AnimaRef {
  std::vector<KVTiles> t;
  int R = 0;  // rows
  struct Pic { int r0, n, first; };  // rows of each picture (whole sixteens apart: those between two hold nothing), the first block that sees it
  std::vector<Pic> pics;
  // a logit bias a key (kernels.h kbias): for blocks in front of and behind those a picture is seen from, for the biases a request gives the pictures
  mutable std::map<std::vector<float>, DBuf> bias;
  size_t bytes() const {
    size_t n = 0;
    for (auto& b : t) n += b.t.size();
    return n;
  }
};

// Control pictures added to the tokens behind the patch embedding (Anima-Control-Pose): each one's latent through an embedding of its own
struct AnimaCtrl {
  struct One { Linear w; DBuf b, x; };  // [D][64] bf16, [D] fp32, [T][64] bf16
  std::vector<One> all;
};


// first starts from the picture's tokens and the control's, each adding what it makes to the model's rows behind the block it stands for
struct AnimaHints {
  const float* latent = nullptr;  // [T][64] fp32, device
  float strength = 1.f;
};

// Prompts for parts of the picture beside the item's own: their conditionings, and what each prompt counts at each token (pipeline/regions.h weights: the item's own first)
struct AnimaRegions {
  std::vector<const AnimaCond*> c;
  DBuf w;                                 // [1 + c.size()][T] fp32
  std::vector<std::pair<int, int>> rows;  // of each prompt: the tokens from the first to the last it counts at, whole sixteens
  AnimaRegions(std::vector<const AnimaCond*> conds, const std::vector<float>& weights, int T);
};

// A prompt as Qwen3.5-4B's layers have it [4][Ls][2560], for a model with a connector; `share` of what it adds (1)
struct AnimaSecond { const std::vector<float>* sem = nullptr; int Ls = 0; float share = 1.f; };

class AnimaDiT {
 public:
  static constexpr int HD = 128, CIN = 64, AHD = 64;

  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int dim() const { return D_; }
  int layers() const { return L_; }
  int text_dim() const { return SD_; }  // the Qwen hidden size the adapter takes
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }
  WT weight_type() const;  // of the first block with quantised MLP weights (mixed files keep the outer blocks 16-bit)
  WT act_of(int l) const { return l < L_ ? act_[l] : act_.one; }  // (behind the blocks: a connector's)
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;
  static bool is_anima(const SafeTensors& st);

  // LoRAs (ComfyUI / diffusers `diffusion_model.blocks.N.self_attn.q_proj` or kohya `lora_unet_blocks_N_self_attn_q_proj`
  // module names, lora_A/B or lora_down/up), merged into 16-bit weights or kept as runtime branches as KreaDiT.
  // Files of the 28-block model on one of 40 or 52 blocks go to the blocks that came from theirs (models/lora_files.h: every kind, strengths a block)
  using LoraSpec = korat::LoraSpec;
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before load(): what they change of the weights is done on the way
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false, bool keep = false);  // keep: LLLite files come onto them
  // ControlNet-LLLite files in front of the blocks' linears, after set_loras: strengths: the request's LoRAs (they are part of what W is). A file made for 28 blocks goes to
  // the blocks of a grown model that came from them, as a LoRA
  void set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths = nullptr);
  const std::vector<std::shared_ptr<const Lllite>>& lites() const { return lites_.files(); }
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_dynamic() const { return lora_.dynamic(); }

  // LLM adapter + RoPE for one conditioning: `qwen` [Lq, text_dim()] fp32 device (the text encoder's last hidden
  // states), the prompt's T5 ids and their weights, target latent grid h x w (in 2x2 patches). minus: a word of a negative weight is found as one of the positive and its
  // values are subtracted (NegPiP, laksjdjf / hako-mikan, as ComfyUI-ppm has it for Anima); without, its row is negative as ComfyUI has it
  using Second = AnimaSecond;
  void prepare_cond(const float* qwen, int Lq, const std::vector<int>& t5, const std::vector<float>& t5w, int h, int w,
                    AnimaCond& out, const std::vector<float>* strengths = nullptr, const Second& second = {}, bool minus = false);
  const AnimaConnector& connector() const { return conn_; }
  void load_connector(const std::string& file);  // the first version's file ("": the model's own, or none)
  // One velocity evaluation: patch tokens x [h*w, 64] fp32 device at sigma -> v_out [h*w, 64] fp32 device.
  // a control branch's file ("": none); its blocks in the model's own weight format
  static bool is_branch(const SafeTensors& st);
  void load_branch(const std::string& file);
  const std::string& branch() const { return branch_path_; }
  // Reference pictures ([h w][64] latent tokens each) read one by one with the LoRAs that are on: they lie `at` on the RoPE's first axis, in the middle of a picture of th x tw tokens;
  // mode: added to the time embedding (empty: nothing)
  // a control picture's latent [T][64] and a file's control_embedder.proj times `strength`
  AnimaCtrl::One control(const std::string& file, const std::vector<float>& x, float strength) const;
  // (a picture may have LoRA strengths and a mode of its own, and be seen from block `first` on: SnapRef's Mix)
  struct RefIn { const float* x; int h, w; const std::vector<float>* strengths = nullptr; const std::vector<float>* mode = nullptr; int first = 0; };
  void build_ref(const std::vector<RefIn>& refs, int th, int tw, int at, const std::vector<float>& mode, const AnimaCond& empty, const std::vector<float>* strengths, AnimaRef& out);
  struct Item {
    const float* x = nullptr;
    int h = 0, w = 0;
    float sigma = 0.f;
    const AnimaCond* c = nullptr;
    const std::vector<float>* strengths = nullptr;
    float* v_out = nullptr;
    const LiteJob* lites = nullptr;  // its conditions for set_lites' files
    const AnimaCtrl* ctrl = nullptr;
    const AnimaRef* ref = nullptr;   // reference pictures it sees, their logits plus ref_bias
    float ref_bias = 0.f;
    const std::vector<float>* pic_bias = nullptr;  // .. and one for each picture (null: none)
    const AnimaRegions* regions = nullptr;
    const AnimaHints* hints = nullptr;   // for load_branch's file
    StepCache* cache = nullptr;
    int cache_pass = 0;
  };
  // Several evaluations in one pass (rows stacked for every GEMM, attention per item); each item's result is what
  // it gets alone.
  void forward_batch(const std::vector<Item>& items);
  static int item_rows(const AnimaCond& c) { return c.T; }

 private:
  friend struct LoraProbe;  // tools/lora_test.cpp
  struct Block {
    Linear qkv, so, cq, ckv, co, l1, l2;  // self [q | k | v], self out, cross q, cross [k | v], cross out, MLP
    DBuf qn, kn, cqn, ckn;                // q / k RMSNorm weights [128] fp32
    Linear ada[3][2];                     // AdaLN modulation of self / cross / MLP: Linear(D -> 256), Linear(256 -> 3D)
  };
  struct ABlock {  // LLM adapter block
    Linear sqkv, so, cq, ckv, co, m1, m2;
    DBuf n1, n2, n3, sqn, skn, cqn, ckn;  // RMSNorm weights fp32
  };
  struct Mod {  // modulation of one timestep for every block, fp32 device
    DBuf a[3], b[3], g[3];  // [L][D]: 1 + scale, shift, gate of self / cross / MLP
    DBuf af, bf;            // final layer [D]
  };
  struct Seg {  // rows sharing a modulation
    int r0, n;
    const Mod* m;
    int item = 0;
  };
  struct AttItem {
    int r0 = 0, n = 0;
    const AnimaCond* c = nullptr;
    const LiteJob* lites = nullptr;
    float sigma = 0.f;
    const AnimaRef* ref = nullptr;
    float ref_bias = 0.f;
    const std::vector<float>* pic_bias = nullptr;
    const AnimaRegions* regions = nullptr;
    std::vector<std::shared_ptr<const AnimaCond>> more;  // the regions' prompts at this noise level
    const std::vector<DBuf>* hints = nullptr;            // [branch_at_][n][D] fp32, added behind those blocks
    float hint_strength = 0.f;
  };
  struct Part {
    float* x = nullptr;
    int M = 0;
    const std::vector<Seg>* segs = nullptr;
    const float* cs = nullptr;
    const std::vector<AttItem>* items = nullptr;
    const LoraRun* run = nullptr;
    bool set_run = false;
  };
  void modulation(float sigma, Mod& m, const std::vector<float>& strengths, const std::vector<float>* mode = nullptr);  // mode: added to the time embedding
  const Mod& mod_for(float sigma, const std::vector<float>& strengths);
  std::vector<float> strengths_of(const std::vector<float>* s) const { return lora_.strengths_of(s); }
  // fill: every block's keys and values of the (one) part's rows kept there
  void run_blocks(const std::vector<Part>& parts, int l0 = 0, int l1 = -1, AnimaRef* fill = nullptr);
  void cross_kv(const Block& B, int l, const AnimaCond& c);  // c's K / V^T for block l (B acquired)
  void make_ctx(AnimaCond::Words& m, float sigma, AnimaCond& out);  // the adapter's rows at this noise level, by out.st's LoRAs
  // what the blocks' cross-attention sees of a conditioning at a noise level: itself, or what its connector makes of it then
  std::shared_ptr<const AnimaCond> at_level(const AnimaCond& c, float sigma);
  void adapter_block(const ABlock& B, DBuf& x, int Lt, const bf16_t* ctx, int Lq, const float* cs_t, const float* cs_q);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0, reserve_ = 0;
  // the control branch: its blocks stand behind the model's own in `blocks`
  void make_hints(const Item& it, const AnimaCond& c, const float* x, const std::vector<Seg>& segs, std::vector<DBuf>& out);
  std::string branch_path_;
  Linear branch_emb_, branch_before_;
  std::vector<Linear> branch_after_;
  std::vector<int> branch_at_;
  const std::vector<std::vector<DBuf>>* hints_ = nullptr;  // of the items of the pass under way
  int D_ = 2048, H_ = 16, L_ = 28, F_ = 8192, CD_ = 1024, ADA_ = 256;
  int SD_ = 1024, AD_ = 1024, AH_ = 16, AF_ = 4096, VOCAB_ = 32128;  // adapter: source / model dims, heads, MLP
  Linear x_emb, t1, t2, fa1, fa2, fin, a_out;
  std::vector<float> tnorm_;           // t_embedding_norm weight [D]
  std::vector<int> fin_src_;           // fin row r = checkpoint row fin_src_[r]
  std::vector<uint16_t> embed_;        // adapter embedding [VOCAB][AD] bf16 (host)
  DBuf a_norm;
  std::vector<Block> blocks;
  std::vector<ABlock> ablocks;
  AnimaConnector conn_;
  std::string conn_path_;  // the file it came from (the model's own: path_)
  LoraState lora_;
  LiteSet lites_;
  WConv conv_;
  BlockActs act_ = WT::I8;
  bool attn8_ = false;
  datapath::UnitStack stack_{"Anima DiT"};
  std::map<std::string, Mod> mods_;
};

}  // namespace korat
