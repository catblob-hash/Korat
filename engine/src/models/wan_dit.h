// Wan 2.1's video transformer (14B: 5120 wide, 40 blocks, 16 latent channels), which SCAIL-2 is made from.
// Block: self-attention, cross-attention to the text (and, summed with it, to rows of a picture's
// CLIP encoder with K / V projections of their own), GELU feed-forward. The q / k RMSNorms run over the whole width, not over a head: the fused QKV
// projection leaves the heads' sums of squares and kern::wide_norm scales the rows (arch/wide_norm.h). Every size comes from the file, whose names are
// Wan's own or diffusers' (wan_names.h).
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"
#include "models/step_cache.h"
#include "runtime/datapath/stack.h"

namespace korat {

// Every block's K / V of rows that do not change from step to step
struct WanKV {
  int n = 0;                       // rows
  bool k8 = false;                 // K as int8 codes
  std::vector<KVTiles> kv;         // a block each: the attention ring's tiles ...
  std::vector<DBuf> k, sk, vt;     // ... or plainly, where no ring kernel runs
  size_t bytes() const {
    size_t b = 0;
    for (auto& t : kv) b += t.t.size();
    for (auto* l : {&k, &sk, &vt})
      for (auto& d : *l) b += d.size();
    return b;
  }
};

// Tokens that lie on one grid, and their places in the rotation
struct WanGrid {
  int f = 0, h = 0, w = 0;         // latent frames, height / 2, width / 2
  double t0 = 0, y0 = 0, x0 = 0;   // the first token's place
  bool half = false;               // a token covers 2 x 2 places (a video at half the size: SCAIL-2): the mean of their cos and sin, not of length 1
  int rows() const { return f * h * w; }
};

// What the prompts and the sizes decide: RoPE and every block's K / V of the text and of the picture (they do not depend on the time)
struct WanCond {
  int L = 0, f = 0, h = 0, w = 0;  // text rows; the first grid
  int M = 0;                       // tokens of a pass
  int rows() const { return M; }
  DBuf cs;                         // [rows][64] (cos, sin)
  WanKV txt;
  std::shared_ptr<WanKV> img;      // the CLIP rows', or none (shared: they are the same with and without the prompt)
  size_t bytes() const { return cs.size() + txt.bytes() + (img ? img->bytes() / std::max<long>(1, img.use_count()) : 0); }
};

class WanDiT {
 public:
  static constexpr int HD = 128;   // head dim

  static bool is_wan(const SafeTensors& st);
  // reserve: device bytes to leave free; blocks that do not fit are streamed from RAM
  // rows: of the pass ahead (plan_blocks). loras: added while the weights are read where those are made anew then (16-bit files kept in fewer bits, formats with
  // block scales), which costs a step nothing; set_loras does the rest and has to be called with the same
  void load(const std::string& path, const WConv& conv = {}, size_t reserve = size_t(2) << 30, int rows = 0, const std::vector<LoraSpec>& loras = {});
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_; }
  int in_channels() const { return cin_; }    // latent channels a token of 1 x 2 x 2 is made of (image to video: with the condition)
  int out_channels() const { return cout_; }
  int text_dim() const { return td_; }
  int width() const { return D_; }
  int layers() const { return L_; }
  bool sees() const { return !image_.empty(); }  // has a cross-attention to a picture's CLIP rows
  int mask_channels() const { return embed_[Mask].K / 4; }    // SCAIL-2's (0: none)
  int streamed_blocks() const { return stack_.n_streamed(); }
  // block placement (engine VRAM governance): the blocks a step runs, the text's K / V weights (once a prompt)
  datapath::WeightStream& weights() { return stack_.ws(); }
  datapath::WeightStream& text_weights() { return tstack_.ws(); }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  WT weight_type() const { return blocks_.empty() ? WT::BF16 : blocks_[0].up.wt; }
  WT native_act() const { return blocks_.empty() ? WT::BF16 : act_for(blocks_[0].up.wt, WT::BF16); }
  void set_act(const BlockActs& a) {  // (the norms over all heads want the dense projections, which read 16 bits)
    act_ = a;
    auto fit = [&](WT& t) { if (weight_type() == WT::GG && kern::dt_quantized(act_for(WT::GG, t))) t = WT::BF16; };
    fit(act_.one);
    for (WT& t : act_.by) fit(t);
  }
  void set_attn8(bool on) { attn8_ = on; }    // int8 Q.K
  std::string mode_desc() const;
  // LoRAs of every kind (models/lora_files.h) in Wan's, diffusers', ComfyUI's, kohya's and SCAIL-2's makers' names, with what distilled ones change of biases and norms (.diff, .diff_b): merged
  // into 16-bit weights, else a low-rank tail in the products
  void set_loras(const std::vector<LoraSpec>& loras);
  const std::vector<LoraSpec>& loras() const { return lora_.specs(); }
  bool lora_needs_reload(const std::vector<LoraSpec>& loras);
  // what LoRAs beside weights of 8 bits or fewer take: bytes on the card, and the most ranks one product has (its x A^T). By the files' headers
  struct Tails { size_t bytes = 0; int ranks = 0; };
  static Tails tails_of(const std::string& path, const std::vector<LoraSpec>& loras);
  size_t tails_ahead(const std::vector<LoraSpec>& loras) const { return remade_ || blocks_.empty() || kern::dt_bits(blocks_[0].up.wt) >= 16 ? 0 : tails_of(path_, loras).bytes; }  // set_loras' (0: into the weights)

  // ctx: [L, text_dim] fp32, the text encoder's rows, zeros behind the prompt up to the 512 the model was trained with
  void prepare_cond(const float* ctx, int L, int f, int h, int w, WanCond& out) { prepare_cond(ctx, L, {WanGrid{f, h, w}}, nullptr, out); }
  // grids: of the pass's tokens in order; img: prepare_image's rows
  void prepare_cond(const float* ctx, int L, const std::vector<WanGrid>& grids, std::shared_ptr<WanKV> img, WanCond& out);
  void prepare_places(const std::vector<WanGrid>& grids, WanCond& out) const;  // nothing of a prompt: Pass::places
  // clip: [n, 1280] fp32, the rows of one picture's CLIP encoder (models/clip_vision.h), of two one behind the other (first and last frame)
  std::shared_ptr<WanKV> prepare_image(const float* clip, int n) { return image_kv(see(clip, n), n); }
  std::shared_ptr<WanKV> image_kv(const DBuf& rows, int n);
  DBuf see(const float* clip, int n);   // ... those rows at the model's width
  static DBuf rope(const std::vector<WanGrid>& grids);

  enum Patches { Video, Pose, Mask, PatchKinds };  // the patch embeddings of a file
  bool has_patches(Patches k) const { return embed_[k].K > 0; }
  // tokens [n, 4 channels] -> [n, width] fp32, added to what is there or not
  void embed(Patches k, const float* x, int n, float* out, bool add) const;

  // One evaluation. x: fp32 tokens [n, 4 in_channels], each its patch as (row, column, channel); v_out: [n, 4 out_channels] in the same order
  struct Pass {
    const float* x = nullptr;
    float t = 0;                     // 0 .. 1000
    float t_first = -1.f;            // >= 0: the first latent frames' tokens are at that time instead (a given first image, the video before) ...
    int first_frames = 1;            // ... so many
    const WanCond* c = nullptr;
    const WanCond* places = nullptr; // the tokens' places (prepare_places), where they are not c's: one prompt for passes of several shapes
    float* v_out = nullptr;
    // the pass's other tokens, embedded, which are the same in every step: they stand in its rows [at, at + n), x's in those between, in order
    struct Fixed { int at = 0, n = 0; const float* rows = nullptr; };
    std::vector<Fixed> fixed;
    bool plain_mask = false;         // x's tokens have a mask of zeros as well: the mask embedding's bias (SCAIL-2)
    // what the first block's self-attention makes of the tokens does not depend on the prompt: the pass that finds `ready` false leaves it here, those of the same tokens, time and
    // places after it take it (a guided step's second pass)
    struct First { DBuf x; bool ready = false; };
    First* first = nullptr;
    StepCache* cache = nullptr;      // the middle blocks' work of a step like the last one is taken from there (models/step_cache.h) ...
    int cache_pass = 0;              // ... a slot for each of a job's passes
  };
  void forward(const Pass& p);
  void forward(const float* x, float t, const WanCond& c, float* v_out, float t_first = -1.f) {
    Pass p;
    p.x = x; p.t = t; p.t_first = t_first; p.c = &c; p.v_out = v_out;
    forward(p);
  }

 private:
  struct Block {
    Linear qkv, so, cq, co, up, down;  // every step's
    DBuf qn, kn, cqn;                  // [D] norm weights
    DBuf n3a, n3b;                     // the affine LayerNorm before the cross-attention
    std::vector<float> mod;            // [6][D] added to the time's
  };
  struct TextKV { Linear k, v; DBuf kn; };   // run once a prompt (a picture)
  struct Mod { DBuf blk, fa, fb; };  // [L][6][D]: shift, 1 + scale, gate of the attention, then of the feed-forward; the head's
  struct Seg { int r0, n; const Mod* m; };
  struct Embed { DBuf w, b; int K = 0; };    // a patch embedding, fp32 [D][4 channels], [D]
  struct Work;

  const Mod& mod_for(float t);
  std::vector<Linear*> small_lins() { return {&x1_, &x2_, &t1_, &t2_, &tp_, &head_, &eye_.a, &eye_.b}; }
  void load_embed(const SafeTensors& st, const std::string& name, Embed& e);
  std::vector<Linear*> lins(Block& B) { return {&B.qkv, &B.so, &B.cq, &B.co, &B.up, &B.down}; }
  // mine: the rows whose answers are wanted, all of them or a run (then they lie from o's first row on)
  void self_attention(int l, const Block& B, Work& w, const Pass& p, const DBuf& o, kern::Layout fo, const QAct& qa, const GemmExtra& ex, const RowRun& mine);
  void cross_attention(const Block& B, int l, Work& w, const WanCond& c, int M, const DBuf& o, kern::Layout fo, const QAct& qa, const GemmExtra& ex);
  kern::AttnArgs cross_args(int M, int n, const Work& w) const;
  void make_kv(const std::vector<TextKV>& of, int M, const DBuf& rows, int n, WanKV& out);
  bool lora_place(const std::string& module, LoraPlace& t);
  void lora_at_load(SafeTensors& st, const std::string& prefix, const WConv& conv, const std::vector<LoraSpec>& loras);

  bool loaded_ = false, attn8_ = false;
  int D_ = 0, H_ = 0, F_ = 0, L_ = 0, td_ = 0, cin_ = 0, cout_ = 0;
  BlockActs act_ = WT::BF16;
  Embed embed_[PatchKinds];
  Linear t1_, t2_, tp_, x1_, x2_, head_;
  struct Eye {                           // a picture's rows to the model's width: LayerNorm, linear, GELU, linear, LayerNorm
    Linear a, b;
    DBuf n0[2], n1[2];                   // the norms' weights and biases
    std::vector<float> pos;              // [n][1280] added to the rows of first and last frame
  } eye_;
  std::vector<float> hmod_;              // [2][D]
  std::vector<Block> blocks_;
  std::vector<TextKV> text_, image_;
  datapath::UnitStack stack_{"Wan DiT"}, tstack_{"Wan text K / V"};
  std::map<float, Mod> mods_;
  LoraState lora_;
  std::vector<LoraSpec> at_load_;        // those load() was given ...
  std::set<std::pair<size_t, std::string>> in_weights_;  // ... and the low-rank pairs it added: (which, module)
  bool remade_ = false;                  // the file's weights are made anew at load
  std::string path_, prefix_;            // prefix_: in front of the file's names
  size_t reserve_ = 0;
  WConv conv_;
  size_t bytes_ = 0;
};

}  // namespace korat
