// Z-Image single-stream DiT (Tongyi-MAI: Turbo and Base, 30 blocks + 2 image + 2 text refiner blocks, 3840 dim, 30 heads of 128,
// SwiGLU 10240) in any weight / activation precision, with the formats, block streaming and LoRAs of the other DiTs; the graph of
// the models built from the same block (Ming-Image, LLaDA-Image) is this one with other options (ZOptions, read from the file).
// After diffusers' ZImageTransformer2DModel; the checkpoint's names are diffusers' or those of ComfyUI's repack (one `qkv`).
//  * tokens: 2x2 patches of the 16-channel FLUX.1 latent, (dy, dx, c), through a linear; the text encoder's rows through RMSNorm
//    and a linear. Each picture and the text are padded to a multiple of 32 rows with a learned token that takes part in the
//    attention; without one in the file (Ming-Image) there are no padding rows, which is what masking them comes to;
//  * blocks: x += tanh(g) * RMSNorm2(f(RMSNorm1(x) * (1 + s))) for the attention and the SwiGLU, eps 1e-5, no shift, no biases;
//    [s, g, s, g] = a linear of the block on the 256 values of the time embedding, no SiLU before it. The refiner blocks of the
//    image see its rows alone; those of the text have no modulation, so they run once a conditioning;
//  * attention: per-head q / k RMSNorm (eps 1e-5), interleaved-pair RoPE, theta 256, head dims 32 / 48 / 48 on (frame, row,
//    column): text row i at (1 + i, 0, 0), its padding too; the picture behind it at (1 + padded text rows, y, x), its padding at 0;
//  * the time is 1000 (1 - sigma) (0 = noise): [cos | sin] of 256 -> linear -> SiLU -> linear -> 256. Tokens that hold no noise
//    (reference pictures of the omni form) take the values of time 1000;
//  * final layer: LayerNorm (eps 1e-6) * (1 + linear(SiLU(time))) -> linear; the model's output is x0 - noise.
// Rows here: [pictures | text | further embedded rows]; the attention's result does not depend on the order but for rounding.
#pragma once
#include "models/sandwich_dit.h"

namespace korat {
// One block of the files (`b`: its prefix with the last dot), diffusers' names or those of ComfyUI's repack (one `qkv`): its linears for a block stack
// [qkv, out, gate / up, down], and its norms: q, k onto the card, the four others [D] behind what dst holds (weighted: no weights in the file, ones)
std::vector<LinearSpec> zimage_block_specs(const SafeTensors& st, const std::string& b);
void zimage_block_norms(const SafeTensors& st, const std::string& b, int D, bool weighted, DBuf& qn, DBuf& kn, std::vector<float>* const (&dst)[4]);
}  // namespace korat

namespace korat {

struct ZOptions {
  int channels = 64;            // values of a token (patch included)
  int text_dim = 2560;
  int pad = 32;                 // rows are padded to a multiple of it; 1: no padding tokens in the file
  bool norm_weights = true;     // the blocks' RMSNorms have weights (LLaDA-Image: none)
  std::vector<int> axes{32, 48, 48};
  double theta = 256.0;
  float eps = 1e-5f;
};

class ZImageControl;
class ZImageDiT : public SandwichDiT {
 public:
  struct ZCond : Cond {
    DBuf txt;       // text (and further) rows after their refiner blocks, padding included [L, D] fp32
    DBuf ref;       // reference pictures' embedded rows [R, D] fp32, before the image's refiner blocks
    DBuf cs;        // RoPE rows of the whole sequence
    int I = 0;      // rows of the pictures: references [R], target, its padding
    int R = 0, L = 0;
    DBuf bias;      // the prompt's words with weights (models/words.h): a number for each key
    KeySigns minus;
    int lo = 0, hi = 0;  // the prompt's rows
    // rows that hold no noise and take the clean time (merged runs over the whole sequence)
    struct Run { int r0, n; bool clean; };
    std::vector<Run> runs;
    size_t bytes() const override { return txt.size() + ref.size() + cs.size() + bias.size(); }
  };
  // A run of tokens of one kind. pos: the first axis of a text's row 0 (row i: pos + i), or of a picture's every token
  struct Text { const float* x; int n; int pos; bool clean = false; };               // [n, text_dim()] fp32 device
  struct Picture { const float* x; int h, w; int pos; bool clean = true; };          // [h * w, channels()] fp32 device
  struct Extra { const float* x; int h, w; int pos; int of; bool clean = true; };    // picture features (siglip) [h * w, extra_dim()]; `of`: the picture
                                                                                     // whose grid it is laid over; h = w = 0: a picture without

  const char* family() const override { return "zimage"; }
  const char* title() const override { return "Z-Image DiT"; }
  static bool is_zimage(const SafeTensors& st);
  void load(const std::string& path, const WConv& conv, size_t reserve, int rows) override;
  void unload() override;
  int channels() const override { return o_.channels; }
  int dim() const override { return D_; }
  int layers() const override { return (int)run_.size(); }
  std::vector<datapath::UnitStack*> stacks() override { return {&cstack_, &stack_}; }
  WT weight_type() const override { return run_.empty() ? WT::BF16 : run_.back().gate_up.wt; }
  const ZOptions& options() const { return o_; }
  int text_dim() const { return o_.text_dim; }
  int extra_dim() const { return sig_embed_.K; }

  // Text to image: L rows of the text encoder, target grid h x w
  std::shared_ptr<ZCond> prepare(const float* ctx, int L, int h, int w, const std::vector<float>* strengths = nullptr, const std::vector<float>& weights = {});
  // Any mixture: texts in order, pictures (references, then the target: x null), features
  std::shared_ptr<ZCond> prepare(const std::vector<Text>& texts, const std::vector<Picture>& pics, const std::vector<Extra>& extras,
                                 const std::vector<float>* strengths = nullptr, const std::vector<float>& weights = {});  // weights: of the last text's words
  void forward(const Item& it) override;
  // a Fun ControlNet's rows of the target (ZImageControl::rows), padded as the target's own
  DBuf control_rows(ImageDiT& net, const float* given, const ImageDiT::Cond& c) override;

 protected:
  bool lora_target(const std::string& m, LoraTarget& t) override;
  std::vector<Linear*> lora_linears() override;
  std::string lora_module(std::string k) const override;
  std::vector<LoraRows> lora_at(const SafeTensors& ckpt, const std::string& module) const override;
  void mods_changed() override { mods_.clear(); }
  void load_small(const SafeTensors& st) override;

 private:
  void small_ends(const SafeTensors& st, const std::string& prefix);
  struct ZMod : Mod {
    DBuf fin;  // final layer's 1 + scale [D]
  };
  std::vector<float> time_vec(float t) const;
  void forward_controlled(const Item& it, DBuf& x, const std::vector<Seg>& segs, const std::vector<Seg>& isegs, Work& w, const WordRows* words);
  const ZMod& mod_for(float t, const std::vector<float>& strengths);

  ZOptions o_;
  int nref_ = 0;                              // the image's refiner blocks, first in run_
  int nctx_ = 0;                              // the text's, first in cond_; the rest: the features'
  std::vector<Block> run_, cond_;
  Norms norms_;                               // run_'s
  Mod cond_mod_;                              // cond_'s, which have no modulation
  Linear x_in_, txt_in_, t1_, t2_, last_, last_mod_, sig_embed_;
  Linear ada_;                                // run_'s modulations stacked: rows [l * 4D, (l + 1) * 4D)
  DBuf txt_norm_, sig_norm_;
  DBuf x_pad_, txt_pad_, sig_pad_;            // [pad][D] fp32: the padding token, repeated
  datapath::UnitStack stack_{"Z-Image blocks"}, cstack_{"Z-Image text refiner"};
  std::map<std::string, ZMod> mods_;
};

}  // namespace korat
