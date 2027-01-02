// The vision transformer the vision models share (SAM 3, DINOv3, CLIP) and the towers in front of language models
// (llm/tower.h): pre-norm blocks with LayerNorm or RMSNorm, q / k / v with or without bias, optional layer scale, GELU feed-forward, SwiGLU or GEGLU,
// bidirectional attention over all rows or over a range of rows each.
// The model around it makes the token rows (patch embedding, class token, position grid) and says what a picture size decides
// (VitSeq); it runs the blocks in pieces and reads the rows between them (taps). Sizes come from the file, the heads from the
// model. A block is 7 launches: norm, [q | k | v] with q's and k's norm and rotation and V transposed, attention, projection, norm, up with
// its activation, down (heads of other widths than 64 and formats the hand-written GEMM does not read: up to 9).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "arch/tower.h"
#include "device/gpu.h"
#include "models/layers.h"
#include "runtime/datapath/stack.h"

namespace korat {

// Where a checkpoint keeps a block's tensors: `block` + number + "." + the names below (linears without ".weight")
struct VitNames {
  std::string block;                   // e.g. "encoder.layer."
  std::string norm1, norm2;
  std::vector<std::string> qkv;        // one fused [q | k | v], the three, or more pieces in that order (llm/tower_more.cpp: heads of k and v that serve several of q)
  std::string out;
  std::vector<std::string> up;         // GELU: one; SwiGLU: the gate and the up projection, or one with [gate; up]; empty: the block is its attention alone
  std::string down;
  std::string scale1, scale2;          // layer scales, whole tensor names (empty: none)
  std::string qnorm, knorm;            // RMSNorms of q and k a head; only the blocks that have them (empty: none)
};

struct VitShape {
  int heads = 0;
  bool swiglu = false;
  float eps = 1e-6f;                   // of the blocks' LayerNorms
  bool k_bias = true;                  // false: the file's bias of k counts as 0 (DINOv3's bias_mask)
  bool quick = false;                  // x sigmoid(1.702 x) for the GELU (CLIP)
  bool tanh = false;                   // the GELU's tanh form (SigLIP, Qwen3-VL)
  bool rms = false;                    // RMSNorms without bias in place of the LayerNorms
  bool silu = false;                   // SiLU for the GELU
  bool enc_ring = false;               // heads of 128: the encoders' ring (sched::enc_attn)
  float qk_eps = 1e-5f;                // of q's and k's norms
};

// The values of a head (D of them) that a RoPE turns together, each pair by an angle of its own
enum class Turn {
  Pairs,                               // (2 i, 2 i + 1)
  Halves,                              // (i, i + D / 2)
  Axes                                 // (i, i + D / 4) in each half of the head: a half an axis
};
// What a picture (clip) size decides, kept between pictures of the same size
struct VitSeq {
  int M = 0;                           // rows
  Turn turn = Turn::Pairs;
  DBuf rope;                           // [M][D / 2] (cos, sin), pairs in order (Axes: the first axis', then the second's); empty: none
  DBuf wide;                           // Pairs: the same table as often as it fits 128 dims
  DBuf still;                          // heads of 72 without a RoPE: angles of 0 (tower_turn takes a table always)
  DBuf lo, hi;                         // [M] int: the keys a row attends to, [lo, hi); empty: all
  size_t bytes() const { return rope.size() + wide.size() + still.size() + lo.size() + hi.size(); }
};

class Vit {
 public:
  // how many blocks `names` has in the file
  static int count(const SafeTensors& st, const VitNames& names);

  // reserve: device bytes to leave free; blocks that do not fit are streamed from RAM
  void load(std::shared_ptr<const SafeTensors> st, const VitNames& names, const VitShape& shape, const StagePrec& prec, size_t reserve,
            const char* what);
  void unload();
  int dim() const { return D_; }
  int heads() const { return H_; }
  int head_dim() const { return D_ / H_; }
  int hidden() const { return F_; }
  int layers() const { return (int)blocks_.size(); }
  int streamed_blocks() const { return stack_.n_streamed(); }
  void free_slots() { stack_.ws().release_slots(); }  // (between passes)
  datapath::WeightStream& weights() { return stack_.ws(); }
  size_t bytes() const;
  std::string mode_desc() const;

  // row stride of the token rows (rows of a multiple of 4 KiB collide in the caches)
  int64_t ldx() const { return D_ + (D_ % 1024 ? 0 : 32); }
  int64_t ldq() const { return D_ + (D_ % 1024 || device::nvidia() ? 0 : 64); }  // of q's and k's (NVIDIA's attention reads rows without gaps)
  // a sequence of M rows; rope: [M][head dim] (cos, sin), a column each, for neighbouring pairs (empty: no RoPE); lo / hi: [M] (empty: all)
  VitSeq seq(int M, const std::vector<float>& rope = {}, const std::vector<int>& lo = {}, const std::vector<int>& hi = {}) const;
  // ... with the table as VitSeq::rope has it
  VitSeq seq(int M, Turn turn, const std::vector<float>& rope, const std::vector<int>& lo = {}, const std::vector<int>& hi = {}) const;

  struct Work {
    QAct qa, qh;
    DBuf q, k, vt, ss, o, h, qkv, v;
    int M = 0;
    const void* hclean = nullptr;      // h as room_h left it, with zeros behind the feed-forward's width
    kern::Layout hl = kern::Layout::Rows;
    int64_t hld = 0;
  };
  // blocks [i0, i1) on the token rows x [M][ldx()] fp32, in place
  void run(float* x, const VitSeq& s, int i0, int i1, Work& w);
  // block i's layer scales (gates that change from call to call: the token refiners in front of a DiT)
  void set_scales(int i, const std::vector<float>& s1, const std::vector<float>& s2);

 private:
  struct Block {
    Linear qkv, out, up, down;
    DBuf n1w, n1b, n2w, n2b, s1, s2, qw, kw;
  };
  void attention(const Block& B, float* x, const VitSeq& s, Work& w);
  void feed_forward(const Block& B, float* x, int M, Work& w);
  void room_h(Work& w, size_t bytes, kern::Layout l, int64_t ld);
  kern::Layout back_layout(const Block& B, WT act) const;
  // [q | k | v] as rows, then arch/tower.h; qa null: the rows are in w.qkv already
  void project(const Block& B, const QAct* qa, int M, const VitSeq& s, Work& w, bf16_t* k, bf16_t* vt, int64_t capv);

  int D_ = 0, H_ = 0, F_ = 0, FK_ = 0;  // FK_: F_ as the second linear of a feed-forward has it
  bool enc_ring_ = false, swiglu_ = false, quick_ = false, tanh_ = false, rms_ = false;
  float eps_ = 1e-6f, qk_eps_ = 1e-5f;
  StagePrec prec_;
  std::vector<Block> blocks_;
  DBuf ones_;
  datapath::UnitStack stack_{"ViT"};
};

// A LayerNorm outside the blocks (final norm, a tap's)
struct VitNorm {
  DBuf w, b;
  float eps = 1e-6f;
  void load(const SafeTensors& st, const std::string& prefix, float e);
  // rows x [M][ldx] fp32 -> y [M][ldy] bf16
  void run(const float* x, int64_t ldx, int M, int D, bf16_t* y, int64_t ldy) const;
};

// ... whose result stays in fp32
struct Norm32 {
  DBuf w, b;
  float eps = 1e-5f;
  void load(const SafeTensors& st, const std::string& name, float e);
  void run(const float* x, int64_t ldx, int M, int D, float* y, int64_t ldy) const;
};

// The patch embedding: a convolution whose kernel is its stride, as a linear on whole patches. Weights in fp32, the pixels as they
// come. Rows are ordered (frame, row, column, channel), so a patch is t * p runs of p pixels
struct VitPatch {
  int D = 0, t = 1, p = 0;
  int K() const { return t * p * p * 3; }
  DBuf w, b;                           // b: where the file has one
  void load(const SafeTensors& st, const std::string& prefix);  // [D, 3, p, p] or [D, 3, t, p, p]
  // px: fp32 [T][H][W][3], T a multiple of t, H and W of p -> out [T/t * H/p * W/p][ldo] fp32; add: onto what is there (positions)
  void run(const float* px, int T, int H, int W, float* out, int64_t ldo, bool add = false) const;
};

// The class token, registers and learned positions, [1 + n n][D]: the rows a picture of h x w patches starts from. The registers stand
// between the class row and the patches and have no position
struct VitGrid {
  int D = 0, n = 0;                    // n 0: no positions
  std::vector<float> cls, pos, regs;
  void load(const SafeTensors& st, const std::string& cls_name, const std::string& pos_name, const std::string& regs_name = "");
  int special() const { return 1 + (D ? (int)regs.size() / D : 0); }  // the rows before the patches
  // [special + h w][ldx] fp32: class token + its position, registers, the positions of the patches; kept for the next picture of this size. With positions: h = w = n
  const DBuf& rows(int h, int w, int64_t ldx);

 private:
  DBuf rows_;
  int h_ = 0, w_ = 0;
};

}  // namespace korat
