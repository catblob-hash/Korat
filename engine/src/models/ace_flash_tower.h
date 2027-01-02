// The transformer all networks of ACE-Music V1 Flash but its decoder are made of: Qwen3.5's layers (three with a Gated DeltaNet, one with gated attention of eight query heads of 256 on
// two key heads, a quarter of a head turned; SwiGLU) over one whole sequence that starts from nothing: no cache, no logits. Two ways to run it:
//   * causal: the two text encoders (24 layers of 1024);
//   * both ways: the DiT (24 of 2048). Every row sees every row in the attention; the Gated DeltaNet layers 1, 5, 9 .. go over the rows from the last to the first; and the last six
//     layers read 16 learned keys and values a head for the rows from `audio` on (arch/ace_flash.h refiner_read), with the mixer's own query: turned and normed, or behind
//     the convolution.

#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"
#include "runtime/datapath/stack.h"

namespace korat {

class FlashTower {
 public:
  explicit FlashTower(const char* what) : stack_(what), what_(what) {}
  // names: what stands in front of "layers.N."; reserve: device bytes to leave free; keep_ram: layers that do not fit stay in host memory (used on every pass)
  void load(const std::shared_ptr<SafeTensors>& st, const std::string& names, bool both_ways, const WConv& conv, size_t reserve, bool keep_ram, int rows);
  void unload();

  void adapt(const std::vector<LoraSpec>& loras);
  bool loaded() const { return !blocks_.empty(); }
  int width() const { return D_; }
  int layers() const { return (int)blocks_.size(); }
  void set_act(WT a) { act_ = a; }
  WT weight_type() const { return blocks_.empty() ? WT::BF16 : blocks_[0].down.wt; }
  size_t bytes() const { return bytes_; }
  int streamed() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }
  std::string mode_desc() const;
  static size_t work_bytes(int D, int F, int rows);  // of a pass
  // the residual [M][width()] fp32, in place; audio: the refiner's first row
  void run(DBuf& x, int M, int audio = -1);

 private:
  struct Block {
    bool scan = false;                 // a Gated DeltaNet
    Linear qkvz, ab;                   // [q k v z]; the two gates' inputs
    DBuf conv, A_log, dt, gnorm;
    Linear qkvg;                       // [q | k | v | output gate], the dims of a head's q and k in the order the rotation wants (perm)
    DBuf qn, kn;
    Linear o, gate_up, down;
    DBuf n1, n2;                       // RMSNorm weights, 1 + w
    DBuf rkey, rval; float rscale = 0.f;  // the refiner's, [16][2048] fp32
  };
  void mix_scan(const Block& B, int l, float* x, int M, bool back, int audio);
  void mix_attention(const Block& B, float* x, int M, int audio);
  void feed_forward(const Block& B, float* x, int M);
  void places(int M);
  std::vector<Linear*> linears(Block& B) const;
  void dump(int l, const float* x, int M, bool back) const;

  std::vector<Block> blocks_;
  datapath::UnitStack stack_;
  const char* what_;
  bool both_ = false;
  int D_ = 0, F_ = 0, n_scan_ = 0;
  std::shared_ptr<const std::vector<int>> qkvg_;  // the rows of [q_proj | k_proj | v_proj] in Block::qkvg
  float eps_ = 1e-6f;
  WT act_ = WT::BF16;
  size_t bytes_ = 0;
  // of a pass
  struct Work {
    QAct qa, qh;
    DBuf rows, ab, q, k, v, o, h, turned;
    DBuf dq, dk, pre, ring, state;     // the delta rule's
    DBuf cs, slot, pos, pages, hi, back;  // of `at` rows
    int at = 0;
  } w_;
};

}  // namespace korat
