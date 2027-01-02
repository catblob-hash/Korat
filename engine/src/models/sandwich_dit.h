// The DiT block of Lumina 2 and its descendants (Z-Image):
//   x += g1 * RMSNorm2(attention(RMSNorm1(x) * a1)),  x += g2 * RMSNorm4(SwiGLU(RMSNorm3(x) * a2)),
// no shift, no biases, per-head q / k RMSNorm, RoPE on interleaved pairs, grouped keys, a time's a = 1 + scale and g = tanh(gate) a
// block (blocks without modulation: 1).
#pragma once
#include "models/image_dit.h"

namespace korat {

class SandwichDiT : public ImageDiT {
 protected:
  struct Block {
    Linear qkv, out, gate_up, down;
    DBuf qn, kn;
  };
  struct Mod {            // of one time for blocks [0, n): [n][D] fp32 device, the norms' weights in them
    DBuf a1, g1, a2, g2;  // norm w * (1 + scale), tanh(gate) * post norm w: attention, MLP
  };
  struct Seg {            // rows of one time
    int r0, n;
    const Mod* m;
  };
  struct Norms {          // the weights of n blocks' four norms, host [n][D]
    std::vector<float> n1, n2, n3, n4;
    void clear() { n1.clear(); n2.clear(); n3.clear(); n4.clear(); }
  };
  static std::vector<Linear*> lins(Block& b) { return {&b.qkv, &b.out, &b.gate_up, &b.down}; }
  // mod: n blocks' rows [scale1, gate1, scale2, gate2] [n][4][D], as the block's linear gives them; null: no modulation
  static Mod make_mod(const Norms& w, const float* mod, int n, int D);
  // blocks [l0, l1) of `bs` over rows x [M, D], dumped as `what`<l>
  void run_blocks(std::vector<Block>& bs, datapath::UnitStack& stack, int l0, int l1, float* x, int M, const std::vector<Seg>& segs,
                  const float* cs, Work& w, const char* what);
  // the activation type of a stack's block: the first of its blocks may be none of the model's own (`first_`), other stacks' never are
  WT act_of(const datapath::UnitStack& stack, int l) const { return &stack == main_ && l >= first_ ? act_[l - first_] : act_.one; }
  const datapath::UnitStack* main_ = nullptr;
  int first_ = 0;
  int D_ = 3840, F_ = 10240;
  Heads heads_;
  float eps_ = 1e-5f;  // of the four norms
};

}  // namespace korat
