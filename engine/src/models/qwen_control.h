// ControlNet of Qwen-Image 2.1 (alibaba-pai Qwen-Image-2.1-Fun-Controlnet-Union, after VideoX-Fun's QwenImage21ControlTransformer2DModel): copies of
// some of the transformer's blocks beside it. Their stream starts as the model's embedded rows plus before_proj of what the net is given (zeros for the
// text's and the references' rows), runs through them with the model's modulation, rotation and attention (the prefix's rows see the prefix alone, so
// its keys are kept over the steps as the model's own are: QwenImageDiT::run_controlled), and after block n after_proj(stream) x strength joins the
// model's rows behind their block n * 32 / blocks. A token is given 129 values: the control picture's latent (64), whether it is kept (1 = kept,
// 0 = made anew), the latent of the picture whose parts are kept, the others grey (64); zeros for what there is not.
// Files: the makers' (gate_layer, proj) and ComfyUI's repacks (gate_up; bf16, int8 convrot).
#pragma once
#include <memory>
#include <string>
#include "models/qwen_dit.h"

namespace korat {

class QwenControl {
 public:
  static constexpr int CIN = 129, CPAD = 192;  // values a token is given, and with zeros behind them (whole K tiles)
  static bool is_control(const SafeTensors& st);
  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  WT weight_type() const { return net_.b.empty() ? WT::BF16 : net_.b[0].gate_up.wt; }
  datapath::WeightStream& weights() { return net_.stack.ws(); }
  int blocks() const { return (int)net_.b.size(); }
  QwenBlocks& net() { return net_; }
  // before_proj(control_img_in(given)) of a target's rows given [T][CPAD] fp32 (device): [T][4096] bf16, the same in every step
  DBuf embed(const float* given, int T) const;
  // the stream's first rows: x [M][4096] fp32 += those rows, or (null) what before_proj makes of zeros
  void enter(float* x, int M, const DBuf* rows) const;

 private:
  bool loaded_ = false;
  std::string path_;
  WConv conv_;
  size_t bytes_ = 0;
  Linear in_, before_;
  std::vector<uint16_t> zero_;  // before_proj's bias
  QwenBlocks net_{"Qwen-Image ControlNet"};
};

}  // namespace korat
