// ControlNets of Z-Image: alibaba-pai's Z-Image(-Turbo)-Fun-Controlnet-Union 1.0, 2.0, 2.1, -lite, -Tile and files of their form (neuralvfx SAM), after
// VideoX-Fun's ZImageControlTransformer2DModel. A stream of copies of the DiT's own blocks beside it, with its time embedding and rotation:
//  * a token is given 64 values (1.0: the control picture's latent) or 132 (a pixel of the 2x2 patch: its 16 | kept or not | 16 of the picture whose
//    parts are kept); through a linear, padded with the DiT's padding token;
//  * beside the image's refiner blocks: 1.0's two plain blocks over those rows alone; later ones start from before_proj(rows) + the image's embedded rows,
//    and after_proj(stream) x strength joins the image's rows behind refiner blocks 0 and 1. 2.0 runs its main blocks here (the published weights were
//    trained so): all 15, the first two skips used;
//  * beside the blocks: [stream | text] through before_proj + the DiT's rows, then block n's skip joins behind the DiT's block n * 30 / blocks.
#pragma once
#include <map>
#include "models/sandwich_dit.h"

namespace korat {

class ZImageControl : public SandwichDiT {
 public:
  static constexpr int WIDE = 132, PADDED = 192;  // values a token is given (all but 1.0), and with zeros behind them (whole K tiles)
  static bool is_control(const SafeTensors& st);
  const char* family() const override { return "zimage-control"; }
  const char* title() const override { return "Z-Image ControlNet"; }
  void load(const std::string& path, const WConv& conv, size_t reserve, int rows) override;
  void unload() override;
  void forward(const Item&) override { FAIL("%s runs beside its DiT", title()); }
  int channels() const override { return in_.K; }  // values a token is given, as control_cells makes them
  int dim() const override { return D_; }
  int layers() const override { return (int)run_.size(); }
  std::vector<datapath::UnitStack*> stacks() override { return {&stack_}; }
  WT weight_type() const override { return run_.empty() ? WT::BF16 : run_.back().gate_up.wt; }

  // given [T][channels()] fp32 (device) -> [I, D] fp32 rows of the image, the padding token (repeated: `pad`) behind the first T
  DBuf rows(const float* given, int T, int I, const DBuf& pad) const;

  struct Stream {  // of one evaluation
    ZImageControl* net = nullptr;
    const DBuf* given = nullptr;
    const Mod* m = nullptr;
    int I = 0, M = 0;
    DBuf c;         // [M, D] fp32 (the image's rows first)
    DBuf gate;      // strength, D times
    int skip = -1;  // the block (of run_) whose skip join() adds, -1: none
    int next = 0;   // the main block that runs next
  };
  // e: the DiT's time embedding (its 256 values); I rows of the image, M in all
  Stream start(const DBuf& given, float strength, float sigma, const std::vector<float>& e, int I, int M);
  void refine_start(Stream& s, const float* x, const float* cs, Work& w);
  bool refine(Stream& s, int l, const float* cs, Work& w);      // beside the image's refiner block l; whether join() has something behind it
  void refine_end(Stream& s, const float* cs, Work& w);
  void enter(Stream& s, const float* x, const float* text, Work& w);
  bool beside(int l, int n) const { return l % (n / main_) == 0 && l / (n / main_) < main_; }  // a skip joins behind block l of the DiT's n
  void step(Stream& s, int l, int n, const float* cs, Work& w);  // beside block l
  void join(Stream& s, float* x, int M, Work& w);                // x += the skip

 private:
  void run(Stream& s, int b0, int b1, int M, const float* cs, Work& w);
  void add(const Linear& lin, const float* c, int M, float* x, const DBuf* gate, Work& w);  // x += (gate) lin(c)
  Linear in_, before_ref_, before_;
  Linear ada_;                    // run_'s modulations stacked, as ZImageDiT's
  std::vector<Block> run_;        // the image's refiner blocks (nref_), then the main ones (main_)
  std::vector<Linear> after_;
  int nref_ = 0, main_ = 0;
  bool plain_ = false;            // 1.0
  bool twice_ = false;            // 2.0
  Norms norms_;
  std::map<std::string, Mod> mods_;
  datapath::UnitStack stack_{"Z-Image ControlNet blocks"};
};

}  // namespace korat
