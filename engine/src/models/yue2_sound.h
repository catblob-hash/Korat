

//   * rows [start | frames | end], start and end with zeros for values: linear 64 -> width, plus the time's row, plus a sinusoid of the row's number;
//   * the layers of a Qwen3 (RMSNorm, q / k norm, half-split RoPE, SwiGLU), 16 heads of 128 over 8 of keys. Every row sees all others and the whole token
//     sequence [prompt, score, codes, end of music]: the keys and values the first half left for it in the same layer, which stay the same over all steps;
//   * positions go on behind the tokens; the first half's final norm, linear width -> 64: noise - sound.
// A song longer than its context holds goes in runs of frames, each behind the prompt and its own codes alone (Yue2Sound::runs).
// Hum adapters (Mothersuperior/YuE2-hum-to-song): the latents of a sine that follows a voice, through a linear a place, added in front of some layers.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "arch/song.h"
#include "models/image_dit.h"
#include "models/yue2_file.h"
#include "runtime/datapath/pinned.h"

namespace korat {

class Yue2Sound : public ImageDiT {
 public:
  static constexpr int kLatent = 64, kContext = 24576;
  const char* family() const override { return "yue2"; }
  const char* title() const override { return "YuE2 (sound)"; }
  void load(const std::string& path, const WConv& conv, size_t reserve, int rows) override;
  void unload() override;
  void forward(const Item&) override { FAIL("internal: a song goes through Yue2Sound::velocity"); }
  int channels() const override { return kLatent; }
  int dim() const override { return D_; }
  int layers() const override { return (int)blocks_.size(); }
  std::vector<datapath::UnitStack*> stacks() override { return {&stack_}; }
  WT weight_type() const override { return blocks_.empty() ? WT::BF16 : blocks_.back().gate_up.wt; }

  // What the token half leaves behind: every layer's keys and values of the first n tokens, made while this half need not be loaded yet
  struct Tokens {
    int n = 0, layers = 0, heads = 0, kv_heads = 0;
    bool k8 = false, tiled = false;
    std::vector<KVTiles> t;           // the attention ring's tiles,
    std::vector<DBuf> k, v, sk;       // or plain matrices (k [n][heads 128], v^T [heads][128][vpad], int8: its scales)
    int vpad = 0;
    std::vector<PinnedBuf> host;             // each layer's in RAM instead, until back()
    bool parked = false;
    // room for n tokens of a model of this shape, for a song of so many frames. park: in RAM, a layer after the other
    Tokens(const Yue2Shape& s, int n, int frames, bool int8, bool park);
    void take(int layer, const kern::KvPages& kv, int slot);  // a layer's, from the language model's pages
    void back();                      // onto the card
    size_t bytes() const;

   private:
    void room(int layer);
  };

  // A run of frames behind its tokens. hum: [frames][64] (null: none)
  struct Run {
    std::shared_ptr<const Tokens> tok;
    int T = 0;
    DBuf cs, base;                    // RoPE rows; the rows' numbers as sinusoids, with what a hum adds to the first layer's input
    bool hummed = false;
    std::vector<std::pair<int, DBuf>> add, plain;  // what goes on in front of layer i with the hum, and without it
    DBuf base0;                       // base without the hum
  };
  std::shared_ptr<Run> run(std::shared_ptr<const Tokens> tok, int T, const std::vector<float>* hum = nullptr);
  // x, v [T][64] fp32 on the device; t: 1 noise .. 0 sound. no_hum: as if nobody had hummed (guidance)
  void velocity(const Run& r, const float* x, double t, float* v, bool no_hum = false);
  bool has_hum() const { return !hum_.empty(); }


  static std::vector<std::pair<int, int>> runs(int frames, int prompt);
  static double time_of(double t);    // as the model sees it: through a logit and a sigmoid of its own precision
  const Yue2Shape& shape() const { return s_; }

 protected:
  std::vector<Linear*> lora_linears() override;

 private:
  struct Block {
    Linear qkv, out, gate_up, down;
    DBuf n1, n2, qn, kn;
  };
  static std::vector<Linear*> lins(Block& b) { return {&b.qkv, &b.out, &b.gate_up, &b.down}; }
  void block(int l, float* x, int M, const float* cs, Work& w, const Tokens& tok);
  void set_small();                   // in_ and last_ from their rows on the host
  std::vector<float> hum_rows(int i, const std::vector<float>* hum, int T) const;
  bool place(const Yue2Module& m, LoraTarget& t);

 public:
  // LoRA files (yue2_lora), the parts of them that are this half's
  void set_adapters(const std::vector<LoraSpec>& loras);
  bool adapters_need_reload(const std::vector<LoraSpec>& loras) const { return merged_ && active_loras(loras) != specs_; }

 private:
  Yue2Shape s_;
  int D_ = 0, F_ = 0;
  std::vector<LoraSpec> specs_;       // set_adapters'
  bool merged_ = false;               // they are in the weights, some of them
  Heads heads_;
  std::vector<Block> blocks_;
  Linear in_, last_, t1_, t2_;
  struct Small { std::vector<float> w, b; int N = 0, K = 0; };
  Small in0_, last0_;                 // as published, without what adapters change
  std::vector<float> din_[2], dlast_[2];
  DBuf norm_;
  std::vector<uint16_t> pos_;         // the table of rows' numbers, as the file has it ([rows][D] bf16)
  struct Hum { int layer; std::vector<float> w, b; float s; };
  std::vector<Hum> hum_;
  datapath::UnitStack stack_{"YuE2 sound layers"};
};

}  // namespace korat
