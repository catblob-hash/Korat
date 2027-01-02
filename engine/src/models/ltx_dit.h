// The audio-video transformer of LTX-2, 2.3 and 2.5: 48 blocks of two streams (picture 4096 wide, 32 heads of 128; sound 2048, 32 of 64).
// A block: each stream's self-attention and cross-attention to its own text rows, then picture <- sound and sound <- picture (both from
// the rows before either, heads of 64), then a GELU feed-forward each. RMSNorms without weights, scale / shift / gate from the time plus a
// table a block. The q / k norms run over the whole width, the rotation differs from head to head (arch/ltx.h), 2.3 and 2.5 have a
// gate a head on every attention. Every size comes from the file; the original names and diffusers' are both read.
// Text: what the text encoder's connectors give, a row set for each stream (LtxText); 2.0's caption projections run here.
#pragma once
#include <algorithm>
#include <map>
#include <string>
#include <vector>
#include "models/step_cache.h"
#include "arch/ltx.h"
#include "models/layers.h"
#include "models/lora_files.h"
#include "runtime/datapath/stack.h"

namespace korat {

// The rows both streams attend to, a prompt each: the output of the connectors, every row counts (2.3 / 2.5: registers behind the prompt)
struct LtxText {
  int L = 0;
  DBuf v, a;                 // [L][text width] bf16; prepare_text: at the streams' widths
  size_t bytes() const { return v.size() + a.size(); }
};

// The rotation of a kind of rows: LtxEpi::rope and ax
struct LtxRope {
  DBuf tab, ax;
  size_t bytes() const { return tab.size() + ax.size(); }
};
// Tokens on a grid of their own: the video to make (the first clip of a job), and behind it the pictures and videos it goes by (ltx-core conditioning/types)
struct LtxClip {
  int f = 0, h = 0, w = 0;
  std::vector<float> t;      // the middle of each frame, seconds (LtxDiT::times and others)
  int space = 1;             // a token stands for this many of the video's a side (a guide made smaller: reference_downscale_factor)
  float y0 = 0, x0 = 0;      // where its first place begins, pixels of the video (a tile of it)
  bool key = false;          // every frame is a keyframe slot: one picture frame the model makes (2.5's keyframe vector). (The first clip's first frame always is one)
  // How far a token is the sampler's: 1 altogether, 0 given and clean; its time is mask x sigma. One number, one a frame or one a token
  std::vector<float> mask{1.f};
  int rows() const { return f * h * w; }
  float mask_at(int i) const { return mask.size() == 1 ? mask[0] : mask.size() == (size_t)f ? mask[i / (h * w)] : mask[i]; }

  // the first clip on that has less than 1 the clips do not see each other
  std::vector<float> attention{1.f};
  bool dim() const { return attention.size() != 1 || attention[0] != 1.f; }
};
// Sound tokens: the video's own (LtxDiT::audio_tokens), or a voice to go by behind them
struct LtxSound {
  std::vector<float> t;      // middles, seconds
  std::vector<float> mask{1.f};
  int rows() const { return (int)t.size(); }
  float mask_at(int i) const { return mask.size() == 1 ? mask[0] : mask[i]; }
};
// What the tokens' places decide. The network has the rows of one time side by side: its row r is token order[r] of the clips one behind the other
struct LtxGrid {
  struct Run { int r0, n; float mask; };
  int M = 0, N = 0;                            // rows of the two streams (0: the stream is not there)
  std::vector<int> order, a_order;             // (empty: as they come)
  std::vector<Run> runs, a_runs;
  std::vector<std::pair<int, int>> keys;       // rows with the keyframe vector: first, how many
  // Where clips have an attention of their own: the picture's rows [r0, r0 + n) look at its keys by this table (kern::attn_bias_table: for bf16 keys, for int8 ones)
  struct Look { int r0, n; DBuf tab[2]; };
  std::vector<Look> looks;
  LtxRope v, a, cv, ca;      // self-attentions; the attentions between the streams, by time alone
  int rows() const { return M; }
  size_t bytes() const { return v.bytes() + a.bytes() + cv.bytes() + ca.bytes(); }
};

class LtxDiT {
 public:
  static constexpr int HD = 128, HA = 64;    // head dims: the picture's; the sound's and both attentions between the streams

  static bool is_ltx(const SafeTensors& st);
  // loras: on every linear of the model, under the names of the original files, of diffusers and of the trainers (models/lora_files.h). Added to the weights as they are
  // read, with one rounding, whatever they are stored as then (SafeTensors::change: no cost in a step); on blocks that stay in the 8 bits or fewer they are stored in, up
  // to rank kTail, and on GGUF files a tail of the products, which rounds nothing away. Another set is another load
  // sound_only: the sound's half of the blocks alone (a seventh of the weights), for jobs without pictures
  void load(const std::string& path, const WConv& conv = {}, size_t reserve = size_t(2) << 30, int rows = 0, const std::vector<LoraSpec>& loras = {}, bool sound_only = false);
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_; }
  int width() const { return D_; }
  int audio_width() const { return A_; }
  int text_dim() const { return td_; }       // width of the text rows prepare_text takes, and of the sound's
  int audio_text_dim() const { return ta_; }
  int channels() const { return cv_; }
  int audio_channels() const { return ca_; }
  int layers() const { return L_; }
  bool sound_only() const { return sound_only_; }
  bool gated() const { return gated_; }      // 2.3 on
  bool keyframe_vector() const { return !kf_.empty(); }  // 2.5
  int stg_block() const { return gated_ ? 28 : 29; }     // the official choice of the block that is perturbed
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }
  // Buffers besides the slots while streamed blocks are read from the model file (weights().n_file()) and not as they lie there: two blocks and, where they
  // are converted, the rows they are made of. Later they come from RAM or the spill file
  size_t reread_room() const { return reread_; }
  // ... and what LoRAs beside the weights need for a pass of so many rows: those in bf16 (the feed-forward's hidden ones too), their products with A, the projections' rows
  size_t tail_room(int rows) const { return tails_.empty() ? 0 : (size_t)rows * (D_ * 10 + tail_rank_ * 2) + (size_t)std::min(rows, 8192) * D_ * 8; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  const std::vector<LoraSpec>& loras() const { return loras_; }
  WT weight_type() const { return blocks_.empty() ? WT::BF16 : blocks_[0].v.up.wt; }
  WT native_act() const { return blocks_.empty() ? WT::BF16 : act_for(blocks_[0].v.up.wt, WT::BF16); }
  void set_act(const BlockActs& a) { act_ = a; }
  void set_attn8(bool on) { attn8_ = on; }   // int8 Q.K in the picture's attentions (heads of 64 stay bf16)
  std::string mode_desc() const;

  // sound tokens beside `frames` pixel frames
  static int audio_tokens(int frames, float fps) { return (int)lrintf((float)frames / fps * 25.f); }
  // the middles of a video's frames in seconds: the first latent frame is one picture frame, the others eight each
  static std::vector<float> times(int f, float fps);
  static std::vector<float> audio_times(int n);
  void prepare_grid(const std::vector<LtxClip>& clips, const std::vector<LtxSound>& sounds, LtxGrid& g) const;
  void prepare_grid(int f, int h, int w, int na, float fps, LtxGrid& g) const;  // a video of its own and its sound
  // video, audio: [L][text_dim], [L][audio_text_dim] fp32
  void prepare_text(const float* video, const float* audio, int L, LtxText& t);
  // the vectors of these times (sigma * 1000), ahead of the steps: the modulation's weights (0.7 GB) are only on the card meanwhile
  void prepare_times(const std::vector<float>& t);

  // One evaluation of a step. stg, stg_a: in these blocks (bit l: block l) the picture's (the sound's) self-attention gives its values instead; cross: the
  // streams see each other
  struct Pass {
    const LtxText* text = nullptr;
    uint64_t stg = 0, stg_a = 0;
    bool cross = true;
    float* v = nullptr;      // [M][channels] fp32 (null: not wanted)
    float* a = nullptr;      // [N][audio_channels]
  };
  // x, a: fp32 tokens (one latent place each) in the grid's order. t = sigma * 1000. still_v, still_a: the stream is given as a whole ("frozen" in ltx-core): not
  // only its tokens are at time 0, but the prompt's scales and the other stream's gates go by 0 as well. All passes go through a block before the next one is fetched
  void forward(const float* x, const float* a, float t, const LtxGrid& g, const std::vector<Pass>& passes, bool still_v = false, bool still_a = false,
               StepCache* cache = nullptr);  // cache: the step cache of this grid; its passes by their place in `passes`
  // The scales and shifts of the attentions between the streams go by a token's own time (ltx-core since 1.1, 2026-07) or by the pass's (its first releases,
  // diffusers): only a given picture's tokens differ. The gates go by the other stream's time in both
  void set_cross_own_time(bool on) { cross_own_ = on; }

 private:
  struct Attn {                              // a stream's q side ...
    Linear q, gate, out;                     // self-attention: q | k | v in q
    DBuf qn, kn;
    Linear kv;                               // ... and the keys it reads from other rows, k | v
  };
  struct Stream {
    Attn self, text, cross;                  // cross: this stream's q, the other's rows as kv
    Linear up, down;
  };
  struct Block {
    Stream v, a;
    std::vector<float> tv, ta;               // [R][D], [R][A]: the tables in Vec's order
  };
  // the vectors of a stream in a block. 1 + scale where a scale stands
  enum Vec { ShSelf, ScSelf, GSelf, ShFF, ScFF, GFF, ShText, ScText, GText, ShKV, ScKV, ScA2V, ShA2V, ScV2A, ShV2A, GCross, R };
  struct Temb { std::vector<float> v, a, ev, ea; };  // [R][D], [R][A] without the blocks' tables; the heads' [D], [A]
  struct Mod { DBuf v, a, hv, ha; };         // [L][R][D], [L][R][A]; [2][D], [2][A]: 1 + scale, shift
  struct Seg { int r0, n; const Mod* m; };
  bool here(bool audio) const { return audio || !sound_only_; }
  struct Keys;
  struct Query;
  struct Work;

  std::string nm(const std::string& original) const;  // the file's name of a tensor
  static constexpr int kTail = 128;
  struct Tail { std::shared_ptr<SafeTensors> from; std::string a, b; int r = 0; float scale = 1.f; };
  void read_loras(const SafeTensors& st);             // loras_ -> changes_, tails_
  void change(SafeTensors& st) const;                 // changes_ onto the file's linears
  std::vector<float> changed(const SafeTensors& st, const std::string& linear) const;  // a linear's weight in fp32, with them
  Linear small(const SafeTensors& st, const std::string& linear) const;                // one outside the blocks, bf16
  void attach(Linear& l, const std::vector<std::string>& names) const;                 // tails_ onto a linear of these stacked ones
  const Mod& mod_for(float t);
  void project(const Linear& l, const QAct& qa, int M, int hd, int H, int Hk, const Attn& w, const LtxRope* r, Work& k, Query* q, Keys* keys, int Mq);
  void attend(int hd, int H, int M, const Query& q, const Keys& keys, Work& k, const DBuf& o, kern::Layout fo, const std::vector<LtxGrid::Look>* looks = nullptr);
  void gates(bf16_t* o, int64_t ldo, kern::Layout fo, int M, int H, int hd, Work& k);
  bool shares(const Linear& gate, const Linear& beside, WT act) const;
  void gate(const Linear& g, const Linear& beside, const QAct& same, int M, int H, Work& k, WT act);

  bool loaded_ = false, attn8_ = false, gated_ = false, diffusers_ = false, prompt_time_ = false;
  std::string pre_;
  int D_ = 0, A_ = 0, L_ = 0, td_ = 0, ta_ = 0, cv_ = 0, ca_ = 0;
  BlockActs act_ = WT::BF16;
  DBuf pw_, pb_, aw_, ab_;                   // the inputs' projections, fp32
  Linear cap_v1_, cap_v2_, cap_a1_, cap_a2_; // 2.0
  Linear head_v_, head_a_;
  std::vector<float> hv_, ha_, kf_;          // [2][D], [2][A]; [D]
  DBuf kfb_;
  std::vector<Block> blocks_;
  size_t reread_ = 0;
  datapath::UnitStack stack_{"LTX DiT"};
  std::map<float, Temb> temb_;
  std::map<float, Mod> mods_;
  std::string path_;
  WConv conv_;
  std::vector<LoraSpec> loras_;
  std::vector<std::pair<std::string, SafeTensors::Adapter>> changes_;
  std::map<std::string, std::vector<Tail>> tails_;   // by the file's name of the linear
  size_t tail_bytes_ = 0;
  int tail_rank_ = 0;
  bool cross_own_ = false, sound_only_ = false;
  size_t bytes_ = 0;
};

}  // namespace korat
