// The vision encoders of the language models that see, one graph with options on models/vit.h: patches through a linear with their positions, transformer blocks, what
// makes one row for the language model of a block of patches.
//   Qwen3.5                24 x 1024 or 27 x 1152, learned positions 48 x 48 stretched over the picture, 2 x 2 patches side by side through two linears (Qwen3-VL's
//                          DeepStack: such rows of three more depths, which its first layers add)
//   Pixtral, Muse Glimmer  tower_more.cpp
// Pictures of any sizes go through together, each attending to itself: a picture's rows are the same bits alone or in company. Weights in bf16 unless the user chose
// another format (--vision W/A); patches, positions and what lies between the linears in fp32.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>
#include "models/vit.h"

namespace korat::llm {

// The encoders that differ from each other by such options alone (tower_more.cpp has the families and their names)
struct TowerMore {
  std::string family;             // "": none of them
  bool rms = false, swiglu = false;  // blocks of RMSNorm, of SwiGLU; else LayerNorm, GELU by erf
  float eps = 1e-5f, merge_eps = 1e-6f;
  bool merge_tanh = false;        // the merger's GELU by tanh, else by erf (Conv)
  // the pairs of a head: Even: all frequencies of the head, the even ones for the rows, the odd ones for the columns (Pixtral)
  // Wh: a half an axis, columns first (Muse)
  enum Turn { None, Even, Wh } turn = None;
  bool pairs = false;             // neighbours turn, not (i, i + D / 2)
  // learned positions, stretched with zeros outside the table. Turned: laid out as if the picture lay on its side (Muse Glimmer's first version: a square picture sees no difference); Upright: not so (1.5)
  enum Pos { NoPos, Turned, Upright } pos = NoPos;
  // Conv: a convolution over the patches behind their norm, then two linears; Adapter: three linears, the patches' values channel by channel, a GELU behind the first two, a norm without weights at the end
  enum Merge { Each, Conv, Adapter } merge = Each;
  int from = 0;                   // the first row's and column's number in the angles
  int window = 0;                 // patches a side of the windows that all blocks but `whole` see only (their rows lie together)
  std::vector<uint8_t> whole;
  int pool = 1;                   // a video's patches: the mean of pool x pool of them is one patch for the merger (Muse 1.5's video_compression_ratio 4: 2)
  std::string root, merger;       // where the file has them
};

struct TowerConfig {
  enum Kind { Qwen, More } kind = Qwen;
  TowerMore more;
  int dim = 0, heads = 0, layers = 0, ffn = 0, patch = 16;
  int steps = 1;                  // frames a patch (Qwen: 2; a picture is the same frame twice)
  int merge = 2;                  // patches a side of what becomes one row of the language model
  int side = 0;                   // of the learned positions
  int out = 0;                    // the language model's width
  double theta = 10000;
  std::vector<int> deep;          // blocks whose rows DeepStack takes
};
// Mistral's params.json of a model with pictures in the words of a config.json (anything else: as it is); the file beside a model's weights that says what it is
void mistral_config(nlohmann::json* j);
std::string config_beside(const std::string& dir);
// The encoder of a NemoChonk's GGUF file lies in one of its own beside it (mmproj-*.gguf): that file, and what it says in the words of a config.json ("": there is none, or the model is no such file)
std::string mmproj_beside(const std::string& model, nlohmann::json* j);
// one of the encoders of tower_more.cpp (top: config.json, v its vision part, t its text part); where the file has its tensors (false: it has none)
bool load_tower_more(const nlohmann::json& top, const nlohmann::json& v, const nlohmann::json& t, TowerConfig* c);
bool tower_more_names(const SafeTensors& st, TowerMore* m);
// of a model's config.json; false: it has no such encoder
bool load_tower_config(const std::string& config_path, TowerConfig* c);
bool load_tower_config(const nlohmann::json& top, const std::string& path, TowerConfig* c);  // ... of its contents (path: for what is said)

class Tower {
 public:
  // null: the model has none. In front of the language model, whose K / V pool takes what VRAM is free. `keep`: bytes to leave free: blocks that do not fit are read
  // from RAM for every pass
  // later: its configuration alone, no weights yet (`there`). opened: what is to be done to the file first (adapters)
  static std::unique_ptr<Tower> open(const std::string& model, const std::string& config, const StagePrec& prec, size_t keep, bool later = false, const std::function<void(SafeTensors&)>& opened = {});
  // ... of a configuration that is known, in the file that has it
  static std::unique_ptr<Tower> open(const std::string& file, const TowerConfig& c, const StagePrec& prec, size_t keep, bool later = false, const std::function<void(SafeTensors&)>& opened = {});
  bool there() const { return there_; }
  const TowerConfig& cfg() const { return c_; }
  size_t bytes() const;
  // a ceiling for the VRAM a pass over so many patches works in, with the two slots of an encoder whose blocks come from RAM; free_slots: gives those back until the next pass
  size_t work(int patches) const;
  void free_slots() { vit_.free_slots(); }
  int streamed() const { return vit_.streamed_blocks(); }
  std::string desc() const;

  struct Picture {                // pixels [steps or 1][h patch][w patch][3], normalised as the model's processor does it; h, w: patches
    int h = 0, w = 0, frames = 1;  // frames: 1 (a picture) or cfg().steps
    const float* px = nullptr;
  };
  struct Rows {                   // a picture's rows for the language model, gh x gw of them, and DeepStack's
    std::vector<uint16_t> rows;   // [gh gw][out] bf16
    std::vector<std::vector<uint16_t>> deep;
    int gh = 0, gw = 0;
  };
  std::pair<int, int> shape(int h, int w, int frames = 1) const { return {h / unit(frames), w / unit(frames)}; }  // the rows of such a picture, as lines of so many
  int unit(int frames = 1) const { return c_.merge * pool(frames); }  // patches a side that become one row
  std::vector<Rows> encode(const std::vector<Picture>& v);
  // every stage's rows to a caller (tests): name, picture, rows, columns, fp32 values; the patches in the order of the picture's rows
  std::function<void(const std::string&, int, int, int, const std::vector<float>&)> tap;

 private:
  struct Grid {                   // what a size decides: rows of the learned positions, the angles; kept for the next pictures of that size
    std::vector<float> pos, turn;
  };
  struct Part { int r0, n, pic; };  // a picture's rows in a pass: its patches from r0 on
  int pool(int frames) const { return frames > 1 ? c_.more.pool : 1; }
  std::shared_ptr<const Grid> grid(int h, int w, int frames);
  std::vector<int> order(int h, int w, int frames) const;                      // [h w]: the patch (row * w + column) of each row
  void pass(const std::vector<Picture>& v, size_t from, size_t to, std::vector<Rows>& out);
  VitSeq seq(const std::vector<Part>& parts, int M, const std::vector<float>& turn, const Vit& vit) const;
  VitSeq windows(const std::vector<Part>& parts, int M, const std::vector<float>& turn, const std::vector<Picture>& v) const;  // ... of blocks that see their window only
  // rows of `parts` at x -> the language model's (or DeepStack's `deep`-th), appended to `out`
  void merge(float* x, const std::vector<Part>& parts, int deep, const std::vector<Picture>& v, std::vector<Rows>& out);
  void see(const std::string& name, const float* x, const std::vector<Part>& parts);
  void load_more(std::shared_ptr<SafeTensors> st, size_t keep);               // tower_more.cpp
  void grid_more(Grid& g, const std::vector<int>& o, int h, int w) const;
  void merge_more(float* x, const std::vector<Part>& parts, int deep, const std::vector<Picture>& v, std::vector<Rows>& out);
  void norm_rows(const VitNorm& n, float* x, int M) const;                     // x = bf16(norm(x))

  bool there_ = true;
  TowerConfig c_;
  StagePrec prec_;
  Vit vit_;
  Vit::Work w_;
  DBuf patch_w_, patch_w1_, patch_b_;  // patches of `steps` frames; of one frame that stands for all
  std::vector<float> pos_;        // the learned positions
  std::map<std::vector<int>, std::shared_ptr<const Grid>> grids_;
  struct Merger { VitNorm norm; Linear a, b; };
  Merger last_;
  std::vector<Merger> deep_;
  Linear down_;                   // More: the merger's convolution, an adapter's first linear
  DBuf ones_;                     // ... the weights of a norm that has none
  VitNorm pre_;                   // ... the norm behind the patches
};

}  // namespace korat::llm
