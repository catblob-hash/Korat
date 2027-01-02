// SAM 3 / SAM 3.1 (Meta, "Segment Anything with Concepts"): every object of a picture that fits a few words or example boxes, as masks with scores; and the
// SAM 2 way, one object from clicks or a box. A vision transformer (models/vit.h; patches of 14 on 1008 x 1008, windows of 24 x 24 but in four global
// layers, 2D RoPE) with a feature pyramid each for the detector and for the clicks; the detector is a DETR: a CLIP-like text encoder,
// an encoder for boxes and points, six fusion layers, six decoder layers of 200 queries and a presence token, whose attention to the picture is
// biased by the distance to each query's box, and a mask head. Checkpoints: the original .pt files, transformers' `sam3_video` file (what
// facebook/sam3 has) and its detector alone. The video tracker: models/sam3_video.h.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/sam3_click.h"
#include "models/vit.h"
#include "runtime/datapath/pinned.h"

namespace korat {

namespace sam3 { struct ManyNet; }

class Sam3 {
 public:
  static bool is_sam3(const std::string& path);

  struct Options {
    int size = 1008;               // of the picture the model sees, both sides
    int window = 24;
    std::vector<int> global;       // the layers that attend to the whole picture; empty: every eighth, as the official model
  };
  // what a config.json beside the file says (the files themselves do not name the global layers)
  static Options options_for(const std::string& path);
  // prec: of the two encoders; everything behind them is bf16. words: with the detector; clicks: with the interactive head and its pyramid
  struct Parts { bool words = true, clicks = true; };
  void load(const std::string& path, const StagePrec& prec, size_t reserve, const Options& opt, const Parts& parts);
  void load(const std::string& path, const StagePrec& prec = {}, size_t reserve = size_t(2) << 30) { load(path, prec, reserve, options_for(path), {}); }
  void unload();
  bool loaded() const { return vit_->layers() > 0; }
  bool multiplex() const { return f_.multiplex; }  // SAM 3.1
  size_t bytes() const;
  std::string mode_desc() const { return vit_->mode_desc(); }
  int size() const { return opt_.size; }

  // 8-bit RGB -> [size][size][3], as the official code: resized to the square (its aspect is not kept), (v / 255 - 0.5) / 0.5
  std::vector<float> preprocess(const uint8_t* rgb, int W, int H) const;

  // ---- a picture ----
  // what the encoder makes of it; any number of prompts work on it
  struct Picture {
    int W = 0, H = 0;              // its own size
    sam3::Map follow[3];              // SAM 3.1: the pyramid of its video tracker, the finer ones as its decoder reads them (SAM 3's tracker reads the clicks')
    sam3::Map map;                    // ... and the encoder's map, for add_clicks()
    sam3::Map words[3], clicks[3];    // the pyramids: 4, 2 and 1 times the grid of patches (empty: not asked for); the clicks' finer ones as
                                   // their decoder reads them, 32 and 64 channels
  };
  // follow: with what the model's video tracker reads
  Picture look(const float* px, bool words = true, bool clicks = false, bool follow = false);
  void add_clicks(Picture& p) const;  // the clicks' pyramid, where `follow` alone was asked for
  Picture look(const uint8_t* rgb, int W, int H, bool words = true, bool clicks = false);

  // ---- words and examples ----
  struct Box { float cx = 0, cy = 0, w = 0, h = 0; bool positive = true; };  // in 0 .. 1 of the picture
  struct Point { float x = 0, y = 0; bool positive = true; };
  struct Prompt {
    std::vector<int> tokens;       // CLIP's, with start and end (tokens_of); a prompt of boxes alone: the word "visual"
    std::vector<Box> boxes;        // examples: objects like this one (or not)
    std::vector<Point> points;
  };
  static constexpr int kStart = 49406, kEnd = 49407, kContext = 32;
  // a prompt's tokens from the tokenizer's plain ones: start, at most 30 of them, end
  static std::vector<int> tokens_of(const std::vector<int>& plain);

  struct Object {
    float score = 0;
    float box[4] = {};             // x0, y0, x1, y1 in pixels of the picture
    std::vector<uint8_t> mask;     // [H][W], 0 or 1
  };
  std::vector<Object> find(const Picture& p, const Prompt& q, float threshold = 0.5f);

  // ---- clicks ----
  // one object from points and / or a box, and the logits of an earlier answer to refine it
  struct Clicks {
    std::vector<Point> points;
    bool has_box = false;
    float box[4] = {};             // x0, y0, x1, y1 in 0 .. 1 of the picture
    std::vector<float> mask;       // an Answer's logits; empty: none
  };
  struct Answer {
    float score = 0;               // the overlap with the object that the model expects
    std::vector<float> logits;     // [288][288], to hand in again
    std::vector<uint8_t> mask;     // [H][W], 0 or 1
  };
  // several: three answers (part, whole, ...; for a single point), else the one. object: a logit, > 0: the object is there
  std::vector<Answer> click(const Picture& p, const Clicks& c, bool several, float* object = nullptr) const;
  // ... the decoder's answer as it is, masks on the device
  sam3::ClickHead::Out click_raw(const Picture& p, const Clicks& c) const;

  // ---- words, in two steps: the queries' scores and boxes, then masks of those wanted
  struct Found {
    int Q = 0;
    float presence = 0;            // logit: that the picture has any
    std::vector<float> logit;      // [Q] of each query
    std::vector<float> box;        // [Q][4] cx, cy, w, h in 0 .. 1
    DBuf hs;                       // [Q][256] bf16
    sam3::Map pixels;                 // the mask head's map, 4 times the grid
    float score(int q) const;      // the logit's and the presence's sigmoid
  };
  Found detect(const Picture& p, const Prompt& q);
  // the mask logits of queries `ids`: fp32 [pixels.H * W][stride]
  DBuf mask_logits(const Found& f, const std::vector<int>& ids, int& stride) const;
  // map c of such logits at the size of the picture: bilinear, > 0
  static std::vector<uint8_t> mask_of(const DBuf& logits, int stride, int c, int gh, int gw, int H, int W);
  // ... maps c .. c + n - 1
  static std::vector<std::vector<uint8_t>> masks_of(const DBuf& logits, int stride, int c, int n, int gh, int gw, int H, int W);

  // tests: called with every stage's rows (name, data on the device, rows, columns, row stride, bf16)
  using Dump = std::function<void(const std::string&, const void*, int, int, int64_t, bool)>;
  Dump dump;

 private:
  friend class Sam3Video;
  friend class Sam3Many;
  static constexpr int D = 256, kHeads = 8, kSide = 64;  // kSide: columns of the distances' rows (two of them used)
  struct GeoLayer { sam3::Norm n1, n2, n3; Linear qkv, o1, q, o2, up, down; };
  struct EncLayer { sam3::Norm n1, n2, n3; Linear qk, v, o1, q, o2, up, down; };
  struct DecLayer { sam3::Norm self, text, vision, mlp; Linear qk, v, o1, tq, to, mq, mo; DBuf w1, b1, w2, b2; };

  void clicks_level(Picture& p, int i, const sam3::Map& map) const;
  void load_words(const SafeTensors& st, const std::shared_ptr<SafeTensors>& stp, const StagePrec& prec, size_t reserve);
  void show(const std::string& n, const DBuf& x, int M, int d, int64_t ld, bool bf) const { if (dump) dump(n, x.get(), M, d, ld, bf); }
  void show(const std::string& n, const sam3::Map& m) const { show(n, m.x, m.H * m.W, m.C, m.Cp(), true); }
  void text(const std::vector<int>& tokens, bf16_t* out);
  void geometry(const Picture& p, const Prompt& q, bf16_t* out);
  DBuf fuse(const Picture& p, const DBuf& prompt, int P);
  void decode(const DBuf& mem, const DBuf& prompt, int P, DBuf& x, DBuf& hs, DBuf& box);
  sam3::Map mask_map(const Picture& p, DBuf& mem, const DBuf& prompt, int P);

  Options opt_;
  sam3::Format f_;
  std::shared_ptr<SafeTensors> st_;
  int gh_ = 0, gw_ = 0;                      // the grid of patches
  bool has_words_ = false, has_clicks_ = false;
  // the picture encoder. The token rows lie window by window, so that a window is a range of rows
  std::unique_ptr<Vit> vit_ = std::make_unique<Vit>();
  int patch_ = 0;
  DBuf patch_w_, start_;                     // the patch embedding [D][14 * 14 * 3]; the positions in the rows' order
  sam3::Norm pre_;
  // page-locked memory a picture's values are gathered in, and when the last ones had left it
  struct Stage {
    PinnedStage mem{"SAM 3's picture"};
    hipEvent_t sent = nullptr;
    ~Stage() { if (sent) { (void)hipEventSynchronize(sent); (void)hipEventDestroy(sent); } }
  };
  std::unique_ptr<Stage> stage_;
  std::vector<int> order_;                   // row -> patch (row * gw + column)
  DBuf back_;                                // patch -> row
  VitSeq windows_, whole_;
  sam3::Neck nw_, nc_;
  DBuf pos_;                                 // [gh gw][256] bf16
  sam3::ClickHead click_;
  std::vector<float> no_memory_;             // [256], added to the picture's rows where the tracker has no memories
  std::shared_ptr<sam3::ManyNet> many_;      // SAM 3.1's video tracker, loaded with the first clip
  const sam3::ManyNet& many();
  // the text encoder
  std::unique_ptr<Vit> clip_ = std::make_unique<Vit>();
  std::vector<float> tpos_;
  sam3::Norm tnorm_;
  Linear tproj_;
  std::vector<int> said_;                    // the last prompt's words and their rows: a clip asks for them again and again
  DBuf said_rows_;
  // boxes and points
  sam3::HostLinear box_xywh_, box_sine_, pt_xy_, pt_sine_;
  Linear box_pool_, pt_pool_;
  std::vector<float> label_, cls_;
  sam3::Norm gpre_, gnorm_, gout_;
  Linear gfinal_, gk_, gv_;
  std::vector<GeoLayer> geo_;
  bool has_points_ = false;
  // fusion, decoder, scores
  std::vector<EncLayer> enc_;
  std::vector<DecLayer> dec_;
  Linear enc_pkv_, dec_tkv_, dec_mk_, dec_mv_;  // keys and values of what does not change between the layers, all layers' in one linear
  int Q_ = 0;
  DBuf queries_, ref_;
  sam3::Norm dnorm_;
  sam3::Mlp box_head_, ref_head_, bias_x_, bias_y_, text_mlp_, mask_embed_;
  std::vector<float> pres_w_, pres_b_;
  sam3::HostMlp presence_;
  sam3::Norm tmlp_norm_;
  sam3::HostLinear text_proj_;
  Linear query_proj_;
  // the mask head
  sam3::Norm mnorm_;
  Linear mq_, mkv_, mo_, inst_;
  Conv mconv_[2];
  DBuf gnw_[2], gnb_[2];
};

}  // namespace korat
