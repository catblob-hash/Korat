// SAM 3's video tracker (SAM 2's way): objects given by clicks, a box or a painted mask on some frame are found again on every frame after it. What a
// frame leaves of an object: its map under the mask, 64 values a patch, and a pointer of 256 values; a new frame's rows attend to those of the frames with prompts
// (the four nearest) and of the last six on which the model was sure of the object, to up to 15 older pointers, and go to the decoder of the clicks.
// A stream: frames come one after the other, forwards; an object keeps at most 19 memories of 0.7 MB. This is SAM 3's own; SAM 3.1's works on
// buckets of 16 objects with other layers: models/sam3_many.h. Sam3Tracker is what the two have in common, sam3_tracker() makes the one a model has.
#pragma once
#include "models/sam3.h"

namespace korat {

class Sam3Tracker {
 public:
  virtual ~Sam3Tracker() = default;
  // m: loaded with its clicks; it has to outlive this
  virtual void load(Sam3& m) = 0;
  virtual bool loaded() const = 0;
  virtual size_t bytes() const = 0;

  struct Options {
    int frames = 0;                // the clip's length; 0: not known. (Below 16 it scales the pointers' distances)
    bool select = true;            // memories only of frames on which the object was seen (the official video model of SAM 3); false: of the last six whatever they show (SAM 3.1: always)
  };
  virtual void start(const Options& o) = 0;  // a new clip
  void start() { start(Options()); }

  struct Result {
    int id = 0;
    float object = 0;              // logit: > 0, the object is on this frame
    float overlap = 0;             // the mask's expected overlap with the object
    std::vector<uint8_t> mask;     // [H][W] of the frame, 0 or 1
  };
  // the next frame (Sam3::look with `follow`): where every object is on it
  virtual std::vector<Result> next(Sam3::Picture p) = 0;
  // prompts on the frame next() took last. A new id is a new object, known from here on; an old one is corrected, its last mask and the
  // clicks together (all of this frame's clicks, not only the new ones). SAM 3.1 takes the clicks alone where the object is new or first corrected on this frame
  virtual Result click(int id, const Sam3::Clicks& c) = 0;
  Result paint(int id, const uint8_t* mask, int W, int H);
  // several new objects at once, as the official video model takes a frame's new detections: where they overlap the later one has the place (SAM 3.1: none of them),
  // they share the choice of frames to remember, and a prompt for one of them later on makes that frame one with a prompt for all
  struct Painted { int id = 0, W = 0, H = 0; std::vector<uint8_t> mask; };
  virtual void paint(const std::vector<Painted>& p) = 0;
  virtual void drop(int id) = 0;
  virtual std::vector<int> ids() const = 0;
  int frame() const { return at_; }
  virtual std::vector<float> pointer(int id) const = 0;  // [256]: what the decoder says of an object on the current frame, to compare it with others
  virtual size_t kept() const = 0;             // bytes of the memories

  // ---- for a model on top that decides what is remembered (Sam3Follow): track() is next() without the memories, settle() makes them. Between the two the
  // objects' maps, logits [side^2] in the order of ids(), may be changed, and correct() gives objects' pointers from masks instead
  struct Carried { int id = 0; float object = 0, overlap = 0; };
  virtual std::vector<Carried> track(Sam3::Picture p) = 0;
  virtual int side() const = 0;
  virtual std::vector<float> maps() const = 0;
  virtual void correct(const std::vector<Painted>& p) = 0;
  // maps of which other objects cover more than 7 tenths count as hidden
  virtual void settle(const std::vector<float>& maps) = 0;

  // tests: every stage's rows, as Sam3::dump
  Sam3::Dump dump;

 protected:
  virtual Result shown(int id) const = 0;      // the object as it is on the current frame
  int at_ = -1;
  Sam3::Picture now_;
};
std::unique_ptr<Sam3Tracker> sam3_tracker(Sam3& m);  // loaded

class Sam3Video : public Sam3Tracker {
 public:
  using Sam3Tracker::start;
  using Sam3Tracker::paint;
  void load(Sam3& m) override;
  bool loaded() const override { return !layers_.empty(); }
  size_t bytes() const override;
  void start(const Options& o) override;
  std::vector<Result> next(Sam3::Picture p) override;
  Result click(int id, const Sam3::Clicks& c) override;
  void paint(const std::vector<Painted>& p) override;
  void drop(int id) override;
  std::vector<int> ids() const override;
  std::vector<float> pointer(int id) const override;
  size_t kept() const override;
  std::vector<Carried> track(Sam3::Picture p) override;
  int side() const override { return 4 * g_; }
  std::vector<float> maps() const override;
  void correct(const std::vector<Painted>& p) override;
  void settle(const std::vector<float>& maps) override;

 private:
  static constexpr int D = 256, kMem = 64, kNear = 6, kPrompted = 4, kPointers = 16;
  struct Layer { sam3::Norm n1, n2, n3; Linear qkv, o1, q, o2, up, down; };
  struct Memory { int at = 0; DBuf rows; std::vector<float> pointer; float sure = 0; };
  struct Object {
    int id = 0, group = 0;
    std::vector<Memory> prompted, seen;  // oldest first
    // its state on the current frame
    bool fresh = false;            // a prompt that is no memory yet
    bool again = false;            // (between track() and settle()) corrected, or one of its group was
    float sure = 0;                // its group's: how sure the model was of them on this frame
    int on = -1;                   // the frame `logits` is of
    DBuf logits;                   // fp32 [16 grid^2]
    std::vector<float> pointer;
    float object = 0, overlap = 0;
  };

  void show(const std::string& n, const DBuf& x, int M, int d, int64_t ld, bool bf) const { if (dump) dump(n, x.get(), M, d, ld, bf); }
  Object& find(int id);
  void commit();                   // the current frame's prompts become memories
  void point(Object& o, const uint8_t* mask, int W, int H);  // the pointer and the score from a mask
  void take(Object& o, const sam3::ClickHead::Out& h, bool several);
  Result result(const Object& o) const;
  Result shown(int id) const override;
  // what a frame's rows read of an object: its memories' maps and pointers, far: how many frames ago (0: a frame with a prompt)
  struct Near { const Memory* m; int far; };
  struct Chosen { std::vector<Near> maps, pointers; };
  Chosen choose(const Object& o) const;
  // the frame's rows with that, of several objects whose choices are of the same size: [n][grid^2][D] fp32
  DBuf condition(const std::vector<const Chosen*>& o) const;
  // the memory of map c of `maps` [n][side^2], as MemoryMaskArgs has it; there: the object is on the frame
  DBuf remember(const float* maps, int n, int c, int T, bool hard, float cap, bool there);

  Sam3* m_ = nullptr;
  int g_ = 0;                      // the grid's side
  Options opt_;
  DBuf now_proj_;                  // the memory encoder's projection of it
  std::vector<Object> objects_;
  int groups_ = 0;

  std::vector<Layer> layers_;
  Linear mem_k_, mem_v_;           // keys and values of the memories, all layers' in one linear
  sam3::Norm norm_;
  DBuf cs_, pos01_, mem_pos_;      // the RoPE's table; 0.1 times the picture's positions; a memory's positions
  DBuf when_[kNear + 1];           // [64] by distance: 1 .. 6, and [0] for frames with prompts
  sam3::HostMlp pointer_;
  sam3::HostLinear when_proj_, mask_down_;
  std::vector<float> no_object_;
  DBuf no_object_mem_;
  DBuf cw_[2], cb_[2], cn_[2][2];  // the mask's first two convolutions
  Conv conv_[2];
  sam3::Norm conv_norm_[2];
  Linear mask_out_, feat_, out_;
  sam3::Fuser fuser_;
};

}  // namespace korat
