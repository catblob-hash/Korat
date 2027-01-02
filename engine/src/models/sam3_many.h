// SAM 3.1's video tracker ("object multiplex", facebookresearch/sam3): up to 16 objects share a bucket. What a frame leaves of a bucket: one map of 256 values a patch
// that a memory encoder makes of all its masks together, and a pointer of 256 values an object; a new frame's rows attend to them once for the whole bucket, with the
// remembered frames' own rows in the keys, and one decoder of 80 tokens says of all 16 places at once where their objects are. What a user marks goes through the head of
// the clicks, as in SAM 3. Objects found together, or later while there is room, are a group: one or more buckets with the same memories.
#pragma once
#include <array>
#include <memory>
#include "models/sam3_video.h"

namespace korat {
namespace sam3 {

// Linears with ReLU between them on the host, fp32, for a few rows
struct HostRows {
  struct L { int N = 0, K = 0; std::vector<float> w, b; };  // w [K][N]
  std::vector<L> l;
  void load(const SafeTensors& st, const std::vector<std::string>& names);
  std::vector<float> run(const float* x, int n) const;  // [n][K] -> [n][N]
};

// The network: weights and what they compute, one for all clips
struct ManyNet {
  static constexpr int D = 256, kSlots = 16, kMasks = 3, kNear = 6;
  void load(const SafeTensors& st, const Format& f, int grid, int size);
  size_t bytes() const;
  Map level(int i, const Map& map) const;  // of the tracker's pyramid; the finer ones as the decoder reads them

  // ---- a frame's rows with what is remembered of a bucket: fp32 [grid^2][D]
  struct Seen { const bf16_t* rows; const bf16_t* picture; int far; };  // a memory and the rows of its frame, both [grid^2][D]; index of its distance, 0 .. 6
  struct Told { const float* pointers; float far; };                   // [16][D], zeros where no object is; its distance in 0 .. 1
  DBuf condition(const bf16_t* now, const std::vector<Seen>& maps, const std::vector<Told>& pointers) const;
  // ---- its objects there, one of three answers each: the one with the highest expected overlap
  struct Out {
    float object[kSlots] = {}, overlap[kSlots] = {};
    int best[kSlots] = {};
    std::vector<float> token[kSlots];
    DBuf maps;                               // logits, fp32 [16 grid^2][ld], a column a slot
    int ld = 0;
  };
  Out decode(DBuf rows, const Map* follow, uint32_t objects) const;  // objects: a bit a slot that has one
  std::vector<float> pointer(const std::vector<float>& token, bool there) const;          // of an object, from the decoder's token
  std::vector<float> clicked_pointer(const std::vector<float>& token, bool there) const;  // ... from the clicks' decoder
  std::vector<float> without(const std::vector<float>& pointer) const;                     // what becomes of a pointer whose object is not there
  // ---- a memory: bf16 [grid^2][D], of maps [n][side^2] (logits; T: the size they go through the sigmoid at; apart: where several overlap the highest has the place)
  struct Slot { int map = -1; float cap = 1e30f; bool prompted = false, there = false; };
  DBuf projected(const bf16_t* now) const;  // the frame's part of it
  DBuf remember(const DBuf& projected, const float* maps, int n, int T, bool apart, const std::array<Slot, kSlots>& slot) const;

  mutable const Sam3::Dump* dump = nullptr;
  HostLinear mask_down;                      // 4x4 of stride 4: a painted mask as the clicks' decoder reads it
  int grid = 0, size = 0;

 private:
  struct Layer { Norm n1, n2, n3; Linear qkv, o1, cross, o2, up, down; DBuf bq, bk; };  // cross: q of the rows, q of the picture, k of a memory, k of its picture, v
  void show(const std::string& n, const DBuf& x, int M, int d, int64_t ld, bool bf) const { if (dump && *dump) (*dump)(n, x.get(), M, d, ld, bf); }

  Neck neck_;
  std::vector<Layer> layers_;
  Norm norm_;
  DBuf cs_, pos_, pos01_, when_;             // the RoPE's table, the places' sines, 0.1 times those, [7][D] of the distances
  HostLinear when_proj_, gone_;
  HostRows pointer_, clicked_;
  // the decoder
  std::vector<float> tok_, valid_, invalid_;  // [80][D]; [16][D] added to a slot's three mask tokens
  DBuf places_;
  TwoWay two_;
  MaskPixels px_;
  HostRows hyper_[kMasks], iou_, object_;
  // the memory encoder
  Conv conv_[4];
  Norm conv_norm_[4];
  Linear mask_out_, feat_;
  Fuser fuser_;
  std::vector<float> no_object_;             // [16][D]
};

}  // namespace sam3

class Sam3Many : public Sam3Tracker {
 public:
  using Sam3Tracker::start;
  using Sam3Tracker::paint;
  void load(Sam3& m) override;
  bool loaded() const override { return net_ != nullptr; }
  size_t bytes() const override { return 0; }  // (the model has the weights)
  void start(const Options& o) override;
  std::vector<Result> next(Sam3::Picture p) override;
  Result click(int id, const Sam3::Clicks& c) override;
  void paint(const std::vector<Painted>& p) override;
  void drop(int id) override;
  std::vector<int> ids() const override;
  std::vector<float> pointer(int id) const override;
  size_t kept() const override;
  std::vector<Carried> track(Sam3::Picture p) override;
  int side() const override { return 4 * net_->grid; }
  std::vector<float> maps() const override;
  void correct(const std::vector<Painted>& p) override;
  void settle(const std::vector<float>& maps) override;

 private:
  static constexpr int D = 256, kSlots = sam3::ManyNet::kSlots, kNear = sam3::ManyNet::kNear, kPrompted = 4, kPointers = 16;
  using Rows = std::shared_ptr<DBuf>;
  // what a group keeps of a frame
  struct Frame {
    int at = 0;
    Rows picture;                            // the frame's rows
    std::vector<DBuf> rows;                  // a memory a bucket (empty: none)
    std::vector<float> pointers;             // [buckets][16][D]
    std::vector<uint32_t> had;               // a bit a slot whose object was there to follow
  };
  struct Object {
    int id = 0, slot = 0;                    // 16 bucket + place
    bool prompted = false;                   // on the current frame
    int refined = -1;                        // the frame of its last clicks
    DBuf logits;                             // of the current frame, fp32 [side^2]
    std::vector<float> pointer;
    float object = 0, overlap = 0;
    int map = 0;                             // settle(): its map among the ones handed in; covered by others; still there
    bool hidden = false, kept = false;
  };
  struct Group {
    std::vector<Object> objects;             // in the order they came
    std::vector<uint32_t> used;              // a bit a place that had an object: never given again
    std::vector<Frame> prompted, seen;       // oldest first
    int born = 0;
    enum Due { None, Followed, Settled, Prompted } due = None;  // what the current frame is to leave
    bool cond = false;                       // ... as a frame with prompts
    Rows maps;                               // Settled: the maps of all objects
    int buckets() const { return (int)used.size(); }
  };
  struct At { Group* g; Object* o; };

  std::vector<At> all();                     // all objects, by their ids
  At find(int id);
  void leave(Group& g);                      // the current frame's memory, if one is due
  void put(Object& o, const std::vector<float>& logits);
  void point(Object& o, const Painted& p);
  // masks at the frame's size, none of a place that another one has as well -> logits [side^2] each
  std::vector<std::vector<float>> split(const std::vector<Painted>& p) const;
  Group& alone(int id);                      // the object's group, with only this one in it
  std::vector<uint8_t> mask_of(const Object& o) const;
  Result result(const Object& o) const;
  Result shown(int id) const override;
  Sam3::Picture& clicks();                   // the current picture with the clicks' pyramid

  Sam3* m_ = nullptr;
  const sam3::ManyNet* net_ = nullptr;
  Options opt_;
  Rows rows_;                                // the current frame's, of its pyramid's last level
  DBuf projected_;
  std::vector<std::unique_ptr<Group>> groups_;
};

}  // namespace korat
