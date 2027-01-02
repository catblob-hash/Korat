// SAM 3 on a clip: every object the words name, found on whatever frame it appears and followed from there. The detector looks at every frame; the
// tracker carries on what is known; a match of the two says what is new, what was a mistake (its object goes, also from the frames before) and
// when an object's memory is made again from what the detector sees. As facebookresearch/sam3's Sam3VideoInference with its settings for SAM 3, and its
// Sam3MultiplexTracking for SAM 3.1.
#pragma once
#include <deque>
#include <map>
#include <set>
#include "models/sam3_video.h"

namespace korat {
namespace sam3 {

// The bookkeeping, apart from the model: maps are logits [side^2], one behind the other
class Follower {
 public:
  struct Options {
    float detect = 0.5f, twice = 0.1f;    // a detection's least score, and the overlap (of masks: common over joint area) at which the weaker of two goes
    float match = 0.1f, lost = 0.5f;      // a detection is of a known object from this overlap on; an object without one above `lost` is unmatched
    float fresh = 0.7f;                   // the least score of a new object, once there are others
    float sure = 0.8f, close = 0.8f;      // a detection with this score and overlap may renew an object's memory, on every `again`th frame (0: never)
    int again = 16;
    int delay = 15, unmatched = 8, same = 8;  // an object goes if within its first `delay` frames it was unmatched, or matched together with an older one, so often.
                                          // Frames come out delay - 1 later, without the objects that went by then; 0: at once, and none goes
    float covered = 0.7f;                 // of two known objects that overlap so much the one hidden more recently is hidden
    int speck = 16;                       // holes and specks up to this many pixels of the maps are closed
    int most = kern::kAreaMaps;           // objects at once (the official code sets no bound; SAM 3.1's is 16, a parameter of its predictor)
    // ---- what SAM 3.1 does otherwise
    bool many = false;                    // overlaps of detections and with objects are taken over the smaller mask; where several objects share a detection the later ones
                                          // count against every earlier one, not the first alone; a renewed object's map takes the detection's side where the two disagree
    float first = 0;                      // the least score of a new object while there are none
    float border = 0;                     // detections whose centre is nearer to the edge of the picture (its side = 1) are left out while objects are followed
    int confirm = 0;                      // an object is given out from where it was found on so many frames in a row for the first time (0: at once)
  };
  static Options options_for(bool multiplex);  // of the two models
  struct Track { int id; float object; };
  struct Plan {
    std::vector<int> fresh, ids;          // detections that are new objects, and their ids
    std::vector<std::pair<int, int>> renew;  // object, detection
    std::vector<int> gone;                // objects
    std::vector<int> unsure;              // objects not confirmed yet
  };
  void start(const Options& o);
  const Options& options() const { return o_; }
  // detections with these scores: the ones that stay, in their order
  std::vector<int> keep(const std::vector<float>& score, const std::vector<float>& maps, int side) const;
  // frame `at` with detections and tracks (cleaned maps; those of objects that are to be hidden become -10)
  // edge: detections too near to the border (empty: none)
  Plan plan(int at, const std::vector<float>& score, const std::vector<float>& found, const std::vector<Track>& tracks, std::vector<float>& maps, int side, const std::vector<uint8_t>& edge = {});
  const std::set<int>& gone() const { return gone_; }
  float score(int id) const { return objects_.at(id).score; }  // the detector's, when it found the object

 private:
  static constexpr int never = -1;
  struct Object {
    int first;                            // the frame it was found on
    float score;                          // the detector's on that frame
    int unseen = 0;                       // frames on which the detector did not see it
    std::map<int, int> shared;            // by older object: how many detections were of both, over all frames
    int hidden = never;                   // the last frame on which it was hidden or its mask empty
    bool judged = false;                  // `hidden` was looked at before
    int streak = 0;                       // frames in a row up to now on which it was found
    bool sure = false;                    // the streak was long enough once
    Object(int first, float score) : first(first), score(score) {}
  };
  struct Frame;                           // detections against objects

  void admit(int at, const std::vector<float>& score, size_t objects, Plan& p);
  void count_shared(const Frame& f, const std::vector<Track>& tracks);
  std::vector<int> dismiss(int at);
  std::vector<bool> covered_ones(const Frame& f, const std::vector<Track>& tracks, const std::vector<int>& going) const;
  void hide(int at, const Frame& f, const std::vector<Track>& tracks, const std::vector<int>& going, std::vector<float>& maps, size_t n);
  std::vector<int> unconfirmed(int at, const Frame& f, const std::vector<Track>& tracks);

  Options o_;
  std::vector<Object> objects_;           // by id, those that went too
  std::set<int> gone_;
};

// small regions of a map [S][S]: background of at most `most` pixels becomes 0.1, then foreground of at most min(most, half of it all) -0.1; corners touch
void clean(float* map, int S, int most);

}  // namespace sam3

class Sam3Follow {
 public:
  using Options = sam3::Follower::Options;
  struct Object {
    int id = 0;
    float score = 0;                      // the detector's when it was found
    float seen = 0;                       // the tracker's on this frame, 0 .. 1
    float box[4] = {};                    // x0, y0, x1, y1 in pixels
    std::vector<uint8_t> mask;            // [H][W], 0 or 1; no pixel belongs to two objects
  };
  struct Frame { int at = 0; std::vector<Object> objects; };

  // m: loaded with words and clicks, v: loaded from it; both have to outlive this
  void load(Sam3& m, Sam3Tracker& v) { m_ = &m; v_ = &v; }
  // a new clip. frames: its length where it is known
  void start(const Sam3::Prompt& words, const Options& o, int frames = 0);
  void start(const Sam3::Prompt& words, int frames = 0) { start(words, sam3::Follower::options_for(m_ && m_->multiplex()), frames); }
  // the next picture (Sam3::look with words and `follow`): the frames that are ready, in order
  std::vector<Frame> next(Sam3::Picture p);
  // the clip's end: the rest of them
  std::vector<Frame> finish();
  // what next() decided last, for the tests
  const sam3::Follower::Plan& plan() const { return plan_; }
  const sam3::Follower& book() const { return book_; }

 private:
  struct Held { int at, W, H; std::vector<int> id; std::vector<float> seen, maps; };  // maps at the decoder's size: a tenth of a full frame
  Frame out(const Held& h) const;

  Sam3* m_ = nullptr;
  Sam3Tracker* v_ = nullptr;
  Sam3::Prompt words_;
  sam3::Follower book_;
  sam3::Follower::Plan plan_;
  std::deque<Held> held_;
  std::map<int, std::vector<int>> unsure_;    // by frame: objects that were not confirmed on it
};

}  // namespace korat
