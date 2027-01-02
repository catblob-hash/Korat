// SheetSage2 (M-A-P), YuE2's companion: a recording -> the events of its score (beats, bars, sections, keys, chords, the melodies of the voice and the instruments).
// A mix of all states of MERT-v2-FullSong (mert2.h) over 300 seconds, and a small decoder of 6 post-norm layers (BART's) that writes 31678 kinds of events as
// tokens, the likeliest one the grammar allows each time. What the tokens mean: backend/src/song/sheet.rs.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "arch/asr_step.h"
#include "models/mert2.h"

namespace korat {

class SheetSage {
 public:
  static constexpr int kDim = 512, kHeads = 8, kFfn = 2048, kVocab = 31678, kContext = 5120, kSeconds = 300, kMaxRows = 64;

  enum Token { Pad = 0, Sos = 1, Eos = 2, Out = 3, Prompt = 4, Shift = 260, Time = 517, Meter = 30517, Eighth = 30709, Structure = 30965, Key = 30988, Majmin = 31012, Chord = 31037, Pitch = 31398, Length = 31654 };

  static bool is(const SafeTensors& st);           // the decoder's half, under mert2_names' names
  static bool whole(const SafeTensors& st);        // ... and the encoder's in the same file (merged); else `parent` is m-a-p/MERT-v2-FullSong
  void load(const std::string& path, const std::string& parent, const StagePrec& prec, size_t reserve);
  bool serves(const std::string& path, const std::string& parent, const StagePrec& prec) const { return loaded() && path == path_ && parent == parent_ && prec == asked_; }
  void unload();
  bool loaded() const { return !layers_.empty(); }
  size_t bytes() const { return mert_.bytes() + bytes_; }
  std::string mode_desc() const { return mert_.mode_desc(); }

  // 24 kHz mono, at most 300 s (silence behind it, as the model was trained): what the decoder listens to from now on
  void hear(const float* pcm, int64_t n);
  // From `prefix` ([Sos, the tasks, Out, events ..]) on, until Eos, a time stamp of at least stop_seconds (then an Eos behind it) or max_length tokens in all.
  // token: each one; false ends it (the result is empty then)
  std::vector<int> write(const std::vector<int>& prefix, double stop_seconds, int max_length, const std::function<bool(int)>& token);
  // logits of a sequence's positions, without the grammar [ids][kVocab] (tests)
  std::vector<float> logits(const std::vector<int>& ids);
  Mert2& mert() { return mert_; }
  std::function<void(const char*, int, int, const std::vector<float>&)> tap;

  // What a score may go on with hangs on the kind of its last token and, behind steps forward, on how many of them stand in a row. A state says both: 0 nothing yet,
  // 1 .. kSteps so many steps (kSteps: or more), then the other kinds in the order of their numbers. The pick kernel takes `may` as a table, a row a state
  static constexpr int kSteps = 4, kStates = 1 + kSteps + 8;
  static int after(int state, int token);          // the state with this token behind it
  static bool may(int state, int token);

 private:
  struct Layer {
    DBuf n1w, n1b, n2w, n2b, n3w, n3b;              // the norms behind self-attention, the attention to the sound, the feed-forward
    Linear qkv, o, q, kv, xo, up, down;
    DBuf b_qkv, b_o, b_q, b_xo, b_up, b_down;       // (the decode kernel's linears have no bias of their own: the next stage adds it)
  };
  struct Pool { DBuf k, v, table; int per = 0; size_t layer = 0; };
  void open(Pool& p, int rows);
  kern::KvPages pages(const Pool& p, int layer) const;
  void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) const;
  // rows at positions pos ..: their logits [M][] of all (`lg`), or the best token of the last row in a grammar's state
  int pass(const std::vector<int>& ids, int pos, int state, DBuf* lg);

  std::string path_, parent_;
  StagePrec prec_, asked_;
  Mert2 mert_;
  std::vector<float> mix_;
  Linear proj_;
  std::vector<Layer> layers_;
  DBuf emb_, off_, enw_, enb_, bias_, zero_;
  Linear head_;
  Pool self_, cross_;
  int heard_ = 0;
  size_t bytes_ = 0;
};

}  // namespace korat
