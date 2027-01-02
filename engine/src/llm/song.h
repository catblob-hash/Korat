// YuE2's token half (models/yue2_file.h): a Qwen3 that writes a song's score (ABC, in the text's own tokens) and then its sound as codes, 25 a second, each stage from a

// (YuE2-RS-FTW-4.6B, patches/dual-guidance). What the layers keep of a sequence is what the sound half reads (models/yue2_sound.h).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "llm/model.h"
#include "models/yue2_file.h"

namespace korat::llm {

namespace yue2 {
constexpr int kEnd = 151643, kScore = 151847, kScoreEnd = 151848, kMusic = 151851, kMusicEnd = 151852, kCode0 = 151853, kCodes = 32768, kContext = 24576;
}

struct SongSampling {
  float temperature = 1.f, top_p = .95f, penalty = 1.2f;
  int top_k = 100, window = 50, min_tokens = 200, max_tokens = 9000;
  int keep = 1;  // likeliest tokens that stay whatever top_p says (3 without a score)
  static SongSampling score() { return {.7f, .9f, 1.005f, 30, 100, 32, 4096, 1}; }
};


// stands among the last `window`), then temperature, top_k (equal ones stay), top_p. *enough: false where values that are not among c could have mattered
// (`rest`: none of those is larger; -inf: there are none)
int song_draw(std::vector<std::pair<float, int>> c, float rest, const std::vector<int>& history, const SongSampling& s, const std::function<double()>& uniform, bool* enough);

class SongLm {
 public:
  enum Stage { Score, Codes };
  struct Load {
    StagePrec prec;
    int max_ctx = yue2::kContext, streams = 1;  // the longest sequence; sequences side by side (songs x prompts each)
    int64_t tokens = 0;                         // of keys and values, all sequences together
    int64_t most = 0;                           // ... but no more than these, where the card has no room for all: a song that needs them ends there (0: no limit)
    size_t reserve = (size_t)1 << 30;           // VRAM to leave free
    std::vector<LoraSpec> loras;                // files with parts of this half (others are passed over)
  };
  void load(const std::string& path, const Load& o);
  void unload();
  bool loaded() const { return m_ != nullptr; }
  bool serves(const std::string& path, const Load& o) const;  // whether what is loaded does for this
  const std::string& path() const { return path_; }
  Model& model() { return *m_; }
  size_t bytes() const { return bytes_; }

  struct Take {
    std::vector<int> prompt;          // all of it, up to the token the stage begins behind; what the song goes on from behind that
    std::vector<int> no_words, bare;  // the same without the lyrics, and without lyrics and style (guided stages)
    uint64_t seed = 0;
    int given = 0;                    // so many of the prompt's last tokens are a song's beginning: they count for the penalty
  };
  struct Song {
    std::vector<int> tokens;          // without the token that ends the stage
    bool ended = false;               // by that token, not by the budget (or the cache's end: Load::most)
    int slot = -1;                    // its sequence, still in the cache: prompt and tokens
  };
  // The next stage of each take, up to `streams` sequences at once. Prompts are run whole, also those whose tokens this has just written: keys and values of a decode
  // step are rounded otherwise than a prompt's, and a song must not depend on whether its score was written here or given. guide 1: the prompt alone. words: the lyrics' own guidance (guide: the same). token: every token as it is drawn; false: stop everything (empty result)
  std::vector<Song> write(Stage s, const std::vector<Take>& takes, const SongSampling& how, float guide, float words, const std::function<bool(int take, int token)>& token);
  // a sequence of the cache that is `ids`, run as a prompt (there already as one: that): the sound half reads its keys and values. Returns its slot
  int hold(const std::vector<int>& ids);
  void drop(int slot);
  void drop_all();
  // greedy tests and dumps: the logits of a prompt's last token over a stage's run
  std::vector<float> logits(Stage s, const std::vector<int>& ids);
  struct Stats { int prompt = 0, tokens = 0; double prompt_ms = 0, tokens_ms = 0; } stats;

 private:
  // a slot with ids[0, upto) in it as a prompt, or an empty one; room for `want` tokens in it
  int slot_for(const std::vector<int>& ids, size_t upto, size_t want, std::vector<int>& used);
  void feed(int slot, const std::vector<int>& ids, size_t upto);
  std::unique_ptr<Model> m_;
  std::string path_;
  Load o_;
  size_t bytes_ = 0;
  std::vector<std::shared_ptr<SafeTensors>> adapters_;
  std::vector<std::vector<int>> seq_;  // what each slot's sequence is (its first slot_len tokens are in the cache)
  std::vector<uint8_t> busy_, prompt_;  // prompt_: nothing but `feed` has written into it
};

}  // namespace korat::llm
