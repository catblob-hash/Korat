// Anima 3.8B (lylogummy, GumGum10; merges like Anima-Gem 3.8B): what brings Qwen3.5-4B's reading of the prompt into the words the DiT sees. Behind each block of Anima's own LLM adapter
// stands a cross-attention to a mix of four of Qwen3.5's layers ("quality anchor": the first version is this alone, a file of its own, once a prompt); the second version ("Semantic
// Connector v2", inside the DiT's file) adds one to 64 rows that six resampler blocks draw out of all four layers at every step's noise level.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

struct KeysValues {  // of a cross-attention, V^T a head
  DBuf k, vt;
  int64_t kts = 0;  // elements a row of k
  int n = 0, ldv = 0;
  KVTiles tiles;    // the same as the rings of heads of 128 read them (k, vt are gone then)
  size_t bytes() const { return k.size() + vt.size() + tiles.t.size(); }
};

class AnimaConnector {
 public:
  static constexpr int kLayers = 4;
  static constexpr int kTaps[kLayers] = {8, 16, 24, 32};  // Qwen3.5's layers behind which it is read (7, 15, 23, 31)
  static std::string inside(const SafeTensors& st);  // the prefix of a connector in a checkpoint ("": none)
  // blocks: the native adapter's; ad: its width; heads of hd
  void load(const SafeTensors& st, const std::string& prefix, int blocks, int ad, int hd);
  void unload() { *this = AnimaConnector(); }
  bool loaded() const { return !anchor_.empty(); }
  bool timed() const { return !res_.empty(); }  // whether its rows change with the noise level
  int source_dim() const { return SD_; }
  size_t bytes() const { return bytes_; }

  // One prompt's part: sem [kLayers][Ls][source_dim()] (host)
  struct Prompt {
    int Ls = 0;
    std::vector<KeysValues> anchor, res;
    size_t bytes() const {
      size_t n = 0;
      for (auto* v : {&anchor, &res})
        for (auto& e : *v) n += e.bytes();
      return n;
    }
  };
  std::shared_ptr<Prompt> prepare(const std::vector<float>& sem, int Ls);
  // the rows of the second version for one noise level: every block's keys and values of them
  std::vector<KeysValues> bank(const Prompt& p, float sigma);
  // behind block i: x [Lt][ad] fp32 += its cross-attentions; cs: the words' RoPE table
  void behind(int i, DBuf& x, int Lt, const float* cs, const Prompt& p, const std::vector<KeysValues>& bank) const;

 private:
  struct Cross { DBuf qnorm, snorm, qn, kn; Linear q, kv, o; };
  struct Block { DBuf sw, sb; Linear cq, ckv, co, sqkv, so, up, down, mod; };
  struct Mod { DBuf a, b; };  // [blocks][3][RD]: 1 + scale, shift
  void load_cross(const SafeTensors& st, const std::string& norms_q, const std::string& norms_s, const std::string& att, int i, std::vector<Cross>& out);
  const Mod& modulation(float sigma);
  void attend(const Cross& c, DBuf& x, int Lt, const float* cs, const KeysValues& kv) const;
  std::vector<Cross> anchor_, bank_;
  std::vector<std::vector<float>> mix_;  // [block][layer]
  std::vector<Block> res_;
  std::vector<float> query_, layer_emb_;  // [NQ][RD], [kLayers][SD]
  Linear t1_, t2_, out_;
  DBuf onw_, onb_;
  int AD_ = 0, HD_ = 64, SD_ = 0, RD_ = 0, RF_ = 0, NQ_ = 0;
  size_t bytes_ = 0;
  std::map<float, Mod> mods_;
};

}  // namespace korat
