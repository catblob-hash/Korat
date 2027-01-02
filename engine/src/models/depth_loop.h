// The loop inside an audio frame: a small transformer that writes the frame's codes one after the other, its cache begun anew every
// frame, with another table and another head each step. All of it - layers, heads, the draws, the next rows - queues as stages of one
// launch of the decode kernel (runtime/seg.h) for any number of sequences side by side; the host looks once a frame. (A single sequence:

// What models of this kind differ in are options:
//   Qwen3-TTS, CSM / MiSo, Breeze: the state of the big network and the code it drew are the first two rows (`given` 1), both through a
//                                  projection; a table and a head of its own for every code
//   Fish S2:                       the same without a projection, one table and one head for all codes
//   MOSS-TTS Local:                the state alone is the first row and the first code comes from it (`given` 0)
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "arch/frame.h"
#include "models/plain_net.h"

namespace korat {

// bf16 rows of several tables one behind the other, and where each begins
struct CodeTables {
  DBuf rows, d_off;
  std::vector<int> off;
  int H = 0;
  // tables `names`, all H wide; through `proj` (with its bias) where one is given: what the loop would do to every row it reads
  void load(const SafeTensors& st, const std::vector<std::string>& names, const Linear* proj = nullptr);
  size_t bytes() const { return rows.size(); }
};

class DepthLoop {
 public:
  struct Cfg {
    PlainNet::Cfg net;
    std::string layers;               // the prefix of its layers.N and norm
    int given = 1;                    // codes of a frame that are there before the loop: 1 (columns 1 .. are written) or 0
    std::vector<std::string> tables;  // of every code but the last, in order; one name: the same table for all
    std::vector<std::string> heads;   // of every code the loop writes; one name: the same head for all
    int codes = 0;                    // codes the loop writes
    int V = 0;                        // tokens of a head that may be drawn
    std::string proj;                 // rows of the big network's width -> the loop's; "": as they are
  };
  static constexpr int kMaxSeqs = kern::kSegSkinnyMaxRows / 2;

  void load(const SafeTensors& st, const Cfg& c, const StagePrec& prec);
  bool loaded() const { return net_.loaded(); }
  size_t bytes() const;
  int codes() const { return c_.codes; }

  // One frame of n sequences: `state` [n][big.H] fp32, the big network's last rows before its last norm; codes [n][ldc] with the given
  // ones in front; p [n], u [n][ldu]: how each is drawn, a number for every code of a frame (that of a given one is not read)
  void frame(const PlainNet& big, const float* state, int n, int* codes, int64_t ldc, const kern::DrawP* p, const float* u, int64_t ldu) const;
  mutable std::function<void(int k, const float* logits, int n, int V)> tap;  // checks: every row of logits (the launch ends there)

 private:
  struct Plan {  // the rows of the passes for n sequences: the first one's, then a row a sequence at position k
    DBuf dev;
    std::vector<PlainNet::Rows> pass;
  };
  const Plan& plan(int n) const;

  Cfg c_;
  mutable PlainNet net_;
  CodeTables tab_;
  std::vector<Linear> heads_;
  Linear proj_;
  DBuf bias_, d_tab_;
  mutable std::map<int, Plan> plans_;
};

}  // namespace korat
