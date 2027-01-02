// LoRAs of MiniMax H3 and H3-Image (models/h3_dit.*): files of any trainer read as changes of the transformer by its own names (ComfyUI's: blocks.N.attn.qkv_proj ..).
// What a file may hold, and what becomes of it:
//   low-rank pairs of the blocks' linears     a tail of the products (LoraPart) where the weights stay as they are stored in 8 bits or fewer: adding to such weights would round
//                                             away whatever is under half a step; else added while the weights load (SafeTensors::change), with no cost in a step
//   LoKr, LoHa, DoRA                          added while the weights load, in the format they are kept in (SafeTensors::change)
//   token refiner, condition_proj             added as they are read
//   AdaLN of the full files                   beside its product, in fp32 (h3_project)
//   a second time embedder (HyperFlow)        a copy of the model's own with changes of its own, and how much of it counts: Endpoint
//   a LoRA for every step (PTD: [steps, r, K])  one of them at a time, as tails: set_hop
//   AdaLN of the pruned files (8 inputs, .diff_b), patch projections, output heads, time embedder, norms      on the host
//   output heads for every interval of a grid (parallel decoding: proj_out [n, 96, 5376])     in place of the model's (PddBank)
// Whatever has no place is refused by name. Row orders: qkv stacked [q; k; v] in ComfyUI's names, three modules in diffusers', heads one after the other in the makers' own
// (bare blocks.N names with peft's ".default"); the FFN's pair [gate; value], in diffusers' names [value; gate].
#pragma once
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "models/lora_files.h"

namespace korat {

class H3Loras {
 public:
  enum Lin { Qkv, Out, Fc1, Fc2 };                                        // of a block
  enum class Rows { Same, Q, K, V, ValueGate, Heads };                    // where a row of the stacked linear lies in the file's (Heads: qkv, heads one after the other)
  struct Net {                                                            // the checkpoint
    const SafeTensors* st = nullptr;
    std::string prefix;
    int layers = 0, refiners = 0, ffn = 0, heads = 1;
    bool interleaved = false, curve = false, audio = false;
    bool split = false;                                                   // q, k, v and the FFN's halves lie on their own (diffusers' names): LoRAs run beside the products
    std::vector<float> table;                                             // curve: adaln_t_table
    std::set<std::pair<int, int>> pairs;                                  // linears (block, Lin) that are products of two (H3 Flash): a LoRA is more of their rank
    std::vector<int> dropped;                                             // blocks of the full model this one lacks: a file for that has the others' numbers
  };
  struct Piece {
    std::shared_ptr<SafeTensors> from;
    std::string a, b;
    Rows rows = Rows::Same;
    int r = 0;
    float scale = 1.f;
    std::shared_ptr<const SafeTensors::Adapter> wide;                     // LoKr, LoHa, DoRA: as SafeTensors::change takes it
    int hops = 0;                                                         // a, b: one pair a step
  };
  struct Low { int r = 0, N = 0, K = 0; std::vector<float> a, b; };       // [r, K], [N, r], the strength in b
  struct Endpoint { bool on = false; float gate = 0.f; };
  struct PddBank {                                                        // full heads [n][rows][5376] of a uniform grid under each stream's shift
    int n = 0, per_step = 0;
    float strength = 1.f;
    std::vector<float> vw, vb, aw, ab;
  };

  // reads the files' heads
  void open(const std::vector<LoraSpec>& loras, const Net& net);
  bool empty() const { return specs_.empty(); }
  const std::vector<LoraSpec>& specs() const { return specs_; }
  bool merges() const { return !merged_.empty() || !paired_.empty(); }    // some blocks' weights change as they load: another set needs another load
  size_t tail_bytes() const { return tail_bytes_; }
  int tail_rank() const { return tail_rank_; }                            // the largest of a linear (rows x rank bf16 are its working memory)
  void change(SafeTensors& st) const;                                     // what is added while weights are read
  // the tail of block l's linear as loaded (rows: its row r is row rows[r] of the stacked one); false: none
  bool tail(int l, Lin what, Linear& lin, const std::vector<int>& rows) const;
  // ... of a linear that is a product of two, in the stacked order of rows and in fp32 (r 0: none)
  Low pair_low(int l, Lin what, int N, int K) const;
  // ... of any other linear of a GGUF file, whose weights do not change as they are read
  bool small_tail(const std::string& linear, Linear& lin, const std::vector<int>& rows = {}) const;
  // host tensors by their names without the checkpoint's prefix ("final_layer.norm.weight"); rows of a fused bank of heads: each gets the change of one
  void host(const std::string& name, std::vector<float>& w, int N, int K) const;
  bool changes_host(const std::string& name) const { return host_.count(name) || whole_.count(name); }
  const PddBank& bank() const { return bank_; }
  std::vector<Low> ada(const std::string& name) const;                    // full files: what comes beside an AdaLN projection ("blocks.0.adaln_proj.linear")
  const Endpoint& endpoint() const { return endpoint_; }
  void endpoint_weights(std::vector<float>& w1, std::vector<float>& w2) const;  // onto the copy of the time embedder [H, 256], [E, H]
  const std::vector<float>& schedule() const { return schedule_; }        // a few-step LoRA's own: places from 1 to 0 on the clock before the shifts (empty: it names none)
  int hops() const { return hops_; }                                      // > 0: LoRAs of their own for so many steps
  void set_hop(int h) { hop_ = h; }
  // a stacked row's place in a file of these rows, -1: not in it
  static int at(Rows rows, int stacked, int ffn);

 private:
  void read(const LoraSpec& spec, const Net& net);
  void attach(const std::vector<Piece>& pieces, Linear& lin, const std::vector<int>& rows) const;
  Low stacked(const std::vector<Piece>& pieces, int N, int K, const std::vector<int>& rows) const;
  std::pair<std::vector<float>, std::vector<float>> factors(const Piece& p) const;  // a, b as fp32 (of the step's own pair)
  std::vector<LoraSpec> specs_;
  std::vector<std::shared_ptr<SafeTensors>> files_;
  std::map<std::pair<int, int>, std::vector<Piece>> tails_, paired_;      // (block, Lin)
  std::map<std::string, std::vector<Piece>> merged_, small_, host_;       // by linear, with the prefix (merged_, small_: SafeTensors::change) or without
  std::map<std::string, std::vector<Piece>> ada_, endpoint_of_;           // without; endpoint_of_: "proj_in", "proj_out"
  Endpoint endpoint_;
  std::vector<float> schedule_;
  int hops_ = 0, hop_ = 0;
  std::map<std::string, std::vector<std::pair<std::shared_ptr<SafeTensors>, std::pair<std::string, float>>>> whole_;  // tensor -> (file, (key, strength))
  size_t tail_bytes_ = 0;
  int tail_rank_ = 0, ffn_ = 0;
  bool interleaved_ = false, beside_ = false;                             // beside_: nothing of the file changes as it is read (GGUF, split)
  PddBank bank_;
};

}  // namespace korat
