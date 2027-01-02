// LoRA files onto a model's linears: lora_A / B, lora_down / up, .alpha under the prefixes of peft, diffusers, kohya and ComfyUI; merged into 16-bit weights,
// else kept as a low-rank tail of the products (models/layers.h LoraPart). Distilled ones (CausVid, Lightning, lightx2v) change whole small tensors too:
// `.diff` of a weight (norms, patch embeddings), `.diff_b` of a bias. LongCat-Video's own files: `lora_up.blocks.<i>` a stacked linear's parts, whose lora_down
// lie one behind the other (module "<name>@<i>" to the hooks), alpha_scale for alpha / rank.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "models/layers.h"
#include "runtime/datapath/stack.h"

namespace korat {

struct LoraSpec {
  std::string path;
  float strength;
  // strengths of single blocks, times the whole one: blocks first .. last (a block none names, and what is in no block: 1)
  struct Span {
    int first = 0, last = 0;
    float weight = 1.f;
    bool operator==(const Span&) const = default;
  };
  std::vector<Span> blocks = {};
  std::optional<float> sound = {};  // LTX: the strength on what makes the sound (else `strength`)
  std::string part = {};  // only the file's tensors whose names begin with this, by the rest of their names (a file of several LoRAs: SnapRef)
  int ranks = 0;          // ... and its first so many ranks (0: all)
  bool operator==(const LoraSpec&) const = default;
  float at(int block) const {  // strength in a block (-1: outside them)
    float w = strength;
    for (auto& b : blocks)
      if (block >= b.first && block <= b.last) w = strength * b.weight;
    return w;
  }
};
std::string lora_key(const LoraSpec& l);  // "|path@strength", with its blocks: what caches of what a model made with it are kept under
// the block a module lies in, by its name: the number behind "blocks." / "layers." where the name starts with it; -1: none
int lora_block(const std::string& module);
struct LoraPlace {  // where a LoRA module's rows go
  Linear* lin = nullptr;
  datapath::UnitStack* stack = nullptr;  // null: a small layer
  int unit = 0, part = 0;                // in the stack
  int row0 = 0, rows = -1;               // of the linear's outputs (-1: all)
  bool glu = false;                      // rows of [gate; up], as glu_row
  float scale = 1.f;                     // -1: a negated layer
  int head_n = 0, head_k = 0;            // RowPlace's: the module's rows / columns come in heads of this many, the layer's in 128
  int cols = 0;                          // of the module (0: the layer's; fewer where the loader appended zeros, more where it left the last ones out)
  bool up_first = false;                 // glu: rows of [up; gate]
  const std::vector<int>* map = nullptr; // the layer's row of each of the module's
};
// PEFT's LoRA configuration as diffusers writes it into a file's metadata ("lora_adapter_metadata"): what a module of rank r is multiplied by, or < 0
float lora_config_scale(const SafeTensors& st, const std::string& module, int r);
struct LoraPair;
struct LoraHooks {
  // a module name with the trainers' prefixes stripped -> the names `place` knows (kohya's underscores)
  std::function<std::string(std::string)> module;
  // a module by the name the model's checkpoint gives it (split q / k / v: to_q ...); false: not one a LoRA can sit on
  std::function<bool(const std::string&, LoraPlace&)> place;
  // LoRA `spec` of the list has put this module into the weights as they were loaded (empty: none has)
  std::function<bool(size_t spec, const std::string& module)> done;
  bool keep = false;  // branches keep what they were made of (LoraPart::host): LLLite modules come onto them (models/lllite.h)
  // d (the strength in it) onto a module's bias or whole weight; false: there is none. Empty: such changes are left out, with a word
  std::function<bool(const std::string& module, bool bias, const std::vector<float>& d)> add;
  // a file's pairs where a model's trainers name them in ways of their own (models/yue2_file.h); empty: lora_pairs
  std::function<std::vector<LoraPair>(SafeTensors&)> pairs;
};
// A file's low-rank pairs, by module (one of the two names empty: not a pair), and its changes of whole tensors
struct LoraPair { std::string module, a, b; float alpha; };  // [r, K], [N, r]: alpha / r B A
struct LoraChange { std::string module, key; bool bias; };
// rest: the names of the tensors that are neither (without it they are passed over in silence)
std::vector<LoraPair> lora_pairs(SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<LoraChange>* whole, std::vector<std::string>* rest = nullptr, const std::string& part = "");
// LoKr modules out of `rest` (their tensors taken from it): full or low-rank factors, alpha / rank where one of them has a rank, else 1
struct LoraKron { std::string module; float scale = 1.f; std::shared_ptr<const SafeTensors::Adapter::Kron> kron; };
std::vector<LoraKron> lora_krons(const SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<std::string>& rest);

// LoHa, DoRA (on any kind), LoKr: what `rest` and `pairs` of a file have of them, taken out of both. a: an adapter as SafeTensors::change takes it, its `from` and
// `rows` still empty, alpha / rank in `scale`; rank: of the low-rank pair it is the same as (0: none, or a DoRA)
struct LoraWide { std::string module; SafeTensors::Adapter a; int rank = 0; };
std::vector<LoraWide> lora_wides(const SafeTensors& st, const std::function<std::string(std::string)>& module, std::vector<LoraPair>& pairs, std::vector<std::string>& rest);

// Where a module's rows lie in the checkpoint: rows [row0, row0 + rows) of its linear are the module's rows from `from` on (rows -1: all of the linear's)
struct LoraRows { std::string linear; int row0 = 0, rows = -1, from = 0; };
struct LoraNames;
// The files of a model whose linears all load through load_linear_placed. What a low-rank branch or a merge into 16-bit weights cannot carry goes into the weights
// while they load (change()): LoKr, LoHa, DoRA, whole differences, norms and biases, on weights of every format (kept in it: kern::change_weight_rows).
// Of these, what is a low-rank pair in truth (LoHa of rank r: r x r ranks; LoKr with a low-rank half) stays beside weights that are stored in 8 bits or fewer.
class LoraSet {
 public:
  struct File {
    LoraSpec spec;
    std::shared_ptr<SafeTensors> st;
    std::vector<LoraPair> pairs;     // a, b: keys of the file, or of `made`
    std::map<std::string, std::pair<int, std::vector<float>>> made;  // factors worked out here: (rows, values)
    std::vector<std::string> left;   // tensors with no place
  };
  // all: low-rank pairs go into the weights as well (change()), nothing is left for after the load
  void open(const std::vector<LoraSpec>& loras, const LoraNames& names, const SafeTensors& ckpt, bool all = false);
  void change(SafeTensors& ckpt) const;
  const std::string& load_key() const { return key_; }  // "": nothing changes while loading; another key: load anew
  const std::string& small_key() const { return small_key_; }  // ... of the small tensors a model reads anew by itself (LoraNames::small)
  const std::vector<File>& files() const { return files_; }
  // whether a file has kinds whose strength cannot differ from request to request (all but plain pairs)
  static bool fixed(const std::string& path);

 private:
  std::vector<File> files_;
  std::vector<std::pair<std::string, SafeTensors::Adapter>> changes_;        // checkpoint's linear -> what changes
  std::vector<std::pair<std::string, std::vector<float>>> values_;           // small tensors
  std::string key_, small_key_;
};

struct LoraDone { int merged = 0, branches = 0, added = 0; };
// The linears must have no LoRA yet. dynamic: always branches, a strength per request (LoraRun); tails: branches of a fixed strength, never merged
LoraDone apply_loras(const std::vector<LoraSpec>& loras, bool dynamic, const LoraHooks& on, bool tails = false);
LoraDone apply_loras(const LoraSet& set, bool dynamic, const LoraHooks& on, bool tails = false);  // ... what a set leaves for after the load
// a trainer's folder says alpha beside the file (adapter_config.json: lora_alpha, r, use_rslora) and not in it: as part of the strength
LoraSpec with_config(LoraSpec l);
std::vector<LoraSpec> active_loras(const std::vector<LoraSpec>& in);  // those of a strength

// The LoRAs of one model whose linears load through load_linear_placed. How a model uses it: expect() before a load; in load(), once `st` is open, load(st);
// set(): when a job's LoRAs are known (loads the model anew where that is needed), then apply()
struct LoraNames {
  // the names of one file -> the model's own (the file, for what only all its names together say); prefixes of trainers are off already
  std::function<std::function<std::string(std::string)>(const SafeTensors& file)> module;
  // a module's place(s) in the checkpoint, empty: none
  std::function<std::vector<LoraRows>(const SafeTensors& ckpt, const std::string& module)> at;
  std::function<bool(const std::string& key)> own;  // tensors of a file the model reads itself (may be empty)
  bool small = false;  // the model reads its norms and what else is small and no part of a linear anew where only those change (LoraState::small_change), instead of all of its file
};
class LoraState {
 public:
  void expect(const std::vector<LoraSpec>& loras) { expected_ = active_loras(loras); }
  void load(SafeTensors& st, const LoraNames& names);
  void unload() { set_ = LoraSet(), specs_.clear(), small_key_.clear(), merged_ = dynamic_ = kept_ = false; }
  // keep: with what the branches are made of at hand (LoraHooks::keep)
  bool is(const std::vector<LoraSpec>& loras, bool dynamic, bool keep = false) const {
    return dynamic == dynamic_ && (dynamic ? loras : active_loras(loras)) == specs_ && (kept_ || !keep || specs_.empty());
  }
  // the model as it is loaded cannot take these: something else is merged into its weights, or they change them while loading
  bool needs_reload(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic);
  // these change other small tensors than those the model has: its file with their changes, to read all of them again (nothing is taken off again: no rounding stays behind);
  // null: they do not. After needs_reload said no
  std::unique_ptr<SafeTensors> small_change(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic);
  LoraDone apply(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic, const LoraHooks& on);  // the linears without any
  const std::vector<LoraSpec>& specs() const { return specs_; }
  const LoraSet& set() const { return set_; }
  bool dynamic() const { return dynamic_; }
  // a request's (dynamic), one more behind them that is always 1 (what is no LoRA of a request, in a branch with them); empty otherwise
  std::vector<float> strengths_of(const std::vector<float>* s) const;
  int one_slot() const { return dynamic_ ? (int)specs_.size() : -1; }

 private:
  const LoraSet& of(const std::string& path, const LoraNames& names, const std::vector<LoraSpec>& loras, bool dynamic);
  std::vector<LoraSpec> expected_, specs_, next_specs_;
  LoraSet set_, next_;
  std::string next_path_, load_key_, small_key_;
  bool merged_ = false, dynamic_ = false, kept_ = false;
};

}  // namespace korat
