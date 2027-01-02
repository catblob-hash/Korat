// Execution plans: a model as somebody outside the engine runs it (a plugin's model executor, docs/kernels.md). A plan is data: ops of the kernel library (kernels/kernels.h) in the order in which
// dependency order, the buffers between them, and what is to be read back. The library chooses the dispatches. The engine brings the weights, finds the room and launches.
//
//   model    prepared weights and constants under a key of the caller's, in VRAM until something else needs the room (VramGov) or the engine ends
//   run      steps over buffers. A buffer lives from the first step that has it to the last; what is kept lives on in its session, for the session's next run
//   group    connected ops, possibly with several edges or results visible outside. Only values private to a dispatch can disappear. Nobody
//            has to draw groups (Run::join finds them), and a plan names no card: each kernel library fuses what it has kernels for. {"fuse": [ops], "one": true}: it has to be a single launch, else
//            the run fails (an official plugin's tests: a group that falls apart is slower, though the bits are the same)
//
// Nothing a plan says is believed. The library says of every op which bytes it reads and writes (check), and each has to lie in its buffer; model data is never written; and what is read before
// anybody wrote it is zeros, not what another model left there.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include "kernels/kernels.h"
#include "runtime/datapath/pinned.h"
#include "runtime/runtime.h"

namespace korat::plan {

using json = nlohmann::json;

const KoratKernels& library();
json describe();  // its ops, fields and weights, for whoever writes plans

struct Matrix;  // row_ops.h
struct Weight {
  KoratWeight w{};
  DBuf part[4];
  std::shared_ptr<Matrix> matrix;  // (one of the row ops'; else the library's)
};
struct Model {
  std::map<std::string, Weight> weights;
  std::map<std::string, DBuf> data;
  size_t bytes = 0;
};
// {"weights": {name: {"kind", "shape": [..], "at": offset}}, "data": {name: [offset, values]}} out of `blob`, and what comes from files without passing by whoever asks:
//   "files": {f: {"path", "loras": [{"path", "strength"}], "lora_prefixes"}}, "precision": {"dtype", "act"} (engine_util.h parse_stage)
//   "matrices": {name: {"file": f, "of": [tensors without ".weight"], "glu": a gate and an up matrix, "turned": stored [inputs][outputs], "bias", "tall": pad rows to this multiple, "own": in the precision of the file; with it "steps": as
//   a network's own matrices lie, for its steps, and "room": outputs at least, zeros behind them; "whole": "qkv" | "block" | "alone": for the ops over whole sequences, a block's fused projection, its
//   other matrices, one outside of the blocks}}: for the row ops; or {"ones": [n, times]}: y [n] is the sum of so many pieces of x
//   Additional matrix forms: plan_linears.h and plan_parts.h
//   "convs": {name: {"file", "of": [prefixes], "transposed", "stride", "by": times so much, "of_x": what its input still lacks, "linear"}}: weights of the library's (weight norms folded in), and their biases
//   as <name>.b; "depthwise": {name: {"file", "of": prefix}}; "snakes": {name: {"file", "of": the alpha}} [alpha | 1 / alpha]
//   "books": {name: {"file", "of": [{"table" | "sum", "count"; "in", "out": prefixes}], "post": prefix}}: a residual quantiser as a table [q][v][d] and its bias <name>.b; with "search" (and "cosine"):
//   what code_search1d reads: <name>, <name>.half, <name>.cross, and where levels have an "in" <name>.in, the linear that makes the planes of all of them
//   "vectors": {name: {"file", "of", "room": values at least, "planes": for the kernels over planes}} in fp32; "tables": {name: {"file", "of": [..], "through": a matrix}} bf16 rows, one table behind the other
std::shared_ptr<Model> load(const json& j, const uint8_t* blob, size_t size);

// [a, b) bytes that were written
struct Written {
  std::vector<std::pair<size_t, size_t>> is;
  void add(size_t a, size_t b);
  bool covers(size_t a, size_t b) const;
  std::vector<std::pair<size_t, size_t>> missing(size_t a, size_t b) const;
};
struct Buffer {
  DBuf mem;
  size_t bytes = 0;
  Written written;
  // of whole numbers that lie in it: each is from 0 to below this (KoratSpan::below, below 0 too); a value of 32 bits each, 0: nobody said. Empty: nobody ever did
  std::vector<int64_t> below;
  void says(size_t from, size_t bytes, int64_t below);
  bool holds(size_t from, size_t bytes, int64_t below) const;
};
class Run;
struct Session {
  std::string model;
  std::map<std::string, Buffer> kept;
  std::map<int64_t, std::shared_ptr<Run>> made;  // plans that run more than once, by their caller's numbers
};

struct Stats { int ops = 0, launches = 0, fused = 0; size_t peak = 0; };

// A plan is bytes (who writes them: plugins/sdk/src/model.rs). n: a number in groups of seven bits, the lowest first; word: n letters and they; thing: a tag (0 buffer, 1 input, 2 a value between the
// ops of a group, 3 a word: something kept or a part of the model; + 8: from some value on) and its n, then where from.
//   1 | n words | n buffers: values each | n to keep: buffer, word | n to let go of, of what was kept: word | n inputs: byte in `blob`, values each | n steps | n to read: thing, values
//   step: 4 * ops + (0 one op nobody grouped; 1 a group; 2 a group that has to be one launch), its ops; or 4 * n + 3 and rows: the next n steps are a step of a network with so many rows, whose row
//         ops (row_ops.h) queue as stages of one launch where they can. rows + 2^20 times what it is: 1 a prompt's rows (a few of them queue too), 2 a part of a pass that is no step (its head);
//         + 4: of a network with recurrent layers beside its attention (rt::seg_general)
//   op: word, n fields: word, then a thing, or 4 and an int64, or 5 and a double
class Run {
 public:
  // blob: what inputs lie in; it has to stay. Throws where the plan is none
  Run(const uint8_t* plan, size_t plan_bytes, const Model& m, Session& s, const uint8_t* blob, size_t size);
  // The same plan with other inputs, that lie in `blob` as those did it was made with (a loop's: what is the same each time is looked at once)
  void on(const uint8_t* blob, size_t size);
  bool keeps() const;  // (what is kept has one name: such a plan runs once)
  size_t peak() const { return stats_.peak; }  // of its buffers, beside what the session holds
  bool again() const { return again_; }         // it can start over (it changes nothing that was there before it)
  // All its launches, behind what the stream has to do already. false: cancelled. look: called now and then on the way, for whoever waits for a run before this one. staging: page-locked memory
  // of large() bytes, the run's until it is done: inputs that do not go with the small ones pass through it, and nobody waits for them (none: they wait for all the stream has to do)
  bool launch(const std::atomic<bool>& cancel, const std::function<void()>& look = nullptr, uint8_t* staging = nullptr);
  size_t large() const;
  // What is to be read, one behind the other: how many bytes; copied behind the launches to `to`, which is page-locked
  size_t results() const;
  void fetch(uint8_t* to);
  const Stats& stats() const { return stats_; }

 private:
  struct Ref { int buffer = -1, input = -1, local = -1; Buffer* kept = nullptr; const DBuf* data = nullptr; const Weight* weight = nullptr; size_t off = 0; };
  struct Item { int op; std::vector<KoratValue> v; std::vector<Ref> ref; };
  struct Group { std::vector<Item> items; int locals = 0, step = -1; std::vector<size_t> room; bool one = false, drawn = false; };  // room: bytes a value has if it was declared as a buffer
  struct Named { std::string name; size_t at = 0, bytes = 0; int first = -1, last = -1; bool keep = false; };             // at: of an input
  struct Word { std::string s; int op = -2, buffer = -1; const Weight* weight = nullptr; const DBuf* data = nullptr; Buffer* session = nullptr; };  // (what it was found to be)
  struct Due { std::vector<std::pair<bool, int>> begin, end; };  // (an input?, which)
  void join(const std::vector<bool>& read);
  void place(Item& it);
  void group(Group& g);

  const Model& m_;
  Session& s_;
  const uint8_t* blob_;
  size_t size_;
  std::vector<Word> words_;
  std::vector<std::vector<int>> field_;  // by op and word
  std::vector<Named> buffers_, inputs_;
  std::vector<std::string> gone_;  // kept until now, no longer
  std::vector<Group> groups_;
  std::vector<int> steps_;  // by a group's step: its rows
  std::vector<Due> due_;
  std::vector<std::pair<Ref, size_t>> reads_;
  bool again_ = true;
  Stats stats_;
  // while it runs
  std::vector<Buffer> made_;
  std::vector<DBuf> came_;             // inputs: a buffer each, or a place in one that takes all the small ones
  std::vector<uint8_t*> came_at_;
  PinnedBuf small_[3];
  unsigned turn_ = 0;
  DBuf few_;
  std::vector<KoratItem> items_;
  std::vector<KoratSpan> spans_;
  std::vector<int> touched_;
  std::vector<int32_t> cut_;
};

}  // namespace korat::plan
