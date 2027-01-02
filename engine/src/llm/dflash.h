// The block drafter DFlash 2 (published as `*-DFlash2`, `dflash-*.gguf`): a small transformer that guesses a whole block of tokens in one pass, from what some layers of the model made of
// the tokens read so far. Transcribed from the makers' code (z-lab/dflash, MIT); the kernels are the engine's. dflash.cpp says how it runs, spec.h how its guesses are used.
#pragma once
#include <string>
#include <vector>
#include "arch/llm_kernels.h"
#include "llm/config.h"
#include "llm/weights.h"
#include "models/layers.h"
#include "runtime/runtime.h"

namespace korat::llm {

struct LoadOpts;

struct DraftCfg {
  int hidden = 0, layers = 0, heads = 0, kv_heads = 0, D = 0, ffn = 0, vocab = 0;
  int block = 0, mask = 0;            // tokens of a block (the one sampled last, then masks); the mask's id
  int taps = 0, group = 0;            // of the convolution over a block's rows
  int rank = 0, topk = 0;             // of the choice among the candidates
  int window = 0;
  bool causal = false;                // a row of a block sees the rows behind it too, unless
  bool mixed = false;                 // Qwen4: it reads the input of the next layer's attention (the streams mixed), not the streams' mean
  float eps = 1e-6f, theta = 1e7f, mult = 1.f, cap = 0.f, emb = 1.f;
  std::vector<int> at;                // behind which of the model's layers it reads
};
// what a file or folder says of itself; false: no such drafter (why: what it is instead). c: the model's
bool draft_config(const Source& s, const Config& c, DraftCfg& d, std::string* why);
// a drafter beside the model: dflash-*.gguf, *DFlash2*.gguf there or in MTP/, a folder *DFlash2* or *-assistant in it, NAME-assistant next to its folder NAME ("": none)
std::string draft_beside(const Source& model, const Config& c);
bool is_draft_file(const std::string& path);
// VRAM it takes: its linears as they are loaded beside a model with these options, the keys of all slots
double draft_bytes(const Source& s, const DraftCfg& d, const LoadOpts& o);

// rows of a host table [rows][K] in any type
struct HostTable {
  const Source* s = nullptr;
  std::string name;
  const uint8_t* at = nullptr;
  int gg = -1;
  DT dt = DT::BF16;
  int64_t n = 0;
  int K = 0;
  void open(const Source& src, const std::string& tensor);
  void row(int64_t r, float* o) const;
};

struct DraftLayer {
  Linear q, kv, o, gate_up, down;     // kv: [k; v]
  Linear ac, mc;                      // the convolutions' filters out of the rows, in front of / behind the attention, the MLP: [2][taps][groups]
  DBuf ln1, ln2, qn, kn, ab, mb;      // norms; their fixed parts [2][taps][hidden]
};
struct Draft {
  DraftCfg c;
  std::unique_ptr<Source> src;
  std::vector<Linear> fc;             // [hidden][hidden] a layer it reads
  DBuf nc, norm;                      // behind their sum; behind the last layer
  std::vector<DraftLayer> l;
  Linear gate;                        // the choice's [rank][hidden]
  HostTable pred, succ;
  std::vector<float> inv_freq, mask_row;
  // K / V: a ring of pages a slot, [layers][slots][ring] pages, and the table that says so for every page number
  DBuf k, v, ptab;
  int ring = 0;
  size_t page_bytes() const { return (size_t)c.kv_heads * kern::KV_PAGE * c.D * 2; }
  DBuf mean_u, mean_1;                // constants of the streams' mean
  int64_t passes = 0;
};

}  // namespace korat::llm
