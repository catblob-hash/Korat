// Linears with weights of one to two bits (arch/lowbit.h) behind the usual calls: a Linear with `low` set is one, quant_act / linear / linear_swiglu hand it on to
// these. Its weights are the file's, repacked without loss; its activations are rows in 16 bits (8 where the stage's A has 8)
// with a scale per 128 values.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "arch/lowbit.h"
#include "models/layers.h"

namespace korat {

struct LowBit {
  kern::lb::Fmt f = kern::lb::Fmt::B1;
  int had = 0;                            // block of the Walsh-Hadamard transform in front of it, 0: none
  DBuf sign;                              // ... and the +-1 before that [K] fp32
  std::map<const float*, DBuf> vecs;      // a norm's weights times `sign`, by the norm's
  std::string from;                       // the file's type(s), for logs
  bool gguf = true;                       // ... of a GGUF file
  // weights in a GGUF file's block formats (arch/blockq.h): the stacked matrices, runs of rows of one format each. f, had, sign are not theirs
  struct Part { kern::bq::Fmt f; int n0 = 0, n = 0; size_t off = 0; };
  std::vector<Part> parts;
  bool two = false;                       // gate and up of two formats: parts[0] and [1], rows in the order of the outputs (else a pair's rows are woven: [16 gate | 16 up])
  int nk = 0, rep = 1;                    // the row's groups of 128 inputs are the file's in another order (kern::bq::ActA)
  bool nf4 = false;                       // all parts are bitsandbytes' NF4
  bool copies = false;                    // only stored so: every launch runs on a bf16 copy (low_dense), as a bf16 linear in fragments
};
// a linear whose products decode its weights themselves
inline bool low_native(const Linear& l) { return l.low && !l.low->copies; }

// ---- DiT blocks: bf16 linears whose weights are one scale times -1, 0, 1 a group of 128 inputs (Bonsai image), kept in 1.1 or 1.7 bits
// L (loaded: bf16 in fragments) -> packed, LowBit::copies set; false, L as it was: no such weights or shape. like: the format it has to have (null: any)
bool pack_low(Linear& L, const std::shared_ptr<LowBit>& like = nullptr);
Linear low_dense(const Linear& L, WT wt = WT::BF16);  // its bf16 weights again (scratch), bit for bit; NF4's: as bitsandbytes decodes them, bf16 or fp16
// whether the first linears of these blocks have such weights, by some rows of each (host)
bool low_values(const SafeTensors& st, const std::vector<std::vector<std::vector<LinearSpec>>>& specs);
std::string low_name(const Linear& L);  // "W 1.73 bits"

// `prism.hadamard.*` of a GGUF file: which weights are rotated (by their llama.cpp names), the block, the signs by width
struct Hadamard {
  int block = 0;
  std::vector<std::string> names;                 // rotated on their inputs
  bool table = false;                             // token_embd.weight holds rotated rows
  std::map<int, std::vector<float>> signs;        // by width; empty: none
  bool heads_grouped = false;                     // Gated DeltaNet's output matrices take the value heads in the published order already
  explicit operator bool() const { return block != 0; }
  bool has(const std::string& name) const;
  const std::vector<float>* sign(int width) const;  // null: none
};
Hadamard read_hadamard(const SafeTensors& st);
// the transform of a row in place (fp32, natural order, normalised), blocks of `block`: for rows of the table on the host. h = signs (H z)
void hadamard_rows(float* v, int K, int block);

// whether a tensor's type is one of these (Q1_0, Q2_0, PQ2_0, PTQ1_0)
bool low_type(const TInfo& t);
// gain: the matrix's own scale (NVFP4). scales: NF4's, one per 64 values. at: its rows lie there, `step` bytes apart (columns of a wider matrix, a whole number of blocks in)
struct LowPart {
  const SafeTensors* st;
  const TInfo* t;
  float gain = 1.f;
  const uint8_t* at = nullptr;
  size_t step = 0;
  std::shared_ptr<const std::vector<float>> scales;
};
// Several matrices over the same inputs stacked into one. row: row n of the linear is row row[n] of the stack (null: as they come); col: its groups of 128 inputs
// likewise. h: null where the weights are not rotated. Rows are filled up to a multiple of 16
Linear load_low(const std::vector<LowPart>& parts, const std::vector<int>* row, const std::vector<int>* col, const Hadamard* h);

// ... in the block formats of arch/blockq.h (kern::bq::Fmt), as they are in the file. `pairs`: the rows are [16 gate | 16 up] by `row`, two matrices of one format.
// Not possible (another format, a width of the wrong kind): false, L untouched, `why` says it
bool block_type(const TInfo& t);
bool load_blocks(const std::vector<LowPart>& parts, const std::vector<int>* row, bool pairs, int nk, int rep, Linear& L, std::string* why = nullptr);
size_t block_bytes(const TInfo& t);  // what a matrix takes there (0: none of these)
bool block_fmt(int ggml_type, kern::bq::Fmt* f);
int block_type_of(kern::bq::Fmt f);  // the ggml type whose blocks a format is (-1: Q5_1's and Q4_1's as bytes)
// gelu(gate) up of a pair in blocks, as a stage of the open decode segment; false: not one (then the sums and the gate each on their own)
bool blocks_gelu(const Linear& lin, const QAct& qa, void* out, int64_t ldo);

// NF4 under many rows with activations of 16 bits: a copy in 16 bits for this launch and the GEMM of such weights, bitsandbytes' own numbers. Decoding costs the same for any number of rows, the
// blocks' own product reads the weights again every 48
bool low_by_copy(const Linear& lin, int M, WT act);
// the activations quant_act made for such a launch
inline bool low_copied(const QAct& qa) { return qa.xt == WT::BF16 || qa.xt == WT::F16; }
void low_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps, const Linear& lin, int bits);
// The rows between an MLP's two linears. Behind them, for a gate and an up matrix in two block formats, the gate's sums of up to kSegSkinnyMaxRows rows: one launch makes both, and its
// table says how far those are from the rows in 32 bits, which two buffers of their own may exceed. While it lives low_linear puts the sums of rows it writes here there
class GluRows {
 public:
  GluRows(const Linear& gate_up, int M, size_t bytes);
  ~GluRows();
  GluRows(const GluRows&) = delete;
  GluRows& operator=(const GluRows&) = delete;
  void* get() const { return b_.get(); }
  template <class T>
  T* as() const { return b_.as<T>(); }
  static float* sums(const void* out, size_t bytes);  // null: `out` lies in no such rows, or they have no room

 private:
  DBuf b_;
  size_t rows_ = 0, sums_ = 0;  // bytes of the rows; where the sums begin (0: none)
  GluRows* up_;
};
void low_linear(const Linear& lin, const QAct& qa, void* out, int64_t ldo, kern::OutMode mode, bool swiglu);
// its first n outputs alone, fp32 (n: whole tiles of 64); false: it cannot (rows of more matrices than one, or in another order)
bool low_can_first(const Linear& lin);
bool low_first(const Linear& lin, const QAct& qa, int n, float* out, int64_t ldo);
std::string low_desc(const Linear& lin, int bits);
inline int low_bits(WT act) { return act == WT::I8 || act == WT::FP8 || act == WT::I4 ? 8 : 16; }  // of the activations' codes where the stage asks for `act`

}  // namespace korat
