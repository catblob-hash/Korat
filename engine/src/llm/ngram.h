// Qwen4 per-layer n-gram embeddings (PLE): a ~20B-parameter hashed embedding table that stays on NVMe.
// Each token looks up (ngram_size - 1) * heads_per_ngram rows (16 x 128 bf16 on Qwen4-35B-A3B) whose ids depend only
// on the token history, so they are known before the forward pass starts. Rows are read from the store's x16 parts
// (blocks of 32 rows, ~5.5 KB compressed) with buffered reads (the page cache keeps hot blocks) and decoded on the
// CPU, or straight from bf16 checkpoint shards. A GGUF file has the table as one tensor of any type (IQ4_NL, Q5_1, Q8_0, BF16, FP8 with a scale ..), 72 to 320 bytes a row,
// and the hash's constants in its metadata: rows are read like the store's blocks, decoded on the CPU and handed over as bf16.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "llm/config.h"
#include "llm/weights.h"
#include "runtime/datapath/codec/x16.h"
#include "runtime/datapath/codec/x16_gpu.h"
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include <hip/hip_runtime.h>

namespace korat::llm {

class CpuPool;

class NgramTable {
 public:
  NgramTable();
  ~NgramTable();
  // `layer`: decoder layer (0-based) holding the table; ple_index: its position among the PLE layers
  void load(const Source& s, const Config& c, int layer, CpuPool* pool);
  int heads() const { return nh_; }
  int dim() const { return dim_; }  // per head
  // per-sequence context: the two previous tokens (eos-initialised)
  struct Ctx {
    int c1, c2;
  };
  Ctx fresh() const { return {eos_, eos_}; }
  // row ids of the tokens (advancing ctx) -> ids [n][heads]
  void ids(const int* tok, int n, Ctx& ctx, int64_t* out) const;
  // embedding rows of ids [n] -> out bf16 [n][dim] (host; CPU decode)
  void lookup(const int64_t* ids, int n, uint16_t* out) const;
  // GPU path: begin() starts the (buffered, parallel) reads of the compressed blocks the ids need; finish() waits
  // for them, decodes the blocks on the GPU and gathers the rows into out_dev bf16 [n][dim]. Overlap the two with
  // other work (the forward pass begins the reads before its first layer).
  struct Fetch;
  std::shared_ptr<Fetch> begin(const int64_t* ids, int n);
  void finish(Fetch& f, uint16_t* out_dev, hipStream_t st);
  double read_ms = 0;
  int64_t blocks_read = 0;

 private:
  struct Part {
    int64_t start = 0, rows = 0;
    std::unique_ptr<x16::File> f;         // x16 store
    std::vector<uint32_t> lut;
    const uint16_t* raw = nullptr;        // or bf16 rows in a mapped checkpoint
    int gg = -1;                          // or a GGUF file's rows: the type, bytes a row, where they lie; fp8: one scale of all
    size_t rb = 0;
    int fd = -1;
    uint64_t off = 0;
    float scale = 0.f;
  };
  int nh_ = 0, dim_ = 0, ngram_ = 3, hpn_ = 8, eos_ = 0;
  int64_t mult_[4] = {};
  std::vector<int64_t> hsize_, hoff_;
  std::vector<Part> parts_;
  CpuPool* pool_ = nullptr;
  std::unique_ptr<datapath::IoPool> io_;
  void* luts_dev_ = nullptr;  // [parts][4096] u32
  PinnedStage stage_{"n-gram staging"};  // compressed blocks (one fetch at a time; begin() to finish())
  int locate(int64_t r, int64_t& block, int& row) const;
  void load_gguf(const Source& s, const Config& c, int layer);
  void decode(const uint8_t* rows, const int64_t* at, int n, uint16_t* out) const;  // GGUF rows -> bf16: row i at byte at[i]
};

}  // namespace korat::llm
