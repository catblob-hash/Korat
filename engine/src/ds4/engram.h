// Engram n-gram memory of DeepSeek-V4.1 (layers 1 and 14): hash ids of the 2..4-grams ending at each position
// (inference/engram.py NgramHashState, exact int64 arithmetic), and the table rows read from the shards on NVMe.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "ds4/ds4.h"

namespace korat::ds4 {

class Engram {
 public:
  // json: tables exported by tools/ref/ds4_ref.py export-engram
  Engram(const std::string& json_path, const Ckpt& ck, const Config& c);
  ~Engram();
  int n_layers() const { return (int)layer_ids_.size(); }
  int index_of(int layer) const;  // -1 if not an engram layer
  static constexpr int kCols = 24, kDim = 256;
  // append tokens to the history and compute the row ids of the new positions: ids [T][n_layers][24]
  void hash(const int* tokens, int T, std::vector<int64_t>& ids);
  void reset() { hist_.clear(); }
  // read rows of engram layer li: w [n][256] e4m3, s [n][8] e8m0 (host buffers)
  void read_rows(int li, const int64_t* ids, int64_t stride, int n, uint8_t* w, uint8_t* s);

 private:
  std::vector<int> layer_ids_;
  std::vector<int32_t> token_map_;
  int pad_ = 2;
  std::vector<int64_t> mult_;    // [layers][4]
  std::vector<int64_t> primes_;  // [layers][3][8]
  std::vector<int64_t> offs_;    // [layers][24]
  std::vector<int32_t> hist_;    // compressed ids of the sequence
  struct Tab {
    int fd_w = -1, fd_s = -1;
    size_t off_w = 0, off_s = 0;
    int64_t rows = 0;
  };
  std::vector<Tab> tabs_;
  const Ckpt* ck_ = nullptr;
  void open_table(int li);  // lazily, per engram layer: the hashes need only the json
};

}  // namespace korat::ds4
