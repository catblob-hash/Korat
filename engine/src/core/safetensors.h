// Memory-mapped safetensors reader with helpers to upload / convert tensors to the GPU. Also opens GGUF files
// (core/gguf.h): their tensors appear under the llama.cpp names and, for the architectures gguf::hf_names knows,
// under the Hugging Face names too. Sharded Hugging Face checkpoints open as one: the path of their
// `*.safetensors.index.json`, or of the folder holding it (or holding a single .safetensors file). PyTorch zip
// checkpoints (torch.save: .pth / .pt) open read-only too (core/pth.h: the state dict's tensors, no code run).
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"

namespace korat {

enum class DT { F32, F16, BF16, I8, U8, I32, I64, F8E4M3, OTHER };
size_t dt_size(DT d);

struct TInfo {
  std::string name;
  DT dt = DT::OTHER;
  std::vector<int64_t> shape;
  size_t offset = 0, nbytes = 0;
  int gg = -1;  // GGUF files: the ggml type (gguf::Type); block-quantised ones have dt OTHER
  // GGUF files: stored row length when it is not shape.back(): ComfyUI-GGUF stores some tensors flattened to rows of
  // 256 and records the real shape in comfy.gguf.orig_shape.<name>; `shape` is the real one. Only whole-tensor
  // dequantisation (to_f32 / upload_*) reads such a tensor correctly
  int64_t gg_row = 0;
  int shard = -1;  // sharded checkpoints (an .index.json): the shard file holding it
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const std::string& path() const { return path_; }
  bool has(const std::string& name) const { return idx_.count(name) > 0; }
  const TInfo& info(const std::string& name) const;
  const TInfo* find(const std::string& name) const;
  const std::map<std::string, TInfo>& all() const { return idx_; }
  const std::map<std::string, std::string>& metadata() const { return meta_; }
  bool is_gguf() const { return gguf_; }
  std::string meta(const std::string& key, const std::string& def = "") const {
    auto it = meta_.find(key);
    return it == meta_.end() ? def : it->second;
  }
  // tensor bytes: small tensors (< 1 MB: scales, norms, biases, quantisation metadata) from a cache filled with one
  // parallel read of all of them on first use (faulting them in one by one behind a model's 8 MB reads cost ~2 ms
  // each), larger ones from the mapping
  const uint8_t* data(const TInfo& t) const;
  const uint8_t* data(const std::string& name) const { return data(info(name)); }
  // drop that cache (pointers from data() for small tensors become invalid; the next call fills it again). For
  // models whose shards hold many small tensors that are only needed once, e.g. DS4's expert scales (17 GB)
  void release_small() const;
  // raw tensor bytes into host memory through the Uploader's readers (faster than faulting the mapping in)
  void read(const TInfo& t, void* dst) const;
  // rows of a 2D tensor placed per `dst` (Uploader::read_rows: asynchronous inside an UploadBatch)
  void read_rows(const TInfo& t, const RowDst& dst) const;
  // the file holding `t` and its byte offset there (sharded: the shard's); file() is the single file of an unsharded one
  const FileSrc& file() const { return src_; }
  const FileSrc& file(const TInfo& t) const { return t.shard >= 0 ? shards_[t.shard]->src_ : src_; }
  size_t file_offset(const TInfo& t) const {
    const SafeTensors& f = t.shard >= 0 ? *shards_[t.shard] : *this;
    return (size_t)(f.base_ - f.map_) + t.offset;
  }
  bool sharded() const { return !shards_.empty(); }

  // CPU conversions (GGUF block-quantised tensors: ggml's dequantisation)
  std::vector<float> to_f32(const std::string& name) const;
  std::string str_u8(const std::string& name) const;  // e.g. comfy_quant JSON

  // GPU uploads (weights: non-scratch allocations)
  DBuf upload_raw(const std::string& name) const;
  DBuf upload_bf16(const std::string& name) const;  // converts f32/f16 -> bf16 if needed
  DBuf upload_f32(const std::string& name) const;   // converts to f32 (small tensors)

 private:
  std::string path_;
  int fd_ = -1;
  FileSrc src_;  // fd_ + an O_DIRECT descriptor
  mutable std::mutex small_mu_;
  mutable bool small_ready_ = false;
  mutable std::vector<uint8_t> small_;                  // small tensors, packed
  mutable std::map<size_t, size_t> small_off_;          // tensor data offset -> offset in small_
  uint8_t* map_ = nullptr;
  size_t size_ = 0;
  const uint8_t* base_ = nullptr;
  std::map<std::string, TInfo> idx_;
  std::map<std::string, std::string> meta_;
  bool gguf_ = false;
  std::vector<std::unique_ptr<SafeTensors>> shards_;
  void open_gguf();
  void open_index(const std::string& index);
};

}  // namespace korat
