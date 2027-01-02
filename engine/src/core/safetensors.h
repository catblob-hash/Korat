// Memory-mapped safetensors reader with helpers to upload / convert tensors to the GPU. Also opens GGUF files
// (core/gguf.h): their tensors appear under the llama.cpp names and, for the architectures gguf::hf_names knows,
// under the Hugging Face names too. Sharded Hugging Face checkpoints open as one: the path of their
// `*.safetensors.index.json`, or of the folder holding it (or holding a single .safetensors file). PyTorch zip
// checkpoints (torch.save: .pth / .pt) open read-only too (core/pth.h: the state dict's tensors, no code run).
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"

namespace korat {

namespace gguf { struct Tensor; }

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
  bool turned = false;  // torch files: stored as the transpose of `shape`'s last two sizes (a view that was saved). to_f32 turns it, nothing else reads it
  char axes = 0;  // GGUF files of speech.cpp's codec: the axes as stored are others than `shape`'s, the makers' (gguf_speech.h speech_turned). to_f32 alone reads it right
  const TInfo* whole = nullptr;  // rows of another tensor (SafeTensors::split_rows): that tensor
  int made = -1;                 // SafeTensors::make: its bytes are worked out when they are read
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class SafeTensors {
 public:
  // path: a file, a folder or an index; or "file#prefix": of a file with several networks (as ComfyUI puts them together) the tensors whose names begin with
  // that, under their names without it; or "file.gguf!name": a torch file an audio.cpp package keeps in it
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const std::string& path() const { return path_; }
  const std::string& path(const TInfo& t) const { return t.shard >= 0 ? shards_[t.shard]->path_ : path_; }  // of the file it lies in
  bool has(const std::string& name) const { return find(name) != nullptr; }
  const TInfo& info(const std::string& name) const;
  const TInfo* find(const std::string& name) const;
  const std::map<std::string, TInfo>& all() const { return idx_; }
  const std::map<std::string, TInfo>& more() const { return part_idx_; }  // what split_rows, alias and make(rows) added: not among all()'s
  // A linear whose rows are several projections (FLUX.2's linear1: q, k, v and the MLP's pair) under a name of its own for
  // rows [r0, r0 + n): `part`.weight and its per-row scales / bias are those rows, everything else of `prefix` is shared.
  // The parts load like any linear, in any format stored by rows; all() lists the file's own tensors only.
  void split_rows(const std::string& part, const std::string& prefix, int64_t r0, int64_t n);
  // Tensor `of`, or its rows [r0, r0 + n), under another name as well (checkpoints of one model that name their tensors differently). all() does
  // not list it
  void alias(const std::string& name, const std::string& of, int64_t r0 = 0, int64_t n = 0);
  // ... a convolution of one tap [N, K, 1] as the matrix [N, K] it is
  void alias_matrix(const std::string& name, const std::string& of);
  // A matrix [N, K] that is in no file (put together from others), kept in a file of its own that is gone with this object and read like the rest: not in all()
  void make(const std::string& name, int64_t N, int64_t K, const std::vector<bf16_t>& v);
  // A low-rank change of this model's linears as a file of its own (PEFT: `adapter_model.safetensors` with its adapter_config.json beside): W + alpha / r * B A,
  // added while a linear loads (models/layers.cpp, load_decoded) with one rounding, whatever it is stored as then
  struct Adapter {
    std::shared_ptr<SafeTensors> from;
    std::string a, b;  // [r, K], [N, r]
    float scale = 1.f;
    // row n of the linear takes row rows[n] of b (-1: none): a file whose rows lie otherwise, or a part of a stacked linear's (empty: as they are)
    std::shared_ptr<const std::vector<int>> rows;
    // instead of a, b: the Kronecker product of w1 [N1, K1] and w2 [N2, K2] (LoKr), its rows as `rows` says
    struct Kron {
      int N1 = 0, K1 = 0, N2 = 0, K2 = 0;
      std::vector<float> w1, w2;
      int rank = 0;               // w2 = a2 [N2, rank] b2 [rank, K2] (0: a full matrix)
      std::vector<float> a2, b2;
    };
    std::shared_ptr<const Kron> kron;
    std::string a2, b2;  // a second pair: (b a) times (b2 a2) element by element (LoHa)
    std::string diff;    // instead of a, b: the whole change, [N, K]
    // DoRA: the lengths the changed matrix's rows ([N] or [N, 1]) or columns ([1, K]) are brought to; the file's strength is then `strength`, not in `scale`
    std::string mag;
    float strength = 1.f;
    bool plain() const { return !kron && a2.empty() && diff.empty() && mag.empty(); }
  };
  void add_adapter(const std::string& path);
  // ---- a file in another form than the makers' as if it had theirs (llm/drama_files.cpp, models/fish_codec_files.cpp)
  // A tensor whose bytes `read` works out: [off, off + n) of them into dst, on any thread
  using Maker = std::function<void(size_t off, size_t n, uint8_t* dst)>;
  void make(TInfo t, Maker read);
  // ... a form of `t.name` beside the file's own, which form() alone gives (models/stored_forms.h nf4_forms); all() and find() do not know it
  void make_form(TInfo t, Maker read);
  const TInfo* form(const std::string& name) const { auto it = forms_.find(name); return it == forms_.end() ? nullptr : &it->second; }
  bool has_forms() const { return !forms_.empty(); }
  void make(const std::string& name, std::vector<int64_t> shape, std::function<std::vector<float>()> values);  // ... fp32
  // `name`: rows [r0, r0 + n) of tensor `of` (its first dimensions together), as `shape`; among all()'s, as if the file had it
  void piece(const std::string& name, const std::string& of, int64_t r0, std::vector<int64_t> shape);
  void drop(const std::string& name) { idx_.erase(name); }
  void put_meta(const std::string& key, const std::string& v) { meta_[key] = v; }
  void as_gguf();  // its tensors count as a GGUF file's (TInfo::gg): some are in ggml's blocks
  // ... one linear's change, from any file (models/lora_files.h). A model whose linears all come this way keeps the formats it is stored in: what is quantised
  // is decoded, changed and quantised again (with add_adapter's it becomes what the caller asks 16-bit weights to be)
  // A GGUF file's blocks stay as they are: every launch adds what is of low rank (models/layers.h Linear::tail); any other change makes 16-bit weights of them
  void change(const std::string& linear, Adapter a);
  // Another file's tensors as this one's (a model in two files, whole tensors that come with a LoRA): `name` says what one is called here ("": it stays out). One
  // that is here already is replaced. How many came. path: a single file; its blocks are read as they are whatever this file is
  int overlay(const std::string& path, const std::function<std::string(const std::string&)>& name);
  // a small tensor's change (a norm's weights, a bias), added wherever it is read as fp32
  void add_values(const std::string& name, const std::vector<float>& v);
  void drop_changes() { adapters_.clear(); added_.clear(); keep_format_ = false; }  // (not while something loads from it)
  bool changes_keep_format() const { return keep_format_; }
  // bytes the changes' factors take beside weights that stay in blocks (0: not a GGUF file)
  size_t tail_bytes() const;
  const std::vector<Adapter>* adapters(const std::string& prefix) const {
    auto it = adapters_.find(prefix);
    return it == adapters_.end() ? nullptr : &it->second;
  }
  // the linear a part belongs to (its format metadata), any other prefix itself
  const std::string& whole_of(const std::string& prefix) const {
    auto it = parts_.find(prefix);
    return it == parts_.end() ? prefix : it->second;
  }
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
  void read_at(const TInfo& t, size_t off, size_t n, uint8_t* dst) const;  // bytes [off, off + n) of it, on the caller's thread
  // rows of a 2D tensor placed per `dst` (Uploader::read_rows: asynchronous inside an UploadBatch)
  void read_rows(const TInfo& t, const RowDst& dst) const;
  // the file holding `t` and its byte offset there (sharded: the shard's); file() is the single file of an unsharded one
  const FileSrc& file() const { return src_; }
  const FileSrc& file(const TInfo& t) const { return t.shard >= 0 ? shards_[t.shard]->src_ : src_; }
  size_t file_offset(const TInfo& t) const {
    seen(t);
    if (t.made >= 0) FAIL("%s: worked out while it is read, it lies in no file (read_at)", t.name.c_str());
    const SafeTensors& f = t.shard >= 0 ? *shards_[t.shard] : *this;
    return (size_t)(f.base_ - f.map_) + t.offset;
  }
  // Where `t`'s bytes lie as they are, for who reads rows here and there by itself: the file, its descriptor and the offset. FAILs for one that is
  // coded in a compressed file (tables read by rows are not: codec/pak/pak_make.cpp left_as_is)
  void lies(const TInfo& t, std::string& path, int& fd, uint64_t& off) const;
  // where `t` ends in its file (0: it lies in none), for who asks whether a file is all there: also of a tensor whose bytes nobody may read as they lie (turned, axes)
  size_t file_end(const TInfo& t) const {
    mark(t);
    if (t.made >= 0) return 0;
    const SafeTensors& f = t.shard >= 0 ? *shards_[t.shard] : *this;
    return (size_t)(f.base_ - f.map_) + t.offset + t.nbytes;
  }
  bool sharded() const { return shards_.size() > (kept_ ? 1 : 0); }

  // CPU conversions (GGUF block-quantised tensors: ggml's dequantisation)
  std::vector<float> to_f32(const std::string& name) const;     // (with add_values' changes)
  std::vector<float> fp8_f32(const std::string& name) const;    // the same of scales in fp8 e4m3, which some files call U8 (ComfyUI takes those bytes as fp8 too)
  std::vector<float> stored_f32(const std::string& name) const;
  std::vector<float> straight_f32(const TInfo& t) const;        // ... as it lies in the file
  std::string str_u8(const std::string& name) const;  // e.g. comfy_quant JSON

  // GPU uploads (weights: non-scratch allocations)
  DBuf upload_raw(const std::string& name) const;
  DBuf upload_bf16(const std::string& name) const;  // converts f32/f16 -> bf16 if needed
  DBuf upload_f32(const std::string& name) const;   // converts to f32 (small tensors)

  // KORAT_LOAD_AUDIT=1, as the process ends (it goes without destructors): of every file, those still open too (models whose blocks are streamed keep theirs), what no opening of it has read
  static void audit_open();

 private:
  // KORAT_LOAD_AUDIT=1 (tools/paper): when a checkpoint is closed that a model was loaded from, the tensors nobody asked for
  void seen(const TInfo& t) const;  // its bytes are asked for
  void mark(const TInfo& t) const;
  void audit(bool tell = true) const;
  void now_open() const;
  mutable std::mutex seen_mu_;
  mutable std::set<std::pair<int, size_t>> seen_;  // (shard, offset)
  bool shard_ = false;                             // of another SafeTensors, which keeps the book
  std::string path_;
  int fd_ = -1;
  FileSrc src_;  // fd_ + an O_DIRECT descriptor
  mutable std::mutex small_mu_;
  mutable bool small_ready_ = false;
  mutable size_t small_min_ = 0;  // tensors from this size on are read where they are
  mutable std::vector<uint8_t> small_;                  // small tensors, packed
  mutable std::map<size_t, size_t> small_off_;          // tensor data offset -> offset in small_
  uint8_t* map_ = nullptr;  // (a compressed file's: addresses for the original's bytes, filled where data() is asked for them)
  size_t size_ = 0;
  const uint8_t* there(size_t offset, size_t n) const;  // the bytes of a tensor at `offset`, in the mapping
  mutable std::mutex fill_mu_;
  mutable std::map<size_t, size_t> filled_;
  mutable const uint8_t* pak_map_ = nullptr;  // the compressed file itself
  const uint8_t* base_ = nullptr;
  std::map<std::string, TInfo> idx_;
  std::map<std::string, TInfo> part_idx_;     // split_rows: tensors of the parts
  std::map<std::string, std::string> parts_;  // ... part prefix -> the linear's
  std::map<std::string, std::vector<Adapter>> adapters_;
  bool keep_format_ = false;
  std::map<std::string, std::vector<float>> added_;
  std::map<std::string, std::string> meta_;
  bool gguf_ = false;
  struct Made { Maker read; std::shared_ptr<std::vector<uint8_t>> all; };  // all: data()'s
  mutable std::vector<Made> made_;
  std::map<std::string, TInfo> forms_;
  mutable std::mutex made_mu_;
  std::vector<std::unique_ptr<SafeTensors>> shards_;
  SafeTensors* kept_ = nullptr;               // one of them: the file of make() with values
  SafeTensors() = default;
  void open(const std::string& path);
  void open_gguf();
  void gguf_parts(std::vector<gguf::Tensor>& ts);
  void open_index(const std::string& index);
};

}  // namespace korat
