// Checkpoint access for the LLM engine: a Hugging Face directory (sharded safetensors + index) or a single
// safetensors file, with tensor names canonicalised (text-model prefix stripped: "layers.3.mlp.gate.weight",
// "embed_tokens.weight", "norm.weight", "lm_head.weight", "mtp...."). Vision tensors are ignored.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "llm/expert_lora.h"
#include "models/layers.h"
#include "models/lora_files.h"
#include "models/stored_forms.h"

namespace korat::llm {

class Source {
 public:
  explicit Source(const std::string& path, const std::string& with = "", const std::vector<LoraSpec>& loras = {});  // with: a model's second file; loras: Drama 3's, added as its linears load (llm/drama_files.cpp); of others nothing happens here (adapt)
  const std::string& dir() const { return dir_; }
  bool has(const std::string& name) const { return map_.count(name) > 0; }
  const TInfo& info(const std::string& name) const;
  const SafeTensors& file(const std::string& name) const;
  std::string full(const std::string& name) const;  // name inside its file
  std::vector<std::string> names() const;
  // the matrix a tensor belongs to: "x.weight" for the scales, offsets, packed codes of a quantised one
  static std::string part_of(const std::string& name);
  // what LoRAs add to a linear (its name without ".weight"); null: nothing
  const std::vector<SafeTensors::Adapter>* changed(const std::string& linear) const {
    const std::string w = linear + ".weight";
    if (!has(w)) return nullptr;
    const std::string f = full(w);
    return file(w).adapters(f.substr(0, f.size() - 7));
  }
  // other names for the tensors (llm/ssm.cpp)
  void rename(const std::function<std::string(const std::string&)>& to);
  // ... the tensors under names of a view's own, and no others: for each file the (name here, name in the file) it returns, which may be made there
  // first (SafeTensors::alias, split_rows, change). llm/song.h
  using View = std::function<std::vector<std::pair<std::string, std::string>>(SafeTensors&)>;
  void view(const View& of);
  // the tensors of another file whose names begin with `prefix`, over those of that name there are (the next-token layer in a file of its own); how many
  int add(const std::string& path, const std::string& prefix);
  // tensor `its` of another file in place of `name`
  void over(const std::string& name, const std::string& path, const std::string& its);
  // what merged adapters change that is not read as a linear (lora.cpp): of each layer's routed experts; of the embeddings (E += scale (B A)^T, A [r, V], B [H, r])
  std::vector<std::vector<ExpertChange>> expert_changes;
  struct EmbedChange { std::shared_ptr<SafeTensors> from; std::string a, b; float scale; };
  std::vector<EmbedChange> embed_changes;
  // config.json next to the weights ("" if none)
  std::string config_path() const;
  // a GGUF file: that file (its metadata has the configuration)
  const SafeTensors* gguf() const { return !files_.empty() && files_[0]->is_gguf() ? files_[0].get() : nullptr; }
  // tensors stored as x16 (Korat store: x16.json): canonical name -> file path
  bool has_x16(const std::string& name) const { return x16_.count(name) > 0; }
  const std::string& x16_path(const std::string& name) const;
  std::vector<std::string> x16_names(const std::string& prefix) const;
  // Tensors a GGUF file has in another order than the published ones (gguf_model.cpp, gguf_turns): row r as published is the file's row rows[r]; a
  // row's column block c of `unit` is the file's block cols[c]. host_f32 and load_lin put them back
  struct Turn {
    std::vector<int> rows, cols;
    int unit = 0;
  };
  std::map<std::string, Turn> turns;
  std::map<std::string, Turn> lora_turns;  // ... those a GGUF adapter's rows and columns have where the model is a folder (its own tensors have none)
  std::map<std::string, std::vector<int>> stacks;  // several matrices one below the other, by the first one's name: row i of what is made of them is row [i] of the stack
  // a GGUF file's NVFP4 matrices have a scale of their own beside them (X.scale): by the matrix's name; host_f32, gguf_rows16 and the block loader multiply by it. 1: none
  // (matrices stacked in one tensor may have one each: that of the at-th)
  float gain(const std::string& name, int64_t at = 0) const {
    auto it = gains_.find(name);
    return it == gains_.end() ? 1.f : it->second.size() == 1 ? it->second[0] : it->second.at((size_t)at);
  }
  // A matrix in groups of 32 columns with a scale each (compressed-tensors' "pack-quantized" of 8 or 4 bits: `weight_packed`; "mxfp8-quantized": fp8 with powers of two): to the
  // rest of the loader a bf16 matrix `<name>.weight`, whose values are rounded once (fp8's not at all). coded_rows16: all its rows
  bool coded(const std::string& name) const { return coded_.count(name) > 0; }
  // bitsandbytes' NF4 matrices as such ones too: all (a type was chosen for them), or the gates alone, which the kernels take in 16 bits. The others stay as they are: nf4()
  void decode_nf4(bool all);
  // ... such a matrix as one in blocks (gguf::NF4: `<name>.weight`, [N, K], its codes' place in the file), null: none; and its scales, one per 64 values.
  // The matrices of models/stored_forms.h as well (Muse Glimmer's INT4, ModelOpt's NVFP4): in ggml's blocks here (block_gain: ModelOpt's scale_2, not in them), in 16 bits by info() and file()
  const TInfo* nf4(const std::string& name) const {
    auto it = nf4_.find(name);
    return it == nf4_.end() ? nullptr : &it->second;
  }
  float block_gain(const std::string& name) const { return form(name) ? form(name)->gain : gain(name); }
  // the matrix in a form of that kind (null: none), whose rows it reads one by one
  const StoredForm* form(const std::string& name) const {
    auto it = forms_.find(name);
    return it == forms_.end() ? nullptr : it->second.get();
  }
  // a routed expert's matrix ("layers.3.mlp.experts.7.up_proj.weight") in such a form, looked up when asked for (null: none)
  std::shared_ptr<const StoredForm> expert_form(const std::string& name) const;
  std::vector<float> nf4_scales(const std::string& name) const;
  // a matrix's rows and columns (NF4's lie in the file as one column of bytes, ComfyUI's codes of four and six bits several to a byte)
  std::vector<int64_t> shape(const std::string& name) const;
  // A LoRA file's changes: those matrices become <name>.weight + strength alpha / r B A, in fp32, rounded once (a coded matrix too). Names as models/lora_files.h reads them, and
  // "<layer>/<module>/<linear>/A", ".../B" (HoppouAI's trainer)
  void adapt(const LoraSpec& l);
  bool merged() const { return merged_; }  // the constructor's LoRAs are in (Drama 3's: its files name and cut the matrices otherwise)
  void coded_rows16(const std::string& name, bool f16, uint16_t* out) const;
  const Turn* turn(const std::string& name) const {
    auto it = turns.find(name);
    return it == turns.end() ? nullptr : &it->second;
  }

 private:
  void add_mtp();
  std::string dir_, single_;
  std::vector<std::unique_ptr<SafeTensors>> files_;
  std::map<std::string, std::pair<int, std::string>> map_;
  std::map<std::string, std::string> x16_;
  std::map<std::string, std::vector<float>> gains_;
  std::map<std::string, TInfo> coded_, nf4_;
  std::map<std::string, std::shared_ptr<const StoredForm>> forms_;
  StoredForm::Told told_;
  void find_coded();
  void find_forms();
  bool merged_ = false;
};

// Rows of [gate; up] (F rows each) re-interleaved as [16 gate | 16 up] groups (fused SwiGLU epilogue).
std::shared_ptr<const std::vector<int>> swiglu_map(int F);

// A linear stacked from `parts` (canonical names without ".weight") along N, converted per `conv`, rows placed per
// `place`. Parts may live in different shards (then they must be 16-bit).
Linear load_lin(const Source& s, const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place = {});
// append zero rows (scale 1) until N is a multiple of `mult` (the WMMA GEMM needs N % 8 == 0)
void pad_rows(Linear& L, int mult);
// rows -> fragments, for a small matrix (N a multiple of 8) whose prefills run on the assembly GEMM: x stays in rows (models/layers.cpp act_layout), the columns are split over the waves
// (sched gemm_split). Nothing on the HIP path, or where the decode steps are launches that read rows (KORAT_SEG=0)
void frag_linear(Linear& L);
void step_linear(Linear& L, WT xt);  // (the module for NVIDIA cards)
// a matrix of few outputs that lies in fragments: x stays in rows (sched::WeightUse::LlmNarrow)
inline void narrow_linear(Linear& L) { if (!L.low && L.wl == kern::Layout::Frag && L.N <= 384 && L.K >= 1024) L.use = sched::WeightUse::LlmNarrow; }
// fp32 vector (norm weights get `add` = 1 for (1 + w) norms)
DBuf load_vec(const Source& s, const std::string& name, float add = 0.f);
std::vector<float> host_f32(const Source& s, const std::string& name);
// the value of each byte of an fp8 (e4m3fn) tensor
const std::vector<float>& fp8_values();
// rows [r0, r0 + n) of a GGUF file's matrix of any type (as published), as bf16 or fp16, its values rounded once: [n][K]. `at`: of a stack of matrices
// [E][N][K] the one meant; `one`: on the caller's thread
void gguf_rows16(const Source& s, const std::string& name, int64_t r0, int64_t n, bool f16, uint16_t* out, int64_t at = 0, bool one = false);

}  // namespace korat::llm
