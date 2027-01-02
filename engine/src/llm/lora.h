// LoRA adapters of a language model: PEFT's folders (adapter_config.json beside adapter_model.safetensors) and llama.cpp's GGUF adapters.
//
// Two ways onto the model. Merged while it loads (`--lora PATH[@S]`): the linears are what they are with it, a step costs what it did; for the model's whole life, and only from
// a safetensors folder (its values are there unrounded). So go the kinds that change more than a linear's sums as well: DoRA, routed experts (expert_lora.h), embeddings, whole tensors
// (modules_to_save), the picture encoder's linears (tower_loras). Or beside it (`--lora NAME=PATH`): each request says which it wants and how strongly, several at once; a linear's
// sums get B (s A x) in fp32 before they are rounded: in a prefill inside the tile product (models/layers.h LoraPart), in a decode step as two more stages of the same launch.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "llm/config.h"
#include "models/layers.h"

namespace korat::llm {

class Source;

struct LoraFile {
  std::string name, path;  // name "": merged
  float scale = 1.f;       // of a merged one; of one with a name: for sequences nobody gave strengths (0: they are without it)
};
// NAME=PATH[@S] or PATH[@S]
LoraFile parse_lora(const std::string& s);

class Adapters {
 public:
  Adapters(const std::vector<LoraFile>& files, Source& s, const Config& c);
  int slots() const { return (int)names_.size(); }
  const std::vector<std::string>& names() const { return names_; }
  const std::vector<float>& usual() const { return usual_; }  // strengths where nothing is said
  // the branches of a linear stacked of `parts` with n[i] rows each (load_lin), its rows placed as `place` says
  void attach(Linear& L, const std::vector<std::string>& parts, const std::vector<int>& n, const RowPlace& place);
  // everything the files change has been found; else says what was not
  void done() const;

 private:
  struct Pair {
    std::string a, b;
    float scale;
    bool turned;
    int r0 = 0;             // the first row it changes (a part of a stacked matrix)
    std::string mag;        // DoRA
    std::vector<int> rows;  // which of b's rows are the matrix's (empty: as they come)
    bool used = false;
  };
  struct File { std::shared_ptr<SafeTensors> st; std::multimap<std::string, Pair> of; std::string path; };
  std::vector<File> files_;  // a slot each
  std::vector<std::string> names_;
  std::vector<float> usual_;
  const Source& src_;
};

// of the merged ones: what they change of the picture encoder, whose file is `st`
void tower_loras(const std::vector<LoraFile>& files, SafeTensors& st);

// The adapters of a pass, for as long as it lives: of() for each request's rows, then on(). (Without an adapter in any row it does nothing.)
class LoraPass {
 public:
  explicit LoraPass(int slots) : slots_(slots) {}
  ~LoraPass();
  LoraPass(const LoraPass&) = delete;
  LoraPass& operator=(const LoraPass&) = delete;
  void of(int r0, int n, const std::vector<float>& strengths);  // empty: none
  void on(int M);
  const float* rows(int slot) const { return d_.as<float>() + (size_t)slot * M_; }  // a strength for each row
  std::pair<bf16_t*, bf16_t*> low(int r, int W) const;

 private:
  int slots_ = 0, M_ = 0;
  LoraRun run_;            // (by segments, for the prefill's products)
  DBuf d_;                 // [slots][M] fp32
  std::unique_ptr<LoraRun::Use> use_;
};
// Few rows (a decode step's): y (fp32 rows) += each adapter's B (s A x), x bf16 rows. Stages of an open decode segment
void lora_tail(const Linear& L, const bf16_t* x, int64_t ldx, int M, float* y, int64_t ldy);
void round_rows(const float* x, int64_t ldx, int M, int N, bf16_t* out, int64_t ldo);

}  // namespace korat::llm
