
// transformers of one kind: the language model (28 layers) steps once a patch; its state, rounded by a scalar quantiser, goes with the patch's own row through the
// residual model (8 layers, no positions); both states are the first two rows of a small network (12 layers) that sees, both ways, them, the time, the patch before and
// the noisy patch, and is run once a step of the flow for each side of the guidance; what comes out is read by the encoder (12 layers, both ways, one row out) and is
// the next row. VoxCPM 1.5 and 0.5B are the same with less: the residual model has positions and reads the sum of the two rows (`two_` false), the flow begins with one row
// that is both states and the time, a voice comes with its words only. A patch of all sequences - the flow with its steps, the encoder, both models - queues as stages of the decode kernel (runtime/seg.h).
#pragma once
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/host_rows.h"
#include "models/plain_net.h"
#include "models/speech_lora.h"

namespace korat {

class VoxCpm {
 public:
  struct Ids { int start = 101, end = 102, ref_start = 103, ref_end = 104; };
  struct Request {
    std::vector<int> text;                       // the words (those of `before` in front), nothing around them
    const std::vector<float>* voice = nullptr;   // a recording to speak in the voice of: rows [4 n][64] (VoxVae::encode)
    const std::vector<float>* before = nullptr;  // a recording to go on from, whose words `text` begins with: likewise
    int min_patches = 2, max_patches = 2000;     // it ends behind patch i > min_patches when the model says so
    uint64_t seed = 0;
  };
  struct Way { int steps = 10; float guidance = 2.f; };
  using Patch = std::function<bool(int k, const float* z)>;  // the next [patch()][dim()] of request k; false: it is to stop

  static bool is_voxcpm(const SafeTensors& st);
  // the config.json beside it; of GGUF files their metadata. more: the files that hold the rest of it (llama.cpp's mmproj)
  void load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras = {}, const std::vector<std::string>& more = {});
  void unload() { *this = VoxCpm(); }
  bool second() const { return two_; }  // VoxCPM2: a voice without its words, one described
  bool loaded() const { return base_.loaded(); }
  size_t bytes() const;
  int patch() const { return P_; }
  int dim() const { return D_; }
  const Ids& ids() const { return ids_; }
  std::string desc() const { return desc_; }

  static constexpr int kMaxSeqs = 16;
  // all requests, up to `side` of them side by side; `more` is called for every patch as it comes, those of a request in order
  // over: request k has ended
  void generate(const std::vector<Request>& q, const Way& way, int side, const Patch& more, const std::function<void(int k)>& over = {});
  struct Stats { int prompt = 0, patches = 0, launches = 0; double prompt_ms = 0, first_ms = 0, patches_ms = 0; } stats;

  // tests: "embed" a prompt's rows [n][H]; a pass of prompts: "text" what goes into the residual model [M][2 H], "runs" whose rows they are (request, first row, rows), "sound" its
  // rows before the last norm; a patch: "who" the requests, "mu" the two states [n][2][W], "v" every evaluation [2 n][P][D] without its bias, "row" the encoder's row, "z" the
  // patch, "lm" the quantised state and that row [n][2 H], "res" the residual model's, "stop" the logits [n][2]
  std::function<void(const char*, const float*, size_t)> tap;

 private:
  struct Lin { Linear l; DBuf b; int K = 0, N = 0; };  // bf16, its bias apart (the decode kernel's units know none)
  Lin lin_of(const SafeTensors& st, const std::string& name, int pad_n = 0) const;
  struct Meta {  // rows of a pass, and for every evaluation which row of its table each begins as
    DBuf dev; PlainNet::Rows r; std::vector<const int*> which;
    const int* states = nullptr; const int* zero = nullptr;  // (1.5, 0.5B: which row of the states' table is added)
  };
  const Meta& flow_rows(int at, int n, int steps) const;    // sequences at .. at + n of a patch
  const Meta& enc_rows(int n) const;
  void encode(const bf16_t* z, int n, float* y, int64_t ldy) const;  // patches [n P][D] -> rows [n][H]
  std::vector<float> patch_rows(const std::vector<float>& z) const;  // ... of a recording, on the host
  std::vector<float> text_rows(const std::vector<int>& ids) const;
  std::vector<float> time_rows(const std::vector<float>& t) const;

  Ids ids_;
  bool two_ = true;  // VoxCPM2
  DBuf mu_bias_;     // (else: both states' biases together)
  PlainNet base_, res_;
  mutable PlainNet enc_, dit_;
  Lin enc_in_, enc_out_, fsq_in_, fsq_out_, fuse_, mu1_, mu2_, x_in_, cond_in_, x_out_, stop1_, stop2_;
  DBuf enc_table_;   // [2][W]: the encoder's first row, the bias of its input
  DBuf enc_pages_, dit_pages_;
  std::vector<float> tm_[4], tb_[4];  // the time's two small networks: weights and biases of both linears of each
  std::shared_ptr<const SafeTensors> st_;  // the text's table stays in the file
  HostTable text_;
  int H_ = 0, W_ = 0, P_ = 4, D_ = 64, Q_ = 512;
  float levels_ = 9.f, mscale_ = 1.f;
  mutable std::map<std::array<int, 3>, Meta> flow_;
  mutable std::map<int, Meta> encs_;
  std::map<int, std::vector<float>> times_;  // time_rows of so many steps
  std::string desc_;
};

}  // namespace korat
