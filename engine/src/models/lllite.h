
// the blocks (q, k, v of the self-attention, the cross-attention's q, the MLP's first layer) the image tokens x become x + s up(h(x, condition)), h a network of one small layer whose
// scale and shift come from the condition picture. The linear is linear: W (x + s up h) = W x + (W up) (s h), so a module is a low-rank tail of the product (LoraPart) whose values
// are h: x goes through `down` with the LoRAs' ranks, kern::lite_rows makes h of it in place, and W up is worked out once, when the file is put on the model.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

class Lllite {
 public:
  struct Module {
    int block = 0;
    std::string target;  // self_attn.q_proj .. (Anima's names), q | k | v (MOSS-Image's)
    int n = 0;           // hidden values
    std::vector<float> down, bd, mid, bm, film, bf, up, bu, depth;  // [n, K] [n] [n, E + n] [n] [2 n, E] [2 n] [K, n] [K] [E]
  };
  static bool is(const SafeTensors& st);
  explicit Lllite(const std::string& path);
  const std::string& path() const { return path_; }
  int K() const { return K_; }                 // the width of the rows it is for
  int channels() const { return cin_; }        // of its condition picture: 3, or 4 with a mask
  bool masks_picture() const { return masked_; }
  const std::vector<Module>& modules() const { return mods_; }
  int blocks() const { return blocks_; }
  // the condition network: a picture [H][W][channels()] in -1 .. 1, sides multiples of 16 -> [H / 16 * W / 16][E]. On the host, in fp32
  std::vector<float> condition(const std::vector<float>& picture, int H, int W) const;

 private:
  struct Conv { int k = 0, stride = 1, dil = 1, in = 0, out = 0; std::vector<float> w, b; };  // w [k][k][in][out]
  struct Norm { std::vector<float> w, b; };
  struct Map { int H = 0, W = 0, C = 0; std::vector<float> v; };
  static Map run(const Conv& c, const Map& x);
  static void norm(const Norm& n, Map& x, bool silu);
  std::string path_;
  int cin_ = 3, E_ = 0, K_ = 0, blocks_ = 0;
  bool masked_ = false;
  std::vector<Conv> stem_;                     // conv1, conv2, conv3
  std::vector<Norm> stem_n_;
  struct Res { Conv c[2]; Norm n[2]; };
  std::vector<Res> res_;
  struct Branch { Conv c; Norm n; };
  std::vector<Branch> aspp_;                   // the dilated ones, the pooled one, the last projection; empty: none
  Conv proj_;
  Norm out_;
  std::vector<Module> mods_;
};

// The part of every module that depends on the condition alone, for T image tokens: g = 1 + gamma, c = (its share of the middle layer) g + beta
struct LiteCond {
  int T = 0;
  std::vector<DBuf> g, c;  // by module: [T][n] bf16
  size_t bytes() const;
};
std::shared_ptr<LiteCond> lite_condition(const Lllite& f, const std::vector<float>& emb, int T);

// the files of a request on its image tokens, at a noise level (engine -> DiT)
struct LiteJob {
  struct One { std::shared_ptr<const LiteCond> cond; float strength = 1.f, from = 1e9f, to = -1.f; };  // on while to <= sigma <= from
  std::vector<One> files;  // in the order the model has them (attach_lites)
};
// what the rows of the pass that runs are (as LoraRun): image tokens of requests, the rest has no condition
struct LiteRun {
  struct Rows { int r0, n; const LiteJob* job; float sigma; };
  std::vector<Rows> rows;  // ascending
  struct Use {
    explicit Use(const LiteRun* r);
    ~Use();
    const LiteRun* prev;
  };
};
const LiteRun* lite_run();

// Files' modules in front of one linear, `on` in the order they act (one target after the other, the files of a target in theirs): its tail anew, with the LoRA that was
// there (LoraPart::host). one_slot: per-request LoRAs' slot that is always 1 (-1: the LoRAs are fixed). To be called under the LoraRun that says what W is
struct LiteOn { const Lllite::Module* m; int file, module, row0, rows; };
void attach_lites(Linear& lin, const std::vector<LiteOn>& on, int one_slot);
void detach_lites(Linear& lin);  // its tail as it was before
// the hidden values behind the down projection of a tail's rows [0, M) at h (row stride p.r), before the product
void lite_tail(const LoraPart& p, bf16_t* h, int M);

// The files on one model: `attach` puts each of their modules where the model says (place: by a module's target and block, null: nowhere)
struct LitePlace { Linear* lin = nullptr; int block = 0, row0 = 0, rows = 0; };  // block: the model's
class LiteSet {
 public:
  using Place = std::function<LitePlace(const Lllite::Module& m, int blocks)>;  // blocks: of the model the file was made for
  // hold(block, true / false): its weights are read in between. key: what else W depends on (strengths a request)
  bool is(const std::vector<std::string>& paths, const std::string& key) const { return paths == paths_ && (paths.empty() || key == key_); }
  void set(const std::vector<std::string>& paths, const std::string& key, int K, int one_slot, const Place& place, const std::function<void(int, bool)>& hold);
  void drop() { paths_.clear(), files_.clear(), on_.clear(), key_.clear(); }  // the linears were made anew
  const std::vector<std::shared_ptr<const Lllite>>& files() const { return files_; }

 private:
  std::vector<std::string> paths_;
  std::string key_;
  std::vector<std::shared_ptr<const Lllite>> files_;
  std::vector<Linear*> on_;
};
std::shared_ptr<const Lllite> lllite_file(const std::string& path);  // read once, the last few kept

// The middle of a picture [h0][w0][C] in the shape of W x H, resized: torch's bicubic without antialiasing, or its "nearest-exact"
std::vector<float> fit_picture(const std::vector<float>& x, int h0, int w0, int C, int H, int W, bool nearest);

}  // namespace korat
