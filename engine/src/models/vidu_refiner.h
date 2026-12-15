// Vidu S3 Refiner (GensPI/Vidu-S3 refiner/avatar, refiner/editing): a learned 2x latent upscaler (fp32 3D convolutions,
// GroupNorm, pixel shuffle, bilinear skip) followed by one t = 0.5 step of a 24-layer dense transformer (hidden 4096,
// SwiGLU 10880; Avatar adds a DAC audio stream in the same attention). Follows engine/transformer/models/
// dense_refiner.py and modules/refiner.py: fp32 modulation (refiner_affine), Q / K RMSNorm and RoPE "exp" in fp32 up to
// one bf16 rounding, full attention over the window [reference frame ; new frames] (+ audio).
//
// Weights: the official INT8 export (Int8Linear, groupwise W8A8; activations int8 or bf16) or a bf16 export (WConv).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"
#include "models/vidu_common.h"

namespace korat {

class ViduRefiner {
 public:
  enum class Task { Avatar, Editing };
  static constexpr int HD = 128, CH = 48;

  static bool is_vidu_refiner(const SafeTensors& st);
  void load(const std::string& path, const WConv& conv, WT act, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  Task task() const { return task_; }
  int dac_dim() const { return AD_; }
  size_t bytes() const { return bytes_; }
  std::string mode_desc() const;

  void reset();  // a new video
  // One window (dense_refiner.py infer). lr: low-resolution latent frames [F][h][w][48] fp32 (device): Avatar's first
  // call the head and 1..3 body frames, later 1..3 body frames; Editing one frame. ref: the 2x reference latent
  // [2h][2w][48] (Avatar always; Editing from the second call, else null). dac: [A][64] (Avatar, 25 * body / 3 rows).
  // noise: [new frames][2h][2w][48] fp32, or null to draw it (seed, frame index). out: the 2x latents (Avatar's first
  // call: the reference frame and the new ones, else the new ones) [n][2h][2w][48]; returns n.
  int refine(const float* lr, int F, int h, int w, const float* ref, const float* dac, int A, const float* noise,
             uint64_t seed, float* out);

 private:
  struct Stream {
    vidu::I8Lin qkv, proj, fc1, fc2;
    DBuf qn, kn;
  };
  struct Block {
    Stream x, a;
    DBuf xmod;  // fp32 [2 times][4][D]: 1 + scale, tanh(gate), 1 + mlp scale, tanh(mlp gate)
    DBuf amod;  // fp32 [4][D] (t = 0)
  };
  struct Conv {
    int cin = 0, cout = 0, kt = 3;
    DBuf wk, b;  // [kt * 9 * cin][cout] fp32, bias
  };
  struct Norm {
    DBuf w, b;
  };
  struct UpBlock {
    Conv c1, c2;
    Norm n1, n2;
  };
  using Rope = vidu::Rope;

  void load_stream(const SafeTensors& st, const std::string& b, const char* p, Stream& s);
  Conv load_conv(const SafeTensors& st, const std::string& name, int kt);
  Norm load_norm(const SafeTensors& st, const std::string& name);
  void precompute_mod(const SafeTensors& st);
  void lin(const vidu::I8Lin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  void small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo);
  void conv(const Conv& c, const float* x, int T, int H, int W, float* y);
  void gnorm(const Norm& n, const float* x, int64_t P, int C, const float* res, bool silu, float* y);
  // window [T][h][w][48] fp32 -> [T][2h][2w][48]
  void upscale(const float* x, int T, int h, int w, float* y);
  void embed(const Linear& lin, const DBuf& nw, const float* in, int M, int K, DBuf& out);
  void heads(DBuf& qkv, int M, const DBuf& qn, const DBuf& kn, const Rope& r, bool audio);
  void attend(const bf16_t* q, int M, const DBuf& vk, int Mv, const DBuf* ak, int Ma, bf16_t* o);
  void mlp(const Stream& s, const bf16_t* x, int M, bf16_t* out);
  // velocity of the state [T][H][W][48] fp32 (rows from first1 at t = 0.5)
  void forward(const float* state, int T, int H, int W, int first1, const float* dac, int A, float* vel);

  bool loaded_ = false;
  std::string path_;
  Task task_ = Task::Editing;
  WConv conv_;
  WT act_ = WT::I8;
  int D_ = 0, H_ = 0, L_ = 0, F_ = 0, AD_ = 0, UC_ = 0;
  double interp_ = 1.0;
  size_t bytes_ = 0;

  Linear patch_, a_embed_, fin_;
  DBuf patch_n_, a_embed_n_, fin_scale_;  // fin_scale_ fp32 [2][D]
  std::vector<Block> blocks_;
  Conv up_in_, up_shuffle_, up_out_;
  Norm up_in_n_;
  std::vector<UpBlock> up_lr_, up_hr_;

  // stream state
  DBuf prev_lr_;   // the last low-resolution frame [h][w][48]
  DBuf dac_tail_;  // the last two DAC rows [2][64]
  int next_start_ = 0, ph_ = 0, pw_ = 0;
  bool have_prev_ = false;

  vidu::LinScratch lsc_;
  DBuf t1_, t2_, t3_, t4_, qkv_, aqkv_, o_, ao_, stats_, ak_, av_;
};

}  // namespace korat
