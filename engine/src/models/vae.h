// Qwen-Image 2.1 VAE (Wan2.2-style residual VAE specialised to single images, 16x, 64 latent channels, RGBA).
// All "causal 3D" convolutions have temporal kernel 1 and run as 2D implicit-GEMM convolutions.
// Also the Qwen-Image (1) VAE used by Krea 2 (Wan2.1 layout: 8x, 16 latent channels, RGB, flat
// encoder.downsamples / decoder.upsamples lists): its causal 3x3x3 convolutions see one frame (zero frames in
// front), so only their last temporal tap is kept; the temporal resample convolutions are skipped for the first
// frame, exactly as the official chunked decode does.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

struct FMap {  // NHWC bf16 feature map, channels padded to Cp
  DBuf buf;
  int H = 0, W = 0, C = 0, Cp = 0;
  bf16_t* p() const { return buf.as<bf16_t>(); }
  int64_t px() const { return (int64_t)H * W; }
};

class VAE {
 public:
  void load(const std::string& path);
  bool loaded() const { return loaded_; }
  void unload();
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }

  // RGBA8 image (H, W multiples of factor()) -> normalised latent tokens [h*w, zc()] fp32 (device)
  // (Wan2.1 variant: RGB with alpha composited over white)
  DBuf encode(const uint8_t* rgba, int H, int W);
  // normalised latent tokens [h*w, zc()] fp32 (device) -> RGBA8 [factor() h, factor() w] (Wan2.1: alpha 255)
  std::vector<uint8_t> decode(const float* lat, int h, int w);

  bool wan21() const { return wan21_; }
  int factor() const { return wan21_ ? 8 : 16; }
  int zc() const { return wan21_ ? 16 : 64; }
  static bool is_wan21(const SafeTensors& st);

  static const float kMean[64];
  static const float kStd[64];
  static const float kMean21[16];
  static const float kStd21[16];

 private:
  struct Res {
    Conv c1, c2, sc;
    DBuf g1, g2;
    int cin = 0, cout = 0;
    bool has_sc = false;
  };
  struct Attn {
    DBuf g;
    Linear qkv, proj;
    int c = 0;
  };
  struct Level {  // one down/up block
    std::vector<Res> res;
    Conv resample;
    bool has_resample = false;
    int cin = 0, cout = 0, ft = 1, fs = 1;  // shortcut factors
    bool shortcut = false;
  };

  struct Op {  // Wan2.1 flat block list: residual block or (down / up) resample convolution
    bool res = true;
    Res r;
    Conv c;
  };
  void load_wan21(const SafeTensors& st);
  DBuf encode21(const uint8_t* rgba, int H, int W);
  std::vector<uint8_t> decode21(const float* lat, int h, int w);
  Res load_res(const SafeTensors& st, const std::string& p);
  Attn load_attn(const SafeTensors& st, const std::string& p);
  FMap conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid);
  FMap res_fwd(const FMap& x, const Res& r);
  FMap attn_fwd(const FMap& x, const Attn& a);
  FMap attn_out(const FMap& x, const Attn& a, const DBuf& att);  // x + proj(att)
  FMap norm_act(const FMap& x, const DBuf& g, bool silu);

  bool loaded_ = false;
  bool wan21_ = false;
  size_t bytes_ = 0;
  std::string path_;
  std::vector<Op> e_ops, d_ops;  // Wan2.1
  // encoder
  Conv e_in, e_head, quant;
  std::vector<Level> e_lv;
  Res e_mid0, e_mid1;
  Attn e_attn;
  DBuf e_head_g;
  // decoder
  Conv d_in, d_head, post_quant;
  std::vector<Level> d_lv;
  Res d_mid0, d_mid1;
  Attn d_attn;
  DBuf d_head_g;
};

}  // namespace korat
