// Qwen-Image 2.1 VAE (Wan2.2-style residual VAE specialised to single images, 16x, 64 latent channels, RGBA).
// All "causal 3D" convolutions have temporal kernel 1 and run as 2D implicit-GEMM convolutions.
// Also the Qwen-Image (1) VAE used by Krea 2 (Wan2.1 layout: 8x, 16 latent channels, RGB, flat
// encoder.downsamples / decoder.upsamples lists): its causal 3x3x3 convolutions see one frame (zero frames in
// front), so only their last temporal tap is kept; the temporal resample convolutions are skipped for the first
// frame, exactly as the official chunked decode does.
#pragma once
#include "runtime/sched/common.h"
#include <memory>
#include <string>
#include <vector>
#include "models/bands.h"
#include "runtime/sched/peak.h"

namespace korat {

class VAE {
 public:
  void load(const std::string& path);
  bool loaded() const { return loaded_; }
  // this file is loaded, with the weights its convolutions read as roundings are now: those of half the products (Conv::wz) stand in place of the plain ones, not beside them
  bool serves(const std::string& path) const { return loaded_ && path_ == path && free_ == sched::free_rounding(); }
  void unload();
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }

  // RGBA8 image (H, W multiples of factor()) -> normalised latent tokens [h*w, zc()] fp32 (device)
  // (Wan2.1 variant: RGB with alpha composited over white)
  // grey (a byte a pixel, or null; not for that variant): pixels whose colours are its zero, half way between black and white
  DBuf encode(const uint8_t* rgba, int H, int W, const uint8_t* grey = nullptr);
  // normalised latent tokens [h*w, zc()] fp32 (device) -> RGBA8 [factor() h, factor() w] (Wan2.1: alpha 255)
  std::vector<uint8_t> decode(const float* lat, int h, int w);
  // the working memory of that decode at its peak, as the scheduler runs it on this card (runtime/sched/peak.h)
  size_t decode_peak(int h, int w) const;

  std::vector<sched::Bands> decode_choices(int h, int w, bool all = false) const;
  sched::Bands decode_pick(int h, int w) const { return dec_bands(h, w); }
  std::string decode_class() const { return wan21_ ? "w21" : "q21"; }  // (kplan.h `b_vae_dec`)

  bool wan21() const { return wan21_; }
  bool rgba21() const { return wan21_ && e_in.cin == 4; }  // Qwen-Image-Layered's: four picture channels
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
  bool over_white_ = false;  // four picture channels: the colours over white, and alpha (Anima RGBA); else as they are (Qwen-Image-Layered)
  DBuf encode21(const uint8_t* rgba, int H, int W);
  std::vector<uint8_t> decode21(const float* lat, int h, int w);
  // The decoder behind its attention: levels (2.1) / operations of the flat list (Wan2.1), the head. Levels before
  // b.from run whole, the rest in bands of b.band output rows (RowChain)
  void dec_tail(FMap x, sched::Bands b, const RowChain::Sink& sink) const;
  // the whole decoder on a latent map: up to its attention, then dec_tail; everything it allocates fits one ScratchArena
  // of dec_bytes
  void dec_run(FMap x, sched::Bands b, const RowChain::Sink& sink) const;
  size_t dec_bytes(int h, int w, sched::Bands b) const;
  int dec_step(RowChain& c, int x, int i) const;  // level / operation i
  int dec_steps() const { return (int)(wan21_ ? d_ops.size() : d_lv.size()); }
  int dec_scale(int i) const;                     // output rows a row of step i's input map becomes
  sched::Bands dec_bands(int h, int w) const;
  size_t attn_rows(int P) const;                  // query pixels of the attention at a time
  Res load_res(const SafeTensors& st, const std::string& p);
  Attn load_attn(const SafeTensors& st, const std::string& p);
  // g: the result's channel norm + SiLU instead of itself
  // g: the result behind this norm + SiLU alone. next: it as it is, and behind this one where that costs no launch (FMap::normed)
  FMap conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid, const DBuf* g = nullptr, const DBuf* next = nullptr) const;
  FMap res_fwd(const FMap& x, const Res& r, const DBuf* next = nullptr) const;
  static int res_step(RowChain& c, int x, const Res& r);
  FMap attn_fwd(const FMap& x, const Attn& a) const;
  FMap attn_out(const FMap& x, const Attn& a, const DBuf& att) const;  // x + proj(att)
  FMap norm_act(const FMap& x, const DBuf& g, bool silu) const;

  bool free_ = false;  // Conv::wz is there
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
