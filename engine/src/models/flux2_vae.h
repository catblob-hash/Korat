// FLUX.2 VAE (AutoencoderKLFlux2, LDM layout as shipped by ComfyUI): 8x convolutional autoencoder with 32
// latent channels, GroupNorm(32) + SiLU residual blocks, one single-head attention block in each mid section.
// MOSS-Image works on 2x2-packed latents (128 channels at 1/16) normalised by the VAE's batch-norm statistics.
// Channel widths are read from the weights, so both the full decoder (flux2-vae) and the small one
// (flux2-vae_small, the official MOSS-Image bundle) load. Activations are bf16 NHWC.
#pragma once
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/vae.h"  // FMap

namespace korat {

class Flux2VAE {
 public:
  void load(const std::string& path);
  bool loaded() const { return loaded_; }
  void unload();
  size_t bytes() const { return bytes_; }
  const std::string& path() const { return path_; }

  // RGBA8 image (H, W multiples of 16; alpha composited over white) -> packed normalised latent tokens
  // [(H/16)*(W/16), 128] fp32 (device). Posterior mode, like the official pipelines.
  DBuf encode(const uint8_t* rgba, int H, int W);
  // packed normalised latent tokens [h*w, 128] fp32 (device) -> RGBA8 [16h, 16w]
  std::vector<uint8_t> decode(const float* lat, int h, int w);

  static bool is_flux2(const SafeTensors& st);
  // the batch-norm statistics of the 2x2-packed channels (c, dy, dx) a FLUX.2 VAE file normalises with: mean and
  // sqrt(var + 1e-4), as encode / decode use them
  static void bn_stats(const std::string& path, std::vector<float>& mean, std::vector<float>& std_);

  // FLUX.1-style AutoencoderKL (16 latent channels, no batch-norm statistics, no quant convolutions: Kandinsky
  // ImageSR's bundled FLUX.1-schnell VAE) and raw-latent access for both:
  bool flux1() const { return flux1_; }
  int zc() const { return zc_; }
  // RGB in [-1, 1] (host, [H][W][3] fp32, rounded to bf16 like a bf16 VAE input; H, W multiples of 8)
  // -> posterior mode [(H/8)*(W/8), zc] fp32 (host), unscaled
  std::vector<float> encode_raw(const float* rgb, int H, int W);
  // raw latent [h*w, zc] fp32 (device) -> RGB [8h][8w][3] fp32 (host), the decoder's bf16 output clamped to [-1, 1]
  std::vector<float> decode_raw(const float* lat, int h, int w);
  // device-side bodies for tile pipelines: NHWC bf16 [H][W][32] (3 channels used, values in [-1, 1]) -> moments
  // [(H/8)(W/8)][Cp] (first zc = posterior mode); bf16 latent [h][w][pad32(zc)] -> RGB [8h][8w][Cp] (first 3)
  FMap encode_map(FMap x);
  FMap decode_map(FMap x);

 private:
  struct Res {
    Conv c1, c2, sc;
    DBuf n1w, n1b, n2w, n2b;
    int cin = 0, cout = 0;
    bool has_sc = false;
  };
  struct Attn {
    DBuf nw, nb;
    Linear qkv, proj;
    int c = 0;
  };
  struct Level {
    std::vector<Res> res;
    Conv resample;
    bool has_resample = false;
  };
  Res load_res(const SafeTensors& st, const std::string& p);
  Attn load_attn(const SafeTensors& st, const std::string& p);
  FMap conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid);
  FMap norm(const FMap& x, const DBuf& w, const DBuf& b, bool silu);
  FMap res_fwd(const FMap& x, const Res& r);
  FMap attn_fwd(const FMap& x, const Attn& a);
  FMap attn_out(const FMap& x, const Attn& a, const DBuf& att);  // x + proj(att)

  bool loaded_ = false;
  size_t bytes_ = 0;
  std::string path_;
  Conv e_in, e_out, quant, post_quant, d_in, d_out;
  std::vector<Level> e_lv, d_lv;  // d_lv in execution order (lowest resolution first)
  Res e_mid0, e_mid1, d_mid0, d_mid1;
  Attn e_attn, d_attn;
  DBuf e_nw, e_nb, d_nw, d_nb;
  std::vector<float> bn_mean_, bn_std_;  // [128]
  int zc_ = 32;
  bool flux1_ = false;
  bool has_quant_ = true, has_post_quant_ = true;
  FMap enc_body(FMap x);           // conv_in .. quant: moments at 1/8
  FMap dec_body(FMap x);           // post_quant .. conv_out
};

}  // namespace korat
