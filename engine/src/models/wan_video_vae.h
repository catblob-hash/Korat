// Wan2.2 video VAE (Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth: 48 latent channels, 16x spatial / 4x temporal, causal 3D
// convolutions) and the LightVAE decoder Vidu S3 uses (GensPI/Vidu-S3 lightvae/decoder.safetensors: the same decoder
// pruned to a quarter of the channels, EMA weights). Follows the official engine/video_vae/wvae/wan2_2.py as Vidu
// runs it on one GPU (WVAEProcessor, parallel, bf16 autocast):
//  * encode: patchify 2 -> Encoder3d over chunks of 1, 4, 4, ... frames with each causal convolution's last two
//    input frames carried between chunks -> conv1 -> (mu - mean) * inv_std in bf16. Videos and large images are
//    encoded in 256 px tiles 192 px apart blended over 4 latent pixels (in place, in the official order, in bf16);
//    single images up to 1376 x 224 pixels whole.
//  * streaming decode: one latent frame at a time through Decoder3d, caches kept across calls (the first frame
//    decodes to one video frame, the others to four), unpatchify, clamp to [-1, 1].
// A causal 3 x 3 x 3 convolution runs as one 2D convolution per frame over the three frames it meets placed side by
// side as channels (kern::vae_stack); the temporal (3, 1, 1) resample convolutions likewise as 1 x 1 convolutions.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"

namespace korat {

class WanVideoVAE {
 public:
  static constexpr int ZC = 48;
  static bool is_wan22(const SafeTensors& st);
  // `vae`: Wan2.2_VAE.pth (or a safetensors copy); `light`: the LightVAE decoder ("" = the full Wan2.2 decoder)
  void load(const std::string& vae, const std::string& light, bool encoder, bool decoder);
  void unload();
  bool loaded() const { return loaded_; }
  size_t bytes() const { return bytes_; }
  std::string desc() const;

  // pixels host fp32 [T][H][W][3] in [-1, 1] (T = 1 + 4k, H and W multiples of 16) -> normalised latents host fp32
  // [1 + (T - 1) / 4][H / 16][W / 16][48]. single_image: the official encode_single_image (T = 1; whole when it
  // has at most 1376 x 224 pixels)
  std::vector<float> encode(const float* px, int T, int H, int W, bool single_image = false);

  void decode_begin();
  // latents host fp32 [n][h][w][48] -> frames appended to `out` (host fp32 [m][16h][16w][3] in [-1, 1]); returns m
  int decode_chunk(const float* lat, int n, int h, int w, std::vector<float>& out);
  void decode_end();

 private:
  struct Frames {  // T NHWC bf16 frames, channels padded to Cp
    DBuf buf;
    int T = 0, H = 0, W = 0, C = 0, Cp = 0;
    int64_t px() const { return (int64_t)H * W; }
    bf16_t* f(int t) const { return buf.as<bf16_t>() + (int64_t)t * px() * Cp; }
  };
  struct TConv {  // causal temporal kernel kt over input channels cin (padded cin_p): c.cin_p = kt * cin_p
    Conv c;
    int kt = 1, cin = 0, cin_p = 0;
  };
  struct State {  // a causal convolution's last two input frames (zero before the first)
    DBuf prev;
    int64_t P = 0;
  };
  struct Res {
    TConv c1, c2;
    Conv sc;
    bool has_sc = false;
    DBuf g1, g2;
    int cin = 0, cout = 0, s1 = 0, s2 = 0;
  };
  struct Attn {
    DBuf g;
    Linear qkv, proj;
    int c = 0;
  };
  struct Down {
    std::vector<Res> res;
    bool down = false, tdown = false;
    Conv rs, tc;  // spatial stride-2 resample; temporal (3, 1, 1) stride 2 over [cache ; frames]
    int ft = 1, fs = 1, cin = 0, cout = 0, cache = -1;
  };
  struct Up {
    std::vector<Res> res;
    bool up = false, tup = false;
    Conv rs, tc0, tc1;  // spatial (nearest 2x + 3 x 3); temporal halves: output frames 2t (tc0), 2t + 1 (tc1)
    int ft = 1, fs = 1, cin = 0, cout = 0, ts = -1;
  };
  struct Coder {  // the per-video state of one encoder / decoder pass
    std::vector<State> st;
    std::vector<DBuf> cache;     // Down time caches (the last spatially resampled frame)
    bool first = true;           // decoder: the first latent frame (no Up time convolution, DupUp3D drops ft - 1)
  };

  TConv load_tconv(const SafeTensors& st, const std::string& name, int r0 = 0, int nr = -1);
  Conv load_c(const SafeTensors& st, const std::string& name);
  DBuf vec(const SafeTensors& st, const std::string& name, int pad);
  Res load_res(const SafeTensors& st, const std::string& p, int& nst);
  Attn load_attn(const SafeTensors& st, const std::string& p);
  std::string k(const std::string& name) const;  // the decoder file's key of a module name (LightVAE EMA names)

  Frames make(int T, int H, int W, int C, int Cp) const;
  Frames conv(const Frames& x, const Conv& c, int stride, int pad, bool upsample, const Frames* resid, int Cout = -1);
  Frames tconv(const Frames& x, const TConv& c, State& s, const Frames* resid);
  Frames norm(const Frames& x, const DBuf& g, bool silu);
  Frames res(const Frames& x, const Res& r, Coder& cd);
  Frames attn(const Frames& x, const Attn& a);
  Frames enc_chunk(const Frames& x, Coder& cd);
  Frames dec_frame(const Frames& x, Coder& cd);
  // one tile (the whole picture when untiled): frames [T][H][W][3] host -> normalised bf16 latent rows [Tz][h][w][48]
  std::vector<uint16_t> encode_tile(const float* px, int T, int H, int W, int x0, int y0, int th, int tw);

  bool loaded_ = false;
  bool light_ = false, enc_ = false, dec_ = false;
  std::string path_, light_path_;
  size_t bytes_ = 0;
  std::unique_ptr<SafeTensors> dst_;  // the decoder's file while loading
  // encoder
  TConv e_conv1, e_head;
  std::vector<Down> e_down;
  Res e_mid0, e_mid1;
  Attn e_attn;
  DBuf e_head_g;
  Conv e_quant;
  int e_nst = 0, e_ncache = 0;
  // decoder
  Conv d_pq;
  TConv d_conv1, d_head;
  Res d_mid0, d_mid1;
  Attn d_attn;
  std::vector<Up> d_up;
  DBuf d_head_g;
  int d_nst = 0, d_nts = 0;
  Coder dcd_;
  bool decoding_ = false;
};

}  // namespace korat
