// The Wan2.1 video VAE (Wan2.1_VAE.pth / wan_2.1_vae.safetensors: 16 latent channels, 8x spatial / 4x temporal, causal 3D convolutions), SCAIL-2's:
//  * encode: Encoder3d over chunks of 1, 4, 4, ... frames with each causal convolution's last two input frames carried between chunks
//  * streaming decode: one latent frame at a time through Decoder3d, caches kept across calls (the first frame
//    decodes to one video frame, the others to four), clamp to [-1, 1].
// A causal 3 x 3 x 3 convolution runs as one 2D convolution per frame over the three frames it meets placed side by
// side as channels (read from the three where they lie: ConvParams::frames); the temporal (3, 1, 1) resample convolutions likewise as 1 x 1 convolutions.
#pragma once
#include "runtime/sched/common.h"
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"
#include "runtime/datapath/pinned.h"

namespace korat {

class WanVideoVAE {
 public:
  static bool is_wan21(const SafeTensors& st);
  void load(const std::string& vae, bool encoder, bool decoder);
  void unload();
  bool loaded() const { return loaded_; }
  // this file is loaded, with the weights its convolutions read as roundings are now: those of half the products (Conv::wz) stand in place of the plain ones, not beside them
  bool serves(const std::string& path) const { return loaded_ && path_ == path && free_ == sched::free_rounding(); }
  size_t bytes() const { return bytes_; }
  std::string desc() const;
  const std::string& path() const { return path_; }
  bool has_encoder() const { return enc_; }
  bool has_decoder() const { return dec_; }
  bool wan21() const { return loaded_; }
  int channels() const { return 16; }  // latent channels
  int factor() const { return 8; }      // pixels a latent pixel

  // Without tiles, as Wan's own pipelines encode (T = 1 + 4k): `frames` gives frame t [H][W][3] in [-1, 1] (its pixels on demand: a video's
  // are gigabytes), latents [1 + (T - 1) / 4][h][w][channels], normalised in fp32
  std::vector<float> encode_whole(const std::function<const float*(int)>& frames, int T, int H, int W);

  void decode_begin();
  // latents host fp32 [n][h][w][channels] -> frames appended to `out` (host fp32 [m][factor h][factor w][3] in [-1, 1]); returns m
  int decode_chunk(const float* lat, int n, int h, int w, std::vector<float>& out);
  // The same as RGB8 (rint((v + 1) 127.5)): on_frames(frames [m][H][W][3], m) for every latent frame's in order, on the calling thread, while
  // the GPU works on the next ones; the buffer is only valid during the call. last: also the last frame's values [H][W][3]
  int decode_rgb(const float* lat, int n, int h, int w, const std::function<void(const uint8_t*, int)>& on_frames, std::vector<float>* last = nullptr);
  void decode_end();

 private:
  struct Frames {  // T NHWC bf16 frames, channels padded to Cp
    std::shared_ptr<DBuf> buf;
    int T = 0, H = 0, W = 0, C = 0, Cp = 0, t0 = 0;
    int64_t px() const { return (int64_t)H * W; }
    bf16_t* f(int t) const { return buf->as<bf16_t>() + (int64_t)(t0 + t) * px() * Cp; }
    Frames part(int t, int n) const { Frames p = *this; p.t0 += t; p.T = n; return p; }
  };
  struct TConv {  // causal temporal kernel kt over input channels cin (padded cin_p): c.cin_p = kt * cin_p
    Conv c;
    int kt = 1, cin = 0, cin_p = 0;
  };
  struct State {  // a causal convolution's last two input frames (zero before the first): places i0 and i0 + 1 of a ring of `cap`
    DBuf prev;
    int64_t P = 0;
    int cap = 0, i0 = 0;
    bf16_t* at(int i, int64_t n) const { return prev.as<bf16_t>() + (i0 + i) % cap * n; }
  };
  struct Feed;  // (wan_video_vae.cpp)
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
    int cache = -1;
  };
  struct Up {
    std::vector<Res> res;
    bool up = false, tup = false;
    Conv rs, tc0, tc1;  // spatial (nearest 2x + 3 x 3); temporal halves: output frames 2t (tc0), 2t + 1 (tc1)
    int cout = 0, ts = -1;
  };
  struct Coder {  // the per-video state of one encoder / decoder pass
    std::vector<State> st;
    std::map<int64_t, DBuf> spare;  // two frames' memory a frame size (Feed)
    std::vector<DBuf> cache;     // Down time caches (the last spatially resampled frame)
    int tl = 1;                  // frames a chunk after the first one has at the level being coded
    bool first = true;           // decoder: the first latent frame (no Up time convolution)
  };

  TConv load_tconv(const SafeTensors& st, const std::string& name, int r0 = 0, int nr = -1, bool linear = false, int stride = 1);
  Conv load_c(const SafeTensors& st, const std::string& name, bool linear = false, int stride = 1);
  DBuf vec(const SafeTensors& st, const std::string& name, int pad);
  Res load_res(const SafeTensors& st, const std::string& p, int& nst);
  Attn load_attn(const SafeTensors& st, const std::string& p);

  Frames make(int T, int H, int W, int C, int Cp) const;
  // next: the result's channel norm + SiLU goes there as well
  Frames conv(const Frames& x, const Conv& c, int stride, int pad, bool upsample, const Frames* resid, const Feed* next = nullptr);
  Frames tconv(const Frames& x, const TConv& c, int si, Coder& cd);  // (si: its state)
  Frames tconv(Feed& f, const Frames* x = nullptr);
  void tpair(const Feed& f, int t, bool two, const bf16_t* const* resid, bf16_t* const* out, const DBuf* g, bf16_t* const* nout);
  void tframes(const Feed& f, int a, int b, const std::function<const bf16_t*(int)>& resid, const std::function<bf16_t*(int)>& out, const DBuf* g, const std::function<bf16_t*(int)>& nout);
  void tframe(const Feed& f, int t, const bf16_t* resid, bf16_t* out, const DBuf* g = nullptr, bf16_t* nout = nullptr);
  Frames norm(const Frames& x, const DBuf& g, bool silu);
  Frames res(const Frames& x, const Res& r, Coder& cd, std::unique_ptr<Feed> in, const Feed* next, bool raw);
  Frames blocks(Frames x, const std::vector<Res>& rs, Coder& cd, std::unique_ptr<Feed> in, const Feed* last);
  std::unique_ptr<Feed> feed(const Res& r, Coder& cd, int T, int H, int W, const Conv& c, int kt, bool ups);
  Frames attn(Frames x, const Attn& a);  // (in place)
  Frames enc_chunk(const Frames& x, Coder& cd);
  Frames dec_frame(const Frames& x, Coder& cd);
  Frames latents(const float* lat, int n, int h, int w);  // on the device, as the decoder reads them
  // the pixels [y0, y0 + th) x [x0, x0 + tw) of the frames given by `frame` -> the mean latents as the encoder writes them,
  // rows [Tz][h][w][channels] bf16
  std::vector<uint16_t> encode_raw(const std::function<const float*(int)>& frame, int T, int W, int x0, int y0, int th, int tw);
  void load21(const SafeTensors& st, int& nst, int& ncache, bool encoder);

  bool free_ = false;  // Conv::wz is there
  bool loaded_ = false;
  bool enc_ = false, dec_ = false;
  std::string path_;
  size_t bytes_ = 0;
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
  int d_nst = 0;
  Coder dcd_;
  bool decoding_ = false;
  PinnedStage stage_{"Wan video frames"};
};

}  // namespace korat
