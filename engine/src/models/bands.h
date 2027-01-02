// Feature maps and the parts of a VAE that run a band of rows at a time. Behind a decoder's attention every step writes a
// row of its map from a few rows of the map before it, so the maps need not lie in VRAM whole: a RowChain walks all the
// steps for one band of rows, then for the next, each map holding the band and the rows a later band still reads. A
// pixel is the same sum either way (the steps' kernels see a view of the rows, the picture's zero padding only at its
// edges). How many rows a band has is the scheduler's (runtime/sched/peak.h).
#pragma once
#include <functional>
#include <type_traits>
#include <vector>
#include "models/layers.h"

namespace korat {

struct FMap {  // NHWC bf16 feature map, channels padded to Cp
  DBuf buf;
  DBuf sums;   // where roundings are free: what a group norm needs of it, left by the convolutions that made it (ConvParams::sums), `tiles` of them; or nothing
  int tiles = 0;
  DBuf normed;  // the map behind the RMS norm by these factors, with SiLU, where the convolution that made it could do that as well (VAE::conv); or nothing
  const float* by = nullptr;
  int H = 0, W = 0, C = 0, Cp = 0;
  bf16_t* p() const { return buf.as<bf16_t>(); }
  int64_t px() const { return (int64_t)H * W; }
  int64_t row() const { return (int64_t)W * Cp; }  // elements
};
// a map of these sizes with its memory
FMap fmap(int H, int W, int C, int Cp);

// a per-pixel norm (+ activation) of px pixels, x -> y
struct PixelNorm {
  std::function<void(const bf16_t* x, int64_t px, bf16_t* y)> f;
  const float* rms = nullptr;  // it is kern::vae_norm by these factors with SiLU, which a convolution can do to its own result (rt::conv_norm)
  PixelNorm() = default;
  template <class F, class = std::enable_if_t<!std::is_same_v<std::decay_t<F>, PixelNorm>>>
  PixelNorm(F g) : f(std::move(g)) {}
  explicit operator bool() const { return (bool)f; }
  void operator()(const bf16_t* x, int64_t px, bf16_t* y) const { f(x, px, y); }
};
PixelNorm rms_norm(const DBuf& g, int C, int Cp);

// Rows [o0, o1) of conv(norm(x)) (+ resid): x holds rows [xr0, ..) of a map of x.H rows; only the rows the taps read are
// normalised (a buffer of their own). out, resid: row o0. o0 odd (or 0) with `up` (nearest 2x before the taps, 3 x 3)
// dup: the shortcut around an upsampling level, added to the result: a map m of x's height and width (its rows from row0 on at p),
// every pixel fs x fs times over and its channels folded (kern::vae_dupup)
// gamma: the result's RMS norm + SiLU as well, -> nout, row o0 (in the convolution's launch where it takes them); out may be null then
struct RowDup { const FMap& m; const bf16_t* p; int row0, ft, fs; };
void norm_conv_rows(const FMap& x, int xr0, const PixelNorm& norm, const Conv& c, int pad, bool up, int o0, int o1,
                    const bf16_t* resid, bf16_t* out, const RowDup* dup = nullptr, const float* gamma = nullptr, bf16_t* nout = nullptr);
// ... with group norms in the same launches where those take them (roundings free): x's in front by pro (kern::group_norm_stats' scales and shifts), else by `norm` in launches of
// their own; what the norm of the result needs -> sums [tiles][Cout][2] if that is not null. norm_conv_tiles: the tiles they write, 0: they cannot
int norm_conv_tiles(const FMap& x, const Conv& c, int pad, bool up, int o0, int o1, bool pro);
void norm_conv_groups(const FMap& x, const PixelNorm& norm, const float* pro, const Conv& c, int pad, bool up, int o0, int o1, const bf16_t* resid, bf16_t* out, float* sums);
// the output rows of that convolution, and how many of them the first `have` rows of x are enough for
int conv_rows(int H, const Conv& c, int pad, bool up);
int conv_rows_ready(int H, const Conv& c, int pad, bool up, int have);

class RowChain {
 public:
  // rows [r0, r0 + n) of the last map, at p
  using Sink = std::function<void(const bf16_t* p, int r0, int n)>;
  explicit RowChain(FMap in);  // map 0, whole
  // y = conv(norm(x)) + resid (a map of y's shape, -1: none); returns y's number. An RMS norm of a map the chain makes itself is
  // left to the convolution that makes it, if its launch takes it: norm(x) is a map of its own then
  int conv(int x, PixelNorm norm, const Conv& c, int pad, bool up, int resid = -1);
  // ... + dupup(d) (the shortcut around a level of the Qwen-Image 2.1 decoder)
  int conv_dup(int x, const Conv& c, int pad, bool up, int d, int ft, int fs);
  const FMap& map(int i) const { return s_[i].m; }  // (its shape)
  // all of it, map 0 taken in bands of at most `band` rows (0: whole). sink: the last map, a band at a time as it is
  // made; without one it stays whole: take()
  void run(int band, const Sink& sink = {});
  FMap take();

 private:
  struct Stream {
    FMap m;               // the map's shape; buf: rows [b0, r1)
    int b0 = 0, r1 = 0;
    std::vector<int> need;  // by consumer: the first row it still reads
    int last = -1;          // the last step that reads it
    bf16_t* at(int r) const { return m.p() + (int64_t)(r - b0) * m.row(); }
  };
  struct Step {
    int in = -1, out = -1, resid = -1, dup = -1;
    int nout = -1;                         // the map norm(out), by these factors
    const float* gamma = nullptr;
    int in_n = 0, resid_n = 0, dup_n = 0;  // which consumer of its maps the step is
    PixelNorm norm;
    const Conv* c = nullptr;
    int pad = 0, ft = 1, fs = 1;
    bool up = false;
  };
  int use(int map);
  int normed(int x, const float* gamma);  // the map norm(x) made by x's own step, or -1
  int add(Step s);
  void step(int i);
  void grow(Stream& s, int to);
  void trim(Stream& s, int step);

  std::vector<Stream> s_;
  std::vector<Step> t_;
};

// A map made on the host: fill(i, d) writes the C values of pixel i to d (zeros before), on several threads; it goes over in pieces while the next ones are filled. Done with the
// host's side when it returns
FMap host_map(int H, int W, int C, const std::function<void(int64_t i, uint16_t* d)>& fill);
void host_pixels(bf16_t* y, int H, int W, int Cp, const std::function<void(int64_t i, uint16_t* d)>& fill);  // ... into memory that is there, Cp values a pixel

// The last map's rows on their way to the host: copied out behind the kernels that write them, converted (`f`: rows
// [r0, r0 + n) of W x Cp values) while the kernels of the next ones run
class RowsOut {
 public:
  using Fn = std::function<void(const uint16_t* rows, int r0, int n)>;
  RowsOut(int W, int Cp, Fn f);
  ~RowsOut();
  void push(const bf16_t* p, int r0, int n);
  void finish();

 private:
  struct Slot { int r0 = 0, n = 0; hipEvent_t ev = nullptr; };
  void convert(int k);
  int64_t row_;
  int rows_;  // rows a slot holds
  Fn f_;
  Slot slot_[2];
  int next_ = 0;
};

}  // namespace korat
