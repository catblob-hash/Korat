// The sound decoder of ACE-Music V1 Flash (a relative of EAR_VAE2's): latents of 128 values at 25 frames a second -> 48 kHz stereo, by way of the spectrogram.
//   two 1x1 layers of 8192 (= 1024 channels x 8 frequency bins); a residual block that makes 2048 channels, half of them a side; then either side by itself through seven blocks
//   (3x3 convolution, transposed convolution, the shortcut's nearest pixels; a snake in front of each with numbers by frequency bin) to 4 frames a latent frame, 2048 bins, 128 channels;
//   a 7x7 convolution to the real and imaginary parts; the inverse transform of 4096 every 480 samples.

// A long sound goes through in chunks of 128 frames, 32 of them shared with the next, of which each side keeps the half next to it (pieces()).
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "models/layers.h"

namespace korat {

constexpr int kFlashSamples = 1920;  // of a latent frame, a side

// cos and sin of 2 pi k / n (n: a multiple of 8) by sums and products alone. What a C library gives differs in the last place from one to the next, and sums of such products in fp64 carry that
// into the fp32 numbers they end as
struct FlashTurn { double c, s; };
inline FlashTurn flash_turn(int k, int n) {
  const int q = k % n / (n / 4), r = k % (n / 4), e = r > n / 8 ? n / 4 - r : r;
  const double x = 2 * 3.14159265358979323846 * e / n, y = x * x;
  double c = 1, s = 1;
  for (int i = 9; i > 0; i--) {
    c = 1 - c * y / ((2 * i - 1) * (2 * i));
    s = 1 - s * y / ((2 * i) * (2 * i + 1));
  }
  s *= x;
  if (e != r) std::swap(c, s);
  return q == 0 ? FlashTurn{c, s} : q == 1 ? FlashTurn{-s, c} : q == 2 ? FlashTurn{-c, -s} : FlashTurn{s, -c};
}

class AceFlashDecoder {
 public:
  static bool is(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return !blocks_.empty(); }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  size_t weight_bytes(const std::string& path) const;   // what load() would take
  static size_t work_bytes(int frames);                 // of a chunk
  // Samples [from, latent frames * 1920) of z [frames][128], in consecutive pieces [n][2]: a sample belongs to one chunk whatever `from` is. false: stop
  void pieces(const float* z, int frames, int64_t from, const std::function<bool(const std::vector<float>&)>& piece);
  static constexpr int kChunk = 128, kShared = 32;
  std::vector<float> chunk(const float* z, int frames);  // the network and its transform over all of z at once: [frames * 1920][2]
  // the middle of both sides below 375 Hz, about: [frames * 1920]. Every block sees its lowest bins alone (0.3 % off by the MS2 encoder's author, whose network was trained with it)
  std::vector<float> low(const float* z, int frames);

 private:
  struct Layer {                       // a convolution, or one place of a transposed one
    DBuf w, b;
    DBuf wt;                           // instead of w: sums rounded otherwise (sched::spec_wino)
    int cin = 0, cout = 0, kh = 1, kw = 1, pt = 0, pl = 0;
  };
  struct Block {
    int cin = 0, cout = 0, sy = 1, sx = 1, bins = 0;  // bins: of its input
    Layer proj, conv;
    std::vector<Layer> up;             // sy x sx places, row by row
    DBuf snake, next;                  // [2][bins]; of the block behind it, [2][bins sx]
  };
  using Get = std::function<float(int o, int y, int x, int i)>;
  static Layer layer(const Get& w, const std::vector<float>& b, int cout, int cin, int kh, int kw, int pt, int pl, int bins = 0);  // bins: of its image, where it may go by Winograd
  Block block(const SafeTensors& st, const std::string& name, int sy, int sx);
  void first(const float* z, int frames, DBuf (&to)[2]);  // the 1x1 layers: the first block's input behind its snake; as it is
  // W: only so many bins of the input, which has no others. act, raw: the block's input behind its snake and as it is, [T][bins][cin], then its output likewise. both: it is one half of an image of twice the channels, which stays
  void run(const Block& B, DBuf& act, DBuf& raw, int& T, const DBuf* both = nullptr, int half = 0, int W = 0);
  std::vector<Block> blocks_;          // the first makes both sides
  DBuf a1_, w1_, b1_, a2_, ws_, bs_, a3_;  // the 1x1 layers: conv1 and the shortcut in fp32 (bs_: conv2's bias with it), the outputs of the shortcut and conv2 in the order of the image; the snakes
  Linear w2_;                          // conv2, 8192 x 8192: fp16 with sums in fp32
  DBuf last(const DBuf& x, int T, int W) const;
  Layer out_;
  std::vector<float> out_b_;
  std::vector<std::vector<float>> snakes_;  // the blocks' on the host
  DBuf tw_, win_;
  std::vector<float> hann_;
  DBuf inv_; int inv_n_ = 0;
  std::string path_;
  size_t bytes_ = 0;
};

}  // namespace korat
