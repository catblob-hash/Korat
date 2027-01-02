// Decoders of speech codecs and vocoders, fp32 on the kernels of arch/audio1d.h.
//   DacDecoder    the transposed convolutions and Snake units of DAC, as it stands behind the codebooks of Higgs, xcodec ...
//   VocosDecoder  ConvNeXt blocks at the frame rate and an inverse STFT
//   RvqTable      a residual quantiser whose levels are looked up and projected: folded into one table at load
//   InverseStft   spectra to samples: a transposed convolution whose weights are the inverse transform, the window and its envelope
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "arch/audio1d.h"
#include "core/safetensors.h"
#include "runtime/runtime.h"

namespace korat {

// a weight in fp32, weight normalisation (weight_g / weight_v or the parametrizations' names) folded in
std::vector<float> weight_normed(const SafeTensors& st, const std::string& prefix, std::vector<int64_t>& shape);

// One convolution over planes [B][C][L], its weights laid out for kern::Conv1dStep. cin: a multiple of 8, zeros behind the model's own
struct Conv1dLayer {
  int cin = 0, cout = 0, taps = 1, dil = 1, up = 1, in_off = 0;
  int k = 1, lost = 0;  // transposed: kernel, and output values cut off (both paddings - the output padding)
  int stride = 1, pads = -1;  // zeros on both sides together; -1: as long as x (the stride has to be known when the weights are laid out: make_conv1d)
  DBuf w, wp, b;        // of the weights those the path in use reads (device/path.h): the baseline's w or the assembly's wp,
  DBuf wf;              // ... or, where the job lets sums be rounded in another order (sched/free1d.h) and the shape gains by it, those of its kernel: build fv
  int fv = 0;
  int out_len(int L) const { return up > 1 ? (L - 1) * up + k - lost : pads < 0 ? L : (L + pads - dil * (taps - 1) - 1) / stride + 1; }
  size_t bytes() const { return w.size() + wp.size() + wf.size() + b.size(); }
  kern::Conv1dStep step(const float* x, int B, int L) const;
};
// Pieces of a long sound: values [a, b) of a plane. `reads`: what the values `out` of a layer read of its input of len values; `piece`: the layer
// from the piece `in` of its input, at x, to the piece `out` of its output, the same bits as those values of the whole
struct Span1d { int64_t a = 0, b = 0; int64_t n() const { return b - a; } };
Span1d reads(const Conv1dLayer& c, Span1d out, int64_t len);
kern::Conv1dStep piece(const Conv1dLayer& c, const float* x, Span1d in, Span1d out);
Span1d widened(Span1d s, int64_t by, int64_t len);  // by so many values on both sides, within the plane
// what a layer of a piece makes, a few values more on NVIDIA's cards: from a multiple of 4 to one, as far as the plane goes. Their convolutions read 16 bytes at a time, and rows that begin elsewhere are other kernels'
Span1d aligned(Span1d s, int64_t len);
// both convolutions of a residual unit
void set_convs(kern::ResUnit1d& r, const Conv1dLayer& c, const Conv1dLayer& c1);
// ... and both linears of a ConvNeXt block
void set_linears(kern::ConvNeXt1d& k, const Conv1dLayer& l1, const Conv1dLayer& l2);
// y as long as x: zeros on both sides, or (causal) all of them before the first value
Conv1dLayer load_conv1d(const SafeTensors& st, const std::string& prefix, int dil = 1, bool causal = false, int stride = 1);
// torch's Conv1d(stride, padding = left); right: zeros behind x, as many unless said
Conv1dLayer load_sconv1d(const SafeTensors& st, const std::string& prefix, int stride, int left, int right = -1, int dil = 1);
// w [cout][cin][taps] as load_conv1d lays it out, without its paddings and its bias
Conv1dLayer make_conv1d(const std::vector<float>& w, const std::vector<float>& b, int cout, int cin, int taps, int stride = 1);
// one step with the knobs of the plan
void run_conv1d(kern::Conv1dStep s);
void plan_unit1d(kern::ResUnit1d& r);  // the knobs of both convolutions of a residual unit whose shape is set
// a linear's weight [Cout][Cin] as a convolution of one tap. kept: always for the kernels of audio1d.h (Conv1dStep::pack, SiLU: free1d.h has neither)
Conv1dLayer make_linear1d(const std::vector<float>& w, const std::vector<float>& b, int cout, int cin, bool kept = false);
// torch's ConvTranspose1d of a weight [cin][cout][k], without a bias; pad, out_pad as there
Conv1dLayer make_tconv1d(const std::vector<float>& w, int cin, int cout, int k, int stride, int pad, int out_pad);
// w [cin][cout][k] of a transposed convolution: y[n] = sum_j w[j] x[(n + in_off - j) / stride], `lost` output values cut off
Conv1dLayer make_tconv1d(const std::vector<float>& w, const std::vector<float>& b, int cin, int cout, int k, int stride, int in_off, int lost);
// torch's ConvTranspose1d. causal: no padding, the last k - stride values cut off
Conv1dLayer load_tconv1d(const SafeTensors& st, const std::string& prefix, int stride, int pad, int out_pad, bool causal = false);
// a depthwise Conv1d's weight [C][1][k] -> [k][C]
DBuf load_depthwise1d(const SafeTensors& st, const std::string& prefix, int C, int& k);
// a vector the convolution kernels read by whole groups of channels (zeros behind it)
DBuf upload_vec1d(std::vector<float> v);
// [alpha | 1 / (alpha + 1e-9)] of Snake1d; with a .beta beside the .alpha (SnakeBeta, both as logarithms) [e^alpha | 1 / (e^beta + 1e-9)]
DBuf load_snake(const SafeTensors& st, const std::string& name);

class DacDecoder {
 public:
  struct Names {  // of a checkpoint: transformers' or the original DAC's
    std::string conv_in, act_out, conv_out, block, act, up, unit, u_act1, u_conv1, u_act2, u_conv2;
    bool hf = false;  // blocks and units counted from 0 and 1, not 1 and 2
  };
  static bool names_of(const SafeTensors& st, const std::string& prefix, Names& n);
  // strides are read off the kernels (2 x stride) unless given; out_pad: a block of odd stride makes stride values of one (Higgs and
  // xcodec pad the transposed convolution's output by one), else its first gives stride - 1 (DAC as it was)
  void load(const SafeTensors& st, const std::string& prefix, bool causal = false, bool out_pad = false, std::vector<int> strides = {});
  bool loaded() const { return !blocks_.empty(); }
  int in_channels() const { return in_.cin; }
  int hop() const { return hop_; }
  int out_len(int L) const;
  size_t bytes() const { return bytes_; }
  // x [B][in_channels][L] -> samples [B][out_len(L)]; tanh: the last activation of the original DAC
  DBuf decode(const float* x, int B, int L, bool tanh_out) const;
  // Long sounds in pieces: the samples [n0, n1) of decode(x, 1, L), bit for bit, from planes of about their own length. Every layer makes what
  // the ones behind it read of it: 39 values more on either side at each rate, so a piece costs hardly more than its share.
  // Decoders whose strides are even, not causal, or causal ones (twice as many before a value, none behind it). input(): the values of x a piece reads
  Span1d input(int L, int64_t n0, int64_t n1) const;
  DBuf decode_range(const float* x, int L, int64_t n0, int64_t n1, bool tanh_out) const;
  size_t range_bytes(int64_t samples) const;  // the most such a piece holds at once
  void clear() { *this = DacDecoder(); }

 private:
  struct Unit { DBuf act1, act2; Conv1dLayer c7, c1; };
  struct Block { DBuf act; Conv1dLayer up; std::vector<Unit> units; };
  Conv1dLayer in_, out_;
  DBuf act_out_;
  std::vector<Block> blocks_;
  int hop_ = 1;
  bool causal_ = false;
  size_t bytes_ = 0;
  Span1d spans(int L, int64_t n0, int64_t n1, std::vector<Span1d>& made) const;  // what every block makes of it; what the first convolution does
};

// sum_q (project_q(E_q[code]) + b_q), then maybe one more projection: all of it linear, so each level's codebook is multiplied out once
struct RvqTable {
  int Q = 0, V = 0, D = 0;
  DBuf table, bias;
  struct Mat { std::vector<float> w, b; int n = 0, k = 0; };  // [n][k], [n] or empty
  // books[q] [V][k]; proj[q] (n 0: none); post (n 0: none)
  void build(const std::vector<std::vector<float>>& books, int V, const std::vector<Mat>& proj, const Mat& post);
  // codes [T][Q] (device) -> planes [D][T] or rows [T][D]
  DBuf sum(const int* codes, int T, bool planes) const;
};

// One-sided spectra as planes [K][T], re and im of a bin by turns, K = 2 (n_fft / 2 + 1) rounded up to a multiple of 8 -> samples, as
// torch.istft (centred) or, `same`, as Vocos' own (the overlap cut off on both sides). A convolution over the frames with `hop` channels
// out, whose rows lie one after the other; at both ends, where fewer windows overlap, a factor goes over it
struct InverseStft {
  int n_fft = 0, hop = 0, K = 0;
  bool same = false;
  void build(int n_fft, int hop, const std::vector<float>& window, bool same, bool zero_ends = false);  // zero_ends: first and last bin left out
  int64_t out_len(int T) const { return (int64_t)(same ? T : T - 1) * hop; }
  size_t bytes() const { return c_.bytes() + ends_.size(); }
  DBuf run(const float* spec, int T) const;

 private:
  std::vector<float> ends(int T, int head, int tail) const;
  Conv1dLayer c_;
  std::vector<float> wsq_;
  int a_ = 0, b_ = 0, m0_ = 0;
  DBuf ends_;
};
std::vector<float> hann_window(int n);  // periodic, as torch.hann_window

class VocosDecoder {
 public:
  struct Cfg {
    int upsample = 1;                   // frames linearly interpolated (align corners) to upsample (T - 1) + 1 before the first layer
    int n_fft = 0, hop = 0;             // 0: n_fft from the head's width, hop n_fft / 4
    bool same = false;                  // the head's padding
    bool causal = false;
    float eps = 1e-6f, cap = 100.f;
    bool zero_ends = false;             // first and last bin set to 0
  };
  // backbone names: embed, norm, convnext.N.{dwconv, norm, pwconv1, pwconv2, gamma}, final_layer_norm; head: out (and istft.window)
  void load(const SafeTensors& st, const std::string& backbone, const std::string& head, const Cfg& c);
  DBuf decode(const float* x, int T, int64_t& n) const;  // [Cin][T] -> n samples
  int in_channels() const { return cin_; }
  int width() const { return C_; }
  size_t bytes() const { return bytes_; }

 private:
  struct Block { DBuf dw, dwb, nw, nb, g; Conv1dLayer l1, l2; };
  Cfg cfg_;
  int cin_ = 0, C_ = 0, taps_ = 0;
  Conv1dLayer embed_, head_;
  DBuf n1w_, n1b_, n2w_, n2b_;
  std::vector<Block> blocks_;
  InverseStft istft_;
  size_t bytes_ = 0;
};

}  // namespace korat
