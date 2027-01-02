// Encoders of speech codecs, fp32 on planes [C][T] with the kernels of arch/audio1d.h and arch/seq1d.h.
//   DacEncoder1d   the strided convolutions and Snake units of DAC, up to the values its quantiser reads
//   HubertEncoder  HuBERT / wav2vec 2.0 of the "group norm in front, norms behind the layers" kind: samples at 16 kHz -> 50 rows a second
//   RvqSearch      a residual quantiser's nearest codes
//   resample       torchaudio's
#pragma once
#include <string>
#include <vector>

#include "arch/seq1d.h"
#include "core/safetensors.h"
#include "models/codec1d.h"

namespace korat {

// torchaudio.functional.resample with its defaults (sinc under a Hann window, 6 zero crossings, roll-off 0.99), in fp32 as there
std::vector<float> resample(const std::vector<float>& x, int from, int to);

class DacEncoder1d {
 public:
  // transformers' names, or DAC's own; strides read off the kernels (2 x stride). causal: all zeros in front (Fish Audio's); bare: up to the last strided convolution
  void load(const SafeTensors& st, const std::string& prefix, bool causal = false, bool bare = false);
  bool loaded() const { return !blocks_.empty(); }
  int channels() const { return bare_ ? blocks_.back().down.cout : out_.cout; }
  int out_len(int L) const;
  size_t bytes() const { return bytes_; }
  // x [B][1][L] -> [B][channels][out_len(L)]
  DBuf encode(const float* x, int B, int L) const;
  // Long sounds of any number of channels in pieces: the values [l0, l1) of the whole sound's planes, bit for bit. input(): the samples of a
  // sound of `total` that takes; x: those, [channels][n]
  Span1d input(int64_t total, int64_t l0, int64_t l1) const;
  DBuf encode_range(const float* x, int channels, int64_t total, int64_t l0, int64_t l1) const;

 private:
  struct Unit { DBuf act1, act2; Conv1dLayer c7, c1; };
  struct Block { std::vector<Unit> units; DBuf act; Conv1dLayer down; };
  // what each layer makes of a piece: the first convolution, then every block's strided one (the last: the output's input)
  std::vector<Span1d> spans(int64_t total, int64_t l0, int64_t l1, Span1d& in) const;
  Conv1dLayer in_, out_;
  DBuf act_out_;
  std::vector<Block> blocks_;
  bool causal_ = false, bare_ = false;
  size_t bytes_ = 0;
};

class HubertEncoder {
 public:
  void load(const SafeTensors& st, const std::string& prefix);
  bool loaded() const { return !layers_.empty(); }
  int width() const { return D_; }
  size_t bytes() const { return bytes_; }
  int out_len(int64_t n) const;
  // samples as they come -> the mean of the hidden states (the first layer's input and every layer's output) as planes [width][out_len(n)]
  DBuf mean_states(const std::vector<float>& x, int& T) const;

 private:
  struct Layer { Conv1dLayer qkv, o, f1, f2; DBuf n1w, n1b, n2w, n2b; };
  std::vector<Conv1dLayer> conv_, pos_;  // pos_: a convolution a group
  DBuf gw_, gb_, pw_, pb_, ew_, eb_;     // norms: over time behind the first convolution, in front of the projection, in front of the layers
  Conv1dLayer proj_;
  std::vector<Layer> layers_;
  int D_ = 0, H_ = 0;
  size_t bytes_ = 0;
};

// Codes of a residual quantiser with projections: level q's nearest entry (Euclidean, the first of equal ones) to in_q (x - sum of the levels
// before it, each out_p e_p). Linear all of it, so x goes through every in_q once and the levels' effects on each other are tables
class RvqSearch {
 public:
  using Mat = RvqTable::Mat;
  // books[q] [V][k]; in[q] [k][D], out[q] [D][k] (n 0: none)
  // tables[q] [V][D]: the entries behind out[q], in its place
  // cosine: the nearest by angle (DAC's own quantiser): the entries are compared at length 1, what a level leaves is reckoned with them as they are
  void build(std::vector<std::vector<float>> books, int V, const std::vector<Mat>& in, const std::vector<Mat>& out, bool cosine = false, const std::vector<std::vector<float>>& tables = {});
  int levels() const { return Q_; }
  int width() const { return k_; }
  size_t bytes() const { return books_.size() + half_.size() + cross_.size(); }
  // planes [Q k][T] of first()'s output, or, without projections, x itself [k][T] -> codes [T][Q]
  std::vector<int> search(const float* y, int T) const;
  // the first step as one linear map [Q k][D] with its bias (without projections: none)
  const Mat& first() const { return first_; }
  // what a search reads, for who launches it himself (pipeline/plan.cpp)
  DBuf& books() { return books_; }
  DBuf& half() { return half_; }
  DBuf& cross() { return cross_; }

 private:
  int Q_ = 0, V_ = 0, k_ = 0;
  Mat first_;
  DBuf books_, half_, cross_;  // half_: |e|^2 / 2; cross_ [q (q - 1) / 2 + p]: [V][k], in_q out_p e_p
};

}  // namespace korat
