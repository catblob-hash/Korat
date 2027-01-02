// What the parts of SAM 3 share (detector, clicks, video): the checkpoint's names, linears that read the same rows as one GEMM, narrow-headed
// attention, LayerNorm of fp32 rows, the feature pyramid behind the vision transformer, sine positions. Residual rows are fp32, what a
// linear reads and an attention works on bf16, as under the official code's bf16 autocast.
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "arch/detr.h"
#include "models/layers.h"
#include "models/vit.h"

namespace korat::sam3 {

// ---- the checkpoint ----
// Three layouts: the original one (`detector.`, `tracker.`), transformers' whole model (`detector_model.`, `tracker_model.`, `tracker_neck.`) and its
// detector alone (no prefix). The code reads transformers' names; the others get them as aliases, but for the two big encoders, whose
// blocks keep their own (VitNames)
struct Format {
  enum Kind { None, Original, Whole, Detector } kind = None;
  bool multiplex = false;                    // SAM 3.1: three pyramids of three levels, the video tracker in buckets of objects
  std::string det, trk;                      // prefixes of the names the code asks for
  VitNames vision, text;
  std::string trunk;                         // of the vision transformer's other tensors
  std::vector<std::string> necks;            // the pyramids: the detector's, the clicks', the video tracker's (the last two may be the same)
  bool has_tracker = false;
};
Format format_of(SafeTensors& st);           // (adds the aliases)

// ---- linears ----
// One linear out of several that read the same rows: their outputs one behind the other, each padded to a multiple of 32 columns. Weights [N, K],
// 1x1 convolutions, k x k ones over whole k x k patches (rows of (y, x, channel)), and with `up` 2x2 transposed ones of stride 2 (output pixel (a, b), channel c at
// (2 a + b) C + c). bf16
// (least: inputs to pad to at least)
Linear stack(const SafeTensors& st, const std::vector<std::string>& names, bool up = false, int least = 0);
// y = x W^T + b of M bf16 rows
void gemm(const Linear& l, const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode = kern::OutMode::StoreBF16, kern::Act act = kern::Act::None);
// ... into rows of its own, bf16 [M][l.N]
DBuf gemm(const Linear& l, const bf16_t* x, int64_t ldx, int M, kern::Act act = kern::Act::None);
// ... as an attention reads its queries, keys and values: [M][l.N] in heads_layout()
kern::Layout heads_layout();                 // fragments where the ring kernels read them (KORAT_HIP: rows)
DBuf heads(const Linear& l, const bf16_t* x, int64_t ldx, int M);
// linears with ReLU between them
struct Mlp {
  std::vector<Linear> l;
  void load(const SafeTensors& st, const std::vector<std::string>& names, int least = 0);
  int N() const { return l.back().N; }
  void run(const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode = kern::OutMode::StoreBF16, kern::Layout ol = kern::Layout::Rows) const;
  DBuf run(const bf16_t* x, int64_t ldx, int M) const;
  size_t bytes() const;
};
// a linear on the host, fp32: for single rows
struct HostLinear {
  int N = 0, K = 0;
  std::vector<float> w, b;
  void load(const SafeTensors& st, const std::string& name);
  void add(const float* x, float* y) const;  // y += w x + b
  std::vector<float> run(const std::vector<float>& x) const;
};
struct HostMlp {
  std::vector<HostLinear> l;
  void load(const SafeTensors& st, const std::vector<std::string>& names);
  std::vector<float> run(std::vector<float> x) const;
};

struct Norm {
  DBuf w, b;
  float eps = 1e-5f;
  void load(const SafeTensors& st, const std::string& name, float e = 1e-5f);
  // x [M][D] fp32 -> y (bf16), yp (+ pos), back into x with `keep`
  void run(float* x, int M, int D, bool keep, bf16_t* y = nullptr, const bf16_t* pos = nullptr, bf16_t* yp = nullptr, const float* pos32 = nullptr) const;
};
// ... without a norm: bf16(x) and bf16(x + pos)
void rows_bf16(const float* x, int M, int D, bf16_t* y, const bf16_t* pos = nullptr, bf16_t* yp = nullptr, const float* pos32 = nullptr);

// The memory encoder's last part: two blocks of a depthwise 7x7 convolution, a norm, two linears and a gate a channel. x: rows [g^2][256] fp32, y: the same in bf16,
// both written over; after(i): behind each (or null)
struct Fuser {
  static constexpr int D = 256;
  struct Block { DBuf w, b, scale; Norm n; Linear up, down; } l[2];
  void load(const SafeTensors& st, const std::string& name);
  size_t bytes() const;
  void run(float* x, bf16_t* y, int g, const std::function<void(int)>& after) const;
};

// ---- attention ----
struct Bias { const bf16_t *y = nullptr, *x = nullptr; int kh = 0, kw = 0, q0 = 0; int64_t ld = 0; };
// queries, keys or values: the columns from c on of a matrix of `ld`, as heads() wrote it
struct Heads {
  const bf16_t* p; int64_t ld; int c;
  Heads(const DBuf& b, int64_t ld, int c = 0) : p(b.as<bf16_t>()), ld(ld), c(c) {}
};
// q, k, v of `n` heads, D wide -> through `out`, added to x [Mq][out.N] fp32 (StoreF32: in its place)
void attend(const Heads& q, int Mq, const Heads& k, const Heads& v, int Mk, int D, int n, const Linear& out, float* x, const Bias& bias = {},
            kern::OutMode mode = kern::OutMode::AddF32);

// ---- maps ----
struct Map {
  DBuf x;                      // [H][W][Cp] bf16, channels last
  int H = 0, W = 0, C = 0;
  int Cp() const { return pad32(C); }
};
Map new_map(int H, int W, int C);
Map conv_map(const Conv& c, const Map& x, int stride = 1);  // k > 1
Map pixel_map(const Linear& l, const Map& x, int C);        // a 1x1 to C channels

// ---- the feature pyramid ----
// Levels 0, 1, 2: 4, 2 and 1 times the size of the transformer's map, 256 channels
struct Neck {
  struct Level { Linear up1, up2, one; Conv three; } l[3];
  void load(const SafeTensors& st, const std::string& prefix, bool original);
  Map level(int i, const Map& x) const;
  size_t bytes() const;
};
size_t conv_bytes(const Conv& c);
// a 2x2 transposed convolution of stride 2 (stack(.., up))
Map enlarge(const Linear& l, const bf16_t* x, int H, int W, kern::Act act = kern::Act::None);

// ---- positions ----
// 128 values of a coordinate p: sin and cos of p / 10000^(2 i / 128), neighbours
void sine128(float p, float* o, int n = 128);
// [h w][256]: the sines of (row + 1) / h, then of (column + 1) / w, times 2 pi, bf16
std::vector<uint16_t> sine_grid(int h, int w, int n = 128);  // (n sines an axis)

// uint8 RGB -> [h][w][3] as torchvision's Resize (bilinear, antialias) on a GPU tensor: fp32 weights, rounded to 8 bits
std::vector<uint8_t> resize_antialias(const uint8_t* rgb, int W, int H, int w, int h);
// ... of one channel of floats (torch's interpolate with antialias; where it enlarges, the plain bilinear one)
std::vector<float> resize_antialias(const float* x, int W, int H, int w, int h);

}  // namespace korat::sam3
