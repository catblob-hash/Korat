// Matrices of published folders whose codes, scales and offsets are tensors of their own, X the matrix's name, [N, K] its values, the low half of a byte the even column:
//   Frac4    X.weight_packed u8 [N, K / 2], X.weight_scale, X.weight_offset fp16 [N, K / 256]: (code + offset) scale    Muse Glimmer 1.5 INT4                       Q4_K
//   Affine4  X.weight_packed u8 [N, K / 2], X.weight_scale, X.weight_min fp16 [N, K / 32]: code scale + min             ... its picture encoder                    Q4_1
//   Int8     X.weight i8 [N, K], X.weight_scale fp16 [N, K / 32]: code scale                                            ... its picture encoder                    Q8_0
//   NvFp4    X.weight u8 [N, K / 2], X.weight_scale fp8 [N, K / 16], X.weight_scale_2 fp32: code scale scale_2          ModelOpt                                   NVFP4
//            X.weight_packed u8 [N, K / 2], X.weight_scale fp8 [N, K / 16], X.weight_global_scale fp32: code scale / it  compressed-tensors (llm-compressor)         NVFP4

//   MxFp4    X.weight u8 [N, K / 2], X.weight_scale u8 [N, K / 32]: code 2^(scale - 127)                                AMD Quark                                  MXFP4
// Four-bit integers with a scale for G neighbours of a row (G a multiple of 32) and perhaps a zero point, value (code - zero) scale; without zero points the zero is 8:
//   Words4   X.weight_packed i32 [N, K / 8] (eight codes a word, the first lowest), X.weight_scale bf16 .. fp32 [N, K / G], X.weight_zero_point i32 [N / 8, K / G] (eight rows a word) or i8 [N, K / G]
//            (counted from 8)                                                                                          compressed-tensors, AWQ in its form
//   Gptq4    X.qweight i32 [K / 8, N] (eight inputs a word), X.scales [K / G, N], X.qzeros i32 [K / G, N / 8]          GPTQModel, AutoRound
//   Awq4     X.qweight i32 [K, N / 8] (eight outputs a word: 0 2 4 6 1 3 5 7), X.scales [K / G, N], X.qzeros i32 [K / G, N / 8] (packed like the codes)   AutoAWQ
//   Their blocks: Q4_0 without zero points, else Q4_1 (its scale the nearest fp16, which bf16's and fp16's are; its minimum -zero scale rounded to fp16: a 4096th of it off at most)
// Whoever asks a file for X.weight gets it in 16 bits, as its makers' own loader makes it (stored_forms), so whatever reads weights by name reads these. And the last column: the blocks of ggml's
// (core/gguf.h) that hold the matrix as it is, for the products that decode weights themselves (arch/blockq.h).
//   Q4_K for Frac4: a group is one block of 256, w = d sc c - dmin mn: d the scale, sc 1, dmin mn the nearest to -scale offset that fp16 times 1 .. 63 has (a few 1e-6 of it off; rounding the
//   finished value to bf16, as the makers do, takes a thousand times as much). Their own GGUF file has the model in Q4_K too.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"

namespace korat {

class StoredForm {
 public:
  enum Kind { Frac4, Affine4, Int8, NvFp4, MxFp8, MxFp4, Words4, Gptq4, Awq4 };
  // what only the folder's config.json says of GPTQ's zero points ("quantization_config"): there are none (sym), or they are one less than they should be (its first format, `checkpoint_format` "gptq")
  struct Told { bool sym = true, less = false; };
  // a tensor by its name in the folder and the file it lies in (null: none)
  using Find = std::function<const TInfo*(const std::string& name, const SafeTensors** in)>;
  // the matrix `name` ("x.weight") where it is in one of these forms, else null; one whose parts do not fit each other is an error. The files stay open as long as it is used
  static std::shared_ptr<const StoredForm> of(const std::string& name, const Find& f, const Told& told);
  static std::shared_ptr<const StoredForm> of(const std::string& name, const Find& f) { return of(name, f, Told()); }

  Kind kind;
  int64_t N = 0, K = 0;
  float gain = 1.f;                      // NvFp4: scale_2, 1 / global_scale
  const char* name() const { constexpr const char* n[] = {"INT4 (a scale per 256)", "INT4 (a scale per 32)", "INT8 (a scale per 32)", "NVFP4", "MXFP8", "MXFP4", "INT4", "GPTQ", "AWQ"}; return n[kind]; }  // for logs
  std::vector<std::string> parts() const;  // endings of the names of what it is made of, X.weight itself not among them
  bool turned() const { return kind == Gptq4 || kind == Awq4; }
  int blocks() const;                    // the ggml type (-1: none)
  // rows [r0, r0 + n): as the makers' loader makes them (their fp32 arithmetic, then bf16), or in those blocks
  void rows16(int64_t r0, int64_t n, uint16_t* out) const;
  void rows_blocks(int64_t r0, int64_t n, uint8_t* out) const;
  void row(int64_t r, uint16_t* out) const;  // one, out of the mapped file (a table's)
  const TInfo& codes(const SafeTensors** in) const { return *in = code_.st, code_.t; }
  // it as a tensor of `to`, whose bytes are worked out when they are read
  TInfo put16(SafeTensors& to, const std::string& name) const;
  TInfo put_blocks(SafeTensors& to, const std::string& name) const;

 private:
  struct Part { const SafeTensors* st = nullptr; TInfo t; size_t rb = 0; };  // rb: bytes a row
  Part code_, scale_, off_;
  float over_ = 0.f;                     // NvFp4 with compressed-tensors' names: global_scale
  int64_t G_ = 0;                        // Words4, Gptq4, Awq4
  Told told_;
  // row r of these three: codes two a byte, the first low; a scale and a zero a group
  struct Four { std::vector<uint8_t> c; std::vector<float> s; std::vector<int> z; };
  // (at: their tensors' bytes)
  struct Bytes { const uint8_t *c, *s, *z; std::vector<uint8_t> own[3]; };
  Bytes bytes(bool read) const;          // out of the mapped files, or read as one
  void four_row(int64_t r, Four& f, const Bytes& at) const;
  std::weak_ptr<const StoredForm> self_;
  std::vector<uint8_t> read(const Part& p, int64_t r0, int64_t n) const;
  void row16(const uint8_t* c, const uint8_t* s, const uint8_t* o, uint16_t* out) const;
  void row_blocks(const uint8_t* c, const uint8_t* s, const uint8_t* o, uint8_t* out) const;
};

// every matrix of a file (or of a folder opened as one) that is in such a form, under its own name: in 16 bits, or `blocks`: in ggml's where there are such, the file then read as one of theirs
void stored_forms(SafeTensors& st, bool blocks = false);

// bitsandbytes' NF4 matrices as blocks (gguf::NF4: an fp32 scale and its 64 codes) beside the file's own form (SafeTensors::form): the loader of placed linears then keeps them as it keeps a GGUF
// file's (models/layers.cpp gg_plan), whose launches unpack them in assembly. A stack that cannot (parts of other formats, a LoRA that changes whole weights) is read as before, from the file's form
void nf4_forms(SafeTensors& st);

}  // namespace korat
