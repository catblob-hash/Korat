// GGUF model files (llama.cpp / ggml): metadata, tensor directory, the ggml weight types with their exact reference
// dequantisation, and the llama.cpp -> Hugging Face tensor names of the architectures the engine runs.
//
// SafeTensors opens .gguf files through this (core/safetensors.h): tensors keep their ggml type in TInfo::gg,
// shapes are row-major (ggml lists dimensions innermost first), F32 / F16 / BF16 / I8.. tensors get the matching DT
// and go through the usual paths; block-quantised ones (DT::OTHER) are only read by the GGUF linears
// (models/layers.h) and dequant_row.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace korat::gguf {

// ggml_type ids
enum Type : int {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12,
  Q5_K = 13, Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
  IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30, TQ1_0 = 34,
  TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, COUNT = 43,
  // Prism ML's (their fork of llama.cpp; Bonsai): 2-bit codes and five trits a byte, a scale per 128
  PQ2_0 = 142, PTQ1_0 = 143,
  // no GGUF file's: bitsandbytes' NF4, for the readers that treat such a matrix as one in blocks (models/low_linear.h); an fp32 scale and 64 codes
  NF4 = 1000
};

struct TypeInfo {
  const char* name = nullptr;  // null: not a known type
  int blck = 0, bytes = 0;     // elements and bytes per block
  // block-quantised weight type the fused kernels decode: every 32-element granule of a block is

  bool quant = false;
};
const TypeInfo& info(int t);
inline const char* name(int t) { return info(t).name ? info(t).name : "?"; }
inline bool quant_type(int t) { return info(t).quant; }
inline size_t row_bytes(int t, int64_t n) { return (size_t)(n / info(t).blck) * info(t).bytes; }

// ggml's dequantize_row_<type> (bit-identical, ported): n elements, a multiple of the block size. Every type above
// except Q8_1 / Q8_K (activation formats) and F64 / I64.
void dequant_row(int t, const uint8_t* src, float* dst, int64_t n);

// The type whose blocks hold every value of type t exactly, for the kernels (arch/blockq.h), which have no TQ1_0 of their own (its trits by powers of three cross the lanes; as TQ2_0 it takes
// 2.06 bits, not 1.69). -1: none needed. recode_row: n elements into them; the same values as dequant_row(t)
int wider_type(int t);
void recode_row(int t, const uint8_t* src, uint8_t* dst, int64_t n);

struct Tensor {
  std::string name;
  int type = 0;
  std::vector<int64_t> shape;  // row-major (outermost first)
  size_t offset = 0, nbytes = 0;  // offset from the start of the data section
  int64_t row = 0;                // stored row length (ne[0]): quantisation blocks never cross a row
};
bool is_gguf(const uint8_t* p, size_t size);
// "FILE.gguf!NAME": a small file an audio.cpp package keeps in it whole (conds.pt, voices/af_heart.bin); where it lies: from, bytes
bool inside(const std::string& path, std::string& file, std::string& name);
std::pair<size_t, size_t> inside(const uint8_t* p, size_t size, const std::string& path, const std::string& name);
// Parse the header of a mapped file. Scalar metadata values become strings (numbers in decimal, bools true / false);
// the arrays under `prism.` whole, strings comma-separated too; of the others
// arrays of up to 1024 numbers / bools become comma-separated lists, longer ones and string arrays
// "<array N>" (tokenizer vocabularies stay in the file; the backend tokenizes).
void parse(const uint8_t* p, size_t size, const std::string& path, std::map<std::string, std::string>& meta,
           std::vector<Tensor>& tensors, size_t& data_offset);

// Matrices llama.cpp's converters stack because they read the same row (since autumn 2026: attn_qkv_gate, ssm_beta_alpha, hc_attn_down_inject, hc_ffn_down_inject): `name` holds the rows
// of `a`, then `rows_b` rows of `b`. The reader cuts them apart again (views of the rows; blocks never cross one)
struct Stacked {
  std::string name, a, b;
  int64_t rows_b = 0;
};
std::vector<Stacked> stacked(const std::map<std::string, std::string>& meta, const std::vector<Tensor>& tensors);
// whether the file's architecture is one of the language models hf_names knows
int loop_blocks(const std::map<std::string, std::string>& meta);  // blocks a looped model counts besides its layers (visits of the same tensors)
bool text_model(const std::map<std::string, std::string>& meta);
// tensors of such a file's layers that hf_names has no name for and that are not known to be without effect: a file this engine would run wrongly
std::vector<std::string> unknown_names(const std::map<std::string, std::string>& meta, const std::vector<Tensor>& tensors);

// Hugging Face name of a llama.cpp tensor for the file's architecture (general.architecture), "" if none:
//   qwen35 (Qwen3.5 / Qwen3.8 dense, hybrid Gated DeltaNet), qwen35moe, qwen3vl / qwen3 (Qwen3-VL text), gemma4, qwen4exp (Qwen4, Qwen3.8-Flash-Next): the
//   Qwen3_5ForConditionalGeneration / Qwen3VL layout (model.language_model.*, lm_head); blocks at or past
//   `layers` (the MTP / nextn blocks) are left out. linear_attn.A carries ssm_a = -exp(A_log) and
//   linear_attn.in_proj_* / conv1d / A / dt_bias / out_proj keep llama.cpp's value-head order (see Qwen3VL).
//   clip (mmproj, projector qwen3vl_merger): model.visual.*; v.patch_embd.weight / .weight.1 (the two temporal slices
//   of the Conv3d) become patch_embed.proj.weight.t0 / .t1; v.deepstack.<block>.* become
//   deepstack_merger_list.<k>.* (k-th DeepStack block in order).
// The usual RMSNorm `+1` of Qwen3.5 is already folded into the GGUF norm weights by the conversion.
std::map<std::string, std::string> hf_names(const std::map<std::string, std::string>& meta,
                                            const std::vector<Tensor>& tensors);

}  // namespace korat::gguf
