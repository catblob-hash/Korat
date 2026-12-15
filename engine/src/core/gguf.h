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
  TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, COUNT = 43
};

struct TypeInfo {
  const char* name = nullptr;  // null: not a known type
  int blck = 0, bytes = 0;     // elements and bytes per block
  // block-quantised weight type the fused kernels decode: every 32-element granule of a block is
  // x[i] = d[i / 16] * code[i] + m[i / 16] with int8 codes and exact fp32 products (arch/gguf_dec.h)
  bool quant = false;
};
const TypeInfo& info(int t);
inline const char* name(int t) { return info(t).name ? info(t).name : "?"; }
inline bool quant_type(int t) { return info(t).quant; }
inline size_t row_bytes(int t, int64_t n) { return (size_t)(n / info(t).blck) * info(t).bytes; }

// ggml's dequantize_row_<type> (bit-identical, ported): n elements, a multiple of the block size. Every type above
// except Q8_1 / Q8_K (activation formats) and F64 / I64.
void dequant_row(int t, const uint8_t* src, float* dst, int64_t n);

struct Tensor {
  std::string name;
  int type = 0;
  std::vector<int64_t> shape;  // row-major (outermost first)
  size_t offset = 0, nbytes = 0;  // offset from the start of the data section
  int64_t row = 0;                // stored row length (ne[0]): quantisation blocks never cross a row
};
bool is_gguf(const uint8_t* p, size_t size);
// Parse the header of a mapped file. Scalar metadata values become strings (numbers in decimal, bools true / false);
// arrays of up to 1024 numbers / bools become comma-separated lists, longer ones and string arrays
// "<array N>" (tokenizer vocabularies stay in the file; the backend tokenizes).
void parse(const uint8_t* p, size_t size, const std::string& path, std::map<std::string, std::string>& meta,
           std::vector<Tensor>& tensors, size_t& data_offset);

// Hugging Face name of a llama.cpp tensor for the file's architecture (general.architecture), "" if none:
//   qwen35 (Qwen3.5 / Qwen3.8 dense, hybrid Gated DeltaNet), qwen3vl / qwen3 (Qwen3-VL text): the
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
