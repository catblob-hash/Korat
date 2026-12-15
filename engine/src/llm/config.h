// LLM text-model configuration (Hugging Face config.json, text part) for the Qwen3.5 family:
//   qwen3_5        dense: Gated DeltaNet + gated attention, SwiGLU FFN (Qwen3.5 / 3.6 / 3.8 27B, 9B ...)
//   qwen3_5_moe    the same mixers with a Qwen3-Next MoE FFN (256 experts, top-8 + sigmoid-gated shared expert)
//   qwen4_moe      Qwen4: + 4-stream gated hyper-connections (no pre-norms), per-layer n-gram embeddings (PLE) and
//                  QSA sparse attention (indexer over 4-token compressed key blocks) on the full-attention layers
#pragma once
#include <string>
#include <vector>

namespace korat::llm {

enum class Arch { Qwen35, Qwen35Moe, Qwen4Moe };
const char* arch_name(Arch a);

struct Config {
  Arch arch = Arch::Qwen35;
  std::string model_type;
  int hidden = 0, layers = 0, vocab = 0;
  float eps = 1e-6f;
  // gated attention
  int heads = 0, kv_heads = 0, head_dim = 256, rot_dim = 64;
  double rope_theta = 1e7;
  std::vector<bool> linear;  // per layer: Gated DeltaNet (else full / indexed attention)
  // Gated DeltaNet
  int lin_nk = 16, lin_nv = 32, lin_dk = 128, lin_dv = 128, conv_k = 4;
  bool gdn_gate_sigmoid = false;  // output gate of the gated norm: sigmoid (Qwen4) or silu
  // FFN
  int ffn = 0;                    // dense SwiGLU intermediate
  int experts = 0, topk = 0, moe_ffn = 0, shared_ffn = 0;
  bool norm_topk = true;
  // Qwen4 hyper-connections
  int hc = 0, hc_rank = 0;
  // Qwen4 per-layer n-gram embeddings (0-based layer ids)
  std::vector<int> ple_layers;
  int ple_dim = 0, ple_conv_k = 4, ngram = 3, heads_per_ngram = 8, ngram_div = 128, seed = 1234;
  long long ngram_base = 0;
  // Qwen4 QSA indexer
  int idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;
  std::vector<int> eos;
  bool tie_embed = false;
  int mtp_layers = 0;

  bool moe() const { return experts > 0; }
  bool qwen4() const { return arch == Arch::Qwen4Moe; }
  bool qsa() const { return idx_heads > 0; }
  int width() const { return hc ? hc * hidden : hidden; }  // residual stream width
  int n_attn() const;
  int n_linear() const;
  int key_dim() const { return lin_nk * lin_dk; }
  int value_dim() const { return lin_nv * lin_dv; }
  int conv_dim() const { return 2 * key_dim() + value_dim(); }
  std::string summary() const;
};

// Parse config.json (top level or its text_config).
Config load_config(const std::string& path);

}  // namespace korat::llm
