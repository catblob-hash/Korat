// LLM text-model configuration (Hugging Face config.json, text part) for the Qwen3.5 family:
//   qwen3_5        dense: Gated DeltaNet + gated attention, SwiGLU FFN (Qwen3.5 / 3.6 / 3.8 27B, 9B ...)
//   qwen3_5_moe    the same mixers with a Qwen3-Next MoE FFN (256 experts, top-8 + sigmoid-gated shared expert)
//   qwen4_moe      Qwen4: + 4-stream gated hyper-connections (no pre-norms), per-layer n-gram embeddings (PLE) and
//                  QSA sparse attention (indexer over 4-token compressed key blocks) on the full-attention layers
// and the plain transformer of Qwen3 (qwen3), every layer attention + SwiGLU behind RMSNorms: heads of any width
// arch/llm_dims.h takes, any ratio of query heads to K / V heads, RoPE over the whole head with its usual scalings.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>

namespace korat { class SafeTensors; }

namespace korat::llm {

enum class Arch { Qwen35, Qwen35Moe, Qwen4Moe, Plain, Gemma, Muse };
const char* arch_name(Arch a);

// RoPE scaling (config.json rope_parameters / rope_scaling): default, linear, llama3 or yarn
struct Rope {
  std::string type = "default";
  double factor = 1, orig_ctx = 0;                      // original_max_position_embeddings
  double low_freq_factor = 1, high_freq_factor = 4;     // llama3
  double beta_fast = 32, beta_slow = 1;                 // yarn
  double attention_factor = 0, mscale = 0, mscale_all_dim = 0;  // (0: not given)
  bool truncate = true;
  std::vector<float> by;                                // "factors": what each frequency is divided by (a GGUF file's rope_freqs)
};

// M-RoPE: the frequencies of a head go to three positions of a token, time, row and column, by turns: 0 1 2 0 1 2 .. as far as the parts reach, then 0
struct MRope {
  int part[3] = {0, 0, 0};
  bool on() const { return part[0] > 0; }
  std::vector<uint8_t> axes(int half) const;  // of each frequency
};

// Experts behind a sigmoid router with a plain shared expert
struct MlaCfg {
  int dense = 0;                     // layers with a plain feed-forward ahead of the MoE ones
  int shared = 0;                    // shared experts (one matrix shared x moe_ffn wide)
  bool softmax = false;              // router: softmax over all experts, not sigmoid + bias
  int groups = 1, keep = 1;          // the router's expert groups, how many of them stay
  float route_scale = 1.f;
};

// Attention that differs from layer to layer
struct WideCfg {
  bool on = false;
  int full_heads = 0;                // query heads of the layers without a window
  std::vector<uint8_t> set;          // which positions a layer has
  int loops = 1;                     // the layers run so often one after the other
};

// Models whose layers have several kinds of parts, experts through WideCfg's and MlaCfg's
struct SsmCfg {
  bool on = false;
  enum Part { Attn = 1, Scan = 2, Mlp = 4, Moe = 8 };
  std::vector<uint8_t> parts;        // of a layer. Attn | Scan: side by side behind one norm
  bool single = false;               // a layer is one part with its norm (Nemotron), else [Attn, Scan] then [Mlp]
  int H = 0, P = 0, N = 0, G = 1;    // heads, their channels, states a channel, groups of B and C (arch/ssm.h SsmDims)
  bool norm = true;                  // y silu(z) goes through an RMSNorm by group
  float norm_eps = 1e-5f;
  bool apart = false;                // the input projection's parts are matrices of their own, the convolution's too (Barbet)
  bool relu2 = false;                // MLP and experts: down(relu(up x)^2), no gate
  int latent = 0;                    // the experts read and write a projection of the stream (Nemotron Super)
  std::vector<int> moe_at;           // the layers with experts
  int C() const { return H * P + 2 * G * N; }
};

// NemoChonk (Mistral 5 Nano; config_chonk.cpp, chonk.cpp). A layer is a mixer, Gated DeltaProduct (SsmCfg::Scan) or sparse attention (Attn), and at most one feed-forward (Mlp, Moe);
// experts through SsmCfg (relu2, latent, moe_at) and MlaCfg's router
struct ChonkCfg {
  bool on = false;
  int streams = 3;                   // of the residual
  float forget = 0.1f;               // a stream keeps 1 - forget sigmoid(-r)
  float cap = 16.f;                  // the feed-forwards: max(cap tanh(x / cap), 0)^2
  int H = 24;                        // heads of the delta product (arch/chonk.h: keys 128, values 64, three updates)
  float floor = 0.f;                 // of its decay's logarithm (0: none)
  int best = 2048;                   // keys a query of the attention sees at most
  float idx_eps = 1e-6f;
  bool kv8 = true;                   // K / V in fp8, as the makers run it (--kv: LoadOpts::kv)
  bool shortcut = true;              // the routed experts read the residual in front of the layer's mixer
  int places = 1;                    // states of the delta products a sequence has room for (Model::accept)
  int drafts = 0;                    // tokens the next-token layer is meant to draft (0: the file has none); it is layer `layers`
  bool mtp_kv8 = false, mtp_shortcut = true;
};

struct Config {
  Arch arch = Arch::Qwen35;
  std::string model_type, pattern;   // pattern: NemoChonk's sublayers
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
  int ple_eos = -1;                // the token the n-grams begin anew behind (-1: the first of `eos`)
  long long ngram_base = 0;
  // Qwen4 QSA indexer
  int idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;
  MRope mrope;
  int deep = 0;                    // DeepStack: the first layers that add rows of their own for a picture (Qwen3-VL)
  // plain transformers
  Rope rope;
  bool qk_norm = false;                                      // RMSNorm on each query / key head
  int window = 0;                                            // keys a query of a windowed layer sees at most
  std::vector<bool> windowed;                                // per layer: sees `window` keys only (empty: none does)
  // Gemma 4 (gemma.cpp): head_dim, kv_heads and rope_local are the windowed layers', these the others'
  struct Gemma {
    int full_dim = 0, full_kv = 0;                           // head width and K / V heads of the layers without a window
    Rope rope_local;
    double theta_local = 1e4, partial = 1;                   // partial: the share of a full layer's dims that turns ("proportional" RoPE)
    float scale = 0.f;                                       // of the scores
    float cap = 0.f;                                         // logits: cap tanh(l / cap)
    bool vnorm = false, kv_same = false, scalar = false;     // v / rms(v); full layers: v is k's projection; a factor on every layer's output
  } gm;
  // Muse Glimmer (muse.cpp). [0]: of the windowed layers, [1]: of the others
  struct Muse {
    double theta[2] = {5e5, 0};                              // RoPE's base; 0: no positions
    float qf = 1.f, post_eps = 1e-8f, out = 1.f;             // factors on q behind its norm, on the logits (then Gemma::cap); the eps of the norms behind the sublayers
  } ms;
  // Fish Audio Drama 3: audio frames among the tokens, and layers behind the last one that write their codes (drama.h)
  struct Frames {
    bool on = false;
    int V = 0, shared = 0, fed = 1;    // codes a book, layers without a head, codes besides the first that the language model reads
    int ffn = 0;
    float eps = 1e-6f;
    double theta = 1e7;
    int first = 0, end = 0, line = -1;  // tokens: code 0's first, the end of the sound, of a line (-1: none)
  } frames;
  MlaCfg mla;
  WideCfg wide;
  SsmCfg ssm;
  ChonkCfg chonk;
  std::vector<int> eos;
  bool tie_embed = false;
  int mtp_layers = 0;
  int mtp = 0;                     // ... of them run, behind the others in `layers` and `linear` (Model::load; llm/mtp.cpp)
  // Layers [lo, hi) run `times` times, one round behind the other, on the same weights; every visit has K / V pages and a recurrent state of its own (loop.cpp)
  struct Loop {
    int lo = 0, hi = 0, times = 1;
    float eps = 0.f;                                         // of the projection where a round begins; 0: the state goes on as it is
    bool on() const { return hi > lo; }
  } loop;
  std::vector<int> visits() const;                           // the layers in the order they run

  bool moe() const { return experts > 0; }
  bool qwen4() const { return arch == Arch::Qwen4Moe; }
  bool plain() const { return arch == Arch::Plain; }
  bool gemma() const { return arch == Arch::Gemma; }
  bool muse() const { return arch == Arch::Muse; }
  bool transformer() const { return plain() || gemma() || muse(); }  // attention in every layer, no recurrent states
  bool is_windowed(int l) const { return l < (int)windowed.size() && windowed[l]; }
  int n_windowed() const;
  bool routed() const { return wide.on; }       // experts behind MlaCfg's router
  bool usual() const { return plain(); }        // norm weights as they are, a bf16 / fp16 / fp32 table, no Gated DeltaNet
  bool qsa() const { return idx_heads > 0; }
  int width() const { return hc ? hc * hidden : hidden; }  // residual stream width
  int n_attn() const;
  int n_linear() const;
  int key_dim() const { return lin_nk * lin_dk; }
  int value_dim() const { return lin_nv * lin_dv; }
  int conv_dim() const { return 2 * key_dim() + value_dim(); }
  bool has_attn(int l) const { return ssm.on ? ssm.parts[l] & SsmCfg::Attn : !linear[l]; }
  size_t conv_bytes() const { return chonk.on ? (size_t)8 * 704 * 2 * chonk.H : ssm.on ? (size_t)8 * ssm.C() : (size_t)12 * conv_dim(); }  // of a sequence, a layer: the last inputs
  size_t rec_bytes() const { return chonk.on ? (size_t)4 * 128 * 64 * chonk.H * chonk.places : (size_t)4 * lin_nv * lin_dk * lin_dv; }                       // ... the state
  std::string summary() const;
};

// Parse config.json (top level or its text_config).
Config load_config(const std::string& path);

// the config.json a GGUF file's language model stands for, by its metadata (gguf_model.cpp)
std::string gguf_config(const SafeTensors& st);

// inverse frequencies [rot_dim / 2] of a plain transformer's RoPE; mscale: the factor on cos and sin (rope.cpp)
std::vector<float> rope_inv_freq(const Config& c, float* mscale);
std::vector<float> rope_inv_freq(const Rope& r, double theta, int dim, float* mscale);
// (cos, sin) x mscale of M rows' angles, [M][f.size()]; pos: a row's position, or with M-RoPE (time, row, column) of it
void rope_turns(const Config& c, const std::vector<float>& f, float mscale, const int* pos, int M, float* cs);

// the same for a GGUF file's metadata, in the words of that file (chonk_params)
std::string chonk_gguf(const SafeTensors& st);
// Mistral's params.json of a NemoChonk (config_chonk.cpp); a tensor's name as the engine has it, given the file's pattern of sublayers; "": not the language model's
bool chonk_params(const nlohmann::json& top);
void load_chonk(const nlohmann::json& top, const std::string& path, Config& c);
std::string chonk_name(const std::string& pattern, const std::string& name);
std::string chonk_summary(const Config& c);
// Modules of LoRA adapters, whose names (and sometimes their layers' numbers, fused projections and the order of the updates) are those of the code that trained them: the published ones, transformers',
// NeMo's, those of the community's first port. What `module` changes here, and which rows of its B are the rows of that matrix as the model's file has them (empty: as they come); `total`: rows B has to have
struct ChonkLora { std::string module; std::vector<int> rows; int64_t total = 0; };
std::vector<ChonkLora> chonk_lora(const Config& c, const std::string& module, bool nemo, bool gguf, bool base_gguf);
// a module that is of routed experts ("layers.3.experts.7.w1" and the like) by the engine's name ("layers.1.mlp.experts.7.up_proj"); any other as it is
std::string chonk_expert(const Config& c, const std::string& module, bool nemo);
bool chonk_lora_nemo(const Config& c, const std::vector<std::string>& modules);  // the adapter's layers are numbered as NeMo does (a plain feed-forward is a layer of its own)

// loop.cpp: the layers of a looped model that run several times, by the folder beside its file and the tensors it has (a network says so itself)
void loop_config(const std::string& dir, const std::function<bool(const char*)>& has, Config& c);

bool gemma_type(const std::string& model_type);
bool muse_type(const std::string& model_type);
void load_frames(const nlohmann::json& top, const std::string& path, Config& c);  // drama.cpp

}  // namespace korat::llm
