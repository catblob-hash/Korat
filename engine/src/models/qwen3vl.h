// Qwen3-VL (8B class) and Qwen3.5 (9B hybrid) vision-language models: text encoders for Qwen-Image 2.1
// and MOSS-Image, and prompt-enhancer LLMs.
//  * vision tower: bf16 (as shipped), Conv3d patch embed run as a GEMM, bilinear-interpolated learned
//    position grid, 2D rotary, DeepStack mergers after blocks 8/16/24 (Qwen3-VL only);
//  * text model: int8 W8A8 / W8A16 (ComfyUI convrot) or bf16 (quantised at load), interleaved MRoPE, GQA,
//    DeepStack injection after layers 0..2 (Qwen3-VL);
//  * Qwen3.5: 3 of every 4 layers are Gated DeltaNet (causal conv + delta-rule recurrence with an fp32
//    state, gated RMSNorm), the rest gated full attention (head dim 256, q interleaved with a sigmoid
//    output gate, RoPE on the first quarter of each head); all RMSNorms except the gated one use (1 + w).
//  * GGUF (llama.cpp layout, core/gguf.h names): per-tensor ggml block types, read in their blocks (layers.h Linear::gg); norms carry the +1 already, A = -exp(A_log) is stored as such, and when the DeltaNet has
//    fewer key heads than value heads the value heads are in llama.cpp's tiled order (kernel flag v_tiled). The
//    vision tower comes from a separate mmproj GGUF (set_mmproj, else one named *mmproj* next to the model).
#pragma once
#include "runtime/datapath/stack.h"
#include <climits>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lora_files.h"

namespace korat {

struct VLImage {      // an RGB image already resized to multiples of 32
  std::vector<uint8_t> rgb;
  std::vector<uint8_t> next;  // two frames of a video that make one block (Qwen3-VL; its placeholders are video_token): the second one; empty: a picture
  int w = 0, h = 0;
};

struct VLConfig {
  int hidden = 4096, layers = 36, heads = 32, kv_heads = 8, head_dim = 128, ffn = 12288, vocab = 151936;
  float rope_theta = 5000000.f, eps = 1e-6f;
  int mrope[3] = {24, 20, 20};
  int rot_dim = 128;         // rotary dims per head (partial rotary: head_dim / 4 on Qwen3.5)
  bool hybrid = false;       // Qwen3.5: Gated DeltaNet + gated attention
  int lin_nk = 16, lin_nv = 32, lin_dk = 128, lin_dv = 128;  // DeltaNet key / value heads and dims
  // vision
  int v_hidden = 1152, v_layers = 27, v_heads = 16, v_ffn = 4304, v_out = 4096, patch = 16, merge = 2, tpatch = 2;
  int v_grid = 48;
  std::vector<int> deepstack = {8, 16, 24};
  int image_token = 151655, video_token = 151656, vision_start = 151652, vision_end = 151653;
};

class Qwen3VL {
 public:
  // `budget`: VRAM the decoder layers may occupy (the data path's placement: datapath::UnitStack::plan); layers beyond
  // it are read from the model file each time they run, the page cache their RAM tier (MiniMax H3's 50-layer
  // Qwen3-VL-32B: ~24 GB of int8 layers). 0: every layer streamed.
  // `conv`: storage of the decoder's 16-bit layer weights (quantised checkpoints keep their format); a different
  // conv reloads.
  void load(const std::string& path, const WConv& conv, bool need_lm_head, size_t budget = SIZE_MAX);
  void unload();
  bool loaded() const { return loaded_; }
  bool has_lm_head() const { return (bool)lm_head.w; }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  int streamed_layers() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // layer placement (engine VRAM governance)
  // VRAM back to other models between encodes: every layer to RAM (the next encode streams them from there), the
  // slots and the vision tower freed
  void park();
  bool has_final_norm() const { return (bool)final_norm; }
  const VLConfig& cfg() const { return c_; }
  const WConv& conv() const { return conv_; }
  // activation type of the decoder layers (its weight storage is the `conv` of load)
  void set_precision(const StagePrec& p) { lm_ = p; }
  // weight storage and activation type of the vision tower; a different storage reloads it on its next use
  void set_vision_precision(const StagePrec& p);
  // VRAM the vision tower's weights take once loaded (0 when it is: loading it takes no more), as stored (bf16)
  size_t vision_load_bytes();
  // VRAM an encode of n tokens with these pictures needs beside the weights (every layer's K / V, the rows' activations, what the tower makes of the pictures)
  size_t encode_bytes(int n, const std::vector<VLImage>& images) const;
  // Run only the first n decoder layers (0: all; a different cap reloads): MiniMax H3 reads hidden_states[50] of
  // Qwen3-VL-32B, so a full 64-layer checkpoint (e.g. a llama.cpp GGUF) serves as its 50-layer truncation
  void set_max_layers(int n) { max_layers_ = n; }
  // Before load(): LoRAs that go into the decoder's weights on the way (any kind, any format of the weights; Ideogram's magic prompt), and the file the language model's head
  // comes from where the checkpoint has none ("": its own): <any prefix>lm_head.weight
  void set_loras(const std::vector<LoraSpec>& l, const std::string& head) { want_loras_ = l, want_head_ = head; }
  bool loras_fit() const { return want_loras_ == loras_ && want_head_ == head_file_; }
  int loaded_max_layers() const { return loaded_max_; }  // what was set when it was loaded
  int layer_cap() const { return loaded_max_; }
  // RoPE theta of a checkpoint whose files do not say it (plain Qwen3 text models, e.g. Anima's Qwen3-0.6B: 1e6;
  // 0 = the detected one: Qwen3-VL 5e6, Qwen3.5 1e7, a GGUF's metadata). Takes effect at once, no reload.
  void set_rope_theta(float t) {
    theta_override_ = t;
    if (loaded_) c_.rope_theta = t > 0.f ? t : theta_file_;
  }
  // GGUF models: the mmproj file with the vision tower ("" = look for one next to the model when an image comes)
  void set_mmproj(const std::string& path);
  std::string mode_desc() const;

  // Text-encoder pass: hidden states of the last decoder layer, [n, hidden] fp32 (device), before the final
  // norm (Qwen-Image 2.1) or after it (`final_norm`, HF last_hidden_state: MOSS-Image).
  // `ids` contains runs of image_token; one run per image, matching `images` in order.
  // pad: rows of padding behind them, as encode_taps
  struct Pad {
    int rows, id, pos;
  };
  struct OwnRows { int at; std::vector<float> v; };  // embeddings of a prompt that are no token's: [n, hidden] from token `at` on
  void put_rows(std::vector<OwnRows> r) { own_ = std::move(r); }  // for the next encode()
  DBuf encode(const std::vector<int>& ids, const std::vector<VLImage>& images, bool final_norm = false, const Pad& pad = {0, 0, -1});
  // Text-only pass returning HF `output_hidden_states` entries: taps[j] = i selects hidden_states[i] (0 = token
  // embeddings, i = output of decoder layer i - 1; i = layers: the last layer's raw output, before the final norm,
  // where HF's last entry is normed). [n, taps, hidden] fp32 (device). Layers after the deepest tap are not run.
  // (Krea 2: Qwen3-VL-4B states 2, 5, ..., 35; Ideogram 4.6: Qwen3-VL-8B layer outputs 0, 3, ..., 33, 35 = 1, ..., 36.)
  // `pad`: rows of a padding token behind the prompt up to `rows` in all, for models whose DiT reads them: each attends to the prompt's tokens only; position pos, or its own index (pos < 0).
  // `images`: pictures in the prompt, as encode takes them. The states of the layers behind which DeepStack adds a picture's features come without them,
  // as transformers records them (5.x: a hook on the layer); ComfyUI's hold them
  DBuf encode_taps(const std::vector<int>& ids, const std::vector<int>& taps, const Pad& pad, const std::vector<VLImage>& images = {});
  DBuf encode_taps(const std::vector<int>& ids, const std::vector<int>& taps) { return encode_taps(ids, taps, Pad{0, 0, -1}); }

  // ---- generation ----
  struct GenParams {
    int max_new_tokens = 1024;
    float temperature = 0.7f, top_p = 0.8f, min_p = 0.f;
    int top_k = 20;
    float presence_penalty = 0.f, repetition_penalty = 1.f;
    uint64_t seed = 0;
    std::vector<int> stop_ids;
  };
  // Calls on_token(id) for each generated token; return false from it to stop early.
  // Returns the number of generated tokens.
  int generate(const std::vector<int>& ids, const std::vector<VLImage>& images, const GenParams& gp,
               const std::function<bool(int)>& on_token);

 private:
  std::vector<OwnRows> own_;
  struct Layer {
    bool linear = false;  // Gated DeltaNet layer (Qwen3.5)
    bool bare = false;    // without an MLP
    // attention: qkv = [q (or q/gate interleaved per head) | k | v], o = o_proj
    // DeltaNet: qkv = [in_proj_qkv | in_proj_z], o = out_proj, ab = [in_proj_a ; in_proj_b] (16-bit)
    Linear qkv, o, gate_up, down, ab;
    DBuf ln1, ln2, qn, kn;
    DBuf conv_w, A_log, dt_bias, gnorm;  // DeltaNet: conv [C][4], [nv], [nv], gated-norm weight [dv]
    DBuf A;                              // GGUF: A = -exp(A_log) as stored [nv] (A_log empty)
  };
  struct VBlock {
    Linear qkv, proj, fc1, fc2;
    DBuf n1w, n1b, n2w, n2b;
  };
  struct Merger {
    Linear fc1, fc2;
    DBuf nw, nb;
    bool post = false;
  };
  struct VisionOut {
    DBuf emb;                 // [n, hidden] fp32
    std::vector<DBuf> ds;     // deepstack features [n, hidden] fp32
    int n = 0, gh = 0, gw = 0;  // llm grid (patches / merge)
  };
  struct KV {
    std::vector<DBuf> k, v;  // per attention layer [cap, kv_heads*head_dim] bf16 (empty for DeltaNet layers)
    int64_t vt = 0;          // > 0: v is stored transposed, [kv_heads*head_dim, vt] (sched::enc_attn: the ring kernels)
    std::vector<DBuf> conv, rec;  // per DeltaNet layer: conv state [3][C] fp32, recurrent state [nv][dk][dv] fp32
    int cap = 0, len = 0;
  };
  struct Seen {  // the pictures of a prompt in its rows
    std::vector<DBuf> rows;
    std::vector<std::pair<const int*, int>> pos;
    std::vector<std::vector<DBuf>> lay;
    std::vector<const DBuf*> feat;
  };
  Seen place_pictures(std::vector<VisionOut>& vis, const std::vector<int>& img_rows, DBuf& x);
  void kv_alloc(KV& kv, int cap);
  void load_layer(int i, Layer& L);
  void load_vision();          // vision tower on first use
  const SafeTensors& vision_file();  // the file holding the vision tower (GGUF: the mmproj)
  void drop_vision();               // free the vision tower (reloaded on its next use)

  VisionOut vision(const VLImage& img);
  void merger_fwd(const Merger& m, const float* x, int n4, float* out);
  // core text pass over M new tokens with embeddings `x` (fp32 [M, hidden], updated in place),
  // MRoPE table `cs`, optional deepstack injection, KV cache (positions [kv.len, kv.len + M)).
  // `taps` / `tap_out`: copy hidden_states[taps[j]] (see encode_taps) into tap_out [M, taps, hidden]; the pass stops
  // after the deepest tap. `keys`: rows from this position on are padding, which no row attends to.
  void text_fwd(DBuf& x, int M, const float* cs, KV& kv, const std::vector<std::pair<const int*, int>>& ds_pos,
                const std::vector<const DBuf*>& ds_feat, bool causal_from_cache, const std::vector<int>* taps = nullptr,
                float* tap_out = nullptr, int keys = INT_MAX);
  std::vector<float> embed_rows(const std::vector<int>& ids);
  std::vector<float> mrope_table(const std::vector<int>& p3, int n);
  void prepare(const std::vector<int>& ids, const std::vector<VLImage>& images, DBuf& x, std::vector<int>& p3,
               std::vector<VisionOut>& vis, std::vector<int>& img_rows);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0;
  WConv conv_{WT::I8};
  StagePrec lm_{WT::I8, WT::BF16};
  StagePrec vis_;          // vision tower precision
  WConv vconv_;            // storage the loaded vision tower was converted to
  WT lw_ = WT::BF16;       // weight format of the last loaded decoder layer (mode_desc)
  int lg_ = 0;
  void lin_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) const;
  VLConfig c_;
  std::unique_ptr<SafeTensors> st_;  // kept mapped for embedding lookups
  bool gguf_ = false;
  std::shared_ptr<GgTune> gg_tune_ = std::make_shared<GgTune>();    // the decoder's GGUF throughput-path threshold
  std::shared_ptr<GgTune> gg_tune_v_ = std::make_shared<GgTune>();  // the vision tower's
  // GGUF with llama.cpp tensor names: llama.cpp's conversion conventions (RMSNorm +1 folded in, tiled value heads,
  // hyperparameters in <arch>.* metadata, vision tower in a separate mmproj). GGUFs with the Hugging Face names keep
  // the checkpoint's own conventions.
  bool lcpp_ = false;
  int max_layers_ = 0, loaded_max_ = 0;
  std::vector<LoraSpec> want_loras_, loras_;
  std::string want_head_, head_file_;
  void load_head();
  float theta_override_ = 0.f, theta_file_ = 0.f;  // set_rope_theta; the detected theta
  bool vtiled_ = false;              // GGUF DeltaNet value heads in tiled order
  std::string gg_mix_;               // GGUF: ggml types of the decoder linears, by bytes ("IQ3_S 41%, IQ4_XS 30%, ...")
  std::string mmproj_;               // GGUF vision tower file (set_mmproj)
  std::unique_ptr<SafeTensors> vst_; // mapped mmproj
  std::string tp_;                   // text prefix
  // the decoder layers' weight matrices, one unit per layer: resident, or streamed from RAM / NVMe through two VRAM
  // slots (layers beyond the load's budget, or demoted later to make room)
  struct LayerSource;
  datapath::UnitStack stack_{"text encoder"};
  void reload_layer(int i, std::vector<DBuf>& out);
  // embedding table (host, mmap)
  const uint8_t* emb_data_ = nullptr;
  bool emb_i8_ = false;
  DT emb_dt_ = DT::BF16;             // a plain table's element type
  int emb_group_ = 0;
  std::vector<float> emb_scale_;
  int emb_gg_ = -1;                  // GGUF embedding rows in another ggml type (dequantised per lookup)
  size_t emb_rb_ = 0;
  std::vector<Layer> layers_;
  DBuf final_norm;
  Linear lm_head;
  // vision
  Linear patch;  // [v_hidden, 3*2*16*16] bf16
  std::vector<float> pos_table_;  // [v_grid*v_grid, v_hidden] fp32 (host)
  std::vector<VBlock> vblocks_;
  Merger merger_;
  std::vector<Merger> ds_mergers_;
  bool vision_loaded() const { return !vblocks_.empty(); }
};

}  // namespace korat
