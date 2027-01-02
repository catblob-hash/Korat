// MOSS-Image single-stream DiT (42 blocks, 3072 dim, 24 heads of 128) in any weight / activation precision
// (same formats and streaming as the Qwen-Image 2.1 DiT, see qwen_dit.h).
//

//  * sequence [image tokens ; text tokens], full joint attention, one AdaLN modulation shared by all blocks:
//    [shift, scale, gate] for attention and FFN, y = RMSNorm(x) * w * (1 + scale) + shift, raw gates;
//  * FFN: ffn_up_gate -> [hidden | gate] -> situ = 4 tanh(g/4) sigmoid(g) * 25 tanh(h/25) -> ffn_down;
//  * 4-axis rotate-half RoPE (r, f, h, w), 16 bands per axis: image (0, L, centred h, centred w), text (0, i, 0, 0);
//  * the text passes once through a 2-block refiner (no modulation); it does not depend on the timestep, so it
//    is computed once per conditioning;
//  * timestep = sigma * 1000 into a float64 cos|sin sinusoid (10000^(-i/128)).

// (i + 1, 0, centred h, centred w), either attending only to each other (their K/V computed once: ai-toolkit
// kv_cache and Moss-Image-Edit) or riding along in the sequence (ai-toolkit without kv_cache). Colour / depth
// control adapters widen video_embedder to 384 input channels: [noisy | colour | depth].
#pragma once
#include <map>
#include <set>
#include <string>
#include <vector>
#include "models/layers.h"
#include "models/lllite.h"
#include "models/lora_files.h"
#include "models/step_cache.h"

namespace korat {

struct MossRefKV {  // per-block K/V of reference images that attend only to each other
  std::vector<DBuf> k, v, sk;  // k [R, 3072] bf16 (int8 + scales [R, 24] when k8); v^T per head [24][128][vpad]
  std::vector<KVTiles> t;      // `tiled`: instead of k / v / sk, per block the K / V^T as tiles of the attention ring
  bool k8 = false, tiled = false;
  int R = 0, vpad = 0;
  size_t bytes() const {
    size_t n = 0;
    for (auto& b : k) n += b.size();
    for (auto& b : v) n += b.size();
    for (auto& b : sk) n += b.size();
    for (auto& b : t) n += b.t.size();
    return n;
  }
};

// Reference pictures as a SnapRef adapter gives them to the picture (snapref-moss/1, "TA"): their keys, and their values times the adapter's factor of each block and head. The picture's
// tokens read them in a softmax of their own, by queries with a LoRA's change, and what they read goes through the output projection with another one
struct MossRead {
  std::vector<KVTiles> t;
  int R = 0;
  size_t bytes() const {
    size_t n = 0;
    for (auto& b : t) n += b.t.size();
    return n;
  }
};
struct MossReadBy {
  const MossRead* r = nullptr;
  const std::vector<float>* q = nullptr;  // strengths with the adapter's drawing LoRA (what the queries are made with)
  const std::vector<float>* o = nullptr;  // that LoRA alone
};

struct MossRef {      // a reference image as latent tokens
  const float* lat;   // [h*w, 128] fp32, device
  int h, w;
};

struct MossCond {     // one conditioning (prompt) prepared for a target size
  DBuf txt;           // refined text tokens [L, 3072] fp32
  DBuf cs;            // RoPE table of [image ; text ; in-sequence refs] rows: [M][64] (cos, sin)
  DBuf kbias;         // optional additive key bias over [image ; text ; refs] (natural log units)
  int L = 0, T = 0, R = 0;  // text tokens, image tokens, in-sequence reference tokens
  // words with a weight, as the picture's rows alone find them (prepare_cond's `weights`): the bias of every key with kbias' in it, and the keys whose values count
  // negative, as kern::ring_signs has them (`minus`: as numbers)
  DBuf pic_bias, flips;
  std::vector<int> minus;
  bool words() const { return pic_bias || !minus.empty(); }
  size_t bytes() const { return txt.size() + cs.size() + kbias.size() + pic_bias.size() + flips.size(); }
};

class MossDiT {
 public:
  static constexpr int D = 3072, H = 24, HD = 128, CIN = 128, TXT = 4096;
  enum class RefMode { None, Isolated, IsolatedTextStart, InSequence };

  void load(const std::string& path, const WConv& conv, size_t reserve);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  size_t bytes() const { return bytes_; }
  int layers() const { return L_; }
  int ffn() const { return F_; }
  int in_channels() const { return video_in.K; }  // 128, or 384 with a colour / depth control adapter
  int streamed_blocks() const { return stack_.n_streamed(); }
  datapath::WeightStream& weights() { return stack_.ws(); }  // block placement (engine VRAM governance)
  WT weight_type() const { return blocks.empty() ? WT::BF16 : blocks[0].gate_up.wt; }
  WT native_act() const { return act_for(weight_type(), weight_type()); }
  void set_act(const BlockActs& a) { act_ = a; }
  const BlockActs& act() const { return act_; }
  void set_attn8(bool on) { attn8_ = on; }
  bool attn8() const { return attn8_; }
  std::string mode_desc() const;

  // LoRAs (see QwenImageDiT::set_loras). `dynamic`: every LoRA stays a runtime branch (never merged) and its
  // strength is chosen per request at run time (`strengths` of prepare_cond / build_ref_kv / Item, indexed like
  // `loras`; null = the strengths given here). A colour / depth control adapter's embedder is then used by the
  // requests that enable it, the checkpoint's by the others.
  using LoraSpec = korat::LoraSpec;
  void expect_loras(const std::vector<LoraSpec>& loras) { lora_.expect(loras); }  // before load(): what they change of the weights is done on the way
  void set_loras(const std::vector<LoraSpec>& loras, bool dynamic = false, bool keep = false);  // keep: LLLite files come onto them
  // ControlNet-LLLite files (models/lllite.h) in front of the blocks' q, k, v, after set_loras: strengths: the request's LoRAs (they are part of what W is)
  void set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths = nullptr);
  const std::vector<std::shared_ptr<const Lllite>>& lites() const { return lites_.files(); }
  bool lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic = false);
  bool lora_dynamic() const { return lora_.dynamic(); }
  int lora_slots() const { return lora_.dynamic() ? (int)lora_.specs().size() : 0; }
  // input channels of the embedder a request with these strengths uses
  int in_channels_for(const std::vector<float>* strengths) const;

  // Text refiner + RoPE for one conditioning: `txt` [L, 4096] fp32 device (text-encoder last hidden states),
  // target latent h x w, reference grids (for in-sequence refs and their RoPE), optional per-text-token bias.
  // weights: of the words, one a text token (empty: 1 each), as ComfyUI-ppm's NegPiP node has them for MOSS: the picture's rows alone find a word with log |w| (at least 1e-4) on its
  // score, all of them less one number so that e^bias is 1 on average over the text, and a word of a negative weight answers with its values' signs turned: it is taken off the picture.
  // What the text's and the references' rows read stays as it is
  void prepare_cond(const float* txt, int L, int h, int w, RefMode mode, const std::vector<MossRef>& refs,
                    const std::vector<float>& text_bias, MossCond& out, const std::vector<float>* strengths = nullptr, const std::vector<float>& weights = {});
  // K/V of references that attend only to each other (t = 0), computed once.
  // `plain`: rows instead of attention ring tiles
  void build_ref_kv(const std::vector<MossRef>& refs, MossRefKV& out, const std::vector<float>* strengths = nullptr,
                    bool plain = false, int place = 0, float f = 0.f, const std::vector<float>* role = nullptr);
  // The pictures read one by one with the LoRAs that are on, at frame f of the RoPE (the prompt's length: where the picture lies), picture i at place i * step; role: added to the time
  // embedding; keep: a picture's tokens that are read (empty: all); lam [layers][heads]
  struct ReadIn { MossRef ref; std::vector<char> keep; };
  void read_refs(const std::vector<ReadIn>& refs, int step, float f, const std::vector<float>& role, const std::vector<float>& lam, const std::vector<float>* strengths, MossRead& out);
  // One velocity evaluation: latent tokens x [h*w, 128] fp32 device (plus `ctrl` [h*w, in_channels - 128] fp32 or
  // null) at sigma. `refs` are the in-sequence reference latents (RefMode::InSequence), `rkv` the isolated K/V,
  // `skip` blocks left out (negative pass / skip-layer guidance), `strengths` the request's LoRA strengths.
  struct Item {
    const float* x = nullptr;
    const float* ctrl = nullptr;
    int h = 0, w = 0;
    float sigma = 0.f;
    const MossCond* c = nullptr;
    const std::vector<MossRef>* refs = nullptr;
    const MossRefKV* rkv = nullptr;
    std::set<int> skip;
    const std::vector<float>* strengths = nullptr;
    const LiteJob* lites = nullptr;  // its conditions for set_lites' files
    std::vector<MossReadBy> reads;
    float* v_out = nullptr;
    StepCache* cache = nullptr;  // the job's step cache (null: every block runs)
    int cache_pass = 0;          // its pass slot (cond / uncond)
  };
  // Several evaluations (of one or more requests, any sizes / timesteps / conditionings) in one pass: their rows
  // are stacked for every GEMM, attention runs per item. Each item's result is what forward() gives for it alone.
  void forward_batch(const std::vector<Item>& items);
  void forward(const float* x, const float* ctrl, int h, int w, float sigma, const MossCond& c,
               const std::vector<MossRef>& refs, const MossRefKV* rkv, const std::set<int>& skip, float* v_out);
  // activation rows a forward pass of this item occupies (for batch / memory planning)
  static int item_rows(const MossCond& c) { return c.T + c.L + c.R; }

 private:
  friend struct LoraProbe;  // tools/lora_test.cpp
  struct Block {
    Linear qkv, out, gate_up, down;  // gate_up rows interleaved [16 gate | 16 hidden]
    DBuf n1, n2, qn, kn;             // norm weights fp32
  };
  struct TBlock {  // text refiner block
    Linear qkv, proj, gate, up, down;
    DBuf n1, n2, qn, kn;
  };
  struct Mod {  // modulation of one timestep for every block, fp32 device
    DBuf a1, b1, g1, a2, b2, g2;  // [L][3072]: norm weight * (1 + scale), shift, gate
    DBuf af, bf;                  // final norm [3072]
  };
  struct Seg {  // rows sharing a modulation
    int r0, n;
    const Mod* m;
    int item = 0;
  };
  struct AttItem {  // rows of one evaluation: they attend to each other (+ isolated reference K/V)
    int r0 = 0, n = 0, nq = 0;  // first row, its rows (query + key), rows incl. alignment padding
    const float* kbias = nullptr;
    const MossRefKV* rkv = nullptr;
    const std::set<int>* skip = nullptr;
    const LiteJob* lites = nullptr;  // on its first T rows
    int T = 0;
    float sigma = 0.f;
    const std::vector<MossReadBy>* reads = nullptr;
    const MossCond* words = nullptr;  // ... which read the words by their weights
  };
  void modulation(float sigma, Mod& m, const std::vector<float>& strengths, const std::vector<float>* role = nullptr);
  const Mod& mod_for(float sigma, const std::vector<float>& strengths);
  std::vector<float> strengths_of(const std::vector<float>* s) const { return lora_.strengths_of(s); }
  const Linear& embedder_for(const std::vector<float>& strengths) const;
  void embed(const float* lat, const float* ctrl, int n, float* out, const Linear& emb, const std::vector<float>& strengths);
  // one chunk of a stacked pass laid out alone: rows x [M, D] fp32, `segs` / `items` / RoPE rows `cs` relative to x;
  // set_run: the chunk's LoRA strengths (`run`, null = none) are made current while it runs (else the caller's stay)
  struct Part {
    float* x = nullptr;
    int M = 0;
    const std::vector<Seg>* segs = nullptr;
    const float* cs = nullptr;
    const std::vector<AttItem>* items = nullptr;
    const LoraRun* run = nullptr;
    bool set_run = false;
  };
  // blocks [l0, l1) (l1 < 0: to the last), each on every part before the next
  void run_blocks(const std::vector<Part>& parts, MossRefKV* fill, int l0 = 0, int l1 = -1);
  void text_refine(DBuf& t, int L, const float* cs, const float* kbias);

  // ---- block streaming (as QwenImageDiT) ----
  void acquire(int l);
  void release(int l);

  bool loaded_ = false;
  std::string path_;
  size_t bytes_ = 0, reserve_ = 0;
  int L_ = 42, F_ = 8192;
  Linear video_in, t1, t2, mod_lin, head_lin, final_lin, txt_proj;
  Linear video_in_orig;  // checkpoint embedder while a control adapter replaces it
  DBuf final_norm;
  std::vector<float> n1h_, n2h_, fwh_;  // host copies of the block / final norm weights (modulation folding)
  std::vector<Block> blocks;
  std::vector<TBlock> tblocks;
  LoraState lora_;
  LiteSet lites_;
  int embedder_slot_ = -1;  // LoRA slot of a control adapter's replacement embedder (dynamic LoRAs)
  WConv conv_;
  BlockActs act_ = WT::I8;
  bool attn8_ = false;
  datapath::UnitStack stack_{"MOSS DiT"};  // the blocks: placed and moved by the data path
  std::map<std::string, Mod> mods_;  // modulations by (sigma, LoRA strengths)
};

// rotate-half RoPE table for 4-axis positions [n][4] -> [n][64] (cos, sin)
std::vector<float> moss_rope_table(const std::vector<float>& pos4);
// official MOSSImageScheduler sigmas (shift, nearest 1/1000 grid, unique), without the final 0
std::vector<float> moss_sigmas(int steps, float shift);

}  // namespace korat
