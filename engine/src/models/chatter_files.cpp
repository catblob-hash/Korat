// Chatterbox's GGUF files, see chatter_files.h.
#include "models/chatter_files.h"
#include <cstring>
#include <memory>
#include <vector>
#include "core/common.h"

namespace korat {

namespace {
bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
bool ends(const std::string& s, const char* p) { const size_t n = strlen(p); return s.size() >= n && s.compare(s.size() - n, n, p) == 0; }
using Pairs = std::vector<std::pair<const char*, const char*>>;

// the rows of q and k as llama.cpp's converters lay them for its rotation (a head's numbers i and i + D / 2 beside each other) -> the makers'
std::vector<bf16_t> unturned(const SafeTensors& st, const TInfo& t, int heads) {
  const std::vector<float> v = st.straight_f32(t);
  const int64_t N = t.shape.at(0), K = t.shape.at(1), D = N / heads;
  std::vector<bf16_t> o(v.size());
  for (int64_t n = 0; n < N; n++) {
    const int64_t h = n / D, i = n % D;
    const float* from = &v[(size_t)(h * D + (i % (D / 2)) * 2 + i / (D / 2)) * K];
    for (int64_t k = 0; k < K; k++) o[(size_t)(n * K + k)] = f2bf(from[k]);
  }
  return o;
}
// a matrix [N, K] as GPT-2's Conv1D has it: [K, N]
std::vector<float> across(const SafeTensors& st, const TInfo& t) {
  const std::vector<float> v = st.straight_f32(t);
  const int64_t N = t.shape.at(0), K = t.shape.at(1);
  std::vector<float> o(v.size());
  for (int64_t n0 = 0; n0 < N; n0 += 64)
    for (int64_t k = 0; k < K; k++)
      for (int64_t n = n0; n < std::min(N, n0 + 64); n++) o[(size_t)(k * N + n)] = v[(size_t)(n * K + k)];
  return o;
}
}  // namespace

std::string crisp_s3gen_name(const std::string& name) {
  if (!starts(name, "s3.")) return "";
  std::string s = name.substr(3);
  const Pairs* p = nullptr;
  static const Pairs unet = {{"fd.", "flow.decoder.estimator."}, {".db.", ".down_blocks."}, {".mb.", ".mid_blocks."}, {".ub.", ".up_blocks."}, {".fb.", ".final_block."}, {".fp.", ".final_proj."}, {".tmx.", ".time_embed_mixer."},
                             {".tm.", ".time_mlp."}, {".b1.", ".block1.block."}, {".b2.", ".block2.block."}, {".rc.", ".res_conv."}, {".attn1.o.", ".attn1.to_out.0."}, {".attn1.q.", ".attn1.to_q."}, {".attn1.k.", ".attn1.to_k."},
                             {".attn1.v.", ".attn1.to_v."}, {".ff.up.", ".ff.net.0.proj."}, {".ff.down.", ".ff.net.2."}},
                    encoder = {{"fe.", "flow.encoder."}, {".uemb.", ".up_embed."}, {".ue.", ".up_encoders."}, {".enc.", ".encoders."}, {".ul.", ".up_layer."}, {".an.", ".after_norm."}, {".pla.", ".pre_lookahead_layer."},
                               {".ff.", ".feed_forward."}, {".nff.", ".norm_ff."}, {".nmha.", ".norm_mha."}, {".sa.lo.", ".self_attn.linear_out."}, {".sa.lp.", ".self_attn.linear_pos."}, {".sa.lq.", ".self_attn.linear_q."},
                               {".sa.lk.", ".self_attn.linear_k."}, {".sa.lv.", ".self_attn.linear_v."}, {".sa.pbu", ".self_attn.pos_bias_u"}, {".sa.pbv", ".self_attn.pos_bias_v"}},
                    voice = {{"v.", "mel2wav."}, {".cpre.", ".conv_pre."}, {".cpost.", ".conv_post."}, {".f0.cls.", ".f0_predictor.classifier."}, {".f0.cn.", ".f0_predictor.condnet."}, {".ms.ll.", ".m_source.l_linear."},
                             {".srb.", ".source_resblocks."}, {".rb.", ".resblocks."}, {".sd.", ".source_downs."}, {".a1.", ".activations1."}, {".a2.", ".activations2."}, {".c1.", ".convs1."}, {".c2.", ".convs2."}},
                    speaker = {{"se.", "speaker_encoder."}, {".xv.", ".xvector."}, {".out_nl.", ".out_nonlinear."}, {".nonl1.", ".nonlinear1."}, {".nonl2.", ".nonlinear2."}, {".nl.", ".nonlinear."}, {".bn.", ".batchnorm."}, {".cam.ll.", ".cam_layer.linear_local."},
                               {".cam.l1.", ".cam_layer.linear1."}, {".cam.l2.", ".cam_layer.linear2."}, {".l1.", ".linear1."}},
                    tokenizer = {{"tok.", "tokenizer."}, {".enc.b.", ".encoder.blocks."}, {".fsmn.", ".fsmn_block."}, {".quant.cb.pd.", ".quantizer._codebook.project_down."}};
  if (starts(s, "flow.")) return s;
  for (const Pairs* q : {&unet, &encoder, &voice, &speaker, &tokenizer}) if (starts(s, q->front().first)) p = q;
  if (!p) return "";
  s = p->front().second + s.substr(strlen(p->front().first));
  for (size_t i = 1; i < p->size(); i++)
    if (const size_t at = s.find((*p)[i].first); at != std::string::npos) s = s.substr(0, at) + (*p)[i].second + s.substr(at + strlen((*p)[i].first));
  return s;
}

void chatter_names(SafeTensors& st, const std::string& beside) {
  if (!st.is_gguf()) return;
  const bool llama = st.has("blk.0.ffn_gate.weight") && st.has("rope_freqs.weight"), gpt = st.has("blk.0.attn_qkv.weight") && st.has("position_embd.weight") && st.has("output.bias");
  const bool rest = st.has("a.gen.fenc.after_norm.weight"), crisp3 = st.has("t3.speech_emb.weight"), crisp = st.has("s3.fe.an.weight");
  const bool two = gpt || st.has("t3.blk.0.attn_qkv.weight");  // a GPT-2: Turbo, Nano
  if (!llama && !gpt && !rest && !crisp3 && !crisp) return;
  // ---- the rest of a pair, in its own file or put beside the layers
  auto of_rest = [](const std::string& n) -> std::string {
    static const Pairs p = {{"a.gen.fenc.", "flow.encoder."}, {"a.gen.est.", "flow.decoder.estimator."}, {"a.gen.hift.", "mel2wav."}, {"a.gen.flow.", "flow."}, {"a.spk.", "speaker_encoder."}, {"a.s3tok.", "tokenizer."},
                            {"a.ve.", ""}, {"a.cenc.", "cond_enc."}};
    if (n == "a.gen.t3.text_pos_emb") return "text_pos_emb.emb.weight";
    if (n == "a.gen.t3.speech_pos_emb") return "speech_pos_emb.emb.weight";
    if (n == "a.gen.code.out_embd.weight") return "speech_emb.weight";
    if (n == "voice.default") return "t3.rows";
    if (n == "voice.default.ref_tokens") return "gen.prompt_token";
    if (n == "voice.default.ref_feat") return "gen.prompt_feat";
    if (n == "voice.default.ref_spk") return "gen.embedding";
    for (auto& [from, to] : p) if (starts(n, from)) return to + n.substr(strlen(from));
    return "";
  };
  if (llama || gpt) {
    if (beside.empty() || beside == st.path()) FAIL("%s is the layers of Chatterbox's T3 alone: the file beside it (mmproj-chatterbox-..) is needed", st.path().c_str());
    st.overlay(beside, [&](const std::string& n) -> std::string { const std::string to = of_rest(n); return starts(to, "cond_enc.") || starts(to, "text_") || starts(to, "speech_") ? to : ""; });
  }
  std::vector<TInfo> own;
  for (auto& [n, t] : st.all()) own.push_back(t);
  auto as = [&](const TInfo& t, const std::string& to, std::vector<int64_t> shape = {}) { st.piece(to, t.name, 0, shape.empty() ? t.shape : shape); };
  // (the makers' shapes, where a converter left a 1 out)
  auto shape = [](const TInfo& t, const std::string& to) -> std::vector<int64_t> {
    if (t.shape.size() == 1 && (ends(to, "classifier.weight") || ends(to, "l_linear.weight"))) return {1, t.shape[0]};
    if (ends(to, "pre_attention_query") && t.shape.size() == 2) return {1, t.shape[0], t.shape[1]};
    return t.shape;
  };
  const SafeTensors* s = &st;
  auto layer = [&](const TInfo& t, const std::string& n) {  // blk.N.X of a Llama or a GPT-2
    const size_t dot = n.find('.', 4);
    if (dot == std::string::npos) return;
    const std::string i = n.substr(4, dot - 4), x = n.substr(dot + 1, n.rfind('.') - dot - 1), e = n.substr(n.rfind('.'));
    static const Pairs one = {{"attn_norm", "input_layernorm"}, {"ffn_norm", "post_attention_layernorm"}, {"attn_q", "self_attn.q_proj"}, {"attn_k", "self_attn.k_proj"}, {"attn_v", "self_attn.v_proj"},
                              {"attn_output", "self_attn.o_proj"}, {"ffn_gate", "mlp.gate_proj"}, {"ffn_up", "mlp.up_proj"}, {"ffn_down", "mlp.down_proj"}},
                       gpt2 = {{"attn_norm", "ln_1"}, {"ffn_norm", "ln_2"}, {"attn_qkv", "attn.c_attn"}, {"attn_output", "attn.c_proj"}, {"ffn_up", "mlp.c_fc"}, {"ffn_down", "mlp.c_proj"}, {"ffn_fc", "mlp.c_fc"},
                              {"ffn_proj", "mlp.c_proj"}};
    for (auto& [from, to] : two ? gpt2 : one) {
      if (x != from) continue;
      const std::string name = (two ? "tfmr.h." : "tfmr.layers.") + i + "." + to + e;
      if (two && t.shape.size() == 2) st.make(name, {t.shape[1], t.shape[0]}, [s, t] { return across(*s, t); });
      else if (llama && (x == "attn_q" || x == "attn_k")) st.make(name, t.shape[0], t.shape[1], unturned(st, t, (int)(t.shape[0] / 64)));
      else as(t, name);
    }
  };
  for (const TInfo& t : own) {
    const std::string& n = t.name;
    std::string to;
    if (llama || gpt) {
      if (starts(n, "blk.")) layer(t, n);
      else if (n == "output_norm.weight" || n == "output_norm.bias") as(t, (gpt ? "tfmr.ln_f" : "tfmr.norm") + n.substr(11));
      else if (n == "position_embd.weight") as(t, "tfmr.wpe.weight");
      else if (starts(n, "cond_enc.") || starts(n, "text_") || starts(n, "speech_")) continue;  // (from the other file)
      if (n == "token_embd.weight" || n == "output.weight" || n == "output.bias") {
        // the text's rows, then speech's
        const int64_t V = st.info("speech_emb.weight").shape.at(0), W = t.shape.at(0) - V;
        if (W <= 0) FAIL("%s: a table of %lld rows, %lld of them speech", st.path().c_str(), (long long)t.shape[0], (long long)V);
        if (n == "output.bias") {
          st.make("speech_head.bias", {V}, [s, t, W] { const std::vector<float> v = s->straight_f32(t); return std::vector<float>(v.begin() + W, v.end()); });
        } else {
          const std::string h = n == "output.weight" ? "_head.weight" : "_emb.weight";
          st.piece("text" + h, n, 0, {W, t.shape[1]});
          if (n == "output.weight") st.piece("speech" + h, n, W, {V, t.shape[1]});
        }
      }
      if (!starts(n, "cond_enc.")) st.drop(n);
      continue;
    }
    if (rest) to = of_rest(n);
    else if (crisp) to = crisp_s3gen_name(n);
    else if (starts(n, "ve.")) to = n.substr(3);
    else if (n == "conds.t3.speech_prompt_tokens") to = "t3.cond_prompt_speech_tokens";
    else if (starts(n, "conds.")) to = n.substr(6);
    else if (starts(n, "t3.blk.")) layer(t, n.substr(3));
    else if (starts(n, "t3.cond.emotion_adv.")) to = "cond_enc.emotion_adv_fc." + n.substr(20);
    else if (starts(n, "t3.cond.")) to = "cond_enc." + n.substr(8);
    else if (n == "t3.wpe.weight") to = "tfmr.wpe.weight";
    else if (starts(n, "t3.output_norm.")) to = (two ? "tfmr.ln_f." : "tfmr.norm.") + n.substr(15);
    else if (n == "t3.text_pos_emb.weight" || n == "t3.speech_pos_emb.weight") to = n.substr(3, n.size() - 10) + ".emb.weight";
    else if (starts(n, "t3.text_") || starts(n, "t3.speech_")) to = n.substr(3);
    if (!to.empty() && to != n) as(t, to, shape(t, to));
    if (to != n) st.drop(n);
  }
  // (what tells a voice encoder: a converter that knows it is never read leaves it out)
  if (rest && st.has("lstm.weight_ih_l0")) st.make("similarity_weight", {1}, [] { return std::vector<float>{0.f}; });
}

}  // namespace korat
