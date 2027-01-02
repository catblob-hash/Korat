// See qwen_files.h.
#include "models/qwen_files.h"
#include <vector>
#include "core/common.h"

namespace korat {

void qwen_names(SafeTensors& st, const std::string& beside) {
  if (!st.is_gguf()) return;
  // [n][rows][width] -> n matrices
  auto slices = [&](const char* of, const std::string& to, const std::string& end) {
    if (!st.has(of)) return;
    const std::vector<int64_t> s = st.info(of).shape;
    if (s.size() != 3) FAIL("%s: %s has %zu dimensions", st.path().c_str(), of, s.size());
    for (int64_t i = 0; i < s[0]; i++) st.piece(strf("%s%lld%s", to.c_str(), (long long)i, end.c_str()), of, i * s[1], {s[1], s[2]});
  };
  if (st.meta("clip.gen.audio.projector_type") == "qwen3tts_gen") {
    slices("a.gen.wav.quant.rest.codebook.weight", "decoder.quantizer.rvq_rest.vq.layers.", "._codebook.embedding");
    slices("a.gen.code.head.weight", "talker.code_predictor.lm_head.", ".weight");
    slices("a.gen.code.embd.weight", "talker.code_predictor.model.codec_embedding.", ".weight");
    return;
  }
  if (st.meta("general.architecture") != "qwen3tts" || !st.has("blk.0.attn_q.weight") || !st.has("token_embd.weight") || !st.has("output.weight")) return;
  if (beside.empty() || beside == st.path()) FAIL("%s is Qwen3-TTS's talker alone: the file beside it (mmproj-Qwen3-TTS-..) is needed", st.path().c_str());
  st.overlay(beside, [](const std::string& n) -> std::string { return n.rfind("talker.", 0) == 0 || n.rfind("speaker_encoder.", 0) == 0 || n == "a.gen.code.head.weight" || n == "a.gen.code.embd.weight" ? n : ""; });
  slices("a.gen.code.head.weight", "talker.code_predictor.lm_head.", ".weight");
  slices("a.gen.code.embd.weight", "talker.code_predictor.model.codec_embedding.", ".weight");
  const int64_t V = st.info("output.weight").shape.at(0), N = st.info("token_embd.weight").shape.at(0), H = st.info("token_embd.weight").shape.at(1);
  if (N <= V) FAIL("%s: a table of %lld rows, %lld of them codes", st.path().c_str(), (long long)N, (long long)V);
  st.piece("talker.model.text_embedding.weight", "token_embd.weight", 0, {N - V, H});
  st.piece("talker.model.codec_embedding.weight", "token_embd.weight", N - V, {V, H});
}

}  // namespace korat
