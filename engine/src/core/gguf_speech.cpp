#include "core/gguf_speech.h"
#include <cctype>
#include <cstring>
#include <sstream>
#include "core/common.h"
#include "core/safetensors.h"

namespace korat::gguf {

using json = nlohmann::json;

namespace {
// `from`: '#' stands for a number; `to`: '#1', '#2' .. the numbers in turn, '#2+2' two more than that
struct Rule { const char *from, *to; };

bool fits(const char* p, const char* s, std::vector<int>& n) {
  while (*p) {
    if (*p == '#') {
      if (!isdigit((unsigned char)*s)) return false;
      int v = 0;
      while (isdigit((unsigned char)*s)) v = v * 10 + (*s++ - '0');
      n.push_back(v);
      p++;
    } else if (*p++ != *s++) {
      return false;
    }
  }
  return !*s;
}
std::string filled(const char* to, const std::vector<int>& n) {
  std::string o;
  for (const char* p = to; *p;) {
    if (*p != '#') { o += *p++; continue; }
    int v = n.at((size_t)(p[1] - '1'));
    p += 2;
    if (p[0] == '+' && isdigit((unsigned char)p[1])) v += p[1] - '0', p += 2;
    o += std::to_string(v);
  }
  return o;
}
template <size_t N> std::string by(const Rule (&rules)[N], const std::string& name) {
  std::vector<int> n;
  for (const Rule& r : rules) {
    n.clear();
    if (fits(r.from, name.c_str(), n)) return filled(r.to, n);
  }
  return "";
}

// the layers of a transformer, behind `prefix`N. in the file and `own`N. at the makers
const Rule kLayer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"}, {"attn_v.weight", "self_attn.v_proj.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"}, {"attn_out.weight", "self_attn.o_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ln1.weight", "input_layernorm.weight"}, {"ln2.weight", "post_attention_layernorm.weight"},
    // (speech.cpp leaves ".weight" out)
    {"attn_norm", "input_layernorm.weight"}, {"ffn_norm", "post_attention_layernorm.weight"}, {"attn_q", "self_attn.q_proj.weight"}, {"attn_k", "self_attn.k_proj.weight"},
    {"attn_v", "self_attn.v_proj.weight"}, {"attn_o", "self_attn.o_proj.weight"}, {"attn_q_norm", "self_attn.q_norm.weight"}, {"attn_k_norm", "self_attn.k_norm.weight"},
    {"ffn_gate", "mlp.gate_proj.weight"}, {"ffn_up", "mlp.up_proj.weight"}, {"ffn_down", "mlp.down_proj.weight"},
    // the codec's: scales a layer
    {"attn_scale", "self_attn_layer_scale.scale"}, {"ffn_scale", "mlp_layer_scale.scale"},
};
std::string layer(const std::string& name, const std::string& prefix, const std::string& own) {
  if (name.rfind(prefix, 0) != 0) return "";
  size_t p = prefix.size(), d = p;
  while (d < name.size() && isdigit((unsigned char)name[d])) d++;
  if (d == p || d >= name.size() || name[d] != '.') return "";
  const std::string rest = by(kLayer, name.substr(d + 1));
  return rest.empty() ? "" : own + name.substr(p, d - p) + "." + rest;
}

const Rule kTalker[] = {
    {"talker.codec_embd.weight", "talker.model.codec_embedding.weight"}, {"talker.codec_embd", "talker.model.codec_embedding.weight"},
    {"talker.token_embd.weight", "talker.model.codec_embedding.weight"},
    {"talker.text_embd.weight", "talker.model.text_embedding.weight"}, {"talker.text_embd", "talker.model.text_embedding.weight"},
    {"talker.token_embd_text.weight", "talker.model.text_embedding.weight"},
    {"talker.output_norm.weight", "talker.model.norm.weight"}, {"talker.norm", "talker.model.norm.weight"},
    {"talker.codec_head.weight", "talker.codec_head.weight"}, {"talker.codec_head", "talker.codec_head.weight"}, {"talker.output.weight", "talker.codec_head.weight"},
    {"talker.text_proj.fc#.weight", "talker.text_projection.linear_fc#1.weight"}, {"talker.text_proj.fc#.bias", "talker.text_projection.linear_fc#1.bias"},
    {"code_pred.codec_embd.#.weight", "talker.code_predictor.model.codec_embedding.#1.weight"}, {"cp.codec_embd.#", "talker.code_predictor.model.codec_embedding.#1.weight"},
    {"code_pred.token_embd.#.weight", "talker.code_predictor.model.codec_embedding.#1.weight"},
    {"code_pred.lm_head.#.weight", "talker.code_predictor.lm_head.#1.weight"}, {"cp.head.#", "talker.code_predictor.lm_head.#1.weight"},
    {"code_pred.output.#.weight", "talker.code_predictor.lm_head.#1.weight"},
    {"code_pred.output_norm.weight", "talker.code_predictor.model.norm.weight"}, {"cp.norm", "talker.code_predictor.model.norm.weight"},
    {"code_pred.mtp_proj.weight", "talker.code_predictor.small_to_mtp_projection.weight"}, {"code_pred.mtp_proj.bias", "talker.code_predictor.small_to_mtp_projection.bias"},
    {"code_pred.small_to_mtp.weight", "talker.code_predictor.small_to_mtp_projection.weight"}, {"code_pred.small_to_mtp.bias", "talker.code_predictor.small_to_mtp_projection.bias"},
    {"code_pred.proj.weight", "talker.code_predictor.small_to_mtp_projection.weight"}, {"code_pred.proj.bias", "talker.code_predictor.small_to_mtp_projection.bias"},
    {"cp.in_proj.weight", "talker.code_predictor.small_to_mtp_projection.weight"}, {"cp.in_proj.bias", "talker.code_predictor.small_to_mtp_projection.bias"},
    // the speaker encoder
    {"spk_enc.conv0.weight", "speaker_encoder.blocks.0.conv.weight"}, {"spk_enc.conv0.bias", "speaker_encoder.blocks.0.conv.bias"},
    {"spk_enc.blk.#.tdnn#.weight", "speaker_encoder.blocks.#1.tdnn#2.conv.weight"}, {"spk_enc.blk.#.tdnn#.bias", "speaker_encoder.blocks.#1.tdnn#2.conv.bias"},
    {"spk_enc.blk.#.res#net.#.weight", "speaker_encoder.blocks.#1.res2net_block.blocks.#3.conv.weight"},
    {"spk_enc.blk.#.res#net.#.bias", "speaker_encoder.blocks.#1.res2net_block.blocks.#3.conv.bias"},
    {"spk_enc.blk.#.se.conv#.weight", "speaker_encoder.blocks.#1.se_block.conv#2.weight"}, {"spk_enc.blk.#.se.conv#.bias", "speaker_encoder.blocks.#1.se_block.conv#2.bias"},
    {"spk_enc.mfa.weight", "speaker_encoder.mfa.conv.weight"}, {"spk_enc.mfa.bias", "speaker_encoder.mfa.conv.bias"},
    {"spk_enc.asp.tdnn.weight", "speaker_encoder.asp.tdnn.conv.weight"}, {"spk_enc.asp.tdnn.bias", "speaker_encoder.asp.tdnn.conv.bias"},
    {"spk_enc.asp.conv.weight", "speaker_encoder.asp.conv.weight"}, {"spk_enc.asp.conv.bias", "speaker_encoder.asp.conv.bias"},
    {"spk_enc.fc.weight", "speaker_encoder.fc.weight"}, {"spk_enc.fc.bias", "speaker_encoder.fc.bias"},
};

// qwentts.cpp's codec. (Its codebooks are divided by their counts already: `embedding`)
const Rule kCodec[] = {
    {"tok_dec.dec.0.conv.weight", "decoder.decoder.0.conv.weight"}, {"tok_dec.dec.0.conv.bias", "decoder.decoder.0.conv.bias"},
    {"tok_dec.dec.6.conv.weight", "decoder.decoder.6.conv.weight"}, {"tok_dec.dec.6.conv.bias", "decoder.decoder.6.conv.bias"},
    {"tok_dec.dec.5.snake.alpha", "decoder.decoder.5.alpha"}, {"tok_dec.dec.5.snake.beta", "decoder.decoder.5.beta"},
    {"tok_dec.dec.#.snake.alpha", "decoder.decoder.#1.block.0.alpha"}, {"tok_dec.dec.#.snake.beta", "decoder.decoder.#1.block.0.beta"},
    {"tok_dec.dec.#.conv_t.weight", "decoder.decoder.#1.block.1.conv.weight"}, {"tok_dec.dec.#.conv_t.bias", "decoder.decoder.#1.block.1.conv.bias"},
    {"tok_dec.dec.#.res.#.act#.alpha", "decoder.decoder.#1.block.#2+2.act#3.alpha"}, {"tok_dec.dec.#.res.#.act#.beta", "decoder.decoder.#1.block.#2+2.act#3.beta"},
    {"tok_dec.dec.#.res.#.conv#.weight", "decoder.decoder.#1.block.#2+2.conv#3.conv.weight"}, {"tok_dec.dec.#.res.#.conv#.bias", "decoder.decoder.#1.block.#2+2.conv#3.conv.bias"},
    {"tok_dec.pre_conv.weight", "decoder.pre_conv.conv.weight"}, {"tok_dec.pre_conv.bias", "decoder.pre_conv.conv.bias"},
    {"tok_dec.pre_tfm.input_proj.weight", "decoder.pre_transformer.input_proj.weight"}, {"tok_dec.pre_tfm.input_proj.bias", "decoder.pre_transformer.input_proj.bias"},
    {"tok_dec.pre_tfm.output_proj.weight", "decoder.pre_transformer.output_proj.weight"}, {"tok_dec.pre_tfm.output_proj.bias", "decoder.pre_transformer.output_proj.bias"},
    {"tok_dec.pre_tfm.norm.weight", "decoder.pre_transformer.norm.weight"},
    {"tok_dec.vq_first.output_proj.weight", "decoder.quantizer.rvq_first.output_proj.weight"}, {"tok_dec.vq_rest.output_proj.weight", "decoder.quantizer.rvq_rest.output_proj.weight"},
    {"tok_dec.vq_first.#.codebook", "decoder.quantizer.rvq_first.vq.layers.#1._codebook.embedding"}, {"tok_dec.vq_rest.#.codebook", "decoder.quantizer.rvq_rest.vq.layers.#1._codebook.embedding"},
    {"tok_dec.upsample.#.conv.weight", "decoder.upsample.#1.0.conv.weight"}, {"tok_dec.upsample.#.conv.bias", "decoder.upsample.#1.0.conv.bias"},
    {"tok_dec.upsample.#.dwconv.weight", "decoder.upsample.#1.1.dwconv.conv.weight"}, {"tok_dec.upsample.#.dwconv.bias", "decoder.upsample.#1.1.dwconv.conv.bias"},
    {"tok_dec.upsample.#.gamma", "decoder.upsample.#1.1.gamma"}, {"tok_dec.upsample.#.norm.weight", "decoder.upsample.#1.1.norm.weight"},
    {"tok_dec.upsample.#.norm.bias", "decoder.upsample.#1.1.norm.bias"}, {"tok_dec.upsample.#.pwconv#.weight", "decoder.upsample.#1.1.pwconv#2.weight"},
    {"tok_dec.upsample.#.pwconv#.bias", "decoder.upsample.#1.1.pwconv#2.bias"},
    {"tok_enc.downsample.weight", "encoder.downsample.conv.weight"}, {"tok_enc.downsample.bias", "encoder.downsample.conv.bias"},
    {"tok_enc.conv.#.weight", "encoder.encoder.layers.#1.conv.weight"}, {"tok_enc.conv.#.bias", "encoder.encoder.layers.#1.conv.bias"},
    {"tok_enc.res.#.blk.#.weight", "encoder.encoder.layers.#1.block.#2.conv.weight"}, {"tok_enc.res.#.blk.#.bias", "encoder.encoder.layers.#1.block.#2.conv.bias"},
    {"tok_enc.vq_acoustic.input_proj.weight", "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight"},
    {"tok_enc.vq_acoustic.output_proj.weight", "encoder.quantizer.acoustic_residual_vector_quantizer.output_proj.weight"},
    {"tok_enc.vq_semantic.input_proj.weight", "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight"},
    {"tok_enc.vq_semantic.output_proj.weight", "encoder.quantizer.semantic_residual_vector_quantizer.output_proj.weight"},
    {"tok_enc.vq_acoustic.#.codebook", "encoder.quantizer.acoustic_residual_vector_quantizer.layers.#1.codebook.embed"},
    {"tok_enc.vq_semantic.#.codebook", "encoder.quantizer.semantic_residual_vector_quantizer.layers.#1.codebook.embed"},
};
// (the encoder's layers have two linears and biases on their norms)
const Rule kCodecEncoderLayer[] = {
    {"tok_enc.blk.#.attn_norm.weight", "input_layernorm.weight"}, {"tok_enc.blk.#.attn_norm.bias", "input_layernorm.bias"},
    {"tok_enc.blk.#.ffn_norm.weight", "post_attention_layernorm.weight"}, {"tok_enc.blk.#.ffn_norm.bias", "post_attention_layernorm.bias"},
    {"tok_enc.blk.#.ffn_up.weight", "mlp.fc1.weight"}, {"tok_enc.blk.#.ffn_down.weight", "mlp.fc2.weight"},
};

// An older qwen3-tts.cpp's codec (librellama): the residual units under the makers' numbers, the encoder with names of its own. (Its books are called sums, but no counts are beside them: divided)
const Rule kCodecOld[] = {
    {"tok_dec.dec.#.res.#.act#.alpha", "decoder.decoder.#1.block.#2.act#3.alpha"}, {"tok_dec.dec.#.res.#.act#.beta", "decoder.decoder.#1.block.#2.act#3.beta"},
    {"tok_dec.dec.#.res.#.conv#.weight", "decoder.decoder.#1.block.#2.conv#3.conv.weight"}, {"tok_dec.dec.#.res.#.conv#.bias", "decoder.decoder.#1.block.#2.conv#3.conv.bias"},
    {"mimi_enc.downsample.conv.weight", "encoder.downsample.conv.weight"},
    {"mimi_enc.enc.#.conv.weight", "encoder.encoder.layers.#1.conv.weight"}, {"mimi_enc.enc.#.conv.bias", "encoder.encoder.layers.#1.conv.bias"},
    {"mimi_enc.enc.#.block.#.conv.weight", "encoder.encoder.layers.#1.block.#2.conv.weight"}, {"mimi_enc.enc.#.block.#.conv.bias", "encoder.encoder.layers.#1.block.#2.conv.bias"},
    {"mimi_enc.rvq_acou.input_proj.weight", "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight"}, {"mimi_enc.rvq_acou.output_proj.weight", "encoder.quantizer.acoustic_residual_vector_quantizer.output_proj.weight"},
    {"mimi_enc.rvq_sem.input_proj.weight", "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight"}, {"mimi_enc.rvq_sem.output_proj.weight", "encoder.quantizer.semantic_residual_vector_quantizer.output_proj.weight"},
    {"mimi_enc.rvq_acou.cb.#.embed_sum", "encoder.quantizer.acoustic_residual_vector_quantizer.layers.#1.codebook.embed"}, {"mimi_enc.rvq_sem.cb.#.embed_sum", "encoder.quantizer.semantic_residual_vector_quantizer.layers.#1.codebook.embed"},
    {"mimi_enc.tfm.#.attn_in_norm.weight", "encoder.encoder_transformer.layers.#1.input_layernorm.weight"}, {"mimi_enc.tfm.#.attn_in_norm.bias", "encoder.encoder_transformer.layers.#1.input_layernorm.bias"},
    {"mimi_enc.tfm.#.ffn_in_norm.weight", "encoder.encoder_transformer.layers.#1.post_attention_layernorm.weight"}, {"mimi_enc.tfm.#.ffn_in_norm.bias", "encoder.encoder_transformer.layers.#1.post_attention_layernorm.bias"},
    {"mimi_enc.tfm.#.ffn_fc#.weight", "encoder.encoder_transformer.layers.#1.mlp.fc#2.weight"}, {"mimi_enc.tfm.#.attn_q.weight", "encoder.encoder_transformer.layers.#1.self_attn.q_proj.weight"},
    {"mimi_enc.tfm.#.attn_k.weight", "encoder.encoder_transformer.layers.#1.self_attn.k_proj.weight"}, {"mimi_enc.tfm.#.attn_v.weight", "encoder.encoder_transformer.layers.#1.self_attn.v_proj.weight"},
    {"mimi_enc.tfm.#.attn_o.weight", "encoder.encoder_transformer.layers.#1.self_attn.o_proj.weight"}, {"mimi_enc.tfm.#.attn_scale", "encoder.encoder_transformer.layers.#1.self_attn_layer_scale.scale"},
    {"mimi_enc.tfm.#.ffn_scale", "encoder.encoder_transformer.layers.#1.mlp_layer_scale.scale"},
};

// speech.cpp's codec, in the talker's file. (Codebooks divided too; Snake as e^alpha and 1 / (e^beta + 1e-9))
const Rule kCodecIn[] = {
    {"codec.vq.first.codebook.#", "decoder.quantizer.rvq_first.vq.layers.#1._codebook.embedding"}, {"codec.vq.rest.codebook.#", "decoder.quantizer.rvq_rest.vq.layers.#1._codebook.embedding"},
    {"codec.vq.first.out_proj", "decoder.quantizer.rvq_first.output_proj.weight"}, {"codec.vq.rest.out_proj", "decoder.quantizer.rvq_rest.output_proj.weight"},
    {"codec.pre_conv.weight", "decoder.pre_conv.conv.weight"}, {"codec.pre_conv.bias", "decoder.pre_conv.conv.bias"},
    {"codec.tf.in_proj.weight", "decoder.pre_transformer.input_proj.weight"}, {"codec.tf.in_proj.bias", "decoder.pre_transformer.input_proj.bias"},
    {"codec.tf.out_proj.weight", "decoder.pre_transformer.output_proj.weight"}, {"codec.tf.out_proj.bias", "decoder.pre_transformer.output_proj.bias"},
    {"codec.tf.norm", "decoder.pre_transformer.norm.weight"},
    {"codec.up.#.tconv.weight", "decoder.upsample.#1.0.conv.weight"}, {"codec.up.#.tconv.bias", "decoder.upsample.#1.0.conv.bias"},
    {"codec.up.#.dwconv.weight", "decoder.upsample.#1.1.dwconv.conv.weight"}, {"codec.up.#.dwconv.bias", "decoder.upsample.#1.1.dwconv.conv.bias"},
    {"codec.up.#.norm.weight", "decoder.upsample.#1.1.norm.weight"}, {"codec.up.#.norm.bias", "decoder.upsample.#1.1.norm.bias"},
    {"codec.up.#.pw#.weight", "decoder.upsample.#1.1.pwconv#2.weight"}, {"codec.up.#.pw#.bias", "decoder.upsample.#1.1.pwconv#2.bias"}, {"codec.up.#.gamma", "decoder.upsample.#1.1.gamma"},
    {"codec.dec.in_conv.weight", "decoder.decoder.0.conv.weight"}, {"codec.dec.in_conv.bias", "decoder.decoder.0.conv.bias"},
    {"codec.dec.out_snake.alpha", "decoder.decoder.5.alpha"}, {"codec.dec.out_snake.inv_beta", "decoder.decoder.5.inv_beta"},
    {"codec.dec.out_conv.weight", "decoder.decoder.6.conv.weight"}, {"codec.dec.out_conv.bias", "decoder.decoder.6.conv.bias"},
    {"codec.dec.blk.#.snake.alpha", "decoder.decoder.#1+1.block.0.alpha"}, {"codec.dec.blk.#.snake.inv_beta", "decoder.decoder.#1+1.block.0.inv_beta"},
    {"codec.dec.blk.#.tconv.weight", "decoder.decoder.#1+1.block.1.conv.weight"}, {"codec.dec.blk.#.tconv.bias", "decoder.decoder.#1+1.block.1.conv.bias"},
    {"codec.dec.blk.#.res.#.snake#.alpha", "decoder.decoder.#1+1.block.#2+2.act#3.alpha"}, {"codec.dec.blk.#.res.#.snake#.inv_beta", "decoder.decoder.#1+1.block.#2+2.act#3.inv_beta"},
    {"codec.dec.blk.#.res.#.conv#.weight", "decoder.decoder.#1+1.block.#2+2.conv#3.conv.weight"}, {"codec.dec.blk.#.res.#.conv#.bias", "decoder.decoder.#1+1.block.#2+2.conv#3.conv.bias"},
};

// llama.cpp's pair of Qwen3-TTS: the talker as a language model of kind qwen3tts, and an mmproj with the rest, whose architecture `clip` is told from VoxCPM2's by its projector (hf_names says
// "clip/qwen3tts"). What it stacks (fifteen tables, heads and codebooks) or joins (text and codes in one table) models/qwen_files.cpp cuts apart; Snake is worked out as speech.cpp's is
const Rule kQwenLm[] = {{"output_norm.weight", "talker.model.norm.weight"}, {"output.weight", "talker.codec_head.weight"}};
const Rule kQwenRest[] = {
    {"a.gen.code.output_norm.weight", "talker.code_predictor.model.norm.weight"}, {"a.gen.code.proj_in.weight", "talker.code_predictor.small_to_mtp_projection.weight"},
    {"a.gen.code.proj_in.bias", "talker.code_predictor.small_to_mtp_projection.bias"},
    {"a.conv1d.0.weight", "speaker_encoder.blocks.0.conv.weight"}, {"a.conv1d.0.bias", "speaker_encoder.blocks.0.conv.bias"},
    {"a.blk.#.conv_pw#.weight", "speaker_encoder.blocks.#1.tdnn#2.conv.weight"}, {"a.blk.#.conv_pw#.bias", "speaker_encoder.blocks.#1.tdnn#2.conv.bias"},
    {"a.blk.#.res2.#.weight", "speaker_encoder.blocks.#1.res2net_block.blocks.#2.conv.weight"}, {"a.blk.#.res2.#.bias", "speaker_encoder.blocks.#1.res2net_block.blocks.#2.conv.bias"},
    {"a.blk.#.se_conv#.weight", "speaker_encoder.blocks.#1.se_block.conv#2.weight"}, {"a.blk.#.se_conv#.bias", "speaker_encoder.blocks.#1.se_block.conv#2.bias"},
    {"a.conv_out.weight", "speaker_encoder.mfa.conv.weight"}, {"a.conv_out.bias", "speaker_encoder.mfa.conv.bias"}, {"a.asp_tdnn.weight", "speaker_encoder.asp.tdnn.conv.weight"},
    {"a.asp_tdnn.bias", "speaker_encoder.asp.tdnn.conv.bias"}, {"a.asp_attn.weight", "speaker_encoder.asp.conv.weight"}, {"a.asp_attn.bias", "speaker_encoder.asp.conv.bias"},
    {"mm.a.fc.weight", "speaker_encoder.fc.weight"}, {"mm.a.fc.bias", "speaker_encoder.fc.bias"},
    {"a.gen.wav.quant.first.codebook.weight", "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding"},
    {"a.gen.wav.quant.first.out_proj.weight", "decoder.quantizer.rvq_first.output_proj.weight"}, {"a.gen.wav.quant.rest.out_proj.weight", "decoder.quantizer.rvq_rest.output_proj.weight"},
    {"a.gen.wav.pre_conv.weight", "decoder.pre_conv.conv.weight"}, {"a.gen.wav.pre_conv.bias", "decoder.pre_conv.conv.bias"},
    {"a.gen.wav.tfm.in_proj.weight", "decoder.pre_transformer.input_proj.weight"}, {"a.gen.wav.tfm.in_proj.bias", "decoder.pre_transformer.input_proj.bias"},
    {"a.gen.wav.tfm.out_proj.weight", "decoder.pre_transformer.output_proj.weight"}, {"a.gen.wav.tfm.out_proj.bias", "decoder.pre_transformer.output_proj.bias"},
    {"a.gen.wav.tfm.output_norm.weight", "decoder.pre_transformer.norm.weight"},
    {"a.gen.wav.tfm.blk.#.ls1.weight", "decoder.pre_transformer.layers.#1.self_attn_layer_scale.scale"}, {"a.gen.wav.tfm.blk.#.ls2.weight", "decoder.pre_transformer.layers.#1.mlp_layer_scale.scale"},
    {"a.gen.wav.up.blk.#.conv.weight", "decoder.upsample.#1.0.conv.weight"}, {"a.gen.wav.up.blk.#.conv.bias", "decoder.upsample.#1.0.conv.bias"},
    {"a.gen.wav.up.blk.#.dwconv.weight", "decoder.upsample.#1.1.dwconv.conv.weight"}, {"a.gen.wav.up.blk.#.dwconv.bias", "decoder.upsample.#1.1.dwconv.conv.bias"},
    {"a.gen.wav.up.blk.#.norm.weight", "decoder.upsample.#1.1.norm.weight"}, {"a.gen.wav.up.blk.#.norm.bias", "decoder.upsample.#1.1.norm.bias"},
    {"a.gen.wav.up.blk.#.pw#.weight", "decoder.upsample.#1.1.pwconv#2.weight"}, {"a.gen.wav.up.blk.#.pw#.bias", "decoder.upsample.#1.1.pwconv#2.bias"}, {"a.gen.wav.up.blk.#.gamma", "decoder.upsample.#1.1.gamma"},
    {"a.gen.wav.dac.entry.weight", "decoder.decoder.0.conv.weight"}, {"a.gen.wav.dac.entry.bias", "decoder.decoder.0.conv.bias"},
    {"a.gen.wav.dac.blk.#.snake.alpha", "decoder.decoder.#1+1.block.0.alpha"}, {"a.gen.wav.dac.blk.#.snake.beta", "decoder.decoder.#1+1.block.0.inv_beta"},
    {"a.gen.wav.dac.blk.#.conv.weight", "decoder.decoder.#1+1.block.1.conv.weight"}, {"a.gen.wav.dac.blk.#.conv.bias", "decoder.decoder.#1+1.block.1.conv.bias"},
    {"a.gen.wav.dac.blk.#.res.#.act#.alpha", "decoder.decoder.#1+1.block.#2+2.act#3.alpha"}, {"a.gen.wav.dac.blk.#.res.#.act#.beta", "decoder.decoder.#1+1.block.#2+2.act#3.inv_beta"},
    {"a.gen.wav.dac.blk.#.res.#.conv#.weight", "decoder.decoder.#1+1.block.#2+2.conv#3.conv.weight"}, {"a.gen.wav.dac.blk.#.res.#.conv#.bias", "decoder.decoder.#1+1.block.#2+2.conv#3.conv.bias"},
    {"a.gen.wav.dac.post_snake.alpha", "decoder.decoder.5.alpha"}, {"a.gen.wav.dac.post_snake.beta", "decoder.decoder.5.inv_beta"},
    {"a.gen.wav.dac.post_conv.weight", "decoder.decoder.6.conv.weight"}, {"a.gen.wav.dac.post_conv.bias", "decoder.decoder.6.conv.bias"},
};

// VoxCPM2: what stands around its four stacks of layers, of all three writers
const Rule kVox[] = {
    {"token_embd.weight", "base_lm.embed_tokens.weight"}, {"output_norm.weight", "base_lm.norm.weight"}, {"rope_factors_short.weight", "rope.short_factor"},
    {"rope_factors_long.weight", "rope.long_factor"},
    {"tslm.token_embd.weight", "base_lm.embed_tokens.weight"}, {"tslm.output_norm.weight", "base_lm.norm.weight"}, {"tslm.rope_short_factors", "rope.short_factor"},
    {"tslm.rope_long_factors", "rope.long_factor"},
    // the residual model's, the encoder's and the flow's last norms
    {"a.gen.res.output_norm.weight", "residual_lm.norm.weight"}, {"residual_lm.output_norm.weight", "residual_lm.norm.weight"}, {"ralm.output_norm.weight", "residual_lm.norm.weight"},
    {"a.gen.enc.post_ln.weight", "feat_encoder.encoder.norm.weight"}, {"locenc.norm.weight", "feat_encoder.encoder.norm.weight"}, {"locenc.output_norm.weight", "feat_encoder.encoder.norm.weight"},
    {"a.gen.code.post_ln.weight", "feat_decoder.estimator.decoder.norm.weight"}, {"locdit.norm.weight", "feat_decoder.estimator.decoder.norm.weight"},
    {"locdit.output_norm.weight", "feat_decoder.estimator.decoder.norm.weight"},
    {"a.gen.enc.special_token", "feat_encoder.special_token"}, {"locenc.cls_token.weight", "feat_encoder.special_token"}, {"locenc.cls_token", "feat_encoder.special_token"}, {"locenc.special_token", "feat_encoder.special_token"},
    {"a.gen.enc.in_proj.weight", "feat_encoder.in_proj.weight"}, {"a.gen.enc.in_proj.bias", "feat_encoder.in_proj.bias"},
    {"locenc.in_proj.weight", "feat_encoder.in_proj.weight"}, {"locenc.in_proj.bias", "feat_encoder.in_proj.bias"},
    {"a.gen.dit.in_proj.weight", "feat_decoder.estimator.in_proj.weight"}, {"a.gen.dit.in_proj.bias", "feat_decoder.estimator.in_proj.bias"},
    {"a.gen.dit.cond_proj.weight", "feat_decoder.estimator.cond_proj.weight"}, {"a.gen.dit.cond_proj.bias", "feat_decoder.estimator.cond_proj.bias"},
    {"a.gen.dit.out_proj.weight", "feat_decoder.estimator.out_proj.weight"}, {"a.gen.dit.out_proj.bias", "feat_decoder.estimator.out_proj.bias"},
    {"locdit.in_proj.weight", "feat_decoder.estimator.in_proj.weight"}, {"locdit.in_proj.bias", "feat_decoder.estimator.in_proj.bias"},
    {"locdit.cond_proj.weight", "feat_decoder.estimator.cond_proj.weight"}, {"locdit.cond_proj.bias", "feat_decoder.estimator.cond_proj.bias"},
    {"locdit.out_proj.weight", "feat_decoder.estimator.out_proj.weight"}, {"locdit.out_proj.bias", "feat_decoder.estimator.out_proj.bias"},
    {"locdit.time_mlp.linear_#.weight", "feat_decoder.estimator.time_mlp.linear_#1.weight"}, {"locdit.time_mlp.linear_#.bias", "feat_decoder.estimator.time_mlp.linear_#1.bias"},
    {"locdit.delta_time_mlp.linear_#.weight", "feat_decoder.estimator.delta_time_mlp.linear_#1.weight"},
    {"locdit.delta_time_mlp.linear_#.bias", "feat_decoder.estimator.delta_time_mlp.linear_#1.bias"},
    {"a.gen.enc_to_lm.weight", "enc_to_lm_proj.weight"}, {"a.gen.enc_to_lm.bias", "enc_to_lm_proj.bias"}, {"proj.enc_to_lm.weight", "enc_to_lm_proj.weight"}, {"proj.enc_to_lm.bias", "enc_to_lm_proj.bias"},
    {"projections.enc_to_lm_proj.weight", "enc_to_lm_proj.weight"}, {"projections.enc_to_lm_proj.bias", "enc_to_lm_proj.bias"},
    {"a.gen.lm_to_dit.weight", "lm_to_dit_proj.weight"}, {"a.gen.lm_to_dit.bias", "lm_to_dit_proj.bias"}, {"proj.lm_to_dit.weight", "lm_to_dit_proj.weight"}, {"proj.lm_to_dit.bias", "lm_to_dit_proj.bias"},
    {"projections.lm_to_dit_proj.weight", "lm_to_dit_proj.weight"}, {"projections.lm_to_dit_proj.bias", "lm_to_dit_proj.bias"},
    {"a.gen.res_to_dit.weight", "res_to_dit_proj.weight"}, {"a.gen.res_to_dit.bias", "res_to_dit_proj.bias"}, {"proj.res_to_dit.weight", "res_to_dit_proj.weight"}, {"proj.res_to_dit.bias", "res_to_dit_proj.bias"},
    {"projections.res_to_dit_proj.weight", "res_to_dit_proj.weight"}, {"projections.res_to_dit_proj.bias", "res_to_dit_proj.bias"},
    {"a.gen.fusion.weight", "fusion_concat_proj.weight"}, {"a.gen.fusion.bias", "fusion_concat_proj.bias"}, {"proj.fusion.weight", "fusion_concat_proj.weight"}, {"proj.fusion.bias", "fusion_concat_proj.bias"},
    {"projections.res_fusion_proj.weight", "fusion_concat_proj.weight"}, {"projections.res_fusion_proj.bias", "fusion_concat_proj.bias"},
    {"a.gen.fsq.in.weight", "fsq_layer.in_proj.weight"}, {"a.gen.fsq.in.bias", "fsq_layer.in_proj.bias"}, {"a.gen.fsq.out.weight", "fsq_layer.out_proj.weight"}, {"a.gen.fsq.out.bias", "fsq_layer.out_proj.bias"},
    {"fsq.in_proj.weight", "fsq_layer.in_proj.weight"}, {"fsq.in_proj.bias", "fsq_layer.in_proj.bias"}, {"fsq.out_proj.weight", "fsq_layer.out_proj.weight"}, {"fsq.out_proj.bias", "fsq_layer.out_proj.bias"},
    {"a.gen.stop_proj.weight", "stop_proj.weight"}, {"a.gen.stop_proj.bias", "stop_proj.bias"}, {"a.gen.stop_head.weight", "stop_head.weight"},
    // (VoxCPM.cpp's, bluryar: all three sizes, everything in one file of kind `llama`)
    {"proj.fusion_concat.weight", "fusion_concat_proj.weight"}, {"proj.fusion_concat.bias", "fusion_concat_proj.bias"},
    {"stop.stop_proj.weight", "stop_proj.weight"}, {"stop.stop_proj.bias", "stop_proj.bias"}, {"stop.stop_head.weight", "stop_head.weight"},
    {"stop.proj.weight", "stop_proj.weight"}, {"stop.proj.bias", "stop_proj.bias"}, {"stop.head.weight", "stop_head.weight"},
};
// ggml-org's and cstr's time networks count from 0. (ggml-org's file has no network of the step's length: what it adds is in the time's last bias)
const Rule kVoxTime[] = {
    {"a.gen.dit.time_mlp.#.weight", "feat_decoder.estimator.time_mlp.linear_#1+1.weight"}, {"a.gen.dit.time_mlp.#.bias", "feat_decoder.estimator.time_mlp.linear_#1+1.bias"},
    {"locdit.time_mlp.#.weight", "feat_decoder.estimator.time_mlp.linear_#1+1.weight"}, {"locdit.time_mlp.#.bias", "feat_decoder.estimator.time_mlp.linear_#1+1.bias"},
    {"locdit.dt_mlp.#.weight", "feat_decoder.estimator.delta_time_mlp.linear_#1+1.weight"}, {"locdit.dt_mlp.#.bias", "feat_decoder.estimator.delta_time_mlp.linear_#1+1.bias"},
};
// the audio VAE. (Weights without weight_g / weight_v are the product of the two)
const Rule kVoxVae[] = {
    // ggml-org
    {"a.vae.enc.conv_in.weight", "encoder.block.0.weight"}, {"a.vae.enc.conv_in.bias", "encoder.block.0.bias"},
    {"a.vae.enc.blk.#.res.#.snake1.alpha", "encoder.block.#1+1.block.#2.block.0.alpha"}, {"a.vae.enc.blk.#.res.#.conv1.weight", "encoder.block.#1+1.block.#2.block.1.weight"},
    {"a.vae.enc.blk.#.res.#.conv1.bias", "encoder.block.#1+1.block.#2.block.1.bias"}, {"a.vae.enc.blk.#.res.#.snake2.alpha", "encoder.block.#1+1.block.#2.block.2.alpha"},
    {"a.vae.enc.blk.#.res.#.conv2.weight", "encoder.block.#1+1.block.#2.block.3.weight"}, {"a.vae.enc.blk.#.res.#.conv2.bias", "encoder.block.#1+1.block.#2.block.3.bias"},
    {"a.vae.enc.blk.#.snake.alpha", "encoder.block.#1+1.block.3.alpha"}, {"a.vae.enc.blk.#.down.weight", "encoder.block.#1+1.block.4.weight"}, {"a.vae.enc.blk.#.down.bias", "encoder.block.#1+1.block.4.bias"},
    {"a.vae.enc.fc_mu.weight", "encoder.fc_mu.weight"}, {"a.vae.enc.fc_mu.bias", "encoder.fc_mu.bias"},
    {"a.gen.vae.conv_in_dw.weight", "decoder.model.0.weight"}, {"a.gen.vae.conv_in_dw.bias", "decoder.model.0.bias"}, {"a.gen.vae.conv_in.weight", "decoder.model.1.weight"},
    {"a.gen.vae.conv_in.bias", "decoder.model.1.bias"}, {"a.gen.vae.blk.#.sr_scale", "decoder.sr_cond_model.#1+2.scale"}, {"a.gen.vae.blk.#.sr_bias", "decoder.sr_cond_model.#1+2.bias"},
    {"a.gen.vae.blk.#.snake.alpha", "decoder.model.#1+2.block.0.alpha"}, {"a.gen.vae.blk.#.up.weight", "decoder.model.#1+2.block.1.weight"}, {"a.gen.vae.blk.#.up.bias", "decoder.model.#1+2.block.1.bias"},
    {"a.gen.vae.blk.#.res.#.snake1.alpha", "decoder.model.#1+2.block.#2+2.block.0.alpha"}, {"a.gen.vae.blk.#.res.#.conv1.weight", "decoder.model.#1+2.block.#2+2.block.1.weight"},
    {"a.gen.vae.blk.#.res.#.conv1.bias", "decoder.model.#1+2.block.#2+2.block.1.bias"}, {"a.gen.vae.blk.#.res.#.snake2.alpha", "decoder.model.#1+2.block.#2+2.block.2.alpha"},
    {"a.gen.vae.blk.#.res.#.conv2.weight", "decoder.model.#1+2.block.#2+2.block.3.weight"}, {"a.gen.vae.blk.#.res.#.conv2.bias", "decoder.model.#1+2.block.#2+2.block.3.bias"},
    {"a.gen.vae.post_snake.alpha", "decoder.model.8.alpha"}, {"a.gen.vae.conv_out.weight", "decoder.model.9.weight"}, {"a.gen.vae.conv_out.bias", "decoder.model.9.bias"},
    // cstr
    {"vae.enc.fc_mu.bias", "encoder.fc_mu.bias"}, {"vae.enc.fc_mu.weight_g", "encoder.fc_mu.weight_g"}, {"vae.enc.fc_mu.weight_v", "encoder.fc_mu.weight_v"},
    {"vae.enc.conv0.bias", "encoder.block.0.bias"}, {"vae.enc.conv0.weight_g", "encoder.block.0.weight_g"}, {"vae.enc.conv0.weight_v", "encoder.block.0.weight_v"},
    {"vae.enc.blk.#.res.#.#.alpha", "encoder.block.#1+1.block.#2.block.#3.alpha"}, {"vae.enc.blk.#.res.#.#.bias", "encoder.block.#1+1.block.#2.block.#3.bias"},
    {"vae.enc.blk.#.res.#.#.weight_g", "encoder.block.#1+1.block.#2.block.#3.weight_g"}, {"vae.enc.blk.#.res.#.#.weight_v", "encoder.block.#1+1.block.#2.block.#3.weight_v"},
    {"vae.enc.blk.#.sub.#.alpha", "encoder.block.#1+1.block.#2.alpha"}, {"vae.enc.blk.#.sub.#.bias", "encoder.block.#1+1.block.#2.bias"},
    {"vae.enc.blk.#.sub.#.weight_g", "encoder.block.#1+1.block.#2.weight_g"}, {"vae.enc.blk.#.sub.#.weight_v", "encoder.block.#1+1.block.#2.weight_v"},
    {"vae.dec.layer.#.bias", "decoder.model.#1.bias"}, {"vae.dec.layer.#.weight_g", "decoder.model.#1.weight_g"}, {"vae.dec.layer.#.weight_v", "decoder.model.#1.weight_v"},
    {"vae.dec.layer.#.alpha", "decoder.model.#1.alpha"}, {"vae.dec.layer.#.block.#.alpha", "decoder.model.#1.block.#2.alpha"}, {"vae.dec.layer.#.block.#.bias", "decoder.model.#1.block.#2.bias"},
    {"vae.dec.layer.#.block.#.weight_g", "decoder.model.#1.block.#2.weight_g"}, {"vae.dec.layer.#.block.#.weight_v", "decoder.model.#1.block.#2.weight_v"},
    {"vae.dec.layer.#.block.#.#.alpha", "decoder.model.#1.block.#2.block.#3.alpha"}, {"vae.dec.layer.#.block.#.#.bias", "decoder.model.#1.block.#2.block.#3.bias"},
    {"vae.dec.layer.#.block.#.#.weight_g", "decoder.model.#1.block.#2.block.#3.weight_g"}, {"vae.dec.layer.#.block.#.#.weight_v", "decoder.model.#1.block.#2.block.#3.weight_v"},
    {"vae.dec.sr_cond.#.scale_embed", "decoder.sr_cond_model.#1.scale_embed.weight"}, {"vae.dec.sr_cond.#.bias_embed", "decoder.sr_cond_model.#1.bias_embed.weight"},
};

std::string vox_name(const std::string& n) {
  static const struct { const char *in, *own; } stacks[] = {
      {"blk.", "base_lm.layers."}, {"tslm.blk.", "base_lm.layers."}, {"a.gen.res.blk.", "residual_lm.layers."}, {"residual_lm.blk.", "residual_lm.layers."}, {"ralm.blk.", "residual_lm.layers."},
      {"a.gen.enc.blk.", "feat_encoder.encoder.layers."}, {"locenc.blk.", "feat_encoder.encoder.layers."},
      {"a.gen.code.blk.", "feat_decoder.estimator.decoder.layers."}, {"locdit.blk.", "feat_decoder.estimator.decoder.layers."}};
  for (auto& s : stacks)
    if (std::string o = layer(n, s.in, s.own); !o.empty()) return o;
  if (std::string o = by(kVox, n); !o.empty()) return o;
  if (std::string o = by(kVoxVae, n); !o.empty()) return o;
  if (std::string o = by(kVoxTime, n); !o.empty()) return o;
  if (n == "stop_predictor.linear1.weight") return "stop_proj.weight";
  if (n == "stop_predictor.linear1.bias") return "stop_proj.bias";
  if (n == "stop_predictor.linear2.weight") return "stop_head.weight";
  if (n.rfind("audio_vae.", 0) == 0) {  // the makers' names, whole weights without ".weight"
    const std::string o = n.substr(10);
    for (const char* end : {".bias", ".alpha", ".weight", ".scale_embed", ".bias_embed", ".sr_bin_boundaries"}) {
      const std::string e = end;
      if (o.size() > e.size() && o.compare(o.size() - e.size(), e.size(), e) == 0) return e == ".scale_embed" || e == ".bias_embed" ? o + ".weight" : o;
    }
    return o + ".weight";
  }
  return "";
}

std::string text(const SafeTensors& st, std::initializer_list<const char*> keys) {
  for (const char* k : keys)
    if (const std::string v = st.meta(k); !v.empty()) return v;
  return "";
}
double number(const SafeTensors& st, std::initializer_list<const char*> keys, double def) {
  const std::string v = text(st, keys);
  return v.empty() ? def : std::stod(v);
}
int count(const SafeTensors& st, const std::string& prefix) {
  int n = 0;
  while (st.has(prefix + std::to_string(n) + ".input_layernorm.weight")) n++;
  return n;
}
int64_t dim(const SafeTensors& st, const std::string& name, int d) {
  const auto& s = st.info(name).shape;
  if ((int)s.size() <= d) FAIL("%s: %s has %zu dimensions", st.path().c_str(), name.c_str(), s.size());
  return s[(size_t)d];
}
}  // namespace

std::string speech_name(const std::string& arch, const std::string& name) {
  if (arch == "qwen3-tts" || arch == "qwen3tts") {
    for (auto& [in, own] : {std::pair{"talker.blk.", "talker.model.layers."}, {"code_pred.blk.", "talker.code_predictor.model.layers."}, {"cp.blk.", "talker.code_predictor.model.layers."}, {"codec.tf.blk.", "decoder.pre_transformer.layers."}})
      if (std::string o = layer(name, in, own); !o.empty()) return o;
    if (std::string o = by(kCodecIn, name); !o.empty()) return o;
    if (std::string o = layer(name, "blk.", "talker.model.layers."); !o.empty()) return o;
    if (std::string o = by(kQwenLm, name); !o.empty()) return o;
    return by(kTalker, name);
  }
  if (arch == "qwen3-tts-tokenizer/old")
    if (std::string o = by(kCodecOld, name); !o.empty()) return o;
  if (arch == "qwen3-tts-tokenizer" || arch == "qwen3-tts-tokenizer/old") {
    std::vector<int> k;
    for (const Rule& r : kCodecEncoderLayer) {
      k.clear();
      if (fits(r.from, name.c_str(), k)) return "encoder.encoder_transformer.layers." + std::to_string(k[0]) + "." + r.to;
    }
    if (std::string o = layer(name, "tok_enc.blk.", "encoder.encoder_transformer.layers."); !o.empty()) return o;
    if (std::string o = layer(name, "tok_dec.pre_tfm.blk.", "decoder.pre_transformer.layers."); !o.empty()) return o;
    return by(kCodec, name);
  }
  if (arch == "clip/qwen3tts") {
    if (std::string o = layer(name, "a.gen.code.blk.", "talker.code_predictor.model.layers."); !o.empty()) return o;
    if (std::string o = layer(name, "a.gen.wav.tfm.blk.", "decoder.pre_transformer.layers."); !o.empty()) return o;
    return by(kQwenRest, name);
  }
  if (arch == "minicpm" || arch == "minicpm4" || arch == "voxcpm.cpp" || arch == "clip" || arch == "voxcpm-acoustic" || arch == "voxcpm2") return vox_name(name);
  return "";
}

// VoxCPM.cpp lays a convolution's channels and taps in one row, and leaves a 1 out: the makers' three sizes again (their taps: 7, 1, 3, twice a stride)
static void vox_conv(const std::string& name, std::vector<int64_t>& s) {
  if (s.size() != 2 || name.rfind("audio_vae.", 0) != 0 || name.find("sr_cond_model") != std::string::npos) return;
  std::vector<int> k;
  auto is = [&](const char* rule) { k.clear(); return fits(rule, name.c_str(), k); };
  if (is("audio_vae.encoder.fc_mu.weight") || is("audio_vae.encoder.fc_logvar.weight")) s = {s[0], s[1] / 3, 3};
  else if (is("audio_vae.encoder.block.#.block.4.weight") || is("audio_vae.decoder.model.#.block.1.weight")) s = {s[0], s[0] / 2, 2 * s[1] / s[0]};
  else if (is("audio_vae.decoder.model.#.weight") && s[1] == 7) s = {1, s[0], 7};
  else s = {s[0], s[1], 1};
}

char speech_turned(const std::string& name, std::vector<int64_t>& s) {
  if (name.rfind("audio_vae.", 0) == 0 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) return vox_conv(name, s), 0;
  auto ends = [&](const char* e) { const size_t n = strlen(e); return name.size() > n && name.compare(name.size() - n, n, e) == 0; };
  if (name.rfind("codec.", 0) != 0 || !ends(".weight")) return 0;
  if (ends(".dwconv.weight") && s.size() == 2) { s = {s[1], 1, s[0]}; return 'd'; }
  if (s.size() == 2 && ends(".conv2.weight")) s.insert(s.begin(), 1);  // (one tap: a writer may leave it out)
  if (s.size() != 3) return 0;
  if (ends(".tconv.weight")) { s = {s[2], s[1], s[0]}; return 't'; }
  s = {s[1], s[2], s[0]};
  return 'c';
}
std::vector<float> speech_turn(const std::vector<float>& v, char how, const std::vector<int64_t>& s) {
  std::vector<float> o(v.size());
  const size_t A = (size_t)s[0], B = (size_t)s[1], K = (size_t)s[2];
  for (size_t a = 0; a < A; a++)
    for (size_t b = 0; b < B; b++)
      for (size_t k = 0; k < K; k++) o[(a * B + b) * K + k] = v[how == 't' ? (k * B + b) * A + a : (k * A + a) * B + b];
  return o;
}

// the config.json of an audio.cpp package (null: none)
static json packed_config(const SafeTensors& st) {
  const std::string s = st.meta("audiocpp.file.config.json");
  return s.empty() ? json() : json::parse(s);
}

json qwen_tts_config(const SafeTensors& st) {
  if (const json j = packed_config(st); !j.is_null()) return j;
  if (!st.is_gguf() || !st.has("talker.model.codec_embedding.weight")) return nullptr;
  const std::string T = "talker.model.layers.", C = "talker.code_predictor.model.layers.";
  auto net = [&](const std::string& L, std::initializer_list<const char*> width, std::initializer_list<const char*> theta, std::initializer_list<const char*> eps) {
    json j;
    const int D = (int)number(st, width, 128), H = (int)dim(st, L + "0.self_attn.q_proj.weight", 1);
    j["hidden_size"] = H;
    j["num_hidden_layers"] = count(st, L);
    j["num_attention_heads"] = dim(st, L + "0.self_attn.q_proj.weight", 0) / D;
    j["num_key_value_heads"] = dim(st, L + "0.self_attn.k_proj.weight", 0) / D;
    j["head_dim"] = D;
    j["intermediate_size"] = dim(st, L + "0.mlp.up_proj.weight", 0);
    j["rms_norm_eps"] = (float)number(st, eps, 1e-6);
    j["rope_theta"] = number(st, theta, 1e6);
    return j;
  };
  json k = net(T, {"qwen3-tts.talker.attention.key_length", "qwen3-tts.talker.head_dim", "qwen3tts.talker.head_dim"},
               {"qwen3-tts.talker.rope.freq_base", "qwen3-tts.talker.rope_theta", "qwen3tts.talker.rope_theta"},
               {"qwen3-tts.talker.attention.layer_norm_rms_epsilon", "qwen3-tts.talker.rms_norm_eps", "qwen3tts.talker.rms_norm_eps"});
  json d = net(C, {"qwen3-tts.code_pred.attention.key_length", "qwen3-tts.code_predictor.head_dim"}, {"qwen3-tts.code_pred.rope.freq_base", "qwen3-tts.code_predictor.rope_theta"},
               {"qwen3-tts.code_pred.attention.layer_norm_rms_epsilon", "qwen3-tts.code_predictor.rms_norm_eps"});
  d["vocab_size"] = dim(st, "talker.code_predictor.lm_head.0.weight", 0);
  k["vocab_size"] = dim(st, "talker.codec_head.weight", 0);
  int books = 1;
  while (st.has("talker.code_predictor.lm_head." + std::to_string(books - 1) + ".weight")) books++;
  k["num_code_groups"] = books;
  k["code_predictor_config"] = d;
  json j;
  auto id = [&](json& to, const char* name, std::initializer_list<const char*> keys) {
    if (const std::string v = text(st, keys); !v.empty()) to[name] = std::stoi(v);
  };
  id(k, "codec_pad_id", {"qwen3-tts.codec.pad_id", "qwen3-tts.talker.codec_pad_id", "qwen3tts.talker.codec_pad_id"});
  id(k, "codec_bos_id", {"qwen3-tts.codec.bos_id", "qwen3-tts.talker.codec_bos_id", "qwen3tts.talker.codec_bos_id"});
  id(k, "codec_eos_token_id", {"qwen3-tts.codec.eos_id", "qwen3-tts.talker.codec_eos_token_id", "qwen3tts.talker.codec_eos_token_id"});
  id(k, "codec_think_id", {"qwen3-tts.codec.think_id", "qwen3-tts.talker.codec_think_id", "qwen3tts.talker.codec_think_id"});
  id(k, "codec_nothink_id", {"qwen3-tts.codec.nothink_id", "qwen3-tts.talker.codec_nothink_id", "qwen3tts.talker.codec_nothink_id"});
  id(k, "codec_think_bos_id", {"qwen3-tts.codec.think_bos_id", "qwen3-tts.talker.codec_think_bos_id", "qwen3tts.talker.codec_think_bos_id"});
  id(k, "codec_think_eos_id", {"qwen3-tts.codec.think_eos_id", "qwen3-tts.talker.codec_think_eos_id", "qwen3tts.talker.codec_think_eos_id"});
  id(j, "im_start_token_id", {"qwen3-tts.text.im_start_id", "qwen3-tts.text.im_start_token_id", "qwen3tts.im_start_token_id"});
  id(j, "tts_pad_token_id", {"qwen3-tts.text.tts_pad_id", "qwen3-tts.text.tts_pad_token_id", "qwen3tts.tts_pad_token_id"});
  id(j, "tts_bos_token_id", {"qwen3-tts.text.tts_bos_id", "qwen3-tts.text.tts_bos_token_id", "qwen3tts.tts_bos_token_id"});
  id(j, "tts_eos_token_id", {"qwen3-tts.text.tts_eos_id", "qwen3-tts.text.tts_eos_token_id", "qwen3tts.tts_eos_token_id"});
  j["talker_config"] = k;
  return j;
}

json voxcpm_config(const SafeTensors& st) {
  if (const json j = packed_config(st); !j.is_null()) return j;
  if (!st.is_gguf() || !st.has("base_lm.embed_tokens.weight")) return nullptr;
  // (all of them: 2 heads of keys and values)
  auto net = [&](const std::string& L, bool own) {
    json j;
    const int rows = (int)dim(st, L + "0.self_attn.q_proj.weight", 0), D = (int)dim(st, L + "0.self_attn.k_proj.weight", 0) / 2;
    if (D < 32 || rows % D) FAIL("%s: %s0 has other heads than VoxCPM's", st.path().c_str(), L.c_str());
    j[own ? "hidden_dim" : "hidden_size"] = dim(st, L + "0.self_attn.q_proj.weight", 1);
    j[own ? "ffn_dim" : "intermediate_size"] = dim(st, L + "0.mlp.up_proj.weight", 0);
    j[own ? "num_heads" : "num_attention_heads"] = rows / D;
    j[own ? "num_layers" : "num_hidden_layers"] = count(st, L);
    j["kv_channels"] = D;
    return j;
  };
  json k = net("base_lm.layers.", false), j;
  k["num_key_value_heads"] = 2;
  k["rms_norm_eps"] = 1e-5;
  k["rope_theta"] = 10000.0;
  k["max_position_embeddings"] = 32768;
  json r = {{"type", "longrope"}, {"original_max_position_embeddings", 32768}};
  for (const char* f : {"short_factor", "long_factor"}) {
    std::vector<float> v;
    if (st.has(std::string("rope.") + f)) {
      v = st.to_f32(std::string("rope.") + f);
    } else {
      std::stringstream in(text(st, {f[0] == 's' ? "voxcpm.rope.short_factor" : "voxcpm.rope.long_factor", "voxcpm.rope.long_factor", f[0] == 's' ? "voxcpm_lm_config_rope_scaling_short_factor" : "voxcpm_lm_config_rope_scaling_long_factor"}));
      for (std::string x; std::getline(in, x, ',');) v.push_back(std::stof(x));
    }
    if (v.empty()) FAIL("%s: no RoPE factors in it", st.path().c_str());
    r[f] = v;
  }
  k["rope_scaling"] = r;
  j["lm_config"] = k;
  const bool two = st.has("fusion_concat_proj.weight");
  j["architecture"] = two ? "voxcpm2" : "voxcpm";
  j["patch_size"] = (int)number(st, {"voxcpm.patch_size", "voxcpm2.patch_size", "voxcpm_patch_size"}, 4);
  j["feat_dim"] = dim(st, "feat_encoder.in_proj.weight", 1);
  j["scalar_quantization_scale"] = (int)number(st, {"voxcpm.fsq.scale", "voxcpm2.fsq.scale", "voxcpm_scalar_quantization_scale"}, 9);
  j["residual_lm_num_layers"] = count(st, "residual_lm.layers.");
  j["residual_lm_no_rope"] = two;
  j["encoder_config"] = net("feat_encoder.encoder.layers.", true);
  j["dit_config"] = net("feat_decoder.estimator.decoder.layers.", true);
  return j;
}

}  // namespace korat::gguf
