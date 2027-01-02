// Fish Audio's codec (fish_codec.h) as the GGUF files of two other programs hold it, under its makers' names and in their order of axes:


// Weights are read when they are asked for. What neither has back: llama.cpp keeps each quantiser's entries multiplied out ("..table" here, [codes][1024]) and, for the search, at length 1
#include "models/fish_codec.h"

namespace korat {

namespace {
// One name or several: '#' a number, the target's '$1', '$2' .. those numbers, '$2+1' one more than that
struct Rule {
  const char *from, *to;
  enum Kind {
    Same,
    Taps,     // [taps / s][out][s in], the input fastest -> [out][in][taps]
    Turned,   // [taps][out][in] -> [in][out][taps] (a transposed convolution)
    Framed,   // [out][taps in], the input fastest -> [out][in][taps]
    Depth,    // [taps][C] -> [C][1][taps]
  } kind = Same;
};
bool fits(const char* p, const char* s, std::vector<int>& n) {
  for (n.clear(); *p;) {
    if (*p != '#') {
      if (*p++ != *s++) return false;
      continue;
    }
    if (!isdigit((unsigned char)*s)) return false;
    int v = 0;
    while (isdigit((unsigned char)*s)) v = v * 10 + (*s++ - '0');
    n.push_back(v);
    p++;
  }
  return !*s;
}
std::string filled(const char* p, const std::vector<int>& n) {
  std::string o;
  while (*p) {
    if (*p != '$') { o += *p++; continue; }
    int v = n.at((size_t)(p[1] - '1'));
    p += 2;
    if ((*p == '+' || *p == '-') && isdigit((unsigned char)p[1])) v += (*p == '+' ? 1 : -1) * (p[1] - '0'), p += 2;
    o += std::to_string(v);
  }
  return o;
}

using K = Rule::Kind;
const Rule kLlama[] = {
    // the way to sound
    {"a.gen.wav.quant.first.codebook.weight", "quantizer.semantic_quantizer.quantizers.0.table"},
    {"a.gen.wav.tfm.blk.#.attn_out.weight", "quantizer.post_module.layers.$1.attention.wo.weight"}, {"a.gen.wav.tfm.blk.#.ln1.weight", "quantizer.post_module.layers.$1.attention_norm.weight"},
    {"a.gen.wav.tfm.blk.#.ls1.weight", "quantizer.post_module.layers.$1.attention_layer_scale.gamma"}, {"a.gen.wav.tfm.blk.#.ln2.weight", "quantizer.post_module.layers.$1.ffn_norm.weight"},
    {"a.gen.wav.tfm.blk.#.ls2.weight", "quantizer.post_module.layers.$1.ffn_layer_scale.gamma"}, {"a.gen.wav.tfm.blk.#.ffn_gate.weight", "quantizer.post_module.layers.$1.feed_forward.w1.weight"},
    {"a.gen.wav.tfm.blk.#.ffn_up.weight", "quantizer.post_module.layers.$1.feed_forward.w3.weight"}, {"a.gen.wav.tfm.blk.#.ffn_down.weight", "quantizer.post_module.layers.$1.feed_forward.w2.weight"},
    {"a.gen.wav.tfm.output_norm.weight", "quantizer.post_module.norm.weight"},
    {"a.gen.wav.up.blk.#.conv.weight", "quantizer.upsample.$1.0.conv.weight"}, {"a.gen.wav.up.blk.#.conv.bias", "quantizer.upsample.$1.0.conv.bias"},
    {"a.gen.wav.up.blk.#.dwconv.weight", "quantizer.upsample.$1.1.dwconv.conv.weight"}, {"a.gen.wav.up.blk.#.dwconv.bias", "quantizer.upsample.$1.1.dwconv.conv.bias"},
    {"a.gen.wav.up.blk.#.norm.weight", "quantizer.upsample.$1.1.norm.weight"}, {"a.gen.wav.up.blk.#.norm.bias", "quantizer.upsample.$1.1.norm.bias"},
    {"a.gen.wav.up.blk.#.pw#.weight", "quantizer.upsample.$1.1.pwconv$2.weight"}, {"a.gen.wav.up.blk.#.pw#.bias", "quantizer.upsample.$1.1.pwconv$2.bias"}, {"a.gen.wav.up.blk.#.gamma", "quantizer.upsample.$1.1.gamma"},
    {"a.gen.wav.dac.entry.weight", "decoder.model.0.conv.weight"}, {"a.gen.wav.dac.entry.bias", "decoder.model.0.conv.bias"},
    {"a.gen.wav.dac.blk.#.snake.alpha", "decoder.model.$1+1.block.0.alpha"}, {"a.gen.wav.dac.blk.#.conv.weight", "decoder.model.$1+1.block.1.conv.weight"}, {"a.gen.wav.dac.blk.#.conv.bias", "decoder.model.$1+1.block.1.conv.bias"},
    {"a.gen.wav.dac.blk.#.res.#.act1.alpha", "decoder.model.$1+1.block.$2+2.block.0.alpha"}, {"a.gen.wav.dac.blk.#.res.#.act2.alpha", "decoder.model.$1+1.block.$2+2.block.2.alpha"},
    {"a.gen.wav.dac.blk.#.res.#.conv1.weight", "decoder.model.$1+1.block.$2+2.block.1.conv.weight"}, {"a.gen.wav.dac.blk.#.res.#.conv1.bias", "decoder.model.$1+1.block.$2+2.block.1.conv.bias"},
    {"a.gen.wav.dac.blk.#.res.#.conv2.weight", "decoder.model.$1+1.block.$2+2.block.3.conv.weight"}, {"a.gen.wav.dac.blk.#.res.#.conv2.bias", "decoder.model.$1+1.block.$2+2.block.3.conv.bias"},
    {"a.gen.wav.dac.post_snake.alpha", "decoder.model.5.alpha"}, {"a.gen.wav.dac.post_conv.weight", "decoder.model.6.conv.weight"}, {"a.gen.wav.dac.post_conv.bias", "decoder.model.6.conv.bias"},
    // the way to codes
    {"a.codec.enc.entry.weight", "encoder.block.0.conv.weight", K::Taps}, {"a.codec.enc.entry.bias", "encoder.block.0.conv.bias"},
    {"a.codec.enc.blk.#.res.#.act1.alpha", "encoder.block.$1+1.block.$2.block.0.alpha"}, {"a.codec.enc.blk.#.res.#.act2.alpha", "encoder.block.$1+1.block.$2.block.2.alpha"},
    {"a.codec.enc.blk.#.res.#.conv1.weight", "encoder.block.$1+1.block.$2.block.1.conv.weight", K::Taps}, {"a.codec.enc.blk.#.res.#.conv1.bias", "encoder.block.$1+1.block.$2.block.1.conv.bias"},
    {"a.codec.enc.blk.#.res.#.conv2.weight", "encoder.block.$1+1.block.$2.block.3.conv.weight", K::Taps}, {"a.codec.enc.blk.#.res.#.conv2.bias", "encoder.block.$1+1.block.$2.block.3.conv.bias"},
    {"a.codec.enc.blk.#.snake.alpha", "encoder.block.$1+1.block.3.alpha"}, {"a.codec.enc.blk.#.conv.weight", "encoder.block.$1+1.block.4.conv.weight", K::Taps}, {"a.codec.enc.blk.#.conv.bias", "encoder.block.$1+1.block.4.conv.bias"},
    {"a.post_ln.weight", "encoder.block.4.block.5.norm.weight"}, {"a.codec.enc.post_snake.alpha", "encoder.block.5.alpha"}, {"a.codec.enc.post_conv.weight", "encoder.block.6.conv.weight", K::Taps}, {"a.codec.enc.post_conv.bias", "encoder.block.6.conv.bias"},
    {"a.codec.down.blk.#.conv.weight", "quantizer.downsample.$1.0.conv.weight", K::Taps}, {"a.codec.down.blk.#.conv.bias", "quantizer.downsample.$1.0.conv.bias"},
    {"a.codec.down.blk.#.dwconv.weight", "quantizer.downsample.$1.1.dwconv.conv.weight", K::Depth}, {"a.codec.down.blk.#.dwconv.bias", "quantizer.downsample.$1.1.dwconv.conv.bias"},
    {"a.codec.down.blk.#.norm.weight", "quantizer.downsample.$1.1.norm.weight"}, {"a.codec.down.blk.#.norm.bias", "quantizer.downsample.$1.1.norm.bias"},
    {"a.codec.down.blk.#.pw#.weight", "quantizer.downsample.$1.1.pwconv$2.weight"}, {"a.codec.down.blk.#.pw#.bias", "quantizer.downsample.$1.1.pwconv$2.bias"}, {"a.codec.down.blk.#.gamma", "quantizer.downsample.$1.1.gamma"},
    {"a.codec.pre_norm.weight", "quantizer.pre_module.norm.weight"},
    {"a.codec.vq.first.in_proj.weight", "quantizer.semantic_quantizer.quantizers.0.in_proj.weight"}, {"a.codec.vq.first.in_proj.bias", "quantizer.semantic_quantizer.quantizers.0.in_proj.bias"},
    {"a.codec.vq.first.codebook.weight", "quantizer.semantic_quantizer.quantizers.0.codebook.weight"},
};
const Rule kSpeech[] = {
    {"codec.enc.in_conv.weight", "encoder.block.0.conv.weight", K::Taps}, {"codec.enc.in_conv.bias", "encoder.block.0.conv.bias"},
    {"codec.enc.blk.#.res.#.snake1.alpha", "encoder.block.$1+1.block.$2.block.0.alpha"}, {"codec.enc.blk.#.res.#.snake2.alpha", "encoder.block.$1+1.block.$2.block.2.alpha"},
    {"codec.enc.blk.#.res.#.conv1.weight", "encoder.block.$1+1.block.$2.block.1.conv.weight", K::Taps}, {"codec.enc.blk.#.res.#.conv1.bias", "encoder.block.$1+1.block.$2.block.1.conv.bias"},
    {"codec.enc.blk.#.res.#.conv2.weight", "encoder.block.$1+1.block.$2.block.3.conv.weight", K::Taps}, {"codec.enc.blk.#.res.#.conv2.bias", "encoder.block.$1+1.block.$2.block.3.conv.bias"},
    {"codec.enc.blk.#.snake.alpha", "encoder.block.$1+1.block.3.alpha"}, {"codec.enc.blk.#.down.bias", "encoder.block.$1+1.block.4.conv.bias"}, {"codec.enc.blk.#.tf.norm", "encoder.block.$1+1.block.5.norm.weight"},
    {"codec.enc.out_snake.alpha", "encoder.block.5.alpha"}, {"codec.enc.out_conv.weight", "encoder.block.6.conv.weight", K::Taps}, {"codec.enc.out_conv.bias", "encoder.block.6.conv.bias"},
    {"codec.q.down.#.conv.weight", "quantizer.downsample.$1.0.conv.weight", K::Framed}, {"codec.q.down.#.conv.bias", "quantizer.downsample.$1.0.conv.bias"},
    {"codec.q.up.#.conv.weight", "quantizer.upsample.$1.0.conv.weight", K::Turned}, {"codec.q.up.#.conv.bias", "quantizer.upsample.$1.0.conv.bias"},
    {"codec.q.down.#.convnext.dwconv.weight", "quantizer.downsample.$1.1.dwconv.conv.weight", K::Depth}, {"codec.q.down.#.convnext.dwconv.bias", "quantizer.downsample.$1.1.dwconv.conv.bias"},
    {"codec.q.down.#.convnext.norm.weight", "quantizer.downsample.$1.1.norm.weight"}, {"codec.q.down.#.convnext.norm.bias", "quantizer.downsample.$1.1.norm.bias"},
    {"codec.q.down.#.convnext.pw#.weight", "quantizer.downsample.$1.1.pwconv$2.weight"}, {"codec.q.down.#.convnext.pw#.bias", "quantizer.downsample.$1.1.pwconv$2.bias"}, {"codec.q.down.#.convnext.gamma", "quantizer.downsample.$1.1.gamma"},
    {"codec.q.up.#.convnext.dwconv.weight", "quantizer.upsample.$1.1.dwconv.conv.weight", K::Depth}, {"codec.q.up.#.convnext.dwconv.bias", "quantizer.upsample.$1.1.dwconv.conv.bias"},
    {"codec.q.up.#.convnext.norm.weight", "quantizer.upsample.$1.1.norm.weight"}, {"codec.q.up.#.convnext.norm.bias", "quantizer.upsample.$1.1.norm.bias"},
    {"codec.q.up.#.convnext.pw#.weight", "quantizer.upsample.$1.1.pwconv$2.weight"}, {"codec.q.up.#.convnext.pw#.bias", "quantizer.upsample.$1.1.pwconv$2.bias"}, {"codec.q.up.#.convnext.gamma", "quantizer.upsample.$1.1.gamma"},
    {"codec.q.pre.norm", "quantizer.pre_module.norm.weight"}, {"codec.q.post.norm", "quantizer.post_module.norm.weight"},
    {"codec.q.semantic.in_proj.weight", "quantizer.semantic_quantizer.quantizers.0.in_proj.weight"}, {"codec.q.semantic.in_proj.bias", "quantizer.semantic_quantizer.quantizers.0.in_proj.bias"},
    {"codec.q.semantic.out_proj.weight", "quantizer.semantic_quantizer.quantizers.0.out_proj.weight"}, {"codec.q.semantic.out_proj.bias", "quantizer.semantic_quantizer.quantizers.0.out_proj.bias"},
    {"codec.q.semantic.codebook", "quantizer.semantic_quantizer.quantizers.0.codebook.weight"},
    {"codec.q.residual.#.in_proj.weight", "quantizer.quantizer.quantizers.$1.in_proj.weight"}, {"codec.q.residual.#.in_proj.bias", "quantizer.quantizer.quantizers.$1.in_proj.bias"},
    {"codec.q.residual.#.out_proj.weight", "quantizer.quantizer.quantizers.$1.out_proj.weight"}, {"codec.q.residual.#.out_proj.bias", "quantizer.quantizer.quantizers.$1.out_proj.bias"},
    {"codec.q.residual.#.codebook", "quantizer.quantizer.quantizers.$1.codebook.weight"},
    {"codec.dec.in_conv.weight", "decoder.model.0.conv.weight", K::Taps}, {"codec.dec.in_conv.bias", "decoder.model.0.conv.bias"},
    {"codec.dec.blk.#.snake.alpha", "decoder.model.$1+1.block.0.alpha"}, {"codec.dec.blk.#.up.weight", "decoder.model.$1+1.block.1.conv.weight", K::Turned}, {"codec.dec.blk.#.up.bias", "decoder.model.$1+1.block.1.conv.bias"},
    {"codec.dec.blk.#.res.#.snake1.alpha", "decoder.model.$1+1.block.$2+2.block.0.alpha"}, {"codec.dec.blk.#.res.#.snake2.alpha", "decoder.model.$1+1.block.$2+2.block.2.alpha"},
    {"codec.dec.blk.#.res.#.conv1.weight", "decoder.model.$1+1.block.$2+2.block.1.conv.weight", K::Taps}, {"codec.dec.blk.#.res.#.conv1.bias", "decoder.model.$1+1.block.$2+2.block.1.conv.bias"},
    {"codec.dec.blk.#.res.#.conv2.weight", "decoder.model.$1+1.block.$2+2.block.3.conv.weight", K::Taps}, {"codec.dec.blk.#.res.#.conv2.bias", "decoder.model.$1+1.block.$2+2.block.3.conv.bias"},
    {"codec.dec.out_snake.alpha", "decoder.model.5.alpha"}, {"codec.dec.out_conv.weight", "decoder.model.6.conv.weight", K::Taps}, {"codec.dec.out_conv.bias", "decoder.model.6.conv.bias"},
};
// a transformer's layer behind its number, both programs' words
const Rule kLayer[] = {
    {"attn_out.weight", "attention.wo.weight"}, {"ln1.weight", "attention_norm.weight"}, {"ls1.weight", "attention_layer_scale.gamma"}, {"ln2.weight", "ffn_norm.weight"}, {"ls2.weight", "ffn_layer_scale.gamma"},
    {"ffn_gate.weight", "feed_forward.w1.weight"}, {"ffn_up.weight", "feed_forward.w3.weight"}, {"ffn_down.weight", "feed_forward.w2.weight"},
    {"attn_o", "attention.wo.weight"}, {"attn_norm", "attention_norm.weight"}, {"attn_scale", "attention_layer_scale.gamma"}, {"ffn_norm", "ffn_norm.weight"}, {"ffn_scale", "ffn_layer_scale.gamma"},
    {"ffn_gate", "feed_forward.w1.weight"}, {"ffn_up", "feed_forward.w3.weight"}, {"ffn_down", "feed_forward.w2.weight"},
};

void turned(SafeTensors& st, const std::string& from, const std::string& to, K kind) {
  const std::vector<int64_t> s = st.info(from).shape;
  if (s.size() != (kind == K::Framed || kind == K::Depth ? 2u : 3u)) FAIL("%s: %zu dimensions", from.c_str(), s.size());
  int64_t out = s[1], in = s.back(), taps = s[0], step = 1;
  if (kind == K::Depth) {
    in = 1;
  } else if (kind == K::Framed) {  // (a halving, as wide as it steps)
    out = in = s[0];
    taps = s[1] / in;
  } else if (kind == K::Taps && to.find(".block.4.conv") != std::string::npos) {  // (an encoder block's: twice the channels)
    in = out / 2;
  } else if (kind == K::Taps && to.find("downsample.") != std::string::npos) {
    in = out;
  }
  if (kind == K::Taps) step = s[2] / in, taps *= step;
  if (kind == K::Taps && in * step != s[2]) FAIL("%s: a convolution of another shape", from.c_str());
  const SafeTensors* const f = &st;
  st.make(to, kind == K::Turned ? std::vector<int64_t>{in, out, taps} : std::vector<int64_t>{out, in, taps}, [=] {
    const std::vector<float> v = f->to_f32(from);
    std::vector<float> w(v.size());
    for (int64_t o = 0; o < out; o++)
      for (int64_t i = 0; i < in; i++)
        for (int64_t t = 0; t < taps; t++) {
          const int64_t at = kind == K::Turned ? (i * out + o) * taps + t : (o * in + i) * taps + t;
          w[at] = v[kind == K::Depth ? t * out + o : kind == K::Framed ? (o * taps + t) * in + i : ((t / step) * out + o) * in * step + (t % step) * in + i];
        }
    return w;
  });
}
// q, k and v of a transformer's layer in one; pairs: llama.cpp's rows of a head (64) are the even ones, then the odd ones
void joined(SafeTensors& st, const std::string& q, const std::string& k, const std::string& v, const std::string& to, bool pairs) {
  const std::vector<int64_t> s = st.info(q).shape;
  const SafeTensors* const f = &st;
  st.make(to, {3 * s.at(0), s.at(1)}, [=] {
    std::vector<float> w;
    for (const std::string& n : {q, k, v}) {
      const std::vector<float> x = f->to_f32(n);
      const size_t at = w.size(), K = (size_t)s[1];
      w.resize(at + x.size());
      for (int64_t r = 0; r < s[0]; r++) {
        const int64_t j = r % 64, to = pairs && n != v ? r - j + (j < 32 ? 2 * j : 2 * (j - 32) + 1) : r;
        std::copy_n(&x[(size_t)r * K], K, &w[at + (size_t)to * K]);
      }
    }
    return w;
  });
}
}  // namespace

bool FishCodec::other_names(SafeTensors& st) {
  const bool llama = st.has("a.gen.wav.quant.first.codebook.weight"), speech = st.has("codec.q.semantic.codebook");
  if (!llama && !speech) return false;
  std::vector<std::string> names;
  for (auto& kv : st.all()) names.push_back(kv.first);
  // the transformers: where their layers stand in the file, and at the makers' (llama.cpp numbers the encoder's two in one row)
  struct Seq { const char *from, *to; int first, end; };
  const std::vector<Seq> seqs = llama ? std::vector<Seq>{{"a.gen.wav.tfm.blk.", "quantizer.post_module.layers.", 0, 1 << 30}, {"a.blk.", "encoder.block.4.block.5.layers.", 0, 4}, {"a.blk.", "quantizer.pre_module.layers.", 4, 1 << 30}}
                                      : std::vector<Seq>{{"codec.enc.blk.3.tf.blk.", "encoder.block.4.block.5.layers.", 0, 1 << 30}, {"codec.q.pre.blk.", "quantizer.pre_module.layers.", 0, 1 << 30}, {"codec.q.post.blk.", "quantizer.post_module.layers.", 0, 1 << 30}};
  std::vector<int> n;
  int left = 0;
  for (const std::string& name : names) {
    if (name.compare(0, 2, "a.") != 0 && name.compare(0, 6, "codec.") != 0) continue;
    bool found = false;
    for (const Seq& q : seqs) {
      const std::string head = q.from;
      if (found || name.compare(0, head.size(), head) != 0 || !isdigit((unsigned char)name[head.size()])) continue;
      const int l = std::stoi(name.substr(head.size()));
      const std::string rest = name.substr(name.find('.', head.size()) + 1), to = q.to + std::to_string(l - q.first) + ".";
      if (l < q.first || l >= q.end) continue;
      const std::string tail = llama ? ".weight" : "", base = head + std::to_string(l) + ".";
      if (rest == "attn_q" + tail) joined(st, base + "attn_q" + tail, base + "attn_k" + tail, base + "attn_v" + tail, to + "attention.wqkv.weight", llama), found = true;
      else if (rest == "attn_k" + tail || rest == "attn_v" + tail) found = true;
      for (const Rule& r : kLayer)
        if (!found && rest == r.from) st.piece(to + r.to, name, 0, st.info(name).shape), found = true;
    }
    auto by = [&](const Rule* r, size_t k) {
      for (size_t i = 0; i < k && !found; i++)
        if (fits(r[i].from, name.c_str(), n)) {
          const std::string to = filled(r[i].to, n);
          if (r[i].kind == K::Same) st.piece(to, name, 0, st.info(name).shape);
          else turned(st, name, to, r[i].kind);
          found = true;
        }
    };
    if (llama) by(kLlama, std::size(kLlama));
    else by(kSpeech, std::size(kSpeech));
    if (found) continue;
    // the quantisers' levels in one tensor; a convolution that steps, in two halves; what follows from another (beta = 1 / alpha); what is the model's own
    const std::vector<int64_t> s = st.info(name).shape;
    const std::string lv = "quantizer.quantizer.quantizers.";
    if (name == "a.gen.wav.quant.rest.codebook.weight") {
      for (int64_t i = 0; i < s.at(0); i++) st.piece(lv + std::to_string(i) + ".table", name, i * s.at(1), {s[1], s.at(2)});
    } else if (name == "a.codec.vq.rest.in_proj.weight" || name == "a.codec.vq.rest.codebook.weight") {
      for (int64_t i = 0; i < s.at(0); i++) st.piece(lv + std::to_string(i) + (name.find("in_proj") != std::string::npos ? ".in_proj.weight" : ".codebook.weight"), name, i * s.at(1), {s[1], s.at(2)});
    } else if (name == "a.codec.vq.rest.in_proj.bias") {
      for (int64_t i = 0; i < s.at(0); i++) st.piece(lv + std::to_string(i) + ".in_proj.bias", name, i, {s.at(1)});
    } else if (fits("codec.enc.blk.#.down.first", name.c_str(), n)) {  // [out][step in] twice: its first taps, its last ones
      const int64_t out = s.at(0), in = out / 2, step = s.at(1) / in;
      const std::string second = name.substr(0, name.size() - 5) + "second";
      const SafeTensors* const f = &st;
      st.make(strf("encoder.block.%d.block.4.conv.weight", n[0] + 1), {out, in, 2 * step}, [=] {
        std::vector<float> w((size_t)(out * in * 2 * step));
        for (int h = 0; h < 2; h++) {
          const std::vector<float> v = f->to_f32(h ? second : name);
          for (int64_t o = 0; o < out; o++)
            for (int64_t t = 0; t < step; t++)
              for (int64_t i = 0; i < in; i++) w[(o * in + i) * 2 * step + h * step + t] = v[(o * step + t) * in + i];
        }
        return w;
      });
    } else if (!fits("codec.enc.blk.#.down.second", name.c_str(), n) && name.compare(0, 11, "a.gen.code.") != 0 && name.find(".beta") == std::string::npos && name.find(".inv_alpha") == std::string::npos) {
      if (!left++) LOGW("%s: %s: no part of Fish Audio's codec that is known (more like it not said)", st.path().c_str(), name.c_str());
    }
  }
  return is_codec(st);
}

}  // namespace korat
