#include "llm/share.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "arch/chonk.h"
#include "core/common.h"
#include "llm/dflash.h"
#include "llm/weights.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/worth.h"
#include "runtime/runtime.h"

namespace korat::llm {

using datapath::Claim;

namespace {
// What a step is compared with: how often the others are needed for each. Guesses for a chat with tools; an order of magnitude either way changes no share on the cards from 8 to 24 GB
constexpr double kPrompt = 4;            // tokens of prompts read (not found in the prefix cache) for a token written
constexpr double kPicture = 1.0 / 2000;  // passes of the encoder
constexpr double kOther = 1.0 / 4000;    // times a second conversation comes back whose keys were given up; another one half as often, ..
constexpr double kCard = 560e9;          // bytes / s this card reads weights at in a step
constexpr double kPass = 0.004;          // seconds a pass over a prompt takes beside its rows
}  // namespace

VramShare share_vram(const std::string& model, const std::string& config, const LoadOpts& o, const TowerConfig* tower, const StagePrec& vision, double gb, bool said) {
  VramShare v;
  v.chunk = o.chunk;
  sync();
  const size_t free = device_free_mem();
  Source s(model);
  const std::string cp = !config.empty() ? config : s.gguf() ? gguf_config(*s.gguf()) : s.config_path();
  if (cp.empty()) return v;
  const Config c = load_config(cp);
  if (c.chonk.on && !s.gguf()) s.rename([&](const std::string& n) { return chonk_name(c.pattern, n); });  // (as Model::chonk_setup)
  if (gb >= 0) v.keep = free - std::min(free, (size_t)(gb * (1 << 30)));
  // the weights of every step: head, layers in the parts they are streamed in, by the files' headers
  const WConv dense = o.dense.conv(WT::BF16), head = o.head.conv(WT::BF16), expert = o.experts.conv(WT::BF16);
  const int cut = c.moe() ? 1 : 3;
  std::vector<double> units((size_t)c.layers * cut, 0.0);
  double fixed = 0, experts = 0;
  for (const std::string& n : s.names()) {
    const bool layer = n.compare(0, 7, "layers.") == 0, mtp = o.mtp && n.compare(0, 4, "mtp.") == 0, top = n == "lm_head.weight" || (n == "embed_tokens.weight" && !s.has("lm_head.weight"));
    if ((!layer && !mtp && !top) || n.find("ngram_embedding") != std::string::npos || s.shape(n).size() < 2) continue;  // (the n-gram table stays on the disk)
    // (NemoChonk's next-token layer is numbered behind the others)
    const bool ahead = c.chonk.on && layer && atoi(n.c_str() + 7) >= c.layers;
    if (ahead && !o.drafts) continue;
    if (n.find(".experts.") != std::string::npos) experts += (double)matrix_bytes(s, n, expert, false);
    else if (ahead) fixed += (double)matrix_bytes(s, n, dense, true);
    else if (const double b = (double)matrix_bytes(s, n, top ? head : dense, true); !layer) fixed += b;
    else if (const int l = atoi(n.c_str() + 7); l < c.layers) units[(size_t)l * cut + (cut == 1 || n.find(".mlp.") == std::string::npos ? 0 : n.find("down_proj") != std::string::npos ? 2 : 1)] += b;
  }
  double every = 0;
  for (size_t u = 0; u < units.size(); u++) {
    units[u] = (double)align_up((size_t)units[u], kVramStep) + (u % cut == 0 ? (double)kVramStep : 0.0);  // (the mixer's are two buffers)
    every += units[u];
  }
  // one sequence of the longest kind; the recurrent states of all, the index of attention that chooses its keys
  const int64_t tokens = o.kv_tokens > 0 ? o.kv_tokens : o.max_ctx;
  double kv = 0;
  for (int l = 0; l < c.layers; l++) {
    const bool full = !c.is_windowed(l), g = c.gemma() && full;
    if (c.linear[l]) continue;
    const int64_t len = full ? tokens : std::min<int64_t>(tokens, c.window + 640);  // (window.cpp: a chunk's pages beside it)
    kv += (double)len / kern::KV_PAGE * 2 * (g ? c.gm.full_kv : c.kv_heads) * (double)kern::kv_page_bytes(full ? full_kv_fmt(c, o) : kern::KvFmt::BF16, g ? c.gm.full_dim : c.head_dim);
  }
  if (c.chonk.on) kv = (double)tokens / kern::KV_PAGE * c.n_attn() * (double)kern::mqa_page(o.kv ? kern::dt_bits(*o.kv) == 8 : c.chonk.kv8);
  if (o.kv_ram) kv = 0;
  fixed += kv + (double)o.max_seqs * c.n_linear() * (c.conv_bytes() + c.rec_bytes());
  if (c.qsa()) fixed += (double)o.max_seqs * c.n_attn() * o.max_ctx / c.idx_ratio * c.idx_dim * 4;
  // a block drafter, where one is asked for or will be taken by itself (Model::draft_worth): beside experts, which give way to it, or where all layers stay beside it
  if (o.draft && !c.plain() && !c.gemma() && !c.ssm.on && !c.chonk.on)
    if (const std::string f = o.draft_file.empty() ? draft_beside(s, c) : o.draft_file; !f.empty()) {
      const Source d(f);
      DraftCfg dc;
      std::string why;
      if (draft_config(d, c, dc, &why))
        if (const double D = draft_bytes(d, dc, o); o.draft == 2 || c.moe() || fixed + every + (double)work_room(c, o, o.chunk) + D <= (double)free) fixed += D;
    }
  const size_t room = (size_t)std::max(0.0, (double)free - fixed);

  const double bus = c.moe() ? datapath::rate::h2d() : datapath::rate::weights();  // (experts wait for their decoding: no more comes in than as they are)
  std::vector<Claim> claims;
  if (c.moe()) {
    // its layers stay; of the experts a step reads top-k a layer, and the cache has the best used ones: a share of the bytes answers more than that share of the reads (Zipf's, s = 1/2: its root)
    Claim x{"experts", 1, {}};
    const double read = experts * std::min(1.0, (double)c.topk / std::max(1, c.experts));
    for (int i = 0; i <= 64; i++) x.at.push_back({(size_t)(every + experts * i / 64), read * (1 - std::sqrt(i / 64.0)) / bus});
    claims.push_back(x);
  } else {
    std::vector<size_t> u;
    for (double b : units) u.push_back((size_t)b);
    claims.push_back(datapath::stack_claim("layers", 1, u, every / kCard, bus));
  }
  // a prompt in shorter passes: more of them, and what is streamed crosses the bus with each (as much as would with the longest)
  const double out = c.moe() ? 0 : std::max(0.0, every + (double)work_room(c, o, o.chunk) - (double)room);
  Claim p{"prompts", kPrompt, {}};
  for (int rows : {512, 1024, 2048, 4096, 8192})
    if (said || c.moe() ? rows == 512 : rows <= o.chunk) {
      const int r = said || c.moe() ? o.chunk : rows;
      p.at.push_back({work_room(c, o, r), (kPass + out / bus) / r});
    }
  claims.push_back(p);
  int at_tower = -1;
  if (tower && gb < 0) {
    const int bits = kern::dt_bits(vision.conv().to);
    const size_t block = (size_t)(4 * (double)tower->dim * tower->dim + (tower->more.swiglu ? 3.0 : 2.0) * tower->dim * tower->ffn) * bits / 8;
    at_tower = (int)claims.size();
    claims.push_back(datapath::stack_claim("encoder", kPicture, std::vector<size_t>(tower->layers, block), 0.03, bus, 0.005));
  }
  if (kv > 0 && o.kv_tokens <= 0) {  // K / V of more conversations: read again without it
    Claim k{"other conversations", kOther, {}};
    double wait = 0;
    for (int i = 0; i < 6; i++) wait += std::pow(0.5, i);
    for (int i = 0; i <= 6; i++) k.at.push_back({(size_t)(kv * i), wait * (double)tokens * every / kCard / 256}), wait -= std::pow(0.5, i);
    claims.push_back(k);
  }
  const datapath::Share sh = datapath::share(room, claims);
  if (!sh.fits) {  // (the layers alone are for UnitStack to spread: every part streamed)
    v.later = tower && gb < 0;
    if (!said) v.chunk = 512;
    return v;
  }
  for (const auto& x : p.at)
    if (x.bytes == sh.bytes[1] && !said && !c.moe()) v.chunk = 512 << (&x - p.at.data());
  if (at_tower >= 0) {
    v.later = sh.bytes[at_tower] == 0 || getenv("KORAT_VISION_LATER");  // (tests, media.cpp: a small model fits, and would keep its encoder)
    v.keep = free - std::min(free, sh.bytes[at_tower]);
  }
  std::string t;
  for (size_t i = 0; i < claims.size(); i++) t += strf("%s%s %.2f of %.2f GB", i ? ", " : "", claims[i].name.c_str(), sh.bytes[i] / 1e9, claims[i].at.back().bytes / 1e9);
  LOGI("VRAM: %.2f GB free, %.2f fixed; %s%s", free / 1e9, fixed / 1e9, t.c_str(), v.chunk != o.chunk ? strf("; prompts in passes of %d", v.chunk).c_str() : "");
  return v;
}

}  // namespace korat::llm
