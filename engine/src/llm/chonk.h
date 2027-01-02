// What a NemoChonk model keeps beside its layers (llm/chonk.cpp). Included by it alone, and by model.cpp for the destructor
#pragma once
#include <memory>
#include <utility>
#include <vector>
#include "llm/model.h"

namespace korat::llm {

struct ChonkPort { float f[4] = {}, put[4] = {}, keep[4] = {}; };  // of a sublayer: the streams' factors it reads with, writes with, and what a stream keeps

struct Model::ChonkL {
  ChonkPort mix, ffn;
  float fs[4] = {};             // the routed experts' read, and whether they have one (else: the shared expert's rows)
  bool cut = false;
  DBuf ln3, ln;                 // norms: the routed experts' input, their output
  Linear in, g;                 // the delta product: [q | k | v | z] by heads, [a | b] by heads
  DBuf conv, head;
  Linear qi, ki;                // the indexer: queries; key and weights
  DBuf qw, qb, kw, kb;
  Linear li, lo;                // the experts' projections
};

struct Model::Chonk {
  int places = 1;               // states of the delta products a sequence has room for
  std::vector<int64_t> page_at; // of an attention layer: where its part of the pool begins, times the pages
  std::vector<uint8_t> page_kv8;
  int64_t page_b = 0;           // bytes of a page of all of them
  float out_f[4] = {};
  DBuf out_n;
  // the next-token layer: its input projection, the norms of a token's embedding, of the row before it, and of what comes out
  std::unique_ptr<Layer> mtp;
  Linear join;
  DBuf ne, nh, nx;
  DBuf last;                    // [slots][H] bf16: the row of a sequence's last token, which waits for the one behind it
  DBuf rows;                    // the last pass's rows behind the final norm
  struct Next { int slot, n, to[4], r0, start; std::vector<int> tok; int keep = 0; };  // runs of the last pass; keep: how many of the tokens stand (accept)
  std::vector<Next> next;
};

}  // namespace korat::llm
