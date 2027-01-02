// Who gets the VRAM of a language model's process: runtime/datapath/worth.h asked with what this model has. What every step reads (the layers, or as much of the experts as there is room for), what
// only a prompt needs (the working memory of a long pass), only a picture (the encoder) or only another conversation (more K / V than one sequence of the longest kind) stand side by side, each by
// how often it is used and what is waited for without it.
#pragma once
#include <string>
#include "llm/model.h"
#include "llm/tower.h"

namespace korat::llm {

struct VramShare {
  size_t keep = 0;      // of the free VRAM, not the encoder's (Tower::open)
  bool later = false;   // the encoder has nothing there: it comes with the first picture, its blocks streamed
  int chunk = 0;        // the longest pass over a prompt
};
// tower: null, no encoder. gb >= 0: the encoder's VRAM as the caller says. said: the chunk is the caller's (o.chunk), not to be changed
VramShare share_vram(const std::string& model, const std::string& config, const LoadOpts& o, const TowerConfig* tower, const StagePrec& vision, double gb, bool said);

}  // namespace korat::llm
