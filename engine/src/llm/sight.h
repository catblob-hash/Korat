// How a language model sees, said by whoever runs it (network.h), beside its network: {"network": 1, .., "sight": {"form": "qwen" | "mistral" | "muse", ..}}: the encoder of its pictures
// (tower.h), how they are cut for it (pictures.h), the numbers of the tokens they stand for in a prompt. A field left out has the value it has by itself, one nobody knows is an error.
#pragma once
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>
#include "llm/pictures.h"
#include "llm/tower.h"

namespace korat::llm {

struct Sight {
  TowerConfig tower;
  PictureRules rules;
  struct Tokens { int image = -1, video = -1, open = -1, close = -1, line = -1, last = -1; } tokens;  // (-1: it has none)
};

// `config`: a network's text; none: it says of no pictures
std::optional<Sight> sight_of(const std::string& config);
nlohmann::json sight_says(const Sight& s);
// of a config.json (or Mistral's params.json) and the processor's files beside it, as the engine itself reads them
std::optional<Sight> sight_beside(const std::string& config, const std::string& dir);

}  // namespace korat::llm
