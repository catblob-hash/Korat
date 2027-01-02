// What a language model is, said by whoever runs it (the language models' plugin, docs/kernels.md): the layers, their parts and their numbers, as JSON. The engine knows forms of layers and no makers'
// configuration files: those are read where the network is written down (plugins/official/language-models).
//   {"network": 1, "form": "qwen3_5" | "qwen4" | "qwen3" | "gemma4" | "muse" | "nemochonk", "hidden", "layers", "vocab", ..}: the fields of llm::Config, grouped as there (network.cpp `fields`)
// `form` is how a layer's parts go together, by the name of the first model that had it. A field left out has the value it has in an empty Config; one nobody knows is an error, not a field passed over.
#pragma once
#include <nlohmann/json_fwd.hpp>
#include "llm/config.h"

namespace korat::llm {

nlohmann::json network_of(const Config& c);
Config config_of(const nlohmann::json& network);
bool is_network(const nlohmann::json& j);
bool is_network(const std::string& config);  // ... a text of one (else a file's path, or a configuration's text)

}  // namespace korat::llm
