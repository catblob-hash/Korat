// A model's file as the loaders of its model open it, for who has names of tensors and no loader (pipeline/plan.cpp: the models of plugins): the makers' names whoever wrote the file, a model
// in two files as one, a network of a package by itself. What a file is, it says itself.
#pragma once
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include "core/safetensors.h"

namespace korat {
// path: as SafeTensors takes it (FILE, FILE#PREFIX, FILE.gguf!NAME). beside: the second file of a model in two ("": none), whose tensors count as the first one's
std::shared_ptr<SafeTensors> open_model_file(const std::string& path, const std::string& beside = "");
// the config.json a file keeps in it, or the one its metadata and shapes stand for (core/gguf_speech.h); null: it has none
nlohmann::json model_file_config(const SafeTensors& st);
// what its tensors take on the card at most: blocks as 16-bit numbers
size_t model_file_bytes(const SafeTensors& st);
}  // namespace korat
