// What a plan's model may say of a matrix beside the names of its tensors (pipeline/plan.h load, "matrices": {name: {..}}):
//   "of": [prefix | [prefix, first row, rows]]       rows of a tensor alone
//   "precision": {"w", "a"}                           its own
//   "adds": [{"file": f, "a", "b", "scale", "strength", "row", "rows", "from"}]   LoRAs, pair by pair: W[row + n] += strength scale (b a)[from + n], n < rows (left out: all of them), as the weights
//                                                     load. "after": into 16-bit weights once these are there, and beside narrower ones, for ops that say so
//   "lay": "tiles" | "qkv" | "plain", "pad", "lead": a matrix whose type decides the layout     laid out for the products of whole tiles, of models whose passes are many rows (diffusion transformers,
//                                                     encoders); "steps": for few rows, as they are; "table": a table of rows as its model's head, 16 bits, zeros up to a whole 32 rows
//   "values": [byte in the data, values], "shape": [out, in], "bias": as values      a small 16-bit one out of numbers that came with the request
#pragma once
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include "core/safetensors.h"
#include "pipeline/plan.h"
#include "pipeline/row_ops.h"

namespace korat::plan {

// files by the request's names for them
using Files = std::function<std::shared_ptr<SafeTensors>(const std::string& name)>;
// its tensors' names, rows of tensors as tensors of their own, and what is added to them as they load
std::vector<std::string> parts_of(const Files& file, const json& x);
std::shared_ptr<Matrix> laid_matrix(const Files& file, const json& x, const StagePrec& prec);
std::shared_ptr<Matrix> small_matrix(const json& x, const uint8_t* blob, size_t size);
// what is added "after", when all are there
void adds_behind(const Files& file, const json& matrices, Model& m);

}  // namespace korat::plan
