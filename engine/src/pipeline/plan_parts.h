// Parts of a plan's model (plan.h `load`) that networks over whole sequences, language models and decoders over spectrograms are made of, out of files: members of "matrices" that say their "kind":
//   laid  {"file", "of": [..], "use": "dit" | "llm" | "", "rows": [byte in the blob, n]: where row r of the stack goes, "glu", "as": "bf16" | "fp16" (else the model's precision)}: matrices for the row ops.
//           "dit": of a network over whole sequences, whose passes are never a step's rows; "" with "fp16": fp16 rows with sums in fp32 (linear_half)
//   heads  {"file", "of"}: the matrix behind a language model's last norm; {"part": a head, "from", "n"}: those of its rows that hold so many tokens, by whole tiles
//   steps  {"file", "of": [..], "glu"}: matrices of a language model's in bf16, whatever the model's precision is
//   words  {"file", "of", "norm": {"file", "of", "eps"}}: a table that stays in its file (word_rows), its rows behind an RMSNorm
//   blocks  {"file", "of", "rows": [from, n], "columns": [from, n]}: a part of a matrix (zeros behind its last row) in bf16, for a language model's steps
//   chains  {"file", "of": [{"w", "from", "n": some of its columns, "across": stored [inputs][outputs], "b"}, .. ], "rows"}: linears one behind the other without anything between them, the last
//             one first, as one matrix in fp32 (product), and what comes of their biases as <name>.b
//   images  {"file", "of", "back": a transposed one, "stride": [times, bins], "bins": of its images, "apart": its taps along the bins as outputs}: convolutions for spec_conv, their biases <name>.b
//   hosted  {"file", "of", "taps": of a convolution over time [out][in][taps], whose rows then are [taps][in]}: a matrix and its bias for host_rows
//   patches  {"file", "of"}: a convolution [out][in][times][bins] whose patches are gathered: rows [times bins][in] for product, and <name>.b
//   filters  {"file", "of"}: ... 3 x 3, as conv_full reads it, and <name>.b
//   normals  {"rows", "wide"}: torch.randn(rows, wide) of seed 42 over sqrt(wide), bf16
//   sums  {"file", "of": a vector, "plus"}: a vector, plus a number
#pragma once
#include <functional>
#include <memory>
#include "pipeline/plan.h"
#include "core/safetensors.h"

namespace korat {
struct StagePrec;
}
namespace korat::plan {

struct Parts {
  const json& j;
  const uint8_t* blob;
  size_t size;
  Model& m;
  const StagePrec& prec;
  std::function<std::shared_ptr<SafeTensors>(const json&)> file;
  std::function<size_t(const std::string& name, const float* w, size_t n, Weight& to)> prepare;  // a weight of the library's, its kind and shape set -> its bytes on the card
};
void load_parts(const Parts& p);

}  // namespace korat::plan
