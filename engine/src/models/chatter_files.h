// Chatterbox out of GGUF files: whatever a file calls a tensor, the models see the makers' names (T3's, S3Gen's, the voice encoder's, conds.pt's). The numbers go the way of any other file's:
// blocks are read once and stored as the precision asks. Whose files:
//   llama.cpp's pair (ggml-org, Serveurperso)   the layers as a `llama` or `gpt2` model, its table and head the text's and speech's rows one behind the other; all the rest in the mmproj file,
//                                               the voice it comes with as T3's finished rows ("t3.rows": the speaker's, 32 of the voice's tokens, the feeling's at 0.5; Turbo: speaker and tokens)
//   CrispASR's (cstr, mazrba)                   T3 with the voice encoder and the voice (t3., ve., conds.), S3Gen in short names (s3.)
//   the makers' own names (calcuis)             nothing to do
#pragma once
#include <string>
#include "core/safetensors.h"

namespace korat {
// beside: the file with the rest (llama.cpp's: a T3 alone lacks its positions and the voice's part). Another file stays as it is
void chatter_names(SafeTensors& st, const std::string& beside = "");
// the makers' name of a tensor of CrispASR's S3Gen
std::string crisp_s3gen_name(const std::string& name);
}  // namespace korat
