// korat-llm serve: JSON-lines continuous-batching loop (see serve.cpp)
#pragma once
#include "llm/model.h"

namespace korat::llm {
// media: what puts pictures and videos into prompts (media.h), for a model that takes them
// spec: guesses at the next tokens (spec.h)
class Media;
struct SpecOpts;
int serve(Model& m, int chunk, int decode_chunk, Media* media, const SpecOpts& spec);
}
