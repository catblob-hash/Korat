// korat-llm serve: JSON-lines continuous-batching loop (see serve.cpp)
#pragma once
#include "llm/model.h"

namespace korat::llm {
int serve(Model& m, int chunk, int decode_chunk);
}
