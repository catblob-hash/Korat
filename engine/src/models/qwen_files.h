// Qwen3-TTS as llama.cpp's pair of GGUF files (ggml-org): the tensors that lie stacked or joined there, by the makers' names (core/gguf_speech.h has the others).
//   the talker's file   text and codes in one table, the text's rows already through the makers' projection (models/qwen_tts.cpp then has none to run)
//   the mmproj          the code predictor, the speaker encoder, the codec: fifteen tables, heads and codebooks each in one tensor. Files of 2026-08 have the codec's decoder alone: a voice of a
//                       recording is then its vector, not its codes (or a codec with an encoder stands beside the pair)
#pragma once
#include <string>
#include "core/safetensors.h"

namespace korat {
// beside: the mmproj, for a talker's file. Other files stay as they are
void qwen_names(SafeTensors& st, const std::string& beside = "");
}  // namespace korat
