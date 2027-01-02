// Speech models as GGUF files (Qwen3-TTS, OmniVoice, VoxCPM2): the makers' names for the tensors of the files people download, and the config.json their metadata and
// shapes stand for. The weights go through the loaders every file goes through: blocks are dequantised as the file is read (models/layers.h).
// Layouts, by general.architecture and names (who writes them):
//   qwen3-tts, qwen3-tts-tokenizer   qwentts.cpp (Serveurperso and its copies): the talker with the speaker encoder, the codec both ways
//   omnivoice-lm, omnivoice-tokenizer omnivoice.cpp: the makers' own names
//   qwen3-tts with cp.*, codec.*     speech.cpp (sakasegawa): one file; its codec holds the decoder only, its convolutions with the taps in front (speech_turned), Snake's two numbers worked out
//   qwen3tts                         CrispASR (cstr): the talker alone
//   qwen3tts + clip (qwen3tts_gen)   llama.cpp (ggml-org): the talker as a language model, its text rows already through the projection, and an mmproj with the rest (models/qwen_files.h)
//   minicpm + clip (voxcpm2_gen)     llama.cpp (ggml-org): VoxCPM2's language model and an mmproj with all the rest, the audio VAE too
//   minicpm4 + voxcpm-acoustic       llama.cpp-omni (DennisHuang648): the same in two
//   voxcpm2                          CrispASR (cstr): one file
#pragma once
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace korat {
class SafeTensors;
namespace gguf {

// The makers' name of a tensor in a file of architecture `arch` ("" : it has none, or is no speech model's)
std::string speech_name(const std::string& arch, const std::string& name);
// A tensor of speech.cpp's codec whose axes lie in another order than the makers': `shape` becomes theirs, and how it is to be turned comes back: 'c' [taps][out][in] -> [out][in][taps],
// 't' (transposed) -> [in][out][taps], 'd' (a channel by itself) [taps][C] -> [C][1][taps]; 0: it lies as theirs
char speech_turned(const std::string& name, std::vector<int64_t>& shape);
std::vector<float> speech_turn(const std::vector<float>& v, char how, const std::vector<int64_t>& shape);
// config.json of the talker / of VoxCPM2, as far as the engine reads it; null: no such file
nlohmann::json qwen_tts_config(const SafeTensors& st);
nlohmann::json voxcpm_config(const SafeTensors& st);

}  // namespace gguf
}  // namespace korat
