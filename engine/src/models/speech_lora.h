// LoRAs of speech models, added to a checkpoint's linears as they load (SafeTensors::change: one rounding, whatever they are stored as then). A file:
//   VoxCPM's own            lora_weights.safetensors or .ckpt, r and alpha in the lora_config.json beside it
//   PEFT                    adapter_model.safetensors with adapter_config.json (OmniVoice's own, Qwen3-TTS's): also whole tensors that came with it (`modules_to_save`:
//                           heads, embeddings), which take the place of the checkpoint's, whatever the strength
//   Drama 3's trainers      adapter.safetensors with adapter_config.json (r, alpha), the modules by their places in fish-speech's own model (Scicom's drama3-finetune)
//   a pair without a word   alpha from adapter.json, the file's own .alpha or metadata, else alpha = r (VoxCPM's own default where r is 8: 16)
#pragma once
#include <string>
#include <vector>
#include "models/lora_files.h"

namespace korat {

// `path` of a spec: the file, or the folder with it. `under`: what a module's name may lack in front of the checkpoint's. How many linears change; a file of which nothing
// fits, or not all, fails
// at: where a module's rows lie in a checkpoint that names or cuts its linears otherwise (nothing: as `under` says); rows: row n of the linear is the module's row rows[n] (null: all)
// across: linears whose matrices lie the other way round in the checkpoint (GPT-2's Conv1D: PEFT's fan_in_fan_out): their reader adds B A the way it turns them
struct LoraAt { std::string linear; std::shared_ptr<const std::vector<int>> rows; };
int add_speech_loras(SafeTensors& st, const std::vector<LoraSpec>& loras, const std::vector<std::string>& under, const std::function<std::vector<LoraAt>(const std::string& module)>& at = {},
                     const std::function<bool(const std::string& linear)>& across = {});
std::string speech_lora_key(const std::vector<LoraSpec>& loras);  // what a loaded model is told apart by

}  // namespace korat
