
// and three small matrices: on the CPU.
#pragma once
#include <string>
#include <vector>

namespace korat {
// video [L][4096], audio [L][2048]: the prompt's rows. Seconds, as the network says them (the makers keep them in 1 .. 20)
double ltx_duration(const std::string& path, const std::vector<float>& video, const std::vector<float>& audio);
}  // namespace korat
