// PyTorch checkpoints written by torch.save (the zip format, e.g. Wan2.2_VAE.pth): the tensors of the saved state dict, read
// without running any of the file's code. The pickle is interpreted by a data-only machine that builds tuples / lists / dicts / strings / numbers and
// recognises the tensor constructors torch.save emits (torch._utils._rebuild_tensor_v2, _rebuild_parameter); any other global stays an inert placeholder. Tensors of fp64, bool and 16-bit whole numbers are left out. Storages must be
// stored uncompressed (torch.save always does) and tensors contiguous.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace korat {
struct TInfo;
namespace pth {

bool is_zip(const uint8_t* p, size_t n);
// tensors with offsets from the start of the file; nested dicts are flattened with "." (a lone wrapper such as
// {"state_dict": {...}} or {"model": {...}} is dropped)
std::vector<TInfo> parse(const uint8_t* p, size_t n, const std::string& path);

}  // namespace pth
}  // namespace korat
