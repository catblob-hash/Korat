// ONNX files as checkpoints: the constant tensors of the graph by the names their weights have in the model they were made from: plain numbers (fp32, fp16), and those of ONNX Runtime's quantisers,
// worked out as they are read: 8 bits (MatMulInteger, ConvInteger, DynamicQuantizeLSTM, tables: X_quantized with X_scale and X_zero_point, one for all or a row's or column's) and 4 bits
// (MatMulNBits). Its kernels round the activations to 8 bits as well; here they stay as the model has them. No graph is run: the engine has its own.
// The exporter renames what it folds (a transposed matrix, a weight norm worked out): such a tensor gets its name back from the node that reads it: beside "X.bias" it is X.weight, as a MatMul's
// second factor stored [inputs][outputs]; without a bias the node's own path says it. An LSTM's three tensors are X.onnx_W, X.onnx_R, X.onnx_B ([directions][4 H][..], gates i o f c).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace korat {
struct TInfo;
namespace onnx {

bool is_onnx(const uint8_t* p, size_t n, const std::string& path);
// worked: tensors whose numbers are worked out (fp32), of the bytes at p
struct Worked { std::string name; std::vector<int64_t> shape; std::function<std::vector<float>()> values; };
std::vector<TInfo> parse(const uint8_t* p, size_t n, const std::string& path, std::vector<Worked>& worked);
// "/encoder/text_encoder/cnn.0/cnn.0.0/Conv" -> "encoder.text_encoder.cnn.0.0"
std::string of_path(const std::string& node);

}  // namespace onnx
}  // namespace korat
