// Pictures into and out of the vision models, as the official pipelines resize them (host code)
#pragma once
#include <cstdint>
#include <vector>

namespace korat {


// PIL's Image.resize of 8-bit RGB: antialiased, columns before rows, 8 bits between them, weights of 22 bits
enum class Pil { Bicubic, Bilinear };
std::vector<uint8_t> resize_pil(const uint8_t* rgb, int W, int H, int w, int h, Pil how, int channels = 3);
// cv2.resize(INTER_CUBIC) (a = -0.75, no antialiasing) of the picture / 255
std::vector<float> resize_cubic(const uint8_t* rgb, int W, int H, int w, int h);
// Python's round(): halves to the even neighbour
int round_even(double v);

}  // namespace korat
