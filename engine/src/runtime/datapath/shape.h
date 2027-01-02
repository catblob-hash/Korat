// Construction of weight matrices in the layouts the kernels read (arch/layout.h). Kernels take a weight as it lies and
// never convert one; everything that puts it there is the data path's, and all of it goes through here:
//   - file rows: the reader threads shape them between the read and their destination (RowDst::layout, uploader.cpp),
//     for VRAM and for the RAM images of streamed layers alike, so a streamed layer crosses PCIe ready to use;
//   - rows a GPU conversion, quantiser or decoder wrote: shape_device.
// When this happens is the data path's business: a file built ahead of time in the layout would be read as plain bytes
// and need neither, without a change on the kernels' side.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "arch/blockq.h"
#include "arch/layout.h"

namespace korat::datapath {

using kern::Layout;

// The reader threads can build `rows` rows of `row_bytes` in layout l, source row r going to row map[r] (null: in
// order). Fragments: each group of 16 rows has to be filled from one read chunk, so either whole groups of 16 source
// rows land on whole groups of 16 rows (SwiGLU interleaves groups of 16, head permutations move whole heads), or the
// rows of each block of kern::kFragRows source rows land on whole groups (rows moved inside a head: the H3 VAE's RoPE
// order), with blocks of rows a read chunk holds whole. block (optional): the rows a part of a stacked linear then has
// to start on, 16 or kern::kFragRows.
bool can_shape(Layout l, int64_t rows, size_t row_bytes, const std::vector<int>* map, int* block = nullptr);
// the readers' request size (uploader.cpp): a chunk of rows built as fragments holds whole blocks of kern::kFragRows rows
// up to rows of kReadChunk / kFragRows bytes
constexpr size_t kReadChunk = (size_t)8 << 20;

// A chunk of file rows on its way into fragments: groups of 16 consecutive source rows, each a destination group
// (destination row / 16). Built in a staging buffer, a chunk goes to the device as a few rectangles.
struct FragRect {
  size_t soff, doff, width, height, spitch, dpitch;  // staging and destination offsets, bytes
};
// 16 source rows (rb bytes each, one after another at s) -> their 512-byte fragments, `step` bytes apart from K step
// (32 bytes of a row) to K step. Streaming stores: follow a batch of calls with frag_fence().
void frag16(uint8_t* d, size_t step, const uint8_t* s, size_t rb);
void frag_fence();
// A row of a 3 x 3 convolution's weights [9 taps][Cin] (bf16; Cin a multiple of 16, the channels of all the images a tap goes through) -> kern::conv_wino's
// row of 18 Cin values of fp16: for every 16 channels the points 1 2 3 4, each its three rows of taps x 16; then for every 16 the points 0 and 5. A point is the

void wino_row(const uint16_t* w, int Cin, uint16_t* out);
// ... of a convolution over three frames, their channels side by side (Cin of all, a multiple of 96) -> kern::conv_wint's row of 24 Cin values: a pass after the other (its two products:
// 2 and 3 at the points 0 and 5; 1 and 4 there; 2 and 3 at 1 2 3 4; 1 and 4 there), in each for every 16 channels of an image [product][point][row of taps][16]
void wint_row(const uint16_t* w, int Cin, uint16_t* out);
// the same for a group's pieces in Layout::Step8 / Step4 / Step16 (shape_piece: whichever l is)
void step16(Layout l, uint8_t* d, size_t step, const uint8_t* s, size_t rb);
inline void shape_piece(Layout l, uint8_t* d, size_t step, const uint8_t* s, size_t rb) { l == Layout::Frag ? frag16(d, step, s, rb) : step16(l, d, step, s, rb); }
// where the pieces of group g of a matrix of N rows begin, and how far they lie apart
inline size_t piece_at(Layout l, int64_t g, size_t rb) { return l == Layout::Frag ? (size_t)kern::lay_row(l, g * 16, (int64_t)rb) : (size_t)g * 512; }
inline size_t piece_step(Layout l, int64_t N) { return l == Layout::Frag ? 2048 : (size_t)N / 16 * 512; }
// memcpy past the caches (streaming stores, and the fence): a read's bytes on their way from an ordinary buffer into the
// driver's pages (pinned.h). About a third less memory traffic than plain stores, which read each line first
void stream_copy(void* dst, const void* src, size_t n);
// The staging layout of a chunk whose source group i goes to destination group dst[i]: at[i] = where frag16 puts group
// i (step[i] apart), and the copies that take the staged bytes to the matrix
void plan_frags(const std::vector<int64_t>& dst, size_t rb, std::vector<size_t>& at, std::vector<size_t>& step,
                std::vector<FragRect>& rects);
// ... of a matrix of N rows in Layout::Step8 / Step4 / Step16
void plan_steps(const std::vector<int64_t>& dst, int64_t N, size_t rb, std::vector<size_t>& at, std::vector<size_t>& step, std::vector<FragRect>& rects);

// Rows of a GGUF file (rb bytes apart from s on) -> fragment t (0 .. 3: rows 16 t ..) of a tile of arch/blockq.h (kern::kBlocks), at `tile`, 64-byte aligned: n of them, zeros for the
// others up to 16. gain: NVFP4, the tensor's own scale. Streaming stores as frag16's (shape_blocks.cpp)
void blocks16(uint8_t* tile, const uint8_t* s, int64_t rb, int n, kern::bq::Fmt f, int K, int t, float gain = 1.f);


// from source row idx[r] (null: in order); the rows that fill the last tile are 0. Rows: a gather (dst pitch rb).
void shape_device(void* dst, Layout l, const void* src, int64_t N, size_t rb, const int* idx, hipStream_t st);

// Some rows of a matrix put where they belong in it: n rows of rb bytes one after another at src (any alignment), row r to row
// map[r] (host memory, null: first + r) of the matrix at dst in layout l (Rows, `pitch` bytes from row to row; Frag: pitch = rb)
constexpr int64_t kPlaceRows = 1 << 16;  // with a map: at most so many at once
void place_device(void* dst, Layout l, size_t pitch, const void* src, int64_t n, size_t rb, int64_t first, const int* map, hipStream_t st);
// The same out of page-locked memory (src and map, until it ran), which the launch reads over the link itself: alone as fast as a copy engine (54 GB/s), 8 MB in 0.34 ms beside a model's launches
void place_there(void* dst, Layout l, size_t pitch, const void* src, int64_t n, size_t rb, int64_t first, const int* map, hipStream_t st);

// bf16 weights [N][K] in layout l (Rows, Frag; row stride K) -> kern::Layout::Pack12: the weights at dst (Pack12::bytes), the tiles'
// headers at head (Pack12::head_bytes). *bad (device, cleared by the caller): tiles whose escapes do not fit
void pack12_device(void* dst, void* head, const void* src, Layout l, int64_t N, int64_t K, int* bad, hipStream_t st);
// ... and rows [n0, n0 + n) (whole tiles) of it back into layout l, for the kernels that do not take it
void unpack12_device(void* dst, Layout l, const void* src, const void* head, int64_t n0, int64_t n, int64_t K, hipStream_t st);

}  // namespace korat::datapath
