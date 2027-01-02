// The ops over rows a plan may name beside those of the kernel library: what a transformer is made of whose passes are steps (a row or a few of every sequence) and prompts (many of them), with
// paged K / V. They are the trunk's: their matrices are linears of the engine's (any file format, any precision, LoRAs) that the data path brings from the file, and which kernel takes one goes by
// how it is stored, by how many rows there are, and by the launch it queues in. In a step (plan.h) they are stages of one launch.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "kernels/table.h"
#include "models/host_rows.h"
#include "models/layers.h"

namespace korat::plan {

// a table of rows that stays in its file; norm: its rows (in bf16) come behind this RMSNorm
struct Words {
  std::shared_ptr<const SafeTensors> st;
  HostTable of;
  std::vector<float> norm;
  float eps = 0.f;
  void row(int64_t r, uint16_t* to, float* room) const;  // bf16; room: a row's
};
// a matrix [N][K] whose products are the host's (host_rows)
struct HostRows { std::vector<float> w, b; int N = 0, K = 0; };
// A model's matrix as these ops read it (KoratWeight::own)
struct Matrix {
  Linear lin;
  StagePrec prec;
  bool glu = false;  // gate and up of an MLP, one behind the other
  std::shared_ptr<Words> words;  // instead of all that; or
  std::shared_ptr<HostRows> host;
};

const kernels::Table& row_ops();
// ... of them those of networks that see a whole sequence at once, pass after pass (row_ops_whole.cpp)
void whole_row_ops(kernels::Table& t);
// While one lives, the layers of such a pass share the memory between their launches; it goes with it. A run of a plan has one
struct WholePass {
  WholePass();
  ~WholePass();
  WholePass(const WholePass&) = delete;
  WholePass& operator=(const WholePass&) = delete;
 private:
  void* was_;
};
void flow_ops(kernels::Table& t);  // row_ops_flow.cpp
Linear ones(int N, int times);     // y [N] = the sum of `times` pieces of x, each as wide as y, as a matrix
void row_ops_ace(std::vector<kernels::Op>& ops);  // row_ops_ace.cpp
// families in files of their own, put into it
void song_ops(kernels::Table& t);

}  // namespace korat::plan
