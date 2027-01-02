// Rows through the linears of a network whose passes are steps (a row or a few of every sequence) and prompts (many): which kernel a linear takes for so many rows. In an open
// rt::SegScope the linears of a step queue as stages of its launch. PlainNet and the ops a plugin's plans name (pipeline/row_ops.cpp) both go through here, so they launch the same.
#pragma once
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat::rows {

RowPlace place(RowPlace::Kind k = RowPlace::Keep);
// bf16 weights in 12 bits, where the decode kernel has units for them at every row count (as llm/model.cpp's packs()); false: they stay as they are
bool pack(Linear& L, bool swiglu);
// Matrices of a file, one behind the other, in the precision asked for
Linear load(const SafeTensors& st, const std::vector<std::string>& names, const StagePrec& prec, bool bias = false, bool swiglu = false);
Linear turned(const SafeTensors& st, const std::string& name, const StagePrec& prec);  // one stored [inputs][outputs]
Linear of(const uint16_t* bf16, int N, int K, const StagePrec& prec);                  // rows made here

void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode);
void swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo, kern::Layout ol);
// x += down(swiglu(gate_up(qa))): the codes of qa are those of the rows gate_up reads
void mlp(const Linear& gate_up, const Linear& down, const QAct& qa, int M, float* x, int64_t ldx, const StagePrec& prec);

}  // namespace korat::rows
