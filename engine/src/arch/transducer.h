

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int kTransSeqs = 64;
constexpr int kTransRows = 128;
constexpr int kTransLayers = 2;

struct TransState {
  int t = 0;
  int token = 0;
  int fresh = 1;
  int symbols = 0;
  int count = 0;
  int done = 0;
  int flip = 0;
  int none = 0;
};
static_assert(sizeof(TransState) == 32);
struct TransToken { int id, row, span; };

struct Transducer {

  const bf16_t* emb = nullptr;
  const bf16_t* lstm[kTransLayers] = {};
  const float* lb[kTransLayers] = {};
  const bf16_t* proj = nullptr; const float* pb = nullptr;
  const bf16_t* head = nullptr; const float* hb = nullptr;

  const bf16_t* dhead = nullptr; const float* db = nullptr;
  int H = 0, J = 0, V = 0, layers = 0, blank = 0, max_symbols = 10;
  int span[16] = {};

  const float* f = nullptr; const int* first = nullptr; const int* len = nullptr;
  int n = 0, window = 1;

  TransState* st = nullptr;
  bf16_t* h = nullptr; float* c = nullptr;
  float* g = nullptr;
  TransToken* out = nullptr; int cap = 0;
  int* left = nullptr;
  void* scratch = nullptr;
  int groups = 0;
};
size_t trans_scratch(const Transducer& a, int steps);
void transducer(const Transducer& a, int steps, hipStream_t st);
namespace hip {
void transducer(const Transducer& a, int steps, hipStream_t st);
}

}
