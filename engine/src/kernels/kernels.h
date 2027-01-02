// Korat Kernel Library | C ABI 2
// Resolve korat_kernels(KORAT_KERNELS_ABI) and check the result before use.
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define KORAT_KERNELS_ABI 2

#ifdef __cplusplus
extern "C" {
#endif

enum KoratKind {
  KORAT_IN = 0,
  KORAT_OUT = 1,
  KORAT_WEIGHT = 2,
  KORAT_TABLE = 3,
  KORAT_INT = 4,
  KORAT_FLOAT = 5
};
enum { KORAT_MAY_MISS = 1 };

typedef struct KoratField {
  const char* name;
  int32_t kind, flags;
  double value;
} KoratField;

typedef struct KoratOp {
  const char* name;
  int32_t version, fields;
  const KoratField* field;
  const char* about;
} KoratOp;

typedef struct KoratWeight {
  int32_t kind, build;
  int64_t shape[6];
  size_t bytes[4];
  const void* at[4];
  void* own;
} KoratWeight;
typedef struct KoratWeightKind {
  const char* name;
  int32_t dims, extra;
  const char* const* dim;
  const char* about;
} KoratWeightKind;

typedef struct KoratValue {
  void* at;
  const int32_t* host;
  size_t room;
  const KoratWeight* weight;
  double number;
  int32_t given, local;
} KoratValue;
typedef struct KoratItem {
  int32_t op;
  const KoratValue* v;
} KoratItem;

typedef struct KoratSpan { int32_t field, write; size_t from, bytes, stride; int64_t count, below; } KoratSpan;

typedef struct KoratLife { int32_t first, last; size_t bytes; } KoratLife;

typedef struct KoratKernels {
  int32_t abi, ops, weights, spans;
  const KoratOp* op;
  const KoratWeightKind* weight;
  const char* card;

  int (*check)(const KoratItem* it, KoratSpan* out, char* why, size_t why_room);

  int (*fused)(const KoratItem* it, int n);

  size_t (*scratch)(const KoratItem* it, int n);
  void (*launch)(const KoratItem* it, int n, void* scratch, hipStream_t st);

  int (*prepare)(const float* w, size_t values, KoratWeight* to, char* why, size_t why_room);
  void (*drop)(KoratWeight* w);

  int (*plan)(const KoratItem* it, int n, int base, const KoratLife* life, int32_t* cuts);

  const uint8_t* adjacent;
} KoratKernels;

__attribute__((visibility("default"))) const KoratKernels* korat_kernels(int32_t abi);

#ifdef __cplusplus
}
#endif
