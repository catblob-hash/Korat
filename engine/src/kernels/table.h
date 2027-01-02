
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "kernels/kernels.h"

namespace korat::kernels {

struct GraphTime;

struct Bad { std::string why; };

struct It {
  const KoratOp& op;
  const KoratValue* v;
  bool has(int f) const { return v[f].given; }
  bool local(int f) const { return v[f].local; }
  void* at(int f) const { return v[f].given ? v[f].at : nullptr; }
  const float* in(int f) const { return (const float*)at(f); }
  float* out(int f) const { return (float*)at(f); }
  double num(int f) const { return v[f].given ? v[f].number : op.field[f].value; }
  int64_t whole(int f) const { return (int64_t)num(f); }

  int64_t whole(int f, int64_t lo, int64_t hi) const;
  const KoratWeight& weight(int f) const { return *v[f].weight; }

  const int32_t* table(int f, int64_t n) const {
    if (v[f].given && (n < 0 || v[f].room / 4 < (size_t)n)) throw Bad{std::string(op.field[f].name) + ": fewer than " + std::to_string(n) + " numbers"};
    return v[f].host;
  }
};

struct Spans {
  const It& it;
  std::vector<KoratSpan>& to;
  void reads(int f, int64_t values, int64_t from = 0) const { put(f, values, from, 0); }
  void writes(int f, int64_t values, int64_t from = 0) const { put(f, values, from, 1); }

  void reads_rows(int f, int64_t rows, int64_t step, int64_t values, int64_t from = 0, int64_t below = 0) const { put_rows(f, rows, step, values, from, below, 0); }
  void writes_rows(int f, int64_t rows, int64_t step, int64_t values, int64_t from = 0, int64_t below = 0) const { put_rows(f, rows, step, values, from, below, 1); }
 private:
  void put(int f, int64_t values, int64_t from, int write) const { put_rows(f, 1, 0, values, from, 0, write); }
  void put_rows(int f, int64_t rows, int64_t step, int64_t values, int64_t from, int64_t below, int write) const {
    if (values <= 0 || rows <= 0 || !it.has(f)) return;

    if (it.op.field[f].kind == KORAT_TABLE && (size_t)(from + (rows - 1) * step + values) * 4 > it.v[f].room) throw Bad{std::string(it.op.name) + ": " + it.op.field[f].name + " has fewer numbers than are read"};
    if (rows > 1 && step == values) values *= rows, rows = 1;
    to.push_back({f, write, (size_t)from * 4, (size_t)values * 4, (size_t)(rows > 1 ? step : 0) * 4, rows, below});
  }
};

struct Op {
  const char* name;
  int version;
  std::vector<KoratField> fields;
  const char* about;
  void (*check)(const It&, const Spans&);
  void (*launch)(const It&, void* scratch, hipStream_t);
  size_t (*scratch)(const It&) = nullptr;
};

struct __attribute__((visibility("hidden"))) Fused {
  const char* name;

  std::vector<std::vector<const char*>> pattern;
  int (*match)(const std::vector<It>&);
  void (*launch)(const std::vector<It>&, void* scratch, hipStream_t);
  size_t (*scratch)(const std::vector<It>&) = nullptr;

  int (*launches)(const std::vector<It>&) = nullptr;

  int64_t (*adjust)(const std::vector<It>&, const GraphTime&) = nullptr;
};

struct Weight {
  const char* name;
  std::vector<const char*> dims;
  int extra;
  const char* about;
  void (*prepare)(const float* w, KoratWeight& to, std::vector<std::vector<uint8_t>>& pieces);
};

struct __attribute__((visibility("hidden"))) Table {
  std::vector<Op> ops;
  std::vector<Fused> fused;
  std::vector<Weight> weights;
  std::vector<KoratOp> c_ops;
  std::vector<KoratWeightKind> c_weights;
  int width() const {
    int n = 1;
    for (const auto& f : fused) if (n < (int)f.pattern.size()) n = (int)f.pattern.size();
    return n;
  }
  std::vector<uint8_t> adjacency() const {
    const size_t n = ops.size();
    std::vector<uint8_t> a(n * n);
    auto id = [&](const char* name) {
      for (size_t i = 0; i < n; i++) if (!std::strcmp(ops[i].name, name)) return i;
      throw Bad{std::string("unknown op in fusion pattern: ") + name};
    };
    for (const auto& f : fused)
      for (size_t i = 1; i < f.pattern.size(); i++)
        for (auto x : f.pattern[i - 1]) for (auto y : f.pattern[i]) a[id(x) * n + id(y)] = 1;
    return a;
  }
  static constexpr int kSpans = 160;

  __attribute__((visibility("default"))) void done();
  It item(const KoratItem& i) const { return {c_ops[i.op], i.v}; }
  __attribute__((visibility("default"))) int check(const KoratItem& i, KoratSpan* out, char* why, size_t room) const;
};

void sound_1d(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void sound_blocks(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void sound_codes(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void sound_channels(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void zipformer(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void sound_2d(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void song(std::vector<Op>& ops, std::vector<Fused>& fused, std::vector<Weight>& weights);
void song_rows(std::vector<Op>& ops);
size_t extra_copy(const It& it);
void sound_flow(std::vector<Op>& ops);
void speak(std::vector<Op>& ops);

int op_of(const char* name);
int kind_of(const char* name);

inline KoratField buf(const char* n, int kind, bool may_miss = false) { return {n, kind, may_miss ? KORAT_MAY_MISS : 0, 0}; }
inline KoratField num(const char* n, int kind) { return {n, kind, 0, 0}; }
inline KoratField num(const char* n, int kind, double is) { return {n, kind, KORAT_MAY_MISS, is}; }

}
