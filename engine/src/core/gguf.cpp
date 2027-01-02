#include "core/gguf.h"
#include "core/gguf_speech.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include "core/common.h"

namespace korat::gguf {

namespace {
#define GG_TABLE_BEGIN(type, name, size) static const type name[size] = {
#define GG_TABLE_END() };
#include "core/ggml_tables.inc"
#undef GG_TABLE_BEGIN
#undef GG_TABLE_END

TypeInfo make(const char* n, int b, int s, bool q) {
  TypeInfo i;
  i.name = n; i.blck = b; i.bytes = s; i.quant = q;
  return i;
}

struct Table {
  TypeInfo t[COUNT];
  Table() {
    t[F32] = make("F32", 1, 4, false);
    t[F16] = make("F16", 1, 2, false);
    t[BF16] = make("BF16", 1, 2, false);
    t[I8] = make("I8", 1, 1, false);
    t[I16] = make("I16", 1, 2, false);
    t[I32] = make("I32", 1, 4, false);
    t[I64] = make("I64", 1, 8, false);
    t[F64] = make("F64", 1, 8, false);
    t[Q4_0] = make("Q4_0", 32, 18, true);
    t[Q4_1] = make("Q4_1", 32, 20, true);
    t[Q5_0] = make("Q5_0", 32, 22, true);
    t[Q5_1] = make("Q5_1", 32, 24, true);
    t[Q8_0] = make("Q8_0", 32, 34, true);
    t[Q8_1] = make("Q8_1", 32, 36, false);
    t[Q2_K] = make("Q2_K", 256, 84, true);
    t[Q3_K] = make("Q3_K", 256, 110, true);
    t[Q4_K] = make("Q4_K", 256, 144, true);
    t[Q5_K] = make("Q5_K", 256, 176, true);
    t[Q6_K] = make("Q6_K", 256, 210, true);
    t[Q8_K] = make("Q8_K", 256, 292, false);
    t[IQ2_XXS] = make("IQ2_XXS", 256, 66, true);
    t[IQ2_XS] = make("IQ2_XS", 256, 74, true);
    t[IQ3_XXS] = make("IQ3_XXS", 256, 98, true);
    t[IQ1_S] = make("IQ1_S", 256, 50, true);
    t[IQ4_NL] = make("IQ4_NL", 32, 18, true);
    t[IQ3_S] = make("IQ3_S", 256, 110, true);
    t[IQ2_S] = make("IQ2_S", 256, 82, true);
    t[IQ4_XS] = make("IQ4_XS", 256, 136, true);
    t[IQ1_M] = make("IQ1_M", 256, 56, true);
    t[TQ1_0] = make("TQ1_0", 256, 54, true);
    t[TQ2_0] = make("TQ2_0", 256, 66, true);
    t[MXFP4] = make("MXFP4", 32, 17, true);
    t[NVFP4] = make("NVFP4", 64, 36, true);
    t[Q1_0] = make("Q1_0", 128, 18, true);
    t[Q2_0] = make("Q2_0", 64, 18, true);
  }
};

inline float h2f(const uint8_t* p) {
  uint16_t h;
  memcpy(&h, p, 2);
  return half2f(h);
}
inline uint16_t u16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}
inline uint32_t u32(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}
// ggml_e8m0_to_fp32_half: 2^(x - 128)
inline float e8m0_half(uint8_t x) {
  uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23;
  float f;
  memcpy(&f, &bits, 4);
  return f;
}
// ggml_ue4m3_to_fp32 (halved: the FP4 code book holds doubled e2m1 values)
inline float ue4m3_half(uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.f;
  const int e = (x >> 3) & 0xF, m = x & 7;
  const float raw = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.f + (float)m / 8.f, e - 7);
  return raw * 0.5f;
}
inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63; *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}
}  // namespace

const TypeInfo& info(int t) {
  static const Table tab;
  static const TypeInfo none, pq2 = make("PQ2_0", 128, 34, false), ptq1 = make("PTQ1_0", 128, 28, false), nf4 = make("NF4", 64, 36, false);
  if (t == NF4) return nf4;
  if (t == PQ2_0 || t == PTQ1_0) return t == PQ2_0 ? pq2 : ptq1;
  return t >= 0 && t < COUNT && tab.t[t].name ? tab.t[t] : none;
}

// ---------------- reference dequantisation (ggml-quants.c, same arithmetic) ----------------
void dequant_row(int t, const uint8_t* x, float* y, int64_t k) {
  const TypeInfo& ti = info(t);
  if (!ti.name || k % ti.blck) FAIL("dequant_row: type %d, %lld elements", t, (long long)k);
  const int64_t nb = k / ti.blck;
  const int bs = ti.bytes;
  switch (t) {
    case F32: memcpy(y, x, k * 4); return;
    case F16: for (int64_t i = 0; i < k; i++) y[i] = h2f(x + 2 * i); return;
    case BF16: for (int64_t i = 0; i < k; i++) y[i] = bf2f(u16(x + 2 * i)); return;
    case I8: for (int64_t i = 0; i < k; i++) y[i] = (int8_t)x[i]; return;
    case I16: for (int64_t i = 0; i < k; i++) y[i] = (int16_t)u16(x + 2 * i); return;
    case I32: for (int64_t i = 0; i < k; i++) y[i] = (float)(int32_t)u32(x + 4 * i); return;
    default: break;
  }
  for (int64_t i = 0; i < nb; i++, x += bs, y += ti.blck) {
    switch (t) {
      case Q1_0: {
        const float d = h2f(x), nd = -d;
        for (int j = 0; j < 128; j++) y[j] = ((x[2 + j / 8] >> (j % 8)) & 1) ? d : nd;
      } break;
      case Q2_0: {
        const float d = h2f(x);
        for (int j = 0; j < 64; j++) y[j] = ((int)((x[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
      } break;
      case PQ2_0: {
        const float d = h2f(x);
        for (int j = 0; j < 128; j++) y[j] = ((int)((x[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
      } break;
      case PTQ1_0: {  // TQ1_0's bytes: 16 of five trits, 8 of five, 2 of four, the scale last
        const float d = h2f(x + 26);
        static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        float* yy = y;
        static const int part[3][3] = {{0, 16, 5}, {16, 8, 5}, {24, 2, 4}};  // first byte, bytes, trits a byte
        for (const auto& c : part)
          for (int n = 0; n < c[2]; n++)
            for (int m = 0; m < c[1]; m++) {
              const uint8_t q = x[c[0] + m] * pow3[n];
              *yy++ = (float)((((uint16_t)q * 3) >> 8) - 1) * d;
            }
      } break;
      case Q4_0: {
        const float d = h2f(x);
        for (int j = 0; j < 16; j++) {
          y[j] = ((x[2 + j] & 0x0F) - 8) * d;
          y[j + 16] = ((x[2 + j] >> 4) - 8) * d;
        }
      } break;
      case Q4_1: {
        const float d = h2f(x), m = h2f(x + 2);
        for (int j = 0; j < 16; j++) {
          y[j] = (x[4 + j] & 0x0F) * d + m;
          y[j + 16] = (x[4 + j] >> 4) * d + m;
        }
      } break;
      case Q5_0: {
        const float d = h2f(x);
        const uint32_t qh = u32(x + 2);
        for (int j = 0; j < 16; j++) {
          const uint8_t h0 = ((qh >> (j + 0)) << 4) & 0x10, h1 = ((qh >> (j + 12))) & 0x10;
          y[j] = (((x[6 + j] & 0x0F) | h0) - 16) * d;
          y[j + 16] = (((x[6 + j] >> 4) | h1) - 16) * d;
        }
      } break;
      case Q5_1: {
        const float d = h2f(x), m = h2f(x + 2);
        const uint32_t qh = u32(x + 4);
        for (int j = 0; j < 16; j++) {
          const uint8_t h0 = ((qh >> (j + 0)) << 4) & 0x10, h1 = ((qh >> (j + 12))) & 0x10;
          y[j] = ((x[8 + j] & 0x0F) | h0) * d + m;
          y[j + 16] = ((x[8 + j] >> 4) | h1) * d + m;
        }
      } break;
      case Q8_0: {
        const float d = h2f(x);
        for (int j = 0; j < 32; j++) y[j] = (int8_t)x[2 + j] * d;
      } break;
      case MXFP4: {
        const float d = e8m0_half(x[0]);
        for (int j = 0; j < 16; j++) {
          y[j] = kvalues_fp4[x[1 + j] & 0x0F] * d;
          y[j + 16] = kvalues_fp4[x[1 + j] >> 4] * d;
        }
      } break;
      case NVFP4:
        for (int s = 0; s < 4; s++) {
          const float d = ue4m3_half(x[s]);
          for (int j = 0; j < 8; j++) {
            y[s * 16 + j] = kvalues_fp4[x[4 + s * 8 + j] & 0x0F] * d;
            y[s * 16 + j + 8] = kvalues_fp4[x[4 + s * 8 + j] >> 4] * d;
          }
        }
        break;
      case Q2_K: {
        const float d = h2f(x + 80), mn = h2f(x + 82);
        const uint8_t* q = x + 16;
        float* yy = y;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; j++) {
            uint8_t sc = x[is++];
            float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
            for (int l = 0; l < 16; l++) *yy++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
            sc = x[is++];
            dl = d * (sc & 0xF); ml = mn * (sc >> 4);
            for (int l = 0; l < 16; l++) *yy++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
          }
          q += 32;
        }
      } break;
      case Q3_K: {
        const float d_all = h2f(x + 108);
        const uint8_t* q = x + 32;
        const uint8_t* hm = x;
        uint32_t aux[4];
        memcpy(aux, x + 96, 12);
        const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        uint8_t m = 1;
        int is = 0;
        float* yy = y;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; j++) {
            float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++) *yy++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++) *yy++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m <<= 1;
          }
          q += 32;
        }
      } break;
      case Q4_K: {
        const float d = h2f(x), mn = h2f(x + 2);
        const uint8_t* q = x + 16;
        float* yy = y;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
          scale_min_k4(is + 0, x + 4, &sc, &m);
          const float d1 = d * sc, m1 = mn * m;
          scale_min_k4(is + 1, x + 4, &sc, &m);
          const float d2 = d * sc, m2 = mn * m;
          for (int l = 0; l < 32; l++) *yy++ = d1 * (q[l] & 0xF) - m1;
          for (int l = 0; l < 32; l++) *yy++ = d2 * (q[l] >> 4) - m2;
          q += 32;
          is += 2;
        }
      } break;
      case Q5_K: {
        const float d = h2f(x), mn = h2f(x + 2);
        const uint8_t* ql = x + 48;
        const uint8_t* qh = x + 16;
        float* yy = y;
        int is = 0;
        uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
          scale_min_k4(is + 0, x + 4, &sc, &m);
          const float d1 = d * sc, m1 = mn * m;
          scale_min_k4(is + 1, x + 4, &sc, &m);
          const float d2 = d * sc, m2 = mn * m;
          for (int l = 0; l < 32; l++) *yy++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
          for (int l = 0; l < 32; l++) *yy++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
          ql += 32;
          is += 2;
          u1 <<= 2;
          u2 <<= 2;
        }
      } break;
      case Q6_K: {
        const float d = h2f(x + 208);
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = (const int8_t*)(x + 192);
        float* yy = y;
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; l++) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            yy[l + 0] = d * sc[is + 0] * q1;
            yy[l + 32] = d * sc[is + 2] * q2;
            yy[l + 64] = d * sc[is + 4] * q3;
            yy[l + 96] = d * sc[is + 6] * q4;
          }
          yy += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      } break;
      case TQ1_0: {
        static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
        const float d = h2f(x + 52);
        float* yy = y;
        for (int j = 0; j < 32; j += 32)
          for (int n = 0; n < 5; n++)
            for (int m = 0; m < 32; m++) {
              const uint8_t q = x[j + m] * pow3[n];
              const int16_t xi = ((uint16_t)q * 3) >> 8;
              *yy++ = (float)(xi - 1) * d;
            }
        for (int j = 32; j < 48; j += 16)
          for (int n = 0; n < 5; n++)
            for (int m = 0; m < 16; m++) {
              const uint8_t q = x[j + m] * pow3[n];
              const int16_t xi = ((uint16_t)q * 3) >> 8;
              *yy++ = (float)(xi - 1) * d;
            }
        for (int n = 0; n < 4; n++)
          for (int j = 0; j < 4; j++) {
            const uint8_t q = x[48 + j] * pow3[n];
            const int16_t xi = ((uint16_t)q * 3) >> 8;
            *yy++ = (float)(xi - 1) * d;
          }
      } break;
      case TQ2_0: {
        const float d = h2f(x + 64);
        float* yy = y;
        for (int j = 0; j < 64; j += 32)
          for (int l = 0; l < 4; l++)
            for (int m = 0; m < 32; m++) {
              const int8_t q = (x[j + m] >> (l * 2)) & 3;
              *yy++ = (float)(q - 1) * d;
            }
      } break;
      case IQ2_XXS: {
        const float d = h2f(x);
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          uint32_t aux32[2];
          memcpy(aux32, x + 2 + 8 * ib, 8);
          const uint8_t* aux8 = (const uint8_t*)aux32;
          const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
          for (int l = 0; l < 4; l++) {
            const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; j++) yy[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            yy += 8;
          }
        }
      } break;
      case IQ2_XS: {
        const float d = h2f(x);
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const uint8_t s = x[66 + ib];
          const float db[2] = {d * (0.5f + (s & 0xf)) * 0.25f, d * (0.5f + (s >> 4)) * 0.25f};
          for (int l = 0; l < 4; l++) {
            const uint16_t q = u16(x + 2 + 2 * (4 * ib + l));
            const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; j++) yy[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            yy += 8;
          }
        }
      } break;
      case IQ2_S: {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        const uint8_t* qh = x + 66;
        const uint8_t* signs = qs + 32;
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const uint8_t s = x[74 + ib];
          const float db[2] = {d * (0.5f + (s & 0xf)) * 0.25f, d * (0.5f + (s >> 4)) * 0.25f};
          for (int l = 0; l < 4; l++) {
            const float dl = db[l / 2];
            const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | (qh[ib] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; j++) yy[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            yy += 8;
          }
          qs += 4;
          signs += 4;
        }
      } break;
      case IQ3_XXS: {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        const uint8_t* sas = x + 2 + 64;
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const uint32_t aux32 = u32(sas + 4 * ib);
          const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
          for (int l = 0; l < 4; l++) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; j++) {
              yy[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
              yy[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            yy += 8;
          }
          qs += 8;
        }
      } break;
      case IQ3_S: {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        const uint8_t* qh = x + 66;
        const uint8_t* signs = x + 74;
        const uint8_t* scales = x + 106;
        float* yy = y;
        for (int ib = 0; ib < 8; ib += 2) {
          const float db1 = d * (1 + 2 * (scales[ib / 2] & 0xf));
          const float db2 = d * (1 + 2 * (scales[ib / 2] >> 4));
          for (int h = 0; h < 2; h++) {
            const float db = h ? db2 : db1;
            for (int l = 0; l < 4; l++) {
              const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[h] << (8 - 2 * l)) & 256)));
              const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[h] << (7 - 2 * l)) & 256)));
              for (int j = 0; j < 4; j++) {
                yy[j + 0] = db * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                yy[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
              }
              yy += 8;
            }
            qs += 8;
            signs += 4;
          }
          qh += 2;
        }
      } break;
      case IQ1_S: {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const uint16_t qh = u16(x + 34 + 2 * ib);
          const float dl = d * (2 * ((qh >> 12) & 7) + 1);
          const float delta = qh & 0x8000 ? -0.125f : 0.125f;
          for (int l = 0; l < 4; l++) {
            const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; j++) yy[j] = dl * (grid[j] + delta);
            yy += 8;
          }
          qs += 4;
        }
      } break;
      case IQ1_M: {
        uint16_t sc[4];
        memcpy(sc, x + 48, 8);
        const uint16_t sf = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float d = half2f(sf);
        const uint8_t* qs = x;
        const uint8_t* qh = x + 32;
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
          const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
          const uint16_t idx[4] = {(uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                                   (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700))};
          const float delta[4] = {qh[0] & 0x08 ? -0.125f : 0.125f, qh[0] & 0x80 ? -0.125f : 0.125f,
                                  qh[1] & 0x08 ? -0.125f : 0.125f, qh[1] & 0x80 ? -0.125f : 0.125f};
          for (int l = 0; l < 4; l++) {
            const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; j++) yy[j] = dl * (grid[j] + delta[l]);
            yy += 8;
          }
          qs += 4;
          qh += 2;
        }
      } break;
      case IQ4_NL: {
        const float d = h2f(x);
        for (int j = 0; j < 16; j++) {
          y[j] = d * kvalues_iq4nl[x[2 + j] & 0xf];
          y[j + 16] = d * kvalues_iq4nl[x[2 + j] >> 4];
        }
      } break;
      case IQ4_XS: {
        const float d = h2f(x);
        const uint16_t sh = u16(x + 2);
        const uint8_t* qs = x + 8;
        float* yy = y;
        for (int ib = 0; ib < 8; ib++) {
          const int ls = ((x[4 + ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
          const float dl = d * (ls - 32);
          for (int j = 0; j < 16; j++) {
            yy[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            yy[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
          }
          yy += 32;
          qs += 16;
        }
      } break;
      default: FAIL("dequant_row: unsupported type %s", name(t));
    }
  }
}

// ---------------- header ----------------
bool is_gguf(const uint8_t* p, size_t size) { return size >= 24 && memcmp(p, "GGUF", 4) == 0; }

namespace {
struct Reader {
  const uint8_t* p;
  size_t size, pos = 0;
  const std::string& path;
  void need(size_t n) {
    if (pos + n > size) FAIL("%s: truncated GGUF header", path.c_str());
  }
  template <typename T>
  T get() {
    need(sizeof(T));
    T v;
    memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    need(n);
    std::string s((const char*)p + pos, n);
    pos += n;
    return s;
  }
};
constexpr int kSize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // value type -> bytes (8 string, 9 array)

std::string scalar(Reader& r, uint32_t vt) {
  switch (vt) {
    case 0: return std::to_string(r.get<uint8_t>());
    case 1: return std::to_string(r.get<int8_t>());
    case 2: return std::to_string(r.get<uint16_t>());
    case 3: return std::to_string(r.get<int16_t>());
    case 4: return std::to_string(r.get<uint32_t>());
    case 5: return std::to_string(r.get<int32_t>());
    case 6: return strf("%.9g", r.get<float>());
    case 7: return r.get<uint8_t>() ? "true" : "false";
    case 8: return r.str();
    case 10: return std::to_string(r.get<uint64_t>());
    case 11: return std::to_string(r.get<int64_t>());
    case 12: return strf("%.17g", r.get<double>());
  }
  FAIL("%s: GGUF value type %u", r.path.c_str(), vt);
}
}  // namespace

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  for (size_t a = 0; a < s.size();) {
    const size_t b = std::min(s.find(',', a), s.size());
    v.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return v;
}

// audio.cpp's files: the shapes as published (GGUF drops dimensions of 1), and the text of config.json, one of the files put in whole
static void audiocpp(const uint8_t* p, size_t size, const std::string& path, size_t at, size_t n, std::map<std::string, std::string>& meta, const std::vector<Tensor>& tensors) {
  const std::vector<std::string> ranks = split(meta["audiocpp.tensor_ranks"]), dims = split(meta["audiocpp.tensor_shapes"]), names = split(meta["audiocpp.tensor_names"]);
  if (names.size() != tensors.size() || ranks.size() != tensors.size()) FAIL("%s: %zu names for %zu tensors", path.c_str(), names.size(), tensors.size());
  size_t d = 0;
  for (size_t i = 0; i < tensors.size(); i++) {
    std::string shape;
    const int nd = std::stoi(ranks[i]);
    for (int k = 0; k < nd; k++) shape += (k ? "," : "") + dims.at(d++);
    meta["comfy.gguf.orig_shape." + tensors[i].name] = shape;
  }
  const std::vector<std::string> files = split(meta["audiocpp.embedded_files.names"]), from = split(meta["audiocpp.embedded_files.offsets"]);
  std::string& spans = meta["audiocpp.embedded_files.spans"];  // (where each lies: from, bytes; a file that has them as strings told so already)
  for (size_t i = 0; i < files.size() && i < from.size(); i++) {
    const size_t a = std::stoull(from[i]), b = i + 1 < from.size() ? std::stoull(from[i + 1]) : n;
    if (a > b || b > n || at + n > size) FAIL("%s: the file %s in it", path.c_str(), files[i].c_str());
    spans += (i ? "," : "") + std::to_string(at + a) + "," + std::to_string(b - a);
  }
  const std::vector<std::string> l = split(spans);
  for (size_t i = 0; i < files.size() && 2 * i + 1 < l.size(); i++)
    if (files[i] == "config.json") meta["audiocpp.file.config.json"] = std::string((const char*)p + std::stoull(l[2 * i]), std::stoull(l[2 * i + 1]));
}

bool inside(const std::string& path, std::string& file, std::string& name) {
  const size_t e = path.rfind(".gguf!");
  if (e == std::string::npos) return false;
  file = path.substr(0, e + 5);
  name = path.substr(e + 6);
  return true;
}
std::pair<size_t, size_t> inside(const uint8_t* p, size_t size, const std::string& path, const std::string& name) {
  std::map<std::string, std::string> meta;
  std::vector<Tensor> tensors;
  size_t data = 0;
  parse(p, size, path, meta, tensors, data);
  const std::vector<std::string> files = split(meta["audiocpp.embedded_files.names"]), l = split(meta["audiocpp.embedded_files.spans"]);
  for (size_t i = 0; i < files.size() && 2 * i + 1 < l.size(); i++)
    if (files[i] == name) return {std::stoull(l[2 * i]), std::stoull(l[2 * i + 1])};
  FAIL("%s: no file %s in it", path.c_str(), name.c_str());
}

void parse(const uint8_t* p, size_t size, const std::string& path, std::map<std::string, std::string>& meta,
           std::vector<Tensor>& tensors, size_t& data_offset) {
  Reader r{p, size, 0, path};
  if (!is_gguf(p, size)) FAIL("%s is not a GGUF file", path.c_str());
  r.pos = 4;
  const uint32_t version = r.get<uint32_t>();
  if (version < 2 || version > 3) FAIL("%s: GGUF version %u (2, 3 supported)", path.c_str(), version);
  const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  size_t files_at = 0, files_n = 0;
  for (uint64_t i = 0; i < nkv; i++) {
    const std::string key = r.str();
    const uint32_t vt = r.get<uint32_t>();
    if (vt != 9) {
      meta[key] = scalar(r, vt);
      continue;
    }
    const uint32_t et = r.get<uint32_t>();
    const uint64_t n = r.get<uint64_t>();
    // (audio.cpp's files: published names, shapes and small files kept beside the tensors)
    const bool own = key.rfind("audiocpp.", 0) == 0, bytes = key == "audiocpp.embedded_files.data";
    if (bytes) files_at = r.pos, files_n = n;
    const bool whole = (key.rfind("prism.", 0) == 0 || own) && !bytes;
    if (key == "audiocpp.embedded_files.contents" && et == 8) {  // (the small files as strings)
      std::string& s = meta["audiocpp.embedded_files.spans"];
      for (uint64_t j = 0; j < n; j++) {
        const uint64_t len = r.get<uint64_t>();
        r.need(len);
        s += (j ? "," : "") + std::to_string(r.pos) + "," + std::to_string(len);
        r.pos += len;
      }
      continue;
    }
    if (whole && et == 8) {
      std::string s;
      for (uint64_t j = 0; j < n; j++) s += (j ? "," : "") + r.str();
      meta[key] = s;
      continue;
    }
    if (et == 8 || et == 9 || et > 12) {  // strings (vocabularies) / nested: skipped
      if (et == 9 || et > 12) FAIL("%s: nested GGUF array %s", path.c_str(), key.c_str());
      for (uint64_t j = 0; j < n; j++) {
        const uint64_t len = r.get<uint64_t>();
        r.need(len);
        if (len == 14 && !memcmp(p + r.pos, "<|semantic:0|>", 14)) meta["tokenizer.ggml.semantic_0"] = std::to_string(j);  // (Drama 3's language model, which says nothing else of what it is: llm/drama_files.cpp)
        r.pos += len;
      }
      meta[key] = strf("<array %llu>", (unsigned long long)n);
      continue;
    }
    if (n > 1024 && !whole) {
      r.need(n * kSize[et]);
      r.pos += n * kSize[et];
      meta[key] = strf("<array %llu>", (unsigned long long)n);
      continue;
    }
    std::string s;
    for (uint64_t j = 0; j < n; j++) s += (j ? "," : "") + scalar(r, et);
    meta[key] = s;
  }
  size_t align = 32;
  if (auto it = meta.find("general.alignment"); it != meta.end()) align = std::stoul(it->second);
  if (!align || (align & (align - 1))) FAIL("%s: GGUF alignment %zu", path.c_str(), align);
  tensors.clear();
  tensors.reserve(nt);
  for (uint64_t i = 0; i < nt; i++) {
    Tensor t;
    t.name = r.str();
    const uint32_t nd = r.get<uint32_t>();
    // ggml itself stops at 4, gguf-py writes more (ComfyUI-GGUF's 5D Conv3d weights, kept F32 / F16)
    if (nd > 8) FAIL("%s: %s has %u dimensions", path.c_str(), t.name.c_str(), nd);
    std::vector<int64_t> ne(nd);
    for (auto& d : ne) d = (int64_t)r.get<uint64_t>();
    t.type = (int)r.get<uint32_t>();
    t.offset = r.get<uint64_t>();
    t.shape.assign(ne.rbegin(), ne.rend());
    const TypeInfo& ti = info(t.type);
    if (!ti.name || t.type == NF4)
      FAIL("%s: %s has ggml type %d, which this engine does not know (newer than ggml type %d)", path.c_str(),
           t.name.c_str(), t.type, COUNT - 1);
    int64_t n = 1;
    for (auto d : ne) n *= d;
    if (nd && ne[0] % ti.blck) FAIL("%s: %s rows of %lld not a multiple of the %s block", path.c_str(), t.name.c_str(),
                                    (long long)ne[0], ti.name);
    t.nbytes = (size_t)(n / ti.blck) * ti.bytes;
    t.row = nd ? ne[0] : 1;
    tensors.push_back(std::move(t));
  }
  data_offset = (r.pos + align - 1) / align * align;
  if (auto it = meta.find("general.architecture"); it != meta.end() && it->second == "audiocpp") audiocpp(p, size, path, files_at, files_n, meta, tensors);
  {  // Bonsai's Q2_0 files from before the type was settled have a scale per 128 weights, not 64: seen by how far apart the tensors lie
    std::vector<Tensor*> by;
    for (auto& t : tensors) by.push_back(&t);
    std::sort(by.begin(), by.end(), [](const Tensor* a, const Tensor* b) { return a->offset < b->offset; });
    auto room = [&](size_t i) { return (i + 1 < by.size() ? by[i + 1]->offset : size - data_offset) - by[i]->offset; };
    auto pad = [&](size_t n) { return (n + align - 1) / align * align; };
    bool old = false, now = false;
    for (size_t i = 0; i < by.size(); i++) {
      const Tensor& t = *by[i];
      if (t.type != Q2_0 || t.row % 128) continue;
      const size_t n128 = t.nbytes / 36 * 34, have = room(i);
      now |= have >= t.nbytes;
      old |= have < t.nbytes && have >= n128 && have <= pad(n128);
    }
    if (old && !now)
      for (auto& t : tensors)
        if (t.type == Q2_0) t.type = PQ2_0, t.nbytes = t.nbytes / 36 * 34;
  }
  for (auto& t : tensors)
    if (data_offset + t.offset + t.nbytes > size) FAIL("%s: %s lies past the end of the file", path.c_str(), t.name.c_str());
}

// ---------------- types in the blocks of wider ones ----------------
int wider_type(int t) { return t == TQ1_0 ? TQ2_0 : -1; }
void recode_row(int t, const uint8_t* src, uint8_t* dst, int64_t n) {
  if (t != TQ1_0) FAIL("recode_row: %s", name(t));
  float one[256];
  uint8_t b[54];
  for (int64_t k = 0; k < n; k += 256, src += 54, dst += 66) {  // -1, 0, 1 as 2-bit codes, planes of 32 (dequant_row's TQ2_0), the same d behind them
    memcpy(b, src, 52);
    b[52] = 0; b[53] = 0x3c;  // (a scale of 1: the trits themselves)
    dequant_row(TQ1_0, b, one, 256);
    memset(dst, 0, 64);
    for (int i = 0; i < 256; i++) dst[i / 128 * 32 + i % 32] |= (uint8_t)(((int)one[i] + 1) << (2 * (i / 32 % 4)));
    memcpy(dst + 64, src + 52, 2);
  }
}

// ---------------- names ----------------
static const std::set<std::string> kText = {"qwen35", "qwen3vl", "qwen3", "qwen35moe", "gemma4", "qwen4exp", "qwen3next", "nemochonk", "muse-glimmer"};
static std::string key(const std::map<std::string, std::string>& meta, const std::string& k) {
  auto it = meta.find(k);
  return it == meta.end() ? std::string() : it->second;
}
bool text_model(const std::map<std::string, std::string>& meta) { return kText.count(key(meta, "general.architecture")) > 0; }

int loop_blocks(const std::map<std::string, std::string>& meta) {
  const std::string a = key(meta, "general.architecture") + ".loop.", n = key(meta, a + "length"), d = key(meta, a + "depth");
  return n.empty() || d.empty() ? 0 : std::stoi(n) * (std::stoi(d) - 1);
}
// (layers from there on are the next-token (MTP) blocks)
static int text_layers(const std::map<std::string, std::string>& meta) {
  const std::string arch = key(meta, "general.architecture"), b = key(meta, arch + ".block_count"), n = key(meta, arch + ".nextn_predict_layers");
  return b.empty() ? 1 << 30 : std::stoi(b) - (n.empty() ? 0 : std::stoi(n)) - loop_blocks(meta);
}

std::vector<Stacked> stacked(const std::map<std::string, std::string>& meta, const std::vector<Tensor>& tensors) {
  std::vector<Stacked> v;
  if (!text_model(meta)) return v;
  const std::string arch = key(meta, "general.architecture");
  auto num = [&](const char* k) {
    const std::string x = key(meta, arch + "." + k);
    if (x.empty()) FAIL("GGUF: no %s.%s for the stacked matrices", arch.c_str(), k);
    return (int64_t)std::stoll(x);
  };
  static const char* const kPairs[][3] = {{"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"},
                                          {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"},
                                          {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight"},
                                          {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"}};
  for (auto& t : tensors)
    for (auto& p : kPairs) {
      const size_t l = strlen(p[0]);
      if (t.name.size() <= l || t.name.compare(t.name.size() - l, l, p[0]) != 0 || t.name[t.name.size() - l - 1] != '.') continue;
      const std::string pre = t.name.substr(0, t.name.size() - l);
      const int64_t b = p == kPairs[0] ? num("ssm.inner_size") : p == kPairs[1] ? num("ssm.time_step_rank") : num("hyper_connection.count");
      if (t.shape.size() < 2 || t.shape[t.shape.size() - 2] <= b) FAIL("GGUF: %s: %zu dimensions, %lld rows at its end asked for", t.name.c_str(), t.shape.size(), (long long)b);
      v.push_back({t.name, pre + p[1], pre + p[2], b});
    }
  return v;
}

std::vector<std::string> unknown_names(const std::map<std::string, std::string>& meta, const std::vector<Tensor>& tensors) {
  std::vector<std::string> v;
  if (!text_model(meta)) return v;
  const auto names = hf_names(meta, tensors);
  if (key(meta, "general.type") == "adapter") return v;  // (its names are another's with `.lora_a` / `.lora_b` behind them: llm/lora.cpp)
  const int layers = text_layers(meta);
  // (Outside the layers only for the newer architectures: files of the others are read elsewhere too, with parts of other uses in them)
  static const std::set<std::string> kStrict = {"qwen4exp", "qwen3next", "nemochonk", "muse-glimmer"};
  const bool strict = kStrict.count(key(meta, "general.architecture")) > 0;
  // (tables of positions, scales of activations that quantised activations alone read)
  static const char* const kNone[] = {".attn_rot_embd.weight", ".input_scale", ".rope_freqs.weight"};
  for (auto& t : tensors) {
    if (names.count(t.name)) continue;
    bool none = t.name == "rope_freqs.weight" || t.name.rfind("nextn.", 0) == 0;
    for (const char* k : kNone) none |= t.name.size() > strlen(k) && t.name.compare(t.name.size() - strlen(k), strlen(k), k) == 0;
    if (t.name.rfind("blk.", 0) == 0) none |= atoi(t.name.c_str() + 4) >= layers + loop_blocks(meta);
    else none |= !strict;
    if (!none) v.push_back(t.name);
  }
  return v;
}


static std::string ace_music_name(const std::string& n) {
  auto at = [&](const char* p) { return n.rfind(p, 0) == 0; };
  if (at("lm/model.language_model.")) return "text_encoders.lm." + n.substr(24);
  if (n == "loop/initial_state") return "text_encoders.lm.initial_state.weight";
  if (at("loop/")) return "text_encoders.lm." + n.substr(5);
  if (at("dit/prompt_encoder.") || at("dit/lyrics_encoder.")) return "text_encoders." + n.substr(4);
  if (at("dit/")) {
    const std::string r = n.substr(4), d = "model.diffusion_model.";
    if (r == "model.embeddings.ace_music_token_embed.weight") return d + "embeddings.hk_music_token_embed.weight";
    if (r == "model.embeddings.ace_music_token_proj.weight") return d + "embeddings.hk_music_token_pair_proj.weight";
    if (r.rfind("model.transformer.", 0) == 0) return d + r.substr(18);
    return d + (r.rfind("model.", 0) == 0 ? r.substr(6) : r);
  }
  if (at("decoder/bottleneck.")) return "vae.bottleneck_block." + n.substr(19);
  if (at("decoder/output.")) return "vae.output_conv." + n.substr(15);
  if (at("decoder/block.")) {
    const size_t e = n.find('.', 14);
    const int b = std::stoi(n.substr(14));
    const std::string p = b ? "vae.decoder_stream." + std::to_string(b - 1) + "." : "vae.pre_split_block.", r = n.substr(e + 1);
    // (`bias` is that of the transposed convolution and that of the projection in one; `upsample` the former by its phases: models/ace_flash_decoder.cpp)
    return p + (r == "alpha" || r == "inverse_beta" ? "act." + r : r == "bias" ? "transposed_conv.bias" : r == "shortcut.weight" ? "projection.weight" : r);
  }
  return n;
}

std::map<std::string, std::string> hf_names(const std::map<std::string, std::string>& meta,
                                            const std::vector<Tensor>& tensors) {
  std::map<std::string, std::string> out;
  auto get = [&](const std::string& k) {
    auto it = meta.find(k);
    return it == meta.end() ? std::string() : it->second;
  };
  const std::string arch = get("general.architecture");
  auto projector = [&] {  // (newer files say it for the encoder of pictures and the one of sound apart)
    const std::string p = get("clip.projector_type");
    return p.empty() ? get("clip.vision.projector_type") : p;
  };
  if (arch == "audiocpp") {  // (tensor i's published name; stacked experts under the names of llama.cpp's files)
    const std::vector<std::string> names = split(get("audiocpp.tensor_names"));
    const bool music = get("audiocpp.model_spec.family") == "ace_music";
    for (size_t i = 0; i < names.size() && i < tensors.size(); i++) {
      std::string n = music ? ace_music_name(names[i]) : names[i];
      // (the speech models' packages: the network's own names; its codec's keep what they stand under, for "FILE#audiovae_weights/" to name them. Chatterbox Turbo's are CrispASR's names:
      // models/chatter_files.cpp)
      for (const char* front : {"model_weights/", "weights/", "kokoro/"}) if (n.rfind(front, 0) == 0) { n = n.substr(strlen(front)); break; }
      for (const auto& [front, as] : {std::pair{"t3/", "t3."}, {"conds/", "conds."}, {"s3gen/v.", "s3gen/mel2wav."}}) if (n.rfind(front, 0) == 0) { n = as + n.substr(strlen(front)); break; }
      if (const size_t e = n.size() > 18 ? n.size() - 18 : 0; e && n.compare(e, 18, ".weight.gguf_scale") == 0)  // (NVFP4: a scale a matrix, of stacked experts one each)
        n = n.substr(0, e) + (n.find(".mlp.experts.") != std::string::npos ? "_gain" : ".weight_gain");
      if (get("audiocpp.model_spec.family") == "voxcpm1") if (const std::string own = speech_name("voxcpm.cpp", n); !own.empty()) n = own;  // (VoxCPM.cpp's names inside)
      if (n.find(".mlp.experts.") != std::string::npos && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0 && tensors[i].shape.size() == 3) n.resize(n.size() - 7);
      out[tensors[i].name] = n;
    }
    return out;
  }

  // their 1), the decays (-e^A_log), the convolution's taps in front of its channels and proj_in in two: models/ace_flash_{tower,dit}.cpp
  if (arch == "ace-music-flash-audio-decoder") {
    for (const Tensor& t : tensors) out[t.name] = ace_music_name("decoder/" + t.name);
    return out;
  }
  if (arch == "ace-music-flash-dit") {
    static const std::map<std::string, std::string> layer = {
        {"norm1", "input_layernorm.weight"}, {"norm2", "post_attention_layernorm.weight"}, {"mlp.gate", "mlp.gate_proj.weight"}, {"mlp.up", "mlp.up_proj.weight"}, {"mlp.down", "mlp.down_proj.weight"},
        {"gdn.qkv", "linear_attn.in_proj_qkv.weight"}, {"gdn.z", "linear_attn.in_proj_z.weight"}, {"gdn.a", "linear_attn.in_proj_a.weight"}, {"gdn.b", "linear_attn.in_proj_b.weight"},
        {"gdn.out", "linear_attn.out_proj.weight"}, {"gdn.conv", "linear_attn.conv1d.taps"}, {"gdn.dt_bias", "linear_attn.dt_bias"}, {"gdn.decay", "linear_attn.decay"}, {"gdn.norm", "linear_attn.norm.weight"},
        {"attn.q", "self_attn.q_proj.weight"}, {"attn.k", "self_attn.k_proj.weight"}, {"attn.v", "self_attn.v_proj.weight"}, {"attn.o", "self_attn.o_proj.weight"}, {"attn.q_norm", "self_attn.q_norm.weight"},
        {"attn.k_norm", "self_attn.k_norm.weight"}, {"refiner_key", "refiner_key"}, {"refiner_value", "refiner_value"}, {"refiner_scale", "refiner_scale"}};
    static const std::map<std::string, std::string> own = {
        {"backbone.norm", "final_norm.weight"}, {"mask_embed", "embeddings.mask_embed.weight"}, {"time_embed", "embeddings.time_embed.weight"}, {"ace_music_token_embed", "embeddings.hk_music_token_embed.weight"},
        {"ace_music_token_proj", "embeddings.hk_music_token_pair_proj.weight"}, {"null_vocal", "vocal_ref_encoder.null_token"}, {"silence", "silence_latents"}};
    const std::string d = "model.diffusion_model.";
    for (const Tensor& t : tensors) {
      const std::string& n = t.name;
      if (auto it = own.find(n); it != own.end()) { out[n] = d + it->second; continue; }
      std::string to;
      size_t a = 0;
      for (auto& [p, q] : {std::pair<std::string, std::string>{"backbone.", d}, {"prompt.", "text_encoders.prompt_encoder."}, {"lyric.", "text_encoders.lyrics_encoder."}})
        if (n.rfind(p, 0) == 0) to = q, a = p.size();
      if (!a) { out[n] = d + n; continue; }
      const std::string r = n.substr(a);
      const size_t dot = r.rfind("layer.", 0) == 0 ? r.find('.', 6) : std::string::npos;
      if (dot != std::string::npos) {
        if (auto it = layer.find(r.substr(dot + 1)); it != layer.end()) out[n] = to + "layers." + r.substr(6, dot - 6) + "." + it->second;
      } else {
        out[n] = to + (r == "embed" ? "embed_tokens.weight" : r + ".weight");
      }
    }
    return out;
  }
  if (arch == "acemusic-tokenizer") {  // (HoppouAI's two files in one)
    for (const Tensor& t : tensors)
      for (const char* p : {"lora.", "projector."})
        if (t.name.rfind(p, 0) == 0) out[t.name] = t.name.substr(strlen(p));
    return out;
  }
  if (arch == "drama3") {
    static const std::map<std::string, std::string> top = {{"token_embd", "model.language_model.embed_tokens.weight"}, {"output", "lm_head.weight"}, {"output_norm", "model.language_model.norm.weight"},
                                                           {"ad.codebook_embd", "audio_decoder.codebook_embeddings.weight"}};
    static const std::map<std::string, std::string> blk = {
        {"attn_norm", "input_layernorm.weight"}, {"post_attn_norm", "post_attention_layernorm.weight"}, {"attn_q", "self_attn.q_proj.weight"}, {"attn_gate", "self_attn.gate_proj.weight"},
        {"attn_k", "self_attn.k_proj.weight"}, {"attn_v", "self_attn.v_proj.weight"}, {"attn_output", "self_attn.o_proj.weight"}, {"attn_q_norm", "self_attn.q_norm.weight"}, {"attn_k_norm", "self_attn.k_norm.weight"},
        {"ssm_in_qkv", "linear_attn.in_proj_qkv.weight"}, {"ssm_in_z", "linear_attn.in_proj_z.weight"}, {"ssm_in_a", "linear_attn.in_proj_a.weight"}, {"ssm_in_b", "linear_attn.in_proj_b.weight"},
        {"ssm_conv1d", "linear_attn.conv1d.weight"}, {"ssm_dt_bias", "linear_attn.dt_bias"}, {"ssm_a_log", "linear_attn.A_log"}, {"ssm_norm", "linear_attn.norm.weight"}, {"ssm_out", "linear_attn.out_proj.weight"},
        {"ffn_gate_inp", "mlp.gate.weight"}, {"ffn_gate_exps", "mlp.experts.gate_proj"}, {"ffn_up_exps", "mlp.experts.up_proj"}, {"ffn_down_exps", "mlp.experts.down_proj"},
        {"ffn_gate_shexp", "mlp.shared_expert.gate_proj.weight"}, {"ffn_up_shexp", "mlp.shared_expert.up_proj.weight"}, {"ffn_down_shexp", "mlp.shared_expert.down_proj.weight"}, {"ffn_gate_inp_shexp", "mlp.shared_expert_gate.weight"}};
    static const std::map<std::string, std::string> ad = {
        {"enorm", "enorm.weight"}, {"hnorm", "hnorm.weight"}, {"eh_proj", "eh_proj.weight"}, {"final_norm", "final_layernorm.weight"}, {"attn_norm", "transformer_layer.attention_norm.weight"},
        {"ffn_norm", "transformer_layer.ffn_norm.weight"}, {"attn_q", "transformer_layer.attention.wq.weight"}, {"attn_gate", "transformer_layer.attention.wg.weight"}, {"attn_k", "transformer_layer.attention.wk.weight"},
        {"attn_v", "transformer_layer.attention.wv.weight"}, {"attn_q_norm", "transformer_layer.attention.q_norm.weight"}, {"attn_k_norm", "transformer_layer.attention.k_norm.weight"},
        {"attn_output", "transformer_layer.attention.wo.weight"}, {"ffn_gate", "transformer_layer.feed_forward.w1.weight"}, {"ffn_up", "transformer_layer.feed_forward.w3.weight"}, {"ffn_down", "transformer_layer.feed_forward.w2.weight"}};
    for (const Tensor& t : tensors) {
      const std::string& n = t.name;
      if (auto it = top.find(n); it != top.end()) { out[n] = it->second; continue; }
      const bool b = n.rfind("blk.", 0) == 0, sh = n.rfind("ad.shared.", 0) == 0, la = n.rfind("ad.layer.", 0) == 0;
      if (n.rfind("ad.head.", 0) == 0) out[n] = "audio_decoder_mtp.heads." + n.substr(8) + ".weight";
      if (!b && !sh && !la) continue;
      const size_t a = b ? 4 : sh ? 10 : 9, d = n.find('.', a);
      if (d == std::string::npos) continue;
      const std::string no = n.substr(a, d - a), rest = n.substr(d + 1);
      if (!b && rest == "embd") { out[n] = (sh ? "audio_decoder_mtp_shared.layers." + no + ".semantic_embedding.weight" : "audio_decoder_mtp.layers." + no + ".codebook_embedding.weight"); continue; }
      const auto& m = b ? blk : ad;
      if (auto it = m.find(rest); it != m.end()) out[n] = (b ? "model.language_model.layers." : sh ? "audio_decoder_mtp_shared.layers." : "audio_decoder_mtp.layers.") + no + "." + it->second;
    }
    return out;
  }
  if (arch == "dflash") {  // a block drafter (llm/dflash.h)
    static const std::map<std::string, std::string> one = {
        {"enc.output_norm.weight", "hidden_norm.weight"}, {"output_norm.weight", "norm.weight"}, {"fc.weight", "fc.weight"},
        {"selector_hidden.weight", "candidate_selector.hidden_projection.weight"}, {"selector_predecessor.weight", "candidate_selector.predecessor_codebook"},
        {"selector_successor.weight", "candidate_selector.successor_codebook"},
    };
    static const std::map<std::string, std::string> blk = {
        {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"}, {"attn_q.weight", "self_attn.q_proj.weight"},
        {"attn_k.weight", "self_attn.k_proj.weight"}, {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"}, {"ffn_gate.weight", "mlp.gate_proj.weight"},
        {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"}, {"attn_conv_base", "attention_conv.base_kernel"},
        {"attn_conv_base.weight", "attention_conv.base_kernel"}, {"attn_conv_proj.weight", "attention_conv.kernel_projection.weight"}, {"ffn_conv_base", "mlp_conv.base_kernel"},
        {"ffn_conv_base.weight", "mlp_conv.base_kernel"}, {"ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"},
    };
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (auto it = one.find(n); it != one.end()) out[n] = it->second;
      if (n.rfind("blk.", 0) != 0) continue;
      const size_t dot = n.find('.', 4);
      if (dot == std::string::npos) continue;
      if (auto it = blk.find(n.substr(dot + 1)); it != blk.end()) out[n] = "layers." + n.substr(4, dot - 4) + "." + it->second;
    }
    return out;
  }
  if (kText.count(arch)) {
    const int layers = text_layers(meta);
    const std::string tp = "model.language_model.";
    static const std::map<std::string, std::string> blk = {
        {"attn_norm.weight", "input_layernorm.weight"},
        {"post_attention_norm.weight", "post_attention_layernorm.weight"},
        {"ffn_norm.weight", "post_attention_layernorm.weight"},
        {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_q.bias", "self_attn.q_proj.bias"},
        {"attn_k.weight", "self_attn.k_proj.weight"}, {"attn_k.bias", "self_attn.k_proj.bias"},
        {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_v.bias", "self_attn.v_proj.bias"},
        {"attn_output.weight", "self_attn.o_proj.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"},
        {"ffn_down.weight", "mlp.down_proj.weight"},
        {"attn_qkv.weight", "linear_attn.in_proj_qkv.weight"}, {"attn_gate.weight", "linear_attn.in_proj_z.weight"},
        {"ssm_out.weight", "linear_attn.out_proj.weight"}, {"ssm_alpha.weight", "linear_attn.in_proj_a.weight"},
        {"ssm_beta.weight", "linear_attn.in_proj_b.weight"}, {"ssm_conv1d.weight", "linear_attn.conv1d.weight"},
        {"ssm_dt.bias", "linear_attn.dt_bias"}, {"ssm_a", "linear_attn.A"}, {"ssm_norm.weight", "linear_attn.norm.weight"},
        {"ssm_ba.weight", "linear_attn.in_proj_ba.weight"},  // (Qwen3-Next: [b | a] of each key head's value heads)
        {"attn_output.bias", "self_attn.o_proj.bias"},
        {"ffn_gate.bias", "mlp.gate_proj.bias"}, {"ffn_up.bias", "mlp.up_proj.bias"}, {"ffn_down.bias", "mlp.down_proj.bias"},
        // experts: the router, the stacked matrices [experts][rows][inputs], the shared expert
        {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"ffn_gate_exps.weight", "mlp.experts.gate_proj"}, {"ffn_up_exps.weight", "mlp.experts.up_proj"},
        {"ffn_down_exps.weight", "mlp.experts.down_proj"}, {"ffn_gate_up_exps.weight", "mlp.experts.gate_up_proj"},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"}, {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"}, {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"},
    };
    // what is another tensor there under the same name, or has a name of its own
    static const std::map<std::string, std::string> gemma = {
        {"post_attention_norm.weight", "post_attention_layernorm.weight"}, {"ffn_norm.weight", "pre_feedforward_layernorm.weight"},
        {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"}, {"layer_output_scale.weight", "layer_scalar"},
    };
    static const std::map<std::string, std::string> qwen4 = {
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight"}, {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight"},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight"}, {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight"},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight"}, {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight"},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight"}, {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight"},
        // (index_qk_proj cut in two)
        {"indexer.q_proj.weight", "self_attn.indexer.index_q_proj.weight"}, {"indexer.k_proj.weight", "self_attn.indexer.index_k_proj.weight"},
        {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"}, {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"},
        {"ple_key.weight", "ple.key_proj.weight"}, {"ple_value.weight", "ple.value_proj.weight"}, {"ple_norm_key.weight", "ple.norm_key.weight"},
        {"ple_norm_query.weight", "ple.norm_query.weight"}, {"ple_norm_conv.weight", "ple.norm_conv.weight"}, {"ple_conv1d.weight", "ple.conv1d.weight"},
    };
    static const std::map<std::string, std::string> chonk = {  // (llm/config_chonk.cpp chonk_name has the same of Mistral's own files)
        {"ffn_pre_exp_norm.weight", "shortcut_layernorm.weight"}, {"hc_attn_read.weight", "mixer.read"}, {"hc_attn_write.weight", "mixer.write"}, {"hc_attn_mix.weight", "mixer.keep"},
        {"hc_ffn_read.weight", "ffn.read"}, {"hc_ffn_write.weight", "ffn.write"}, {"hc_ffn_mix.weight", "ffn.keep"}, {"hc_moe_read.weight", "shortcut.read"},
        {"ssm_a.weight", "linear_attn.A_log"}, {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"}, {"indexer.attn_k.weight", "self_attn.indexer.wk.weight"},
        {"indexer.proj.weight", "self_attn.indexer.weights_proj.weight"}, {"indexer.q_norm.weight", "self_attn.indexer.q_input_norm.weight"}, {"indexer.q_norm.bias", "self_attn.indexer.q_input_norm.bias"},
        {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"}, {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
        {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"}, {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"}, {"ffn_latent_down.weight", "mlp.fc1_latent_proj.weight"},
        {"ffn_latent_up.weight", "mlp.fc2_latent_proj.weight"}, {"ffn_routed_norm.weight", "mlp.latent_norm.weight"},
        // the next-token layer (one behind the others)
        {"nextn.eh_proj.weight", "mtp.linear.weight"}, {"nextn.enorm.weight", "mtp.norm_e.weight"}, {"nextn.hnorm.weight", "mtp.norm_h.weight"}, {"nextn.shared_head_norm.weight", "mtp.norm.weight"},
    };
    static const std::map<std::string, std::string> muse = {
        {"attn_gate.weight", "self_attn.gate_proj.weight"}, {"post_attention_norm.weight", "post_attention_layernorm.weight"}, {"ffn_norm.weight", "pre_feedforward_layernorm.weight"},
        {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"},
    };
    static const std::map<std::string, std::string> none;
    const std::map<std::string, std::string>& own = arch == "nemochonk" ? chonk : arch == "gemma4" ? gemma : arch == "qwen4exp" ? qwen4 : arch == "muse-glimmer" ? muse : none;
    const int looped = loop_blocks(meta), loop_end = looped ? std::stoi(get(arch + ".loop.start")) + std::stoi(get(arch + ".loop.length")) : 0;
    const std::string ple = get(arch + ".ple.layers"), table = ple.empty() ? "" : tp + strf("layers.%d.ple.ple_embedding.ngram_embedding", std::stoi(ple));
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (n == "token_embd.weight") out[n] = tp + "embed_tokens.weight";
      else if (n == "output_norm.weight") out[n] = tp + "norm.weight";
      else if (n == "output.weight") out[n] = "lm_head.weight";
      else if (looped && n == "loop.projection") out[n] = "projection.weight";
      else if (looped && (n == "loop.scale" || n == "loop.decay")) out[n] = n.substr(5);
      else if (n.rfind("blk.", 0) == 0) {
        const size_t dot = n.find('.', 4);
        if (dot == std::string::npos) continue;
        int b = std::stoi(n.substr(4, dot - 4));
        if (looped && b >= loop_end) b -= looped;
        const std::string rest = n.substr(dot + 1);
        if (b >= layers && &own != &chonk) {  // the next-token (MTP) blocks of Qwen's files, as its folders name them (a NemoChonk's: below, by its table)
          if (arch != "qwen35" && arch != "qwen35moe" && arch != "qwen4exp" && arch != "qwen3next") continue;
          static const std::map<std::string, std::string> next = {
              {"nextn.eh_proj.weight", "fc.weight"}, {"nextn.enorm.weight", "pre_fc_norm_embedding.weight"}, {"nextn.hnorm.weight", "pre_fc_norm_hidden.weight"},
              {"nextn.shared_head_norm.weight", "norm.weight"}, {"nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight"},
              {"nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight"}, {"nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight"},
          };
          auto m = next.find(rest);
          if (m != next.end()) out[n] = "mtp." + m->second;
          else if ((m = own.find(rest)) != own.end() || (m = blk.find(rest)) != blk.end()) out[n] = strf("mtp.layers.%d.", b - layers) + m->second;
          continue;
        }
        auto it = own.find(rest);
        if (it == own.end()) it = blk.find(rest);
        else if (it->second.empty()) continue;
        if (it == blk.end() && rest.size() > 6 && rest.compare(rest.size() - 6, 6, ".scale") == 0) {  // (NVFP4: a matrix's own scale)
          const std::string w = rest.substr(0, rest.size() - 6) + ".weight";
          it = own.find(w);
          if (it == own.end()) it = blk.find(w);
          if (it != blk.end() && it != own.end()) out[n] = tp + strf("layers.%d.", b) + it->second + "_gain";
          continue;
        }
        if (it != blk.end()) out[n] = it->second.rfind("mtp.", 0) == 0 ? it->second : tp + strf("layers.%d.", b) + it->second;
      } else if (n == "hc_head_read.weight" && &own == &chonk) out[n] = "readout.read";
      else if (n == "output.scale") out[n] = "lm_head.weight_gain";
      else if (n == "token_embd.scale") out[n] = tp + "embed_tokens.weight_gain";
      else if (n == "output_hc_norm.weight") out[n] = tp + "hyper_connection_mixer.hc_norm.weight";
      else if (n == "output_hc_down.weight") out[n] = tp + "hyper_connection_mixer.input_mix_weight_down.weight";
      else if (n == "output_hc_up.weight") out[n] = tp + "hyper_connection_mixer.input_mix_weight_up.weight";
      else if (n == "per_layer_token_embd.weight" && !table.empty()) out[n] = table + ".weight";
      else if (n == "per_layer_token_embd.scale" && !table.empty()) out[n] = table + ".scale";
    }
  } else if (arch == "clip" && projector() == "pixtral") {  // (Mistral's own names: llm/tower_more.cpp)
    static const std::map<std::string, std::string> top = {{"v.patch_embd.weight", "vision_encoder.patch_conv.weight"}, {"v.pre_ln.weight", "vision_encoder.ln_pre.weight"}, {"mm.input_norm.weight", "pre_mm_projector_norm.weight"},
                                                           {"mm.patch_merger.weight", "patch_merger.merging_layer.weight"}, {"mm.1.weight", "vision_language_adapter.w_in.weight"}, {"mm.2.weight", "vision_language_adapter.w_out.weight"}};
    static const std::map<std::string, std::string> blk = {{"attn_q", "attention.wq"}, {"attn_k", "attention.wk"}, {"attn_v", "attention.wv"}, {"attn_out", "attention.wo"}, {"ln1", "attention_norm"}, {"ln2", "ffn_norm"},
                                                           {"ffn_gate", "feed_forward.w1"}, {"ffn_up", "feed_forward.w3"}, {"ffn_down", "feed_forward.w2"}};
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (auto it = top.find(n); it != top.end()) out[n] = it->second;
      else if (n.rfind("v.blk.", 0) == 0) {
        const size_t d1 = n.find('.', 6), d2 = n.rfind('.');
        if (d1 == std::string::npos || d2 <= d1) continue;
        auto it = blk.find(n.substr(d1 + 1, d2 - d1 - 1));
        if (it != blk.end()) out[n] = "vision_encoder.transformer.layers." + n.substr(6, d1 - 6) + "." + it->second + n.substr(d2);
      }
    }
  } else if (arch == "clip" && projector().rfind("muse-glimmer", 0) == 0) {  // (llm/tower_more.cpp; its rows of q and k are in pairs)
    const std::string vp = "model.vision_tower.";
    static const std::map<std::string, std::string> top = {{"v.patch_embd.weight", "patch_embedder.patch_embedding.weight.t0"}, {"v.patch_embd.weight.1", "patch_embedder.patch_embedding.weight.t1"},
                                                           {"v.position_embd.weight", "patch_embedder.position_embedding_table.weight"}, {"v.pre_ln.weight", "ln_pre.weight"}, {"v.pre_ln.bias", "ln_pre.bias"},
                                                           {"v.post_ln.weight", "ln_post.weight"}, {"v.post_ln.bias", "ln_post.bias"}};
    static const std::map<std::string, std::string> mm = {{"mm.0.weight", "vision_adapter.fc1.weight"}, {"mm.1.weight", "vision_adapter.fc2.weight"}, {"mm.2.weight", "vision_projection.weight"}};
    static const std::map<std::string, std::string> blk = {{"attn_q", "attn.q_proj"}, {"attn_k", "attn.k_proj"}, {"attn_v", "attn.v_proj"}, {"attn_out", "attn.proj"}, {"ln1", "norm1"}, {"ln2", "norm2"},
                                                           {"ffn_up", "mlp.fc1"}, {"ffn_down", "mlp.fc2"}};
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (auto it = top.find(n); it != top.end()) out[n] = vp + it->second;
      else if (auto im = mm.find(n); im != mm.end()) out[n] = "model." + im->second;
      else if (n.rfind("v.blk.", 0) == 0) {
        const size_t d1 = n.find('.', 6), d2 = n.rfind('.');
        if (d1 == std::string::npos || d2 <= d1) continue;
        auto ib = blk.find(n.substr(d1 + 1, d2 - d1 - 1));
        if (ib != blk.end()) out[n] = vp + "layers." + n.substr(6, d1 - 6) + "." + ib->second + n.substr(d2);
      }
    }
  } else if (arch == "clip") {
    const std::string vp = "model.visual.";
    static const std::map<std::string, std::string> blk = {
        {"attn_qkv", "attn.qkv"}, {"attn_out", "attn.proj"}, {"ffn_up", "mlp.linear_fc1"},
        {"ffn_down", "mlp.linear_fc2"}, {"ln1", "norm1"}, {"ln2", "norm2"},
    };
    std::set<int> ds;
    for (auto& t : tensors)
      if (t.name.rfind("v.deepstack.", 0) == 0) ds.insert(std::stoi(t.name.substr(12)));
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (n == "v.patch_embd.weight") out[n] = vp + "patch_embed.proj.weight.t0";
      else if (n == "v.patch_embd.weight.1") out[n] = vp + "patch_embed.proj.weight.t1";
      else if (n == "v.patch_embd.bias") out[n] = vp + "patch_embed.proj.bias";
      else if (n == "v.position_embd.weight") out[n] = vp + "pos_embed.weight";
      else if (n.rfind("v.post_ln.", 0) == 0) out[n] = vp + "merger.norm." + n.substr(10);
      else if (n.rfind("mm.0.", 0) == 0) out[n] = vp + "merger.linear_fc1." + n.substr(5);
      else if (n.rfind("mm.2.", 0) == 0) out[n] = vp + "merger.linear_fc2." + n.substr(5);
      else if (n.rfind("v.blk.", 0) == 0) {
        const size_t d1 = n.find('.', 6), d2 = n.rfind('.');
        if (d1 == std::string::npos || d2 <= d1) continue;
        auto it = blk.find(n.substr(d1 + 1, d2 - d1 - 1));
        if (it != blk.end()) out[n] = vp + "blocks." + n.substr(6, d1 - 6) + "." + it->second + n.substr(d2);
      } else if (n.rfind("v.deepstack.", 0) == 0) {
        const size_t d1 = n.find('.', 12), d2 = n.rfind('.');
        if (d1 == std::string::npos || d2 <= d1) continue;
        const int k = (int)std::distance(ds.begin(), ds.find(std::stoi(n.substr(12))));
        std::string part = n.substr(d1 + 1, d2 - d1 - 1);
        part = part == "fc1" ? "linear_fc1" : part == "fc2" ? "linear_fc2" : part;
        out[n] = vp + strf("deepstack_merger_list.%d.", k) + part + n.substr(d2);
      }
    }
  }
  if (const std::string gen = get("clip.gen.audio.projector_type"); arch != "clip" || gen == "voxcpm2_gen" || gen == "qwen3tts_gen") {
    const bool vox = !get("voxcpm_architecture").empty(), old = arch == "qwen3-tts-tokenizer" && std::any_of(tensors.begin(), tensors.end(), [](const Tensor& t) { return t.name == "mimi_enc.downsample.conv.weight"; });
    for (auto& t : tensors)
      if (std::string own = speech_name(gen == "qwen3tts_gen" ? "clip/qwen3tts" : vox ? "voxcpm.cpp" : old ? "qwen3-tts-tokenizer/old" : arch, t.name); !own.empty()) out[t.name] = std::move(own);
  }
  return out;
}

}  // namespace korat::gguf
