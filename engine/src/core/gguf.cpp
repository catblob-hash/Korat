#include "core/gguf.h"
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
  static const TypeInfo none;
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

void parse(const uint8_t* p, size_t size, const std::string& path, std::map<std::string, std::string>& meta,
           std::vector<Tensor>& tensors, size_t& data_offset) {
  Reader r{p, size, 0, path};
  if (!is_gguf(p, size)) FAIL("%s is not a GGUF file", path.c_str());
  r.pos = 4;
  const uint32_t version = r.get<uint32_t>();
  if (version < 2 || version > 3) FAIL("%s: GGUF version %u (2, 3 supported)", path.c_str(), version);
  const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  for (uint64_t i = 0; i < nkv; i++) {
    const std::string key = r.str();
    const uint32_t vt = r.get<uint32_t>();
    if (vt != 9) {
      meta[key] = scalar(r, vt);
      continue;
    }
    const uint32_t et = r.get<uint32_t>();
    const uint64_t n = r.get<uint64_t>();
    if (et == 8 || et == 9 || et > 12) {  // strings (vocabularies) / nested: skipped
      if (et == 9 || et > 12) FAIL("%s: nested GGUF array %s", path.c_str(), key.c_str());
      for (uint64_t j = 0; j < n; j++) {
        const uint64_t len = r.get<uint64_t>();
        r.need(len);
        r.pos += len;
      }
      meta[key] = strf("<array %llu>", (unsigned long long)n);
      continue;
    }
    if (n > 1024) {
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
    if (!ti.name)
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
  for (auto& t : tensors)
    if (data_offset + t.offset + t.nbytes > size) FAIL("%s: %s lies past the end of the file", path.c_str(), t.name.c_str());
}

// ---------------- names ----------------
std::map<std::string, std::string> hf_names(const std::map<std::string, std::string>& meta,
                                            const std::vector<Tensor>& tensors) {
  std::map<std::string, std::string> out;
  auto get = [&](const std::string& k) {
    auto it = meta.find(k);
    return it == meta.end() ? std::string() : it->second;
  };
  const std::string arch = get("general.architecture");
  if (arch == "qwen35" || arch == "qwen3vl" || arch == "qwen3") {
    int layers = 1 << 30;
    if (auto b = get(arch + ".block_count"); !b.empty()) {
      layers = std::stoi(b);
      if (auto n = get(arch + ".nextn_predict_layers"); !n.empty()) layers -= std::stoi(n);
    }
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
    };
    for (auto& t : tensors) {
      const std::string& n = t.name;
      if (n == "token_embd.weight") out[n] = tp + "embed_tokens.weight";
      else if (n == "output_norm.weight") out[n] = tp + "norm.weight";
      else if (n == "output.weight") out[n] = "lm_head.weight";
      else if (n.rfind("blk.", 0) == 0) {
        const size_t dot = n.find('.', 4);
        if (dot == std::string::npos) continue;
        const int b = std::stoi(n.substr(4, dot - 4));
        if (b >= layers) continue;  // MTP / nextn blocks
        auto it = blk.find(n.substr(dot + 1));
        if (it != blk.end()) out[n] = tp + strf("layers.%d.", b) + it->second;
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
  return out;
}

}  // namespace korat::gguf
