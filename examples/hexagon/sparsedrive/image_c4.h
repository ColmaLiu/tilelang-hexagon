#ifndef TL_SD_C4
#define TL_SD_C4
#include <tl_templates/hexagon/hvx_lanes.h>

// One register holds four successive sites of 32 channels. Widths 44 and
// 88 are multiples of four, so a register never spans two scanlines.
template <int C>
static inline const HVX_Vector *sd_group(const HVX_Vector *base, int g) {
  return base + (g >> 4) * (C / 32) * 16 + (g & 15);
}

static inline HVX_Vector sd_even(HVX_Vector a, HVX_Vector b) {
  return Q6_Vh_vshuff_Vh(Q6_Vb_vpacke_VhVh(b, a));
}

static inline void sd_down(uint8_t *dst, const uint8_t *src, int tile) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  for (int i = 0; i < 16; ++i) {
    int g = tile * 16 + i;
    int start = g / 11 * 44 + g % 11 * 2;
    auto *a = sd_group<512>(in, start);
    auto *b = sd_group<512>(in, start + 1);
    for (int j = 0; j < 16; ++j)
      out[j * 16 + i] = sd_even(a[j * 16], b[j * 16]);
  }
}

// A full-image stripe keeps the neighbouring tiles of all three rows in
// VTCM. The middle row can be shared by successive output windows.
static inline void sd_neighbors(uint8_t *dst, const uint8_t *src, int tile,
                                int down) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  for (int i = 0; i < 16; ++i) {
    int g = tile * 16 + i;
    int y = g / 11, x = g % 11;
    for (int r = 0; r < 3; ++r) {
      HVX_Vector *row = out + r * 3 * 128 + i;
      int yy = y * (1 + down) + r - 1;
      if (unsigned(yy) >= unsigned(16 * (1 + down))) {
        for (int j = 0; j < 24; ++j)
          row[j * 16] = Q6_V_vzero();
        continue;
      }
      int index = (yy * 11 + x) * (1 + down);
      auto *a = sd_group<256>(in, index);
      auto *prev = sd_group<256>(in, index - (x > 0));
      auto *next = sd_group<256>(in, index + (down || x < 10));
      for (int j = 0; j < 8; ++j) {
        HVX_Vector center = a[j * 16];
        HVX_Vector before = x ? prev[j * 16] : Q6_V_vzero();
        HVX_Vector after = (down || x < 10) ? next[j * 16] : Q6_V_vzero();
        HVX_Vector left = Q6_V_vor_VV(Q6_Vw_vasl_VwR(center, 8),
                                      Q6_Vuw_vlsr_VuwR(before, 24));
        HVX_Vector right =
            Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(center, 8), Q6_Vw_vasl_VwR(after, 24));
        if (down) {
          HVX_Vector odd = Q6_Vuw_vlsr_VuwR(after, 8);
          HVX_Vector al = Q6_V_vor_VV(Q6_Vw_vasl_VwR(after, 8),
                                      Q6_Vuw_vlsr_VuwR(center, 24));
          left = sd_even(left, al);
          center = sd_even(center, after);
          right = sd_even(right, odd);
        }
        row[j * 16] = left;
        row[128 + j * 16] = center;
        row[256 + j * 16] = right;
      }
    }
  }
}

// Convert directly from the exact T.gemm result to the next activation
// tile. Multiply bounds include the residual, bias and rounding offset.
static inline void sd_epilogue(uint8_t *dst, const int32_t *acc,
                               const uint8_t *parameters, int n, int add) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *p = reinterpret_cast<const HVX_Vector *>(parameters);
  auto *a = reinterpret_cast<const HVX_Vector *>(acc);
  int panel = n / 32;
  for (int j = 0; j < panel; ++j) {
    HVX_Vector mul = p[j], bias = p[panel + j], skip = p[panel * 2 + j],
               shift = p[panel * 3 + j];
    for (int i = 0; i < 16; ++i) {
      HVX_Vector prior = add ? out[j * 16 + i] : Q6_V_vzero();
      HVX_Vector packed = Q6_V_vzero();
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        HVX_Vector raw = a[(4 * i + r) * panel + j];
        HVX_Vector v = Q6_Vw_vmpyieacc_VwVwVuh(bias, raw, mul);
        if (add) {
          HVX_Vector byte =
              Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(prior, 8 * r), Q6_V_vsplat_R(255));
          v = Q6_Vw_vmpyieacc_VwVwVuh(v, skip, byte);
        }
        v = Q6_Vw_vasr_VwVw(v, shift);
        v = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(v, Q6_V_vzero()),
                            Q6_V_vsplat_R(255));
        packed = Q6_V_vor_VV(packed, Q6_Vw_vasl_VwR(v, 8 * r));
      }
      out[j * 16 + i] = packed;
    }
  }
}
#endif
