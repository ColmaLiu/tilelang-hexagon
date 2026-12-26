#ifndef TL_SD_PACKED
#define TL_SD_PACKED
#include <tl_templates/hexagon/hvx_lanes.h>

// A register interleaves four sites of 32 channels. Each 64-site tile
// has 16 such registers per channel panel.
static inline const HVX_Vector *sd_group(const HVX_Vector *base, int g,
                                         int channels) {
  return base + (g >> 4) * (channels / 32) * 16 + (g & 15);
}

static inline HVX_Vector sd_even(HVX_Vector a, HVX_Vector b) {
  return Q6_Vh_vshuff_Vh(Q6_Vb_vpacke_VhVh(b, a));
}

// Alternate rows and columns for the stride-two shortcut.
static inline void sd_down(uint8_t *dst, const uint8_t *src, int tile,
                           int width, int channels) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  int pitch = (width + 3) / 4;
  for (int i = 0; i < 16; ++i) {
    int g = tile * 16 + i;
    int start = g / pitch * width + g % pitch * 2;
    auto *a = sd_group(in, start, channels);
    auto *b = sd_group(in, start + (g % pitch * 4 + 2 < width), channels);
    for (int j = 0; j < channels / 32; ++j)
      out[j * 16 + i] = sd_even(a[j * 16], b[j * 16]);
  }
}

// All three source rows are in VTCM. C5 stores six groups per row.
// Ignore the final two lanes in its last group at both right borders.
static inline void sd_neighbors_general(uint8_t *dst, const uint8_t *src,
                                        int tile, int down, int height,
                                        int width, int channels, int zero) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  int pitch = (width + 3) / 4, panels = channels / 32;
  HVX_Vector fill = Q6_Vb_vsplat_R(zero);
  for (int i = 0; i < 16; ++i) {
    int g = tile * 16 + i;
    int y = g / pitch, x = g % pitch;
    for (int r = 0; r < 3; ++r) {
      HVX_Vector *row = out + r * 3 * panels * 16 + i;
      int yy = y * (1 + down) + r - 1;
      if (unsigned(yy) >= unsigned(height * (1 + down))) {
        for (int j = 0; j < 3 * panels; ++j)
          row[j * 16] = fill;
        continue;
      }
      int index = yy * (down ? width / 2 : pitch) + x * (1 + down);
      bool have_next = x * 4 + (down ? 2 : 4) < width;
      auto *a = sd_group(in, index, channels);
      auto *prev = sd_group(in, index - (x > 0), channels);
      auto *next = sd_group(in, index + have_next, channels);
      for (int j = 0; j < panels; ++j) {
        HVX_Vector center = a[j * 16];
        HVX_Vector before = x ? prev[j * 16] : fill;
        HVX_Vector after = have_next ? next[j * 16] : fill;
        HVX_Vector left =
            Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(before, 24), center, 8);
        HVX_Vector right =
            Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(center, 8), after, 24);
        if (down) {
          HVX_Vector odd = Q6_Vuw_vlsr_VuwR(after, 8);
          HVX_Vector al =
              Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(center, 24), after, 8);
          left = sd_even(left, al);
          center = sd_even(center, after);
          right = sd_even(right, odd);
        } else if (x * 4 + 4 > width) {
          right = Q6_V_vor_VV(Q6_V_vand_VV(right, Q6_V_vsplat_R(255)),
                              Q6_Vw_vasl_VwR(fill, 8));
        }
        row[j * 16] = left;
        row[panels * 16 + j * 16] = center;
        row[2 * panels * 16 + j * 16] = right;
      }
    }
  }
}

// One panel covers 16 groups of four sites. For the middle tiles all
// three source rows exist. Walk the groups in order, retaining the last
// two vectors. Only the horizontal image boundaries need replacement.
template <int Offset, int Pitch, int Panels>
static inline void sd_row(HVX_Vector *__restrict dst,
                          const HVX_Vector *__restrict src, int tile, int x,
                          HVX_Vector fill) {
  int start = 16 * tile + Offset;
  for (int j = 0; j < Panels; ++j) {
    auto *plane = src + j * 16;
    auto *row = dst + j * 16;
    HVX_Vector previous = *sd_group(plane, start - 1, Panels * 32);
    HVX_Vector center = *sd_group(plane, start, Panels * 32);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
      HVX_Vector next = *sd_group(plane, start + i + 1, Panels * 32);
      HVX_Vector before =
          (x + i == 0 || x + i == Pitch || (Pitch < 16 && x + i == 2 * Pitch))
              ? fill
              : previous;
      HVX_Vector after =
          (x + i + 1 == Pitch || (Pitch < 16 && x + i + 1 == 2 * Pitch)) ? fill
                                                                         : next;
      row[i] = Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(before, 24), center, 8);
      row[Panels * 16 + i] = center;
      row[2 * Panels * 16 + i] =
          Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(center, 8), after, 24);
      previous = center;
      center = next;
    }
  }
}

template <int Pitch, int Panels>
static inline void sd_wide(uint8_t *dst, const uint8_t *src, int tile,
                           int zero) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  int x = tile * 16 % Pitch;
  HVX_Vector fill = Q6_Vb_vsplat_R(zero);
  sd_row<-Pitch, Pitch, Panels>(out, in, tile, x, fill);
  sd_row<0, Pitch, Panels>(out + 48 * Panels, in, tile, x, fill);
  sd_row<Pitch, Pitch, Panels>(out + 96 * Panels, in, tile, x, fill);
}

static inline void sd_neighbors(uint8_t *dst, const uint8_t *src, int tile,
                                int down, int height, int width, int channels,
                                int zero) {
  // A tile crosses at most two row boundaries. Allow an extra
  // four-site group at either end for the horizontal look-ahead.
  int pitch = width / 4;
  if (!down && tile * 16 > pitch && tile * 16 + 16 + pitch < height * pitch) {
    if (width == 176 && channels == 256)
      return sd_wide<44, 8>(dst, src, tile, zero);
    if (width == 176 && channels == 64)
      return sd_wide<44, 2>(dst, src, tile, zero);
    if (width == 88 && channels == 256)
      return sd_wide<22, 8>(dst, src, tile, zero);
    if (width == 44 && channels == 256)
      return sd_wide<11, 8>(dst, src, tile, zero);
    if (width == 88 && channels == 128)
      return sd_wide<22, 4>(dst, src, tile, zero);
  }
  sd_neighbors_general(dst, src, tile, down, height, width, channels, zero);
}

// Convert directly from the exact T.gemm result to the next activation
// tile. Multiply bounds include the residual, bias and rounding offset.
static inline void sd_epilogue(uint8_t *dst, const int32_t *acc,
                               const uint8_t *parameters, int n, int add,
                               int full = 0) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *p = reinterpret_cast<const HVX_Vector *>(parameters);
  auto *a = reinterpret_cast<const HVX_Vector *>(acc);
  int panel = n / 32;
  int pitch = full ? full / 32 : panel;
  for (int j = 0; j < panel; ++j) {
    HVX_Vector mul = p[j], bias = p[pitch + j], skip = p[pitch * 2 + j],
               shift = p[pitch * 3 + j];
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
// Nearest upsampling. Take one pair of pixels from the coarser level
// and duplicate each into two adjacent lanes of the finer tile.
static inline void sd_upsample(uint8_t *dst, const uint8_t *src, int tile,
                               int width) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  for (int i = 0; i < 16; ++i) {
    int group = tile * 16 + i;
    int y = group / (width / 4), x = group % (width / 4);
    auto *higher = sd_group(in, (y / 2) * ((width + 7) / 8) + x / 2, 256);
    // Each delta control byte is the source index XOR the destination.
    // Within each word select 0,0,1,1 or 2,2,3,3.
    HVX_Vector select = Q6_V_vsplat_R((x & 1) ? 0x00010302 : 0x02030100);
    for (int j = 0; j < 8; ++j) {
      out[j * 16 + i] = Q6_V_vdelta_VV(higher[j * 16], select);
    }
  }
}
#endif
