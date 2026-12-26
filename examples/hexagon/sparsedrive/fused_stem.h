#ifndef TL_SD_STEM
#define TL_SD_STEM
#include <tl_templates/hexagon/hvx_lanes.h>

// Each pair of pixels needs nine RGB pixels from the source row. The two
// 42-byte windows overlap by 30 bytes and interleave into 84 bytes.
static inline HVX_Vector sd_row_pair(const half *image, int y, int x) {
  if (unsigned(y) >= 256)
    return Q6_V_vzero();
  const half *row = image + y * 704 * 3;
  HVX_Vector v;
  if (x < 0) {
    v = Q6_V_vror_VR(tl_hvx_load_bytes(row, 36), 110);
    v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(18), Q6_V_vzero(), v);
  } else if (x == 697) {
    v = tl_hvx_load_bytes(row + 697 * 3, 42);
    v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(42), v, Q6_V_vzero());
  } else {
    v = tl_hvx_load_bytes(row + x * 3, 54);
  }
  return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v, 12), v, -2));
}

// Concatenate 7 x 84 bytes into five 128-byte Crouton vectors. The last
// 52 bytes multiply the zero columns of the padded filter.
static inline void sd_stem_pack(half *a, const half *image, int row) {
  int y = 2 * row - 3;
  for (int pair = 0; pair < 176; ++pair) {
    int x = pair * 4 - 3;
    auto *dst = reinterpret_cast<HVX_Vector *>(a) + pair / 16 * 80 + pair % 16;
    HVX_Vector r0 = sd_row_pair(image, y, x);
    HVX_Vector r1 = Q6_V_vror_VR(sd_row_pair(image, y + 1, x), 44);
    HVX_Vector r2 = Q6_V_vror_VR(sd_row_pair(image, y + 2, x), 88);
    HVX_Vector r3 = Q6_V_vror_VR(sd_row_pair(image, y + 3, x), 4);
    HVX_Vector r4 = Q6_V_vror_VR(sd_row_pair(image, y + 4, x), 48);
    HVX_Vector r5 = Q6_V_vror_VR(sd_row_pair(image, y + 5, x), 92);
    HVX_Vector r6 = Q6_V_vror_VR(sd_row_pair(image, y + 6, x), 8);
    dst[0] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(84), r0, r1);
    dst[16] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(124),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(40), r1, r2), r3);
    dst[32] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(80), r3, r4);
    dst[48] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(120),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(36), r4, r5), r6);
    dst[64] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(76), r6, Q6_V_vzero());
  }
}

// Three rows are live. Max is independent of ring order. The values are
// finite ReLU outputs, so unsigned half bits have the same ordering.
static inline void sd_ring_pool(half *out, const half *ring) {
  auto *v = reinterpret_cast<const HVX_Vector *>(ring);
  for (int x = 0; x < 176; ++x) {
    HVX_Vector best = Q6_V_vzero();
#pragma clang loop unroll(full)
    for (int r = 0; r < 3; ++r) {
      const HVX_Vector *row = v + r * 352 + 2 * x;
      if (x)
        best = Q6_Vuh_vmax_VuhVuh(best, row[-1]);
      best = Q6_Vuh_vmax_VuhVuh(best, row[0]);
      best = Q6_Vuh_vmax_VuhVuh(best, row[1]);
    }
    tl_hvx_store<true>(out + 64 * x, best);
  }
}
// Interleave four adjacent RGB stem outputs directly into an HMX tile.
static inline void sd_pool_tiles(uint8_t *dst, const uint8_t *src, int row) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  for (int x = 0; x < 44; ++x) {
    int g = row * 44 + x;
    int offset = g / 16 * 32 + g % 16;
    HVX_VectorPair pairs = Q6_W_vshuff_VVR(in[2 * x + 1], in[2 * x], -1);
    HVX_VectorPair tiles =
        Q6_W_vshuff_VVR(Q6_V_hi_W(pairs), Q6_V_lo_W(pairs), -1);
    out[offset] = Q6_V_lo_W(tiles);
    out[offset + 16] = Q6_V_hi_W(tiles);
  }
}
#endif
