#ifndef TL_SD_RGB8
#define TL_SD_RGB8
#include <tl_templates/hexagon/hvx_lanes.h>

// Four stride-two windows share thirteen RGB pixels of a row. Interleave
// byte pairs at distance twelve, then pairs at distance six.
static inline HVX_Vector sd_rgb4(const uint8_t *rgb, int r, int x, int zero) {
  HVX_Vector fill = Q6_Vb_vsplat_R(zero);
  if (unsigned(r) >= 256)
    return fill;
  const uint8_t *p = rgb + r * 704 * 3;
  HVX_Vector v;
  if (x < 0) {
    v = Q6_V_vror_VR(tl_hvx_load_bytes(p, 30), 119);
    v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(9), fill, v);
  } else if (x == 693) {
    v = tl_hvx_load_bytes(p + x * 3, 33);
    v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(33), v, fill);
  } else {
    v = tl_hvx_load_bytes(p + x * 3, 39);
  }
  auto pair = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v, 12), v, -1));
  return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(pair, 12), pair, -1));
}

static inline void sd_stem8_pack(uint8_t *a, const uint8_t *rgb, int row,
                                 int tile, int zero) {
  int y = row * 2 - 3;
  for (int i = 0; i < 16; ++i) {
    int x = (tile * 16 + i) * 8 - 3;
    auto *dst = reinterpret_cast<HVX_Vector *>(a) + i;
    if (x >= 704) {
      for (int j = 0; j < 5; ++j)
        dst[16 * j] = Q6_V_vzero();
      continue;
    }
    HVX_Vector r0 = sd_rgb4(rgb, y, x, zero);
    HVX_Vector r1 = Q6_V_vror_VR(sd_rgb4(rgb, y + 1, x, zero), 44);
    HVX_Vector r2 = Q6_V_vror_VR(sd_rgb4(rgb, y + 2, x, zero), 88);
    HVX_Vector r3 = Q6_V_vror_VR(sd_rgb4(rgb, y + 3, x, zero), 4);
    HVX_Vector r4 = Q6_V_vror_VR(sd_rgb4(rgb, y + 4, x, zero), 48);
    HVX_Vector r5 = Q6_V_vror_VR(sd_rgb4(rgb, y + 5, x, zero), 92);
    HVX_Vector r6 = Q6_V_vror_VR(sd_rgb4(rgb, y + 6, x, zero), 8);
    dst[0] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(84), r0, r1);
    dst[16] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(124),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(40), r1, r2), r3);
    dst[32] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(80), r3, r4);
    dst[48] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(120),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(36), r4, r5), r6);
    dst[64] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(76), r6, Q6_V_vzero());
  }
}

static inline HVX_Vector sd_pool_column(const HVX_Vector *src, int group,
                                        int panel) {
  auto *v = sd_group(src, group, 64) + 16 * panel;
  return Q6_Vub_vmax_VubVub(v[0], Q6_Vub_vmax_VubVub(v[192], v[384]));
}

static inline void sd_stem8_pool(uint8_t *dst, const uint8_t *ring, int row) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(ring);
  for (int j = 0; j < 2; ++j) {
    HVX_Vector prev = Q6_V_vzero();
    for (int i = 0; i < 44; ++i) {
      int group = row * 44 + i;
      HVX_Vector a = sd_pool_column(in, i * 2, j);
      HVX_Vector b = sd_pool_column(in, i * 2 + 1, j);
      auto left_a =
          Q6_V_vor_VV(Q6_Vw_vasl_VwR(a, 8), Q6_Vuw_vlsr_VuwR(prev, 24));
      auto left_b = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b, 8), Q6_Vuw_vlsr_VuwR(a, 24));
      auto pa = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(a, left_a),
                                   Q6_Vuw_vlsr_VuwR(a, 8));
      auto pb = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(b, left_b),
                                   Q6_Vuw_vlsr_VuwR(b, 8));
      out[group / 16 * 32 + 16 * j + group % 16] = sd_even(pa, pb);
      prev = b;
    }
  }
}
#endif
