#ifndef TL_SD_MOTION_MODES
#define TL_SD_MOTION_MODES

// Six destinations share a detection's class and heading. Only two rows
// of trigonometric features are live before packing them into HMX tiles.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_mode_tiles(half *dst, const float *prior, const float *inv, const float *cls,
              const float *box, int base, int rows) {
  const float *p = prior;
  float co = 1, si = 0;
  alignas(128) float wave[2][256];
  auto out = reinterpret_cast<HVX_Vector *>(dst);
  for (int i = 0; i < 64; i += 2) {
    int r = base + i;
    if (r < rows) {
      if (rows != 18 && (i == 0 || r % 6 == 0)) {
        auto a = box + (r / 6) * 11;
        float angle = atan2f(a[6], a[7]);
        co = cosf(angle);
        si = sinf(angle);
        p = prior + sd_argmax(cls + 10 * (r / 6), 10) * 12;
      }
      for (int t = 0; t < 2; t++) {
        auto xy = p + 2 * (rows == 18 ? r + t : r % 6 + t);
        float x = xy[0] * co - xy[1] * si, y = xy[0] * si + xy[1] * co;
        sd_wave<true>(wave[t], inv, 6.283185307179586f * y);
        sd_wave<true>(wave[t] + 128, inv, 6.283185307179586f * x);
      }
    }
    for (int j = 0; j < 8; j++)
      out[(i >> 5) * 128 + j * 16 + (i & 31) / 2] =
          r < rows
              ? tl_hvx_convert_sf_to_hf(tl_hvx_load<true>(wave[0] + j * 32),
                                        tl_hvx_load<true>(wave[1] + j * 32))
              : Q6_V_vzero();
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_mode_skip(half *dst, const half *src, const float *params,
             const float *features, int base, int rows) {
  for (int i = 0; i < 64; i += 2) {
    int r = base + i;
    auto f = features + (r < rows && rows != 18 ? r / 6 : 900) * 256;
    for (int j = 0; j < 8; j++) {
      int at = (i >> 5) * 128 + j * 16 + (i & 31) / 2;
      auto v = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(src)[at]);
      auto b = tl_hvx_load<true>(params + 768 + j * 32);
      auto skip = tl_hvx_load<true>(f + j * 32);
      auto add = [&](HVX_Vector x) TL_HEXAGON_IEEE_ARITHMETIC {
        return tl_hvx_add_sf(tl_hvx_add_sf(x, b), skip);
      };
      reinterpret_cast<HVX_Vector *>(dst)[at] =
          tl_hvx_convert_sf_to_hf(add(Q6_V_lo_W(v)), add(Q6_V_hi_W(v)));
    }
  }
}
#endif
