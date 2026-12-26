#ifndef TL_SPARSEDRIVE_ATTENTION_IO
#define TL_SPARSEDRIVE_ATTENTION_IO

// A decoupled attention input concatenates a feature and its embedding.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_input(half *dst, const float *x, const float *pos, int base,
                   int rows) {
  for (int i = 0; i < 64; i += 2) {
    auto target =
        reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * 256 + (i & 31) / 2;
    for (int j = 0; j < 16; j++) {
      auto read = [&](int r) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        if (r >= rows)
          return Q6_V_vzero();
        return tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32);
      };
      target[j * 16] =
          tl_hvx_convert_sf_to_hf(read(base + i), read(base + i + 1));
    }
  }
}

template <bool Residual>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_bias(half *dst, const float *bias, const float *x,
                  const float *pos, int base, int rows) {
  for (int j = 0; j < 16; j++) {
    auto b = tl_hvx_load<true>(bias + j * 32);
    for (int i = 0; i < 64; i += 2) {
      auto p = reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * 256 +
               (i & 31) / 2 + j * 16;
      auto pair = tl_hvx_convert_hf_to_sf(*p);
      auto add = [&](HVX_Vector v, int r)
                     TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        auto z = tl_hvx_add_sf(v, b);
        if (Residual && r < rows)
          z = tl_hvx_add_sf(
              z, tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32));
        return z;
      };
      *p = tl_hvx_convert_sf_to_hf(add(Q6_V_lo_W(pair), base + i),
                                   add(Q6_V_hi_W(pair), base + i + 1));
    }
  }
}
#endif
