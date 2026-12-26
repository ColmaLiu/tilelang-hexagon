#ifndef TL_SPARSEDRIVE_REFINEMENT
#define TL_SPARSEDRIVE_REFINEMENT

static inline void sd_next_layer(half *dst, const half *src,
                                 const float *params, int layer, int norm) {
  auto bias = params + layer * 768;
  for (int i = 0; i < 64; i += 2) {
    HVX_Vector rows[2][8];
    auto base = (i >> 5) * 128 + (i & 31) / 2;
    for (int j = 0; j < 8; j++) {
      auto pair = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(src)[base + j * 16]);
      auto b = tl_hvx_load<true>(bias + j * 32);
      rows[0][j] =
          Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_lo_W(pair), b), Q6_V_vzero());
      rows[1][j] =
          Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_hi_W(pair), b), Q6_V_vzero());
    }
    if (norm)
      for (int t = 0; t < 2; t++)
        sd_normalize<256>(rows[t], bias + 256, bias + 512);
    for (int j = 0; j < 8; j++)
      reinterpret_cast<HVX_Vector *>(dst)[base + j * 16] =
          tl_hvx_convert_sf_to_hf(rows[0][j], rows[1][j]);
  }
}

static inline void sd_prediction(float *out, const half *src, const float *bias,
                                 int base, int rows, int width) {
  for (int i = 0; i < 64 && base + i < rows; i += 2) {
    for (int j = 0; j < width; j += 32) {
      auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
          src)[(i >> 5) * 32 + (i & 31) / 2 + j / 2]);
      auto b = tl_hvx_load<true>(bias + j);
      auto store = [&](HVX_Vector x, int r) {
        tl_hvx_store_bytes(out + r * width + j, tl_hvx_add_sf(x, b),
                           4 * (width - j < 32 ? width - j : 32));
      };
      store(Q6_V_lo_W(pair), base + i);
      if (base + i + 1 < rows)
        store(Q6_V_hi_W(pair), base + i + 1);
    }
  }
}
#endif
