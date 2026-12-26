#ifndef TL_SPARSEDRIVE_NORMALIZED_MERGE
#define TL_SPARSEDRIVE_NORMALIZED_MERGE

// The self-attention block always consumes this normalized row next.
static inline void sd_normalized_merge(float *out, const half *tile,
                                       const float *params, int base,
                                       int rows) {
  for (int i = 0; i < 64 && base + i < rows; i += 2) {
    HVX_Vector v[2][8];
    for (int j = 0; j < 8; j++) {
      auto b = tl_hvx_load<true>(params + j * 32);
      auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
          tile)[(i / 32) * 128 + (i % 32) / 2 + j * 16]);
      v[0][j] = tl_hvx_add_sf(Q6_V_lo_W(pair), b);
      v[1][j] = tl_hvx_add_sf(Q6_V_hi_W(pair), b);
    }
    for (int t = 0; t < 2 && base + i + t < rows; t++) {
      sd_normalize<256>(v[t], params + 256, params + 512);
      for (int j = 0; j < 8; j++)
        tl_hvx_store<true>(out + (base + i + t) * 256 + j * 32, v[t][j]);
    }
  }
}
#endif
