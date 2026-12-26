#ifndef TL_SPARSEDRIVE_REFINEMENT
#define TL_SPARSEDRIVE_REFINEMENT

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_next_layer(half *dst, const half *src, const float *params, int layer,
              int norm) {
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

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_prediction(float *out, const half *src, const float *bias, int base,
              int rows, int width) {
  for (int i = 0; i < 64 && base + i < rows; i += 2) {
    for (int j = 0; j < width; j += 32) {
      auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
          src)[(i >> 5) * 32 + (i & 31) / 2 + j / 2]);
      auto b = tl_hvx_load<true>(bias + j);
      auto store = [&](HVX_Vector x, int r) TL_HEXAGON_IEEE_ARITHMETIC -> void {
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
#ifndef TL_SPARSEDRIVE_BOX_PREDICTION
#define TL_SPARSEDRIVE_BOX_PREDICTION

static inline void sd_copy_features(half *dst, const half *src) {
  for (int i = 0; i < 256; i++)
    reinterpret_cast<HVX_Vector *>(dst)[i] =
        reinterpret_cast<const HVX_Vector *>(src)[i];
}

// Geometry and quality see the embedded object. Classification sees the
// feature alone. Both products consume interleaved pairs of half rows.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_box_inputs(half *dst, half *sum, const float *x, const float *pos,
              int base) {
  for (int i = 0; i < 64; i += 2) {
    for (int j = 0; j < 256; j += 32) {
      int target = (i / 32) * 128 + (i % 32) / 2 + j / 2;
      int off = (base + i) * 256 + j;
      auto a = base + i < 900 ? tl_hvx_load<true>(x + off) : Q6_V_vzero();
      auto b = base + i < 900 ? tl_hvx_load<true>(x + off + 256) : Q6_V_vzero();
      reinterpret_cast<HVX_Vector *>(dst)[target] =
          tl_hvx_convert_sf_to_hf(a, b);
      if (base + i < 900) {
        a = tl_hvx_add_sf(a, tl_hvx_load<true>(pos + off));
        b = tl_hvx_add_sf(b, tl_hvx_load<true>(pos + off + 256));
      }
      reinterpret_cast<HVX_Vector *>(sum)[target] =
          tl_hvx_convert_sf_to_hf(a, b);
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_box_output(float *out, const half *src, const float *bias,
              const float *anchor, const float *scale, const float *pose,
              int base) {
  alignas(128) float values[32];
  auto b = tl_hvx_load<true>(bias);
  auto g = tl_hvx_load_bytes(scale, 11 * 4);
  for (int i = 0; i < 64 && base + i < 900; i += 2) {
    auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
        src)[(i / 32) * 32 + (i % 32) / 2]);
    for (int t = 0; t < 2; t++) {
      int r = base + i + t;
      auto v = tl_hvx_add_sf(t ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair), b);
      tl_hvx_store<true>(values, tl_hvx_mul_sf(v, g));
      for (int j = 0; j < 11; j++)
        out[11 * r + j] =
            anchor[11 * r + j] + (j >= 8 ? values[j] / pose[17] : values[j]);
    }
  }
}
#endif
