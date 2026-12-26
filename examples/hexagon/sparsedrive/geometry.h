#ifndef TL_SPARSEDRIVE_GEOMETRY
#define TL_SPARSEDRIVE_GEOMETRY

// The short projections start from a 3x4 camera matrix or 20 map points.
// Pack two rows at once, zero extending the reduction axis to the tiled width.
template <int Stride>
static inline void sd_embed_rows(half *dst, const float *x, int base,
                                 int rows) {
  constexpr int count = Stride == 16 ? 12 : 40;
  for (int i = 0; i < 64; i += 2) {
    auto out =
        reinterpret_cast<HVX_Vector *>(dst) + (i / 32) * 64 + (i % 32) / 2;
    for (int j = 0; j < 4; j++)
      out[j * 16] = Q6_V_vzero();
    for (int t = 0; t < 2; t++) {
      int r = base + i + t;
      if (r < rows) {
        for (int j = 0; j < count; j++) {
          reinterpret_cast<half *>(out + 16 * (j / 32))[2 * (j % 32) + t] =
              half(x[r * Stride + j]);
        }
      }
    }
  }
}

template <int Points>
static inline void sd_project_points(float *dst, float *tile,
                                     const float *anchor, const float *prior,
                                     const float *bias, int base, int rows) {
  constexpr int n = Points == 13 ? 64 : 640;
  constexpr int width = Points == 13 ? 11 : 40;
  for (int i = 0; i < 64 && base + i < rows; i++) {
    auto x = tile + i * n;
    for (int j = 0; j < n; j += 32)
      tl_hvx_store<true>(x + j, tl_hvx_add_sf(tl_hvx_load<true>(x + j),
                                              tl_hvx_load<true>(bias + j)));
    sd_points(dst + (base + i) * Points * 3, anchor + (base + i) * width, x,
              prior, Points);
  }
}
#endif
#ifndef TL_SPARSEDRIVE_EMBED_LAYER
#define TL_SPARSEDRIVE_EMBED_LAYER
static inline void sd_embed_layer(half *z, float *out, const half *tile,
                                  const float *params, int base, int rows,
                                  int layer) {
  sd_anchor_layer<256>(z, out, tile, nullptr, params, base, rows, 64, layer,
                       layer);
}
#endif
