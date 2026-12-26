#ifndef TL_SPARSEDRIVE_GEOMETRY
#define TL_SPARSEDRIVE_GEOMETRY

// The short projections start from a 3x4 camera matrix or 20 map points.
// Pack two rows at once, zero extending the reduction axis to the tiled width.
template <int Stride>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_embed_rows(half *dst, float *scales, const float *x, int base, int rows) {
  constexpr int count = Stride == 16 ? 12 : 40;
  for (int i = 0; i < 64; i += 2) {
    auto out =
        reinterpret_cast<HVX_Vector *>(dst) + (i / 32) * 64 + (i % 32) / 2;
    float scale[2] = {1.f, 1.f};
    if constexpr (Stride == 40) {
      for (int t = 0; t < 2; t++) {
        int r = base + i + t;
        if (r < rows)
          scale[t] = sd_position_scale<40>(x + r * Stride);
        tl_hvx_store<true>(scales + (i + t) * 32, tl_hvx_splat_f(scale[t]));
      }
    }
    for (int j = 0; j < 4; j++) {
      auto read = [&](int r) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        int left = count - j * 32;
        if (r >= rows || left <= 0)
          return Q6_V_vzero();
        auto src = x + r * Stride + j * 32;
        auto v = left >= 32 ? tl_hvx_loadu(src)
                            : Q6_V_vmux_QVV(Q6_Q_vsetq_R(left * 4),
                                            tl_hvx_load_bytes(src, left * 4),
                                            Q6_V_vzero());
        if constexpr (Stride == 40) {
          float s = scale[r - base - i];
          if (s > 1.f)
            v = tl_hvx_mul_sf(v, tl_hvx_splat_f(1.f / s));
        }
        return v;
      };
      out[j * 16] = tl_hvx_convert_sf_to_hf(read(base + i), read(base + i + 1));
    }
  }
}

// Each of the 20 line anchors gives 15 pairs of offsets. Interleave one
// height for every pair, repeating each of the five heights three times.
static inline void sd_line_points(float *dst, const float *anchor,
                                  const float *offset, const float *bias,
                                  HVX_Vector heights) {
  for (int j = 0; j < 20; j++) {
    auto a = tl_hvx_splat_f(anchor[2 * j]);
    auto b = tl_hvx_splat_f(anchor[2 * j + 1]);
    auto ab = Q6_V_lo_W(Q6_W_vshuff_VVR(b, a, -4));
    auto z = tl_hvx_add_sf(tl_hvx_loadu(offset + 30 * j),
                           tl_hvx_loadu(bias + 30 * j));
    auto xy = tl_hvx_add_sf(z, ab);
    auto lo = __builtin_shufflevector(
        xy, heights, 0, 1, 32, 2, 3, 33, 4, 5, 34, 6, 7, 35, 8, 9, 36, 10, 11,
        37, 12, 13, 38, 14, 15, 39, 16, 17, 40, 18, 19, 41, 20, 21);
    auto hi = __builtin_shufflevector(
        xy, heights, 42, 22, 23, 43, 24, 25, 44, 26, 27, 45, 28, 29, 46, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    tl_hvx_storeu(dst + 45 * j, lo);
    tl_hvx_store_bytes(dst + 45 * j + 32, hi, 13 * 4);
  }
}

template <int Points>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_project_points(float *dst, float *tile, const float *anchor,
                  const float *prior, const float *bias, int base, int rows) {
  if constexpr (Points == 300) {
    alignas(128) float heights[32] = {};
    for (int j = 0; j < 15; j++)
      heights[j] = prior[j / 3];
    auto h = tl_hvx_load<true>(heights);
    for (int i = 0; i < 64 && base + i < rows; i++)
      sd_line_points(dst + (base + i) * 900, anchor + (base + i) * 40,
                     tile + i * 640, bias, h);
  } else {
    for (int i = 0; i < 64 && base + i < rows; i++) {
      alignas(128) float offsets[32];
      // All six learned XYZ offsets fit in a single vector.
      auto x = tl_hvx_add_sf(tl_hvx_load<true>(tile + i * 64),
                             tl_hvx_load<true>(bias));
      tl_hvx_store<true>(
          offsets, tl_hvx_sub_sf(tl_hvx_sigmoid_vsf(x), tl_hvx_splat_f(.5f)));
      sd_points(dst + (base + i) * 39, anchor + (base + i) * 11, offsets,
                prior);
    }
  }
}

template <int Stride>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_embed_layer(half *z, float *out, const half *tile, const float *scales,
               const float *params, int base, int rows, int layer) {
  sd_anchor_layer<256>(z, out, tile, Stride == 40 ? scales : nullptr, params,
                       base, rows, 64, layer, layer);
}
#endif
