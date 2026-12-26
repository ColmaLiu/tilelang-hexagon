#ifndef TL_SPARSEDRIVE_ATTENTION_IO
#define TL_SPARSEDRIVE_ATTENTION_IO

static inline void sd_copy_tiles(half *dst, const half *src, int base) {
  auto x = reinterpret_cast<const HVX_Vector *>(src + base * 512);
  auto y = reinterpret_cast<HVX_Vector *>(dst);
  for (int i = 0; i < 512; i++)
    y[i] = x[i];
}

// A decoupled attention input concatenates a feature and its embedding.
// A joined result instead gathers one consecutive pair of lanes per head.
template <bool Join>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_input(half *dst, const float *x, const float *pos, int base,
                   int rows) {
  int stride = (rows + 63) & ~63;
  for (int i = 0; i < 64; i += 2) {
    auto target =
        reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * 256 + (i & 31) / 2;
    for (int j = 0; j < 16; j++) {
      auto read = [&](int r) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        if (r >= rows)
          return Q6_V_vzero();
        if (Join)
          return tl_hvx_load<true>(x + (j / 2 * stride + r) * 64 +
                                   (j % 2) * 32);
        return tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32);
      };
      target[j * 16] =
          tl_hvx_convert_sf_to_hf(read(base + i), read(base + i + 1));
    }
  }
}

// The attention kernel consumes one register of 64 contiguous channels.
// Combine consecutive tiles and separate the two rows in their lane pairs.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_heads(half *dst, const half *x, const float *bias, int base, int rows) {
  int stride = (rows + 63) & ~63;
  for (int h = 0; h < 8; h++) {
    auto output = reinterpret_cast<HVX_Vector *>(dst) + h * stride + base;
    for (int i = 0; i < 64; i += 2) {
      auto narrow = [&](int j) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        auto b = tl_hvx_load<true>(bias + j * 32);
        int ix = (i >> 5) * 256 + (i & 31) / 2 + j * 16;
        auto pair = tl_hvx_convert_hf_to_sf(
            reinterpret_cast<const HVX_Vector *>(x)[ix]);
        return tl_hvx_convert_sf_to_hf(tl_hvx_add_sf(Q6_V_lo_W(pair), b),
                                       tl_hvx_add_sf(Q6_V_hi_W(pair), b));
      };
      auto v = Q6_W_vdeal_VVR(narrow(h * 2 + 1), narrow(h * 2), -2);
      output[i] = base + i < rows ? Q6_V_lo_W(v) : Q6_V_vzero();
      output[i + 1] = base + i + 1 < rows ? Q6_V_hi_W(v) : Q6_V_vzero();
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
