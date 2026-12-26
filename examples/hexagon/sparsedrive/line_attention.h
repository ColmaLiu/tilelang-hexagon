#ifndef TL_SPARSEDRIVE_LINE_ATTENTION
#define TL_SPARSEDRIVE_LINE_ATTENTION

// Three workers prepare Q, K and V activations. A fourth brings the
// prepacked weights into shared storage.
static inline void sd_line_input(half *dst, const float *q, const float *pos,
                                 const float *k, const float *kp, int keys,
                                 int worker) {
  if (worker >= 3)
    return;
  const float *x = worker ? k : q;
  const float *y = worker ? kp : pos;
  int rows = worker ? keys : 100;
  for (int i = 0; i < 128; i += 2) {
    auto out = reinterpret_cast<HVX_Vector *>(dst) + worker * 512 +
               (i / 32) * 128 + (i & 31) / 2;
    for (int j = 0; j < 256; j += 32) {
      auto read = [&](int r) -> HVX_Vector {
        if (r >= rows)
          return Q6_V_vzero();
        auto a = tl_hvx_load<true>(x + r * 256 + j);
        return worker == 2
                   ? a
                   : tl_hvx_add_sf(a, tl_hvx_load<true>(y + r * 256 + j));
      };
      out[j / 2] = tl_hvx_convert_sf_to_hf(read(i), read(i + 1));
    }
  }
}

static inline void sd_line_narrow(half *dst, const float *tile,
                                  const float *bias, int head) {
  auto b = tl_hvx_load<true>(bias + head * 32);
  for (int i = 0; i < 128; i += 2) {
    auto a = tl_hvx_add_sf(tl_hvx_load<true>(tile + i * 32), b);
    auto c = tl_hvx_add_sf(tl_hvx_load<true>(tile + i * 32 + 32), b);
    auto v = tl_hvx_convert_sf_to_hf(a, c);
    tl_hvx_store<true>(dst + i * 32, Q6_Vh_vdeal_Vh(v));
  }
}

static inline void sd_line_merge(half *dst, const float *x, const float *scale,
                                 int h) {
  for (int i = 0; i < 128; i += 2) {
    auto a =
        tl_hvx_mul_sf(tl_hvx_load<true>(x + i * 32), tl_hvx_splat_f(scale[i]));
    auto b = tl_hvx_mul_sf(tl_hvx_load<true>(x + i * 32 + 32),
                           tl_hvx_splat_f(scale[i + 1]));
    reinterpret_cast<HVX_Vector *>(
        dst)[(i / 32) * 128 + (i & 31) / 2 + h * 16] =
        tl_hvx_convert_sf_to_hf(a, b);
  }
}
#endif
