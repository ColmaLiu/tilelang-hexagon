#ifndef TL_SD_EGO
#define TL_SD_EGO
// The offline weights put channels inside the nine taps. Pack each pair
// of pixels into adjacent half lanes so no scalar im2col is needed.
template <int Stride>
static inline void sd_ego_windows(half *dst, const half *image, int base,
                                  int start) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int i = 0; i < 64; i += 2) {
    int p = base + i;
    for (int tap = 0; tap < 9; tap++) {
      auto pixel = [&](int r) -> const half * {
        int y = r / (22 / Stride) * Stride + tap / 3 - 1;
        int x = r % (22 / Stride) * Stride + tap % 3 - 1;
        if (r >= 176 / (Stride * Stride) || unsigned(y) >= 8 ||
            unsigned(x) >= 22)
          return nullptr;
        return image + (start + y * 22 + x) * 256;
      };
      auto a = pixel(p), b = pixel(p + 1);
      auto *t = out + (i >> 5) * 1152 + tap * 128 + (i & 31) / 2;
      for (int j = 0; j < 4; j++) {
        auto x = a ? tl_hvx_load<true>(a + 64 * j) : Q6_V_vzero();
        auto y = b ? tl_hvx_load<true>(b + 64 * j) : Q6_V_vzero();
        auto pair = Q6_W_vshuff_VVR(y, x, -2);
        t[j * 32] = Q6_V_lo_W(pair);
        t[j * 32 + 16] = Q6_V_hi_W(pair);
      }
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_ego_pixels(half *out, const half *src, const float *bias, int base) {
  for (int i = 0; i < 64 && base + i < 176; i += 2) {
    auto *p = reinterpret_cast<const HVX_Vector *>(src) + (i >> 5) * 128 +
              (i & 31) / 2;
    for (int j = 0; j < 8; j += 2) {
      auto add = [&](int k) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        auto b = tl_hvx_load<true>(bias + k * 32);
        auto f = tl_hvx_convert_hf_to_sf(p[k * 16]);
        return tl_hvx_convert_sf_to_hf(tl_hvx_add_sf(Q6_V_lo_W(f), b),
                                       tl_hvx_add_sf(Q6_V_hi_W(f), b));
      };
      auto pair = Q6_W_vdeal_VVR(add(j + 1), add(j), -2);
      tl_hvx_store<true>(out + (base + i) * 256 + j * 32, Q6_V_lo_W(pair));
      tl_hvx_store<true>(out + (base + i + 1) * 256 + j * 32, Q6_V_hi_W(pair));
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_ego_mean(float *out, const half *src, const float *bias) {
  for (int j = 0; j < 8; j++) {
    auto sum = Q6_V_vzero();
    auto b = tl_hvx_load<true>(bias + j * 32);
    for (int i = 0; i < 44; i += 2) {
      auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
          src)[(i >> 5) * 128 + j * 16 + (i & 31) / 2]);
      sum = tl_hvx_add_sf(
          sum,
          Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_lo_W(pair), b), Q6_V_vzero()));
      sum = tl_hvx_add_sf(
          sum,
          Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_hi_W(pair), b), Q6_V_vzero()));
    }
    tl_hvx_store<true>(out + 32 * j,
                       tl_hvx_mul_sf(sum, tl_hvx_splat_f(1.f / 44)));
  }
}
#endif
