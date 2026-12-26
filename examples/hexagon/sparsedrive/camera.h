#ifndef TL_SPARSEDRIVE_CAMERA
#define TL_SPARSEDRIVE_CAMERA
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

// Each projection already contains the bias. Remove one copy before
// broadcasting the six camera contributions over all candidate rows.
static inline void sd_distribution(float *out, const float *features,
                                   const float *camera, const float *bias,
                                   float *scratch, int p) {
  auto tmp = reinterpret_cast<HVX_Vector *>(scratch);
  int steps = 6 * p;
  auto peak = tl_hvx_splat_f(-3e38f);
  for (int c = 0; c < 6; c++) {
    for (int j = 0; j < p; j++) {
      int t = c * p + j;
      auto v = tl_hvx_add_sf(tl_hvx_load<true>(features + j * 32),
                             tl_hvx_sub_sf(tl_hvx_load<true>(camera + t * 32),
                                           tl_hvx_load<true>(bias + j * 32)));
      tmp[t] = v;
      peak = Q6_Vsf_vmax_VsfVsf(peak, v);
    }
  }
  for (int i = 64; i >= 32; i /= 2)
    peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, i));
  auto sum = Q6_V_vzero();
  for (int i = 0; i < steps; i++) {
    tmp[i] = tl_hvx_exp_vsf(tl_hvx_sub_sf(tmp[i], peak));
    sum = tl_hvx_add_sf(sum, tmp[i]);
  }
  for (int i = 64; i >= 32; i /= 2)
    sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, i));
  auto scale = tl_hvx_recip_vsf(sum);
  for (int i = 0; i < steps; i++)
    tmp[i] = tl_hvx_mul_sf(tmp[i], scale);

  // Transpose four points and four camera-level pairs per iteration.
  auto data = reinterpret_cast<const float *>(tmp);
  for (int k = 0; k < 24; k += 4) {
    int j = 0;
    for (; j + 4 <= p; j += 4) {
      auto read = [&](int i) {
        return tl_hvx_loadu(data + ((k + i) * p + j) * 8);
      };
      auto ab = Q6_W_vshuff_VVR(read(1), read(0), -32);
      auto cd = Q6_W_vshuff_VVR(read(3), read(2), -32);
      auto xy = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), -64);
      auto zw = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), -64);
      auto write = [&](int i, HVX_Vector v) {
        tl_hvx_store<true>(out + ((j + i) * 24 + k) * 8, v);
      };
      write(0, Q6_V_lo_W(xy));
      write(1, Q6_V_hi_W(xy));
      write(2, Q6_V_lo_W(zw));
      write(3, Q6_V_hi_W(zw));
    }
    for (; j < p; j++)
      for (int i = k; i < k + 4; i++)
        __builtin_memcpy(out + (j * 24 + i) * 8, data + (i * p + j) * 8, 32);
  }
}

static inline void sd_factors(float *out, const float *x, const float *pos,
                              const float *camera, int rows, int worker,
                              int workers) {
  for (int r = worker; r < rows + 6; r += workers) {
    for (int j = 0; j < 256; j += 32) {
      int i = r * 256 + j;
      auto v = r < rows ? tl_hvx_add_sf(tl_hvx_load<true>(x + i),
                                        tl_hvx_load<true>(pos + i))
                        : tl_hvx_load<true>(camera + i - rows * 256);
      tl_hvx_store<true>(out + i, v);
    }
  }
}
#endif
