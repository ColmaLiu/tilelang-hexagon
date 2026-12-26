#ifndef TL_SPARSEDRIVE_SHARED_CAMERA
#define TL_SPARSEDRIVE_SHARED_CAMERA
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

// For each point, scale, and group, store exp(camera - max_camera),
// the maximum minus the repeated bias and the sum over cameras.
static inline void sd_camera_terms(float *table, const float *logits,
                                   const float *bias, int points, int worker,
                                   int workers) {
  auto terms = reinterpret_cast<HVX_Vector *>(table);
  for (int t = worker; t < points; t += workers) {
    HVX_Vector v[6];
    auto peak = tl_hvx_splat_f(-3e38f);
    for (int c = 0; c < 6; c++) {
      v[c] = tl_hvx_load<true>(logits + (c * points + t) * 32);
      peak = Q6_Vsf_vmax_VsfVsf(peak, v[c]);
    }
    auto sum = Q6_V_vzero();
    for (int c = 0; c < 6; c++) {
      auto e = tl_hvx_exp_vsf(tl_hvx_sub_sf(v[c], peak));
      terms[(2 + c) * points + t] = e;
      sum = tl_hvx_add_sf(sum, e);
    }
    terms[t] = tl_hvx_sub_sf(peak, tl_hvx_load<true>(bias + t * 32));
    terms[points + t] = sum;
  }
}

static inline void sd_weight_row(float *out, const float *features,
                                 const float *table, float *scratch, int p) {
  auto q = reinterpret_cast<HVX_Vector *>(scratch);
  auto terms = reinterpret_cast<const HVX_Vector *>(table);
  auto peak = tl_hvx_splat_f(-3e38f);
  for (int t = 0; t < p; t++) {
    q[t] = tl_hvx_add_sf(tl_hvx_load<true>(features + t * 32), terms[t]);
    peak = Q6_Vsf_vmax_VsfVsf(peak, q[t]);
  }
  for (int i = 64; i >= 32; i /= 2)
    peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, i));
  auto sum = Q6_V_vzero();
  for (int t = 0; t < p; t++) {
    q[t] = tl_hvx_exp_vsf(tl_hvx_sub_sf(q[t], peak));
    sum = tl_hvx_add_sf(sum, tl_hvx_mul_sf(q[t], terms[p + t]));
  }
  for (int i = 64; i >= 32; i /= 2)
    sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, i));
  auto inv = tl_hvx_recip_vsf(sum);
  for (int t = 0; t < p; t++)
    q[t] = tl_hvx_mul_sf(q[t], inv);
  for (int c = 0; c < 6; c++) {
    auto z = table + (2 + c) * p * 32;
    int j = 0;
    for (; j + 4 <= p; j += 4) {
      auto read = [&](int i) {
        int k = (i * p + j) * 8;
        return tl_hvx_mul_sf(tl_hvx_loadu(scratch + k), tl_hvx_loadu(z + k));
      };
      auto ab = Q6_W_vshuff_VVR(read(1), read(0), -32);
      auto cd = Q6_W_vshuff_VVR(read(3), read(2), -32);
      auto xy = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), -64);
      auto zw = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), -64);
      auto write = [&](int i, HVX_Vector v) {
        tl_hvx_store<true>(out + ((j + i) * 6 + c) * 32, v);
      };
      write(0, Q6_V_lo_W(xy));
      write(1, Q6_V_hi_W(xy));
      write(2, Q6_V_lo_W(zw));
      write(3, Q6_V_hi_W(zw));
    }
    for (; j < p; j++) {
      alignas(128) float a[32], b[32];
      for (int i = 0; i < 4; i++) {
        __builtin_memcpy(a + i * 8, scratch + (i * p + j) * 8, 32);
        __builtin_memcpy(b + i * 8, z + (i * p + j) * 8, 32);
      }
      tl_hvx_store<true>(
          out + (j * 6 + c) * 32,
          tl_hvx_mul_sf(tl_hvx_load<true>(a), tl_hvx_load<true>(b)));
    }
  }
}
#endif
