#ifndef TL_SPARSEDRIVE_LINEAR
#define TL_SPARSEDRIVE_LINEAR
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

static inline void sd_weight(half *dst, const half *w, int col, int k) {
  __builtin_memcpy(dst, w + col * k, 64 * k * 2);
}

TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector sd_half(HVX_Vector a,
                                                            HVX_Vector b) {
  HVX_VectorPair t = Q6_W_vdeal_VVR(b, a, -4);
  return tl_hvx_convert_sf_to_hf(Q6_V_lo_W(t), Q6_V_hi_W(t));
}

// The bank projects old box centers across long gaps even when insertion
// is disabled. Use exact powers of two to bound the first matrix product.
static inline float sd_center_scale(const float *x) {
  float scale = 1.f;
  for (int i = 0; i < 3; i++) {
    float v = __builtin_fabsf(x[i]);
    while (v > 1024.f * scale && scale < 0x1p110f)
      scale *= 2.f;
  }
  return scale;
}

// The prepared tensors have padded output and reduction axes. Keep live
// activations compact, including the short inputs of the anchor encoders.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_input(half *dst, const float *src, int base, int rows, int stride,
         int offset, int width, int k, int flags) {
  for (int i = 0; i < 64; i++) {
    auto out = dst + i * k;
    int j = 0;
    if (i + base < rows) {
      auto in = src + (base + i) * stride + offset;
      for (; j + 64 <= width; j += 64)
        tl_hvx_store<true>(
            out + j, sd_half(tl_hvx_loadu(in + j), tl_hvx_loadu(in + j + 32)));
      if (j < width) {
        alignas(128) float tmp[64] = {};
        __builtin_memcpy(tmp, in + j, (width - j) * 4);
        if (flags & 4) {
          float scale = sd_center_scale(in);
          for (int t = 0; t < 3; t++)
            tmp[t] /= scale;
        }
        tl_hvx_store<true>(out + j, sd_half(tl_hvx_load<true>(tmp),
                                            tl_hvx_load<true>(tmp + 32)));
        j += 64;
      }
    }
    for (; j < k; j += 64)
      tl_hvx_store<true>(out + j, Q6_V_vzero());
  }
}

static inline void sd_output(float *dst, const float *acc, const float *bias,
                             const float *skip, int base, int col, int rows,
                             int width, int flags) {
  for (int i = 0; i < 64 && i + base < rows; i++) {
    int ix = (base + i) * width + col;
    auto scale = tl_hvx_splat_f(
        flags & 4 ? sd_center_scale(skip + (base + i) * 11) : 1.f);
    for (int j = 0; j < 64 && col + j < width; j += 32) {
      auto product = tl_hvx_load<true>(acc + i * 64 + j);
      if (flags & 4)
        product = tl_hvx_mul_sf(product, scale);
      auto x = tl_hvx_add_sf(product, tl_hvx_load<true>(bias + col + j));
      if (flags & 1)
        x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vzero());
      if (flags & 2)
        x = tl_hvx_add_sf(x, tl_hvx_loadu(skip + ix + j));
      int left = width - col - j;
      if (left < 32)
        tl_hvx_store_bytes(dst + ix + j, x, 4 * left);
      else
        tl_hvx_storeu(dst + ix + j, x);
    }
  }
}
#endif
