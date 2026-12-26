#ifndef TL_SPARSEDRIVE_CENTER
#define TL_SPARSEDRIVE_CENTER
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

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

#endif
