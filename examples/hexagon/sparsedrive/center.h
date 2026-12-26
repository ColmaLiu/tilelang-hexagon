#ifndef TL_SPARSEDRIVE_CENTER
#define TL_SPARSEDRIVE_CENTER
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

// Both banks project old positions across gaps even when insertion is
// disabled. Bound the first matrix product with an exact power of two.
template <int Count> static inline float sd_position_scale(const float *x) {
  float scale = 1.f;
  for (int i = 0; i < Count; i++) {
    float v = __builtin_fabsf(x[i]);
    while (v > 1024.f * scale && scale < 0x1p110f)
      scale *= 2.f;
  }
  return scale;
}

#endif
