#ifndef TL_SPARSEDRIVE_CAMERA
#define TL_SPARSEDRIVE_CAMERA
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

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
