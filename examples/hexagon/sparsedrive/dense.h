#ifndef TL_SPARSEDRIVE_DENSE
#define TL_SPARSEDRIVE_DENSE
#include <tl_templates/hexagon/crouton.h>
#include <tl_templates/hexagon/hvx_math.h>

// One HVX register holds two rows of 32 channels in lane pairs.
// Rounding directly into the activation layout avoids a second transpose.
template <int K>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_load(half *out, const float *input, int base, int rows, int m) {
  for (int i = 0; i < m; i += 2) {
    int r = base + i;
    auto dest =
        reinterpret_cast<HVX_Vector *>(out) + (i >> 5) * (K / 2) + (i & 31) / 2;
    for (int j = 0; j < K; j += 32) {
      auto a = r < rows ? tl_hvx_load<true>(input + r * K + j) : Q6_V_vzero();
      auto b = r + 1 < rows ? tl_hvx_load<true>(input + (r + 1) * K + j)
                            : Q6_V_vzero();
      dest[j / 2] = tl_hvx_convert_sf_to_hf(a, b);
    }
  }
}

// The two query terms add in float before the half conversion. The last
// six rows come from the camera embedding and use the same projection.
template <int Queries>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_camera_input(half *out, const float *x, const float *pos, const float *cam,
                int base, int m) {
  static_assert(Queries % 2 == 0);
  for (int i = 0; i < m; i += 2) {
    int r = base + i;
    auto dest =
        reinterpret_cast<HVX_Vector *>(out) + (i >> 5) * 128 + (i & 31) / 2;
    for (int j = 0; j < 256; j += 32) {
      auto load = [&](int row) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        if (row < Queries) {
          int k = row * 256 + j;
          return tl_hvx_add_sf(tl_hvx_load<true>(x + k),
                               tl_hvx_load<true>(pos + k));
        }
        if (row < Queries + 6)
          return tl_hvx_load<true>(cam + (row - Queries) * 256 + j);
        return Q6_V_vzero();
      };
      dest[j / 2] = tl_hvx_convert_sf_to_hf(load(r), load(r + 1));
    }
  }
}

template <int N>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_store(float *out, const half *tiles, const float *bias, const float *skip,
         int base, int rows, int m, int flags, int stride, int start) {
  for (int i = 0; i < m && base + i < rows; i += 2) {
    auto src = reinterpret_cast<const HVX_Vector *>(tiles) +
               (i >> 5) * (N / 2) + (i & 31) / 2;
    for (int j = 0; j < N; j += 32) {
      int pos = (i + base) * stride + j + start;
      auto pair = tl_hvx_convert_hf_to_sf(src[j / 2]);
      auto add = tl_hvx_load<true>(bias + j + start);
      auto emit = [&](int off, HVX_Vector x)
                      TL_HEXAGON_IEEE_ARITHMETIC -> void {
        auto y = tl_hvx_add_sf(x, add);
        if (flags & 1)
          y = Q6_Vsf_vmax_VsfVsf(y, Q6_V_vzero());
        if (flags & 2)
          y = tl_hvx_add_sf(y, tl_hvx_load<true>(skip + off));
        tl_hvx_store<true>(out + off, y);
      };
      emit(pos, Q6_V_lo_W(pair));
      if (i + base + 1 < rows)
        emit(pos + stride, Q6_V_hi_W(pair));
    }
  }
}
#endif
