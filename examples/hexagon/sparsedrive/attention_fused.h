#ifndef TL_SD_DETECTION
#define TL_SD_DETECTION

#include <tl_templates/hexagon/hmx_gemm.h>

// All operands are whole, packed tiles. With direct output there is no
// HVX store to overlap. Acquire the matrix unit once for the entire stripe.
template <int N, int K>
static inline void sd_attention_product(half *out, const half *x, const half *w,
                                        uint32_t *config) {
  static_assert(N % 32 == 0 && K % 32 == 0);
  tl_hexagon_hmx_gemm<false, true, false, true>(
      64, N, K, out, N / 32, x, 32 * K, w, 32 * K, true, nullptr, config);
}

TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector
sd_attention_add(HVX_Vector z, HVX_Vector b) {
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  auto pair = tl_hvx_widen_half_ieee_arith(z);
#else
  auto pair = tl_hvx_convert_hf_to_sf(z);
#endif
  return tl_hvx_convert_sf_to_hf(tl_hvx_add_sf(Q6_V_lo_W(pair), b),
                                 tl_hvx_add_sf(Q6_V_hi_W(pair), b));
}

// The weight operand stores each 32-column panel contiguously.
// Transpose K in 32-bit row pairs, then shuffle adjacent halfwords.
// V already has the right lane order. Only its panel stride changes.
template <int N, bool Key>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_kv(half *dst, const half *src, const float *bias, int base) {
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < 16; j++) {
    auto b = tl_hvx_load<true>(bias + j * 32);
    HVX_Vector v[32];
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) {
      v[i] = sd_attention_add(in[(i >> 4) * 256 + j * 16 + (i & 15)], b);
    }
    if constexpr (Key) {
      tl_crouton_transpose_stage<1>(v);
      tl_crouton_transpose_stage<2>(v);
      tl_crouton_transpose_stage<4>(v);
      tl_crouton_transpose_stage<8>(v);
      tl_crouton_transpose_stage<16>(v);
      auto p = out + (j / 2) * N + base + (j % 2) * 16;
#pragma clang loop unroll(full)
      for (int i = 0; i < 16; i++) {
        // The five shuffle stages leave the indices in bit-reversed order.
        int at =
            ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
        auto a = Q6_W_vshuff_VVR(v[at + 16], v[at], -2);
        p[i] = Q6_V_lo_W(a);
        p[i + 32] = Q6_V_hi_W(a);
      }
    } else {
      auto p = out + j * (N / 2) + base / 2;
      for (int i = 0; i < 32; i++)
        p[i] = v[i];
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_query(half *dst, const half *src, const float *bias, int h) {
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < 2; j++) {
    auto b = tl_hvx_load<true>(bias + 64 * h + j * 32);
    for (int i = 0; i < 32; i++)
      out[(i >> 4) * 32 + j * 16 + (i & 15)] =
          sd_attention_add(in[(i >> 4) * 256 + (h * 2 + j) * 16 + (i & 15)], b);
  }
}
#endif
