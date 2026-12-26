#ifndef TL_SPARSEDRIVE_ATTENTION_ROWS
#define TL_SPARSEDRIVE_ATTENTION_ROWS
#include <tl_templates/hexagon/hvx_math.h>

// Compute the maximum and mass of each whole attention row once. The
// numerator occupies the same tile layout as the input to the value GEMM.
template <int Width, int Rows = 64, int Depth = 64, bool Packed = false>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_rows(half *scores, const float *bias, float *inverse,
                  float *scratch) {
  auto v = reinterpret_cast<HVX_Vector *>(scratch);
  auto inv = tl_hvx_splat_f(Depth == 64 ? .125f : .17677669529663688f);
  for (int i = 0; i < Rows; i += 2) {
    auto src = reinterpret_cast<HVX_Vector *>(scores) + (i >> 5) * (Width / 2) +
               (i & 31) / 2;
    HVX_Vector peak[2] = {tl_hvx_splat_f(-3e38f), tl_hvx_splat_f(-3e38f)};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < Width / 32; j++) {
      auto pair = tl_hvx_convert_hf_to_sf(src[j * 16]);
      auto b = tl_hvx_load<true>(bias + j * 32);
      for (int t = 0; t < 2; t++) {
        auto z = tl_hvx_add_sf(
            tl_hvx_mul_sf(t ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair), inv), b);
        v[2 * j + t] = z;
        peak[t] = Q6_Vsf_vmax_VsfVsf(peak[t], z);
      }
    }
    for (int t = 0; t < 2; t++) {
      for (int r = 64; r >= 4; r /= 2)
        peak[t] = Q6_Vsf_vmax_VsfVsf(peak[t], Q6_V_vror_VR(peak[t], r));
    }
    HVX_Vector sums[2] = {Q6_V_vzero(), Q6_V_vzero()};
#pragma clang loop unroll_count(2)
    for (int j = 0; j < Width / 32; j++) {
      auto a = tl_hvx_exp_vsf(tl_hvx_sub_sf(v[2 * j], peak[0]));
      auto b = tl_hvx_exp_vsf(tl_hvx_sub_sf(v[2 * j + 1], peak[1]));
      sums[0] = tl_hvx_add_sf(sums[0], a);
      sums[1] = tl_hvx_add_sf(sums[1], b);
      src[j * 16] = tl_hvx_convert_sf_to_hf(a, b);
    }
    for (int t = 0; t < 2; t++) {
      for (int r = 64; r >= 4; r /= 2)
        sums[t] = tl_hvx_add_sf(sums[t], Q6_V_vror_VR(sums[t], r));
      auto scale = tl_hvx_recip_vsf(sums[t]);
      // All channels must use the same lane of the reduction. Materialize
      // the broadcast here so the epilogue does only aligned vector loads.
      auto mass = Q6_R_vextract_VR(scale, 0);
      if constexpr (Packed)
        tl_hvx_store<true>(inverse + (i + t) * 32, Q6_V_vsplat_R(mass));
      else
        inverse[i + t] = __builtin_bit_cast(float, mass);
    }
  }
}

// The output projection contracts all eight heads. Narrow directly into its
// interleaved activation layout after the FP32 division by the softmax mass.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_tiles(half *out, const half *term, const float *inverse, int start,
                   int head) {
  for (int i = 0; i < 64; i += 2) {
    auto a = tl_hvx_load<true>(inverse + i * 32);
    auto b = tl_hvx_load<true>(inverse + (i + 1) * 32);
    int source = (i / 32) * 32 + (i % 32) / 2;
    int dest = ((start + i) / 32) * 256 + head * 32 + (i % 32) / 2;
    for (int j = 0; j < 32; j += 16) {
      auto pair = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(term)[source + j]);
      reinterpret_cast<HVX_Vector *>(out)[dest + j] = tl_hvx_convert_sf_to_hf(
          tl_hvx_mul_sf(Q6_V_lo_W(pair), a), tl_hvx_mul_sf(Q6_V_hi_W(pair), b));
    }
  }
}

static inline void sd_attention_result(float *out, const float *term,
                                       const float *inverse) {
  for (int i = 0; i < 64; i++) {
    auto scale = tl_hvx_splat_f(inverse[i]);
    for (int j = 0; j < 64; j += 32) {
      auto x = tl_hvx_load<true>(term + i * 64 + j);
      tl_hvx_store<true>(out + i * 64 + j, tl_hvx_mul_sf(x, scale));
    }
  }
}
#endif
