#ifndef TL_SPARSEDRIVE_ATTENTION_ROWS
#define TL_SPARSEDRIVE_ATTENTION_ROWS
#include <tl_templates/hexagon/hvx_math.h>

// Given an unscaled dot product, form exp((score - peak) / sqrt(depth)).
// The scale is 1024 log2(e) / sqrt(depth), so q has ten fractional bits.
// Entry j corrects the linear half mantissa by round(1024 * (2^(j/16) -
// 1 - j/16)). Using exponent bias 25 scales the result by 1024.
// Multiply by 2^-10 last to round the subnormal tail.
TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector
sd_attention_exp(HVX_Vector score, HVX_Vector peak, HVX_Vector scale) {
  alignas(128) static constexpr int16_t table[64] = {
      25600, 0, 25581, 0, 25565, 0, 25550, 0, 25538, 0, 25528, 0,
      25520, 0, 25515, 0, 25512, 0, 25512, 0, 25515, 0, 25521, 0,
      25530, 0, 25542, 0, 25558, 0, 25577, 0};
  auto delta = Q6_Vhf_vsub_VhfVhf(score, peak);
  auto q = Q6_Vh_equals_Vhf(Q6_Vhf_vmpy_VhfVhf(delta, scale));
  // vlut16 reads four bits from each byte. The last interval wraps to
  // entry zero because the correction is zero at both endpoints.
  auto bin = Q6_Vuh_vlsr_VuhR(q, 6);
  auto idx = Q6_Vb_vadd_VbVb(Q6_Vb_vshuffe_VbVb(bin, bin), Q6_Vh_vsplat_R(256));
  auto pair = Q6_Wh_vlut16_VbVhR_nomatch(
      idx, *reinterpret_cast<const HVX_Vector *>(table), 0);
  auto f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q, Q6_Vh_vsplat_R(63)), 9);
  auto diff = Q6_Vh_vsub_VhVh(Q6_V_hi_W(pair), Q6_V_lo_W(pair));
  auto correction = Q6_Vh_vmpy_VhVh_s1_rnd_sat(diff, f);
  auto code = Q6_Vh_vadd_VhVh(Q6_V_lo_W(pair), q);
  auto result =
      Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(code, correction), Q6_V_vzero());
  return Q6_Vhf_vmpy_VhfVhf(result, tl_hvx_splat_hf(1.0f / 1024));
}

// Detection pads to 64 keys. The map may have just 33 keys out of 128.
// Each word holds two independent query rows at the same key. The mask
// is zero on valid keys and a large negative number on the padding.
template <int Width>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_softmax(half *scores, const float *mask, float *inverse,
                     int valid) {
  static_assert(Width == 128 || Width == 640 || Width == 960);
  constexpr bool map = Width == 128;
  constexpr int rows = map ? 128 : 64;
  constexpr int groups = Width / 32;
  constexpr int unroll = map ? 4 : (Width == 960 ? 6 : 5);
  auto scale = tl_hvx_splat_hf(map ? 261.1557f : 184.664965f);
  for (int i = valid; i < rows; ++i) {
    if constexpr (map)
      inverse[i] = 0.f;
    else
      tl_hvx_store<true>(inverse + i * 32, Q6_V_vzero());
  }
  for (int i = 0; i < valid; i += 2) {
    auto src = reinterpret_cast<HVX_Vector *>(scores) + (i >> 5) * (Width / 2) +
               (i & 31) / 2;
    auto peak = Q6_Vh_vsplat_R(0xfc00);
    for (int j = map ? 0 : groups - 2; j < groups; ++j) {
      auto pad =
          Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), tl_hvx_load<true>(mask + 32 * j));
      src[j * 16] = Q6_V_vmux_QVV(pad, peak, src[j * 16]);
    }
#pragma clang loop unroll_count(unroll)
    for (int j = 0; j < groups; j++) {
      peak = Q6_Vhf_vmax_VhfVhf(peak, src[j * 16]);
    }
    for (int r = 64; r >= 4; r /= 2)
      peak = Q6_Vhf_vmax_VhfVhf(peak, Q6_V_vror_VR(peak, r));
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
    HVX_VectorPair sum = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
#else
    HVX_Vector sums[2] = {Q6_V_vzero(), Q6_V_vzero()};
#endif
#pragma clang loop unroll_count(unroll)
    for (int j = 0; j < groups; ++j) {
      auto a = sd_attention_exp(src[j * 16], peak, scale);
      src[j * 16] = a;
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
      sum = Q6_Wsf_vmpyacc_WsfVhfVhf(sum, a, tl_hvx_splat_hf(1.f));
#else
      auto pair = tl_hvx_convert_hf_to_sf(a);
      sums[0] = tl_hvx_add_sf(sums[0], Q6_V_lo_W(pair));
      sums[1] = tl_hvx_add_sf(sums[1], Q6_V_hi_W(pair));
#endif
    }
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
    HVX_Vector sums[2] = {Q6_V_lo_W(sum), Q6_V_hi_W(sum)};
#endif
    for (int t = 0; t < 2; ++t) {
      for (int r = 64; r >= 4; r /= 2)
        sums[t] = tl_hvx_add_sf(sums[t], Q6_V_vror_VR(sums[t], r));
      auto mass = tl_hvx_recip_vsf(sums[t]);
      if constexpr (map)
        inverse[i + t] = __builtin_bit_cast(float, Q6_R_vextract_VR(mass, 0));
      else if (i + t < valid)
        tl_hvx_store<true>(inverse + (i + t) * 32, mass);
    }
  }
}

// Compute the maximum and mass of each whole attention row once. The
// numerator occupies the same tile layout as the input to the value GEMM.
template <int Width, int Rows = 64, int Depth = 64, bool Packed = false>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_attention_rows(half *scores, const float *bias, float *inverse,
                  float *scratch, int valid = Rows) {
  if constexpr (Width == 128 && Rows == 128 && Depth == 32 && !Packed) {
    // The map always has 100 queries. Only the number of keys varies.
    sd_attention_softmax<128>(scores, bias, inverse, 100);
    return;
  }
  auto v = reinterpret_cast<HVX_Vector *>(scratch);
  auto inv = tl_hvx_splat_f(Depth == 64 ? .125f : .17677669529663688f);
  // Padded queries have no consumer. Set their scale to zero for the
  // fixed-size output projection and skip the softmax on those pairs.
  if constexpr (Packed)
    for (int r = valid; r < Rows; ++r)
      tl_hvx_store<true>(inverse + r * 32, Q6_V_vzero());
  for (int i = 0; i < valid; i += 2) {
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
      if constexpr (Packed) {
        if (i + t < valid)
          tl_hvx_store<true>(inverse + (i + t) * 32, Q6_V_vsplat_R(mass));
      } else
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

#endif
