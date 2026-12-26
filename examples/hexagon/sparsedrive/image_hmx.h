#ifndef TL_SD_HMX_OUTPUT
#define TL_SD_HMX_OUTPUT
#include <hmx_hexagon_protos.h>
#include <tl_templates/hexagon/hmx_gemm_int.h>

// The native HMX output tile already interleaves four sites per register.
// Only the shortcut case needs the signed contribution before clamping.
static inline void sd_hmx_output(uint8_t *dst, const uint8_t *a,
                                 const uint8_t *weights, int n, int k, int add,
                                 int32_t *scratch, int rows = 0) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *planes = reinterpret_cast<HVX_Vector *>(scratch);
  auto *config = reinterpret_cast<const HVX_Vector *>(weights + k * n);
  // Keep a full tile of both byte planes so the HMX unit changes owner
  // once per output tile, before the vector shortcut sum.
  tl_hmx_unit_acquire();
  for (int j = 0; j < n / 64; ++j) {
    tl_hmx_int_mac<true>(
        k, a, reinterpret_cast<const int8_t *>(weights) + j * 64 * k);
    for (int group = 0; group < 2; ++group) {
      int channel = 2 * j + group;
      auto *p = config + channel * 4;
      tl_hmx_int_bias(p, 0, 0);
      if (add) {
        tl_hmx_int_convert(planes + j * 64 + group * 32, 0, true);
        tl_hmx_int_bias(p, 1, 0);
      }
      auto *v = add ? planes + j * 64 + group * 32 + 16 : out + channel * 16;
      if (rows)
        Q6_mxmem_AR_after_cm_sat_ub(v, 0xf00);
      else
        Q6_mxmem_AR_after_sat_ub(v, 0xf00);
    }
  }
  tl_hmx_unit_release();
  if (add) {
    auto *scale = config + n / 8;
    HVX_Vector factor =
        Q6_Vh_vsplat_R(reinterpret_cast<const int32_t *>(scale + n / 32)[0]);
    for (int j = 0; j < n / 64; ++j) {
      for (int group = 0; group < 2; ++group) {
        HVX_Vector gain = scale[2 * j + group];
        for (int i = 0; i < 16; ++i) {
          auto *t = planes + j * 64 + group * 32 + i;
          HVX_Vector lo = t[0], hi = Q6_V_vxor_VV(t[16], Q6_Vb_vsplat_R(128));
          HVX_Vector *d = out + (2 * j + group) * 16 + i;
          HVX_Vector even = Q6_Vb_vshuffe_VbVb(hi, lo);
          HVX_Vector odd = Q6_Vb_vshuffo_VbVb(hi, lo);
          HVX_Vector x = Q6_V_vand_VV(*d, Q6_Vh_vsplat_R(255)),
                     y = Q6_Vuh_vlsr_VuhR(*d, 8);
          // Both terms share five fractional bits until the final addition.
          HVX_Vector ex =
              Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(x, 7), factor);
          HVX_Vector oy =
              Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(y, 7), factor);
          even =
              Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(even, gain), ex);
          odd = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(odd, gain), oy);
          *d = Q6_Vub_vasr_VhVhR_rnd_sat(odd, even, 5);
        }
      }
    }
  }
}

// :cm writes 64 rows of 32 channels. Concatenate four panels per vector.
static inline void sd_join_panels(uint8_t *dst, const uint8_t *panels) {
  auto *in = reinterpret_cast<const HVX_Vector *>(panels);
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 16; ++i) {
      auto *p = in + j * 64 + i;
      auto a = Q6_W_vshuff_VVR(p[16], p[0], -32);
      auto b = Q6_W_vshuff_VVR(p[48], p[32], -32);
      auto lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -64);
      auto hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -64);
      out[i * 8 + j] = Q6_V_lo_W(lo);
      out[i * 8 + j + 2] = Q6_V_hi_W(lo);
      out[i * 8 + j + 4] = Q6_V_lo_W(hi);
      out[i * 8 + j + 6] = Q6_V_hi_W(hi);
    }
  }
}
#endif
