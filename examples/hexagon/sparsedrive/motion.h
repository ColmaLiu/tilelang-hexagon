#ifndef TL_SPARSEDRIVE_MOTION
#define TL_SPARSEDRIVE_MOTION

struct SdTrack {
  int32_t id;
  float score;
  int32_t length, source;
};

static inline int sd_argmax(const float *a, int n) {
  int j = 0;
  for (int i = 1; i < n; i++)
    if (a[i] > a[j])
      j = i;
  return j;
}

// The priors use 64 frequencies per coordinate. Reduce modulo pi before
// evaluating paired sine and cosine series on [-pi/2, pi/2].
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_wave(float *out, const float *inverse, float z) {
  for (int j = 0; j < 128; j += 64) {
    auto inv = tl_hvx_load<true>(inverse + j / 2);
    auto a = tl_hvx_mul_sf(tl_hvx_splat_f(z), inv);
    auto x = tl_hvx_mul_sf(a, tl_hvx_splat_f(0.3183098861837907f));
    auto bias = tl_hvx_splat_f(0x1.8p23f);
    auto index = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(x, bias), bias);
    auto sign = Q6_Vw_vasl_VwR(index, 31);
    auto n = Q6_Vsf_equals_Vw(index);
    auto hi = tl_hvx_mul_sf(n, tl_hvx_splat_f(3.140625f));
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
    auto r = Q6_Vsf_vsub_VsfVsf(a, hi);
#else
    auto r = tl_hvx_sub_sf(a, hi);
#endif
    r = tl_hvx_sub_sf(r,
                      tl_hvx_mul_sf(n, tl_hvx_splat_f(.00096765358979323846f)));
    auto t = tl_hvx_mul_sf(r, r);
    auto step = [&](HVX_Vector v, float c) TL_HEXAGON_IEEE_ARITHMETIC {
      return tl_hvx_add_sf(tl_hvx_mul_sf(t, v), tl_hvx_splat_f(c));
    };
    auto s = step(tl_hvx_splat_f(-1.f / 39916800), 1.f / 362880);
    s = step(step(s, -1.f / 5040), 1.f / 120);
    s = tl_hvx_mul_sf(r, step(step(s, -1.f / 6), 1));
    auto c = step(tl_hvx_splat_f(1.f / 479001600), -1.f / 3628800);
    c = step(step(c, 1.f / 40320), -1.f / 720);
    c = step(step(step(c, 1.f / 24), -.5f), 1);
    auto sc = Q6_W_vshuff_VVR(Q6_V_vxor_VV(c, sign), Q6_V_vxor_VV(s, sign), -4);
    tl_hvx_store<true>(out + j, Q6_V_lo_W(sc));
    tl_hvx_store<true>(out + j + 32, Q6_V_hi_W(sc));
  }
}

enum SdJoint { Ego, Append, Save, Last };
static inline void sd_joint(float *y, const float *a, const float *b,
                            const float *c, const float *d, const float *e,
                            int op, int rows, int n, int k, int start,
                            int count, int worker, int workers) {
  for (int r = start + worker; r < start + count; r += workers) {
    auto out = y + r * n;
    switch (op) {
    case Ego:
      __builtin_memcpy(out, a, 44);
      out[9] = c[18] ? b[6] : 0;
      break;
    case Append:
      if (n == 256) {
        auto src = r == rows - 1 ? b : a + r * 256;
        for (int j = 0; j < 256; j += 32)
          tl_hvx_store<true>(out + j, tl_hvx_load<true>(src + j));
      } else {
        __builtin_memcpy(out, r == rows - 1 ? b : a + r * n, n * 4);
      }
      break;
    case Save:
      __builtin_memcpy(out, r == rows - 1 ? b + 900 * n : a + r * n, n * 4);
      break;
    case Last:
      __builtin_memcpy(out, a + 900 * n, n * 4);
      break;
    }
  }
}
#endif
