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

// Keep four slots, right justified. A vehicle may change row after every
// refinement. Match its integer ID only against confident prior detections.
static inline SdTrack sd_track(int r, const float *scores, const int32_t *ids,
                               const SdTrack *prev, const float *pose) {
  int j = -1;
  if (r == 900) {
    if (pose[19])
      j = r;
  } else if (pose[19]) {
    for (int i = 0; i < 900; i++)
      if (prev[i].id == ids[r] && prev[i].score > .2f) {
        j = i;
        break;
      }
  }
  int len = j < 0 || (r == 900 && !pose[18]) ? 1 : prev[j].length + 1;
  return {r == 900 ? -1 : ids[r],
          r == 900 ? 1.f : sd_sigmoid(sd_max(scores + 10 * r, 10)),
          len > 4 ? 4 : len, j};
}

// The priors use 64 frequencies per coordinate. Reduce modulo pi before
// evaluating paired sine and cosine series on [-pi/2, pi/2].
template <bool Reciprocal = false>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_wave(float *out, const float *wave, float z) {
  for (int j = 0; j < 128; j += 64) {
    HVX_Vector inv;
    if constexpr (Reciprocal) {
      inv = tl_hvx_load<true>(wave + j / 2);
    } else {
      auto frequency = Q6_V_lo_W(Q6_W_vdeal_VVR(
          tl_hvx_load<true>(wave + j + 32), tl_hvx_load<true>(wave + j), -4));
      inv = tl_hvx_recip_vsf(frequency);
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
      // Large angles amplify a one-ulp reciprocal error. Correct it in
      // IEEE arithmetic before subtracting the nearly equal multiple of pi.
      auto residual = Q6_Vsf_vsub_VsfVsf(tl_hvx_splat_f(1.f),
                                         Q6_Vsf_vmpy_VsfVsf(frequency, inv));
      inv = Q6_Vsf_vadd_VsfVsf(inv, Q6_Vsf_vmpy_VsfVsf(inv, residual));
#endif
    }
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

static inline void sd_modes(float *out, int r, const float *prior,
                            const float *wave, const float *cls,
                            const float *box, bool ego, bool vectorized) {
  float xy[2];
  if (ego) {
    xy[0] = prior[2 * r];
    xy[1] = prior[2 * r + 1];
  } else {
    int index = sd_argmax(cls + 10 * (r / 6), 10);
    auto pos = prior + (6 * index + r % 6) * 2;
    auto a = box + (r / 6) * 11;
    float angle = atan2f(a[6], a[7]);
    float co = cosf(angle), si = sinf(angle);
    xy[0] = pos[0] * co - pos[1] * si;
    xy[1] = pos[0] * si + pos[1] * co;
  }
  for (int axis = 0; axis < 2; axis++) {
    float z = 6.283185307179586f * xy[1 - axis];
    if (vectorized) {
      sd_wave(out + 128 * axis, wave, z);
      continue;
    }
    for (int j = 0; j < 128; j += 2) {
      float t = z / wave[j];
      out[128 * axis + j] = sinf(t);
      out[128 * axis + j + 1] = cosf(t);
    }
  }
}

enum SdJoint { Ego, Append, Save, Modes, Last };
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
    case Modes:
      sd_modes(out, r, a, b, c, d, rows == 18, k);
      break;
    case Last:
      __builtin_memcpy(out, a + 900 * n, n * 4);
      break;
    }
  }
}
#endif
