#ifndef TL_SD_MOTION_ATTENTION
#define TL_SD_MOTION_ATTENTION

// Detection concatenates the feature and box embedding. Map attention adds
// them. In both cases the projection consumes interleaved half row pairs.
template <int N>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_motion_input(half *dst, const float *x, const float *pos, int first,
                int rows, int m) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int i = 0; i < m; i += 2)
    for (int j = 0; j < N / 32; j++) {
      auto load = [&](int r) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        if (r >= rows)
          return Q6_V_vzero();
        if (N == 512)
          return tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32);
        return tl_hvx_add_sf(tl_hvx_load<true>(x + r * 256 + j * 32),
                             tl_hvx_load<true>(pos + r * 256 + j * 32));
      };
      out[(i >> 5) * (N / 2) + j * 16 + (i & 31) / 2] =
          tl_hvx_convert_sf_to_hf(load(first + i), load(first + i + 1));
    }
}

template <int N, bool Skip>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_motion_bias(half *dst, const float *bias, const float *x, const float *pos,
               int first, int m) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < N / 32; j++) {
    auto b = tl_hvx_load<true>(bias + 32 * j);
    for (int i = 0; i < m; i += 2) {
      auto *p = out + (i >> 5) * (N / 2) + j * 16 + (i & 31) / 2;
      auto f = tl_hvx_convert_hf_to_sf(*p);
      auto add = [&](HVX_Vector v, int r)
                     TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        v = tl_hvx_add_sf(v, b);
        if (Skip && r < 901)
          v = tl_hvx_add_sf(
              v, tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32));
        return v;
      };
      *p = tl_hvx_convert_sf_to_hf(add(Q6_V_lo_W(f), first + i),
                                   add(Q6_V_hi_W(f), first + i + 1));
    }
  }
}

// Slice the eight key or value matrices once. HMX consumes B by columns.
// K needs a transpose of paired row words followed by a halfword shuffle.
template <int D, bool Key>
static inline void sd_motion_heads(half *dst, const half *src) {
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < 8 * D / 32; j++) {
    auto *p = out + j * (D / 2);
    HVX_Vector v[32];
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) {
      v[i] =
          i < D / 2 ? in[(i >> 4) * 4 * D + j * 16 + (i & 15)] : Q6_V_vzero();
    }
    if (Key) {
      tl_crouton_transpose_stage<1>(v);
      tl_crouton_transpose_stage<2>(v);
      tl_crouton_transpose_stage<4>(v);
      tl_crouton_transpose_stage<8>(v);
      tl_crouton_transpose_stage<16>(v);
      p = out + (j / (D / 32)) * (D * D / 64) + (j % (D / 32)) * 16;
#pragma clang loop unroll(full)
      for (int i = 0; i < 16; i++) {
        int at =
            ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
        auto a = Q6_W_vshuff_VVR(v[at + 16], v[at], -2);
        p[i] = Q6_V_lo_W(a);
        if (D == 64)
          p[i + 32] = Q6_V_hi_W(a);
      }
    } else {
      for (int i = 0; i < D / 2; i++)
        p[i] = v[i];
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void sd_object_softmax(half *scores) {
  constexpr int D = 64;
  auto *a = reinterpret_cast<HVX_Vector *>(scores);
  const int tail = 19;
  auto scale = tl_hvx_splat_hf(184.664965f);
  for (int i = 0; i < 16; i++) {
    HVX_Vector col[D / 32];
    for (int j = 0; j < D / 32; j++)
      col[j] = a[j * 16 + i];
    col[D / 32 - 1] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(tail * 4), col[D / 32 - 1],
                                    Q6_Vh_vsplat_R(0xfc00));
    auto peak = col[0];
    peak = Q6_Vhf_vmax_VhfVhf(peak, col[1]);
    for (int r = 64; r >= 4; r /= 2)
      peak = Q6_Vhf_vmax_VhfVhf(peak, Q6_V_vror_VR(peak, r));
    HVX_VectorPair exp[D / 32];
    for (int j = 0; j < D / 32; j++)
      exp[j] = tl_hvx_convert_hf_to_sf(sd_attention_exp(col[j], peak, scale));
    HVX_Vector inv[2] = {Q6_V_lo_W(exp[0]), Q6_V_hi_W(exp[0])};
    {
      inv[0] = tl_hvx_add_sf(inv[0], Q6_V_lo_W(exp[1]));
      inv[1] = tl_hvx_add_sf(inv[1], Q6_V_hi_W(exp[1]));
    }
    for (int t = 0; t < 2; t++) {
      for (int r = 64; r >= 4; r /= 2)
        inv[t] = tl_hvx_add_sf(inv[t], Q6_V_vror_VR(inv[t], r));
      inv[t] = tl_hvx_recip_vsf(inv[t]);
    }
    for (int j = 0; j < D / 32; j++)
      a[j * 16 + i] =
          tl_hvx_convert_sf_to_hf(tl_hvx_mul_sf(Q6_V_lo_W(exp[j]), inv[0]),
                                  tl_hvx_mul_sf(Q6_V_hi_W(exp[j]), inv[1]));
  }
}

template <int D>
TL_HEXAGON_IEEE_ARITHMETIC static inline void sd_motion_softmax(half *scores) {
  if constexpr (D == 64) {
    sd_object_softmax(scores);
    return;
  }
  auto *a = reinterpret_cast<HVX_Vector *>(scores);
  const int tail = D == 64 ? 19 : 10;
  auto scale = tl_hvx_splat_f(D == 64 ? .125f : .1767766952966369f);
  for (int i = 0; i < 16; i++) {
    HVX_Vector v[2][D / 32];
    for (int j = 0; j < D / 32; j++) {
      auto pair = tl_hvx_convert_hf_to_sf(a[j * 16 + i]);
      for (int t = 0; t < 2; t++) {
        auto z = tl_hvx_mul_sf(t ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair), scale);
        if (j == D / 32 - 1)
          z = Q6_V_vmux_QVV(Q6_Q_vsetq_R(tail * 4), z, tl_hvx_splat_f(-1.e30f));
        v[t][j] = z;
      }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < 2; t++) {
      auto peak = v[t][0];
      if constexpr (D == 64)
        peak = Q6_Vsf_vmax_VsfVsf(peak, v[t][1]);
      for (int r = 64; r >= 4; r /= 2)
        peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, r));
      auto sum = Q6_V_vzero();
      for (int j = 0; j < D / 32; j++) {
        v[t][j] = tl_hvx_exp_vsf(tl_hvx_sub_sf(v[t][j], peak));
        sum = tl_hvx_add_sf(sum, v[t][j]);
      }
      // Keep both rows in HVX across the reduction and reciprocal.
      for (int r = 64; r >= 4; r /= 2)
        sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, r));
      auto inv = tl_hvx_recip_vsf(sum);
      for (int j = 0; j < D / 32; j++)
        v[t][j] = tl_hvx_mul_sf(v[t][j], inv);
    }
    for (int j = 0; j < D / 32; j++)
      a[j * 16 + i] = tl_hvx_convert_sf_to_hf(v[0][j], v[1][j]);
  }
}

template <bool Skip>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_motion_output(float *dst, const half *src, const float *bias,
                 const float *skip, const float *g, const float *b, int base) {
  for (int i = 0; i < 32 && base + i < 901; i += 2) {
    HVX_Vector row[2][8];
    for (int j = 0; j < 8; j++) {
      auto pair = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(src)[j * 16 + i / 2]);
      auto add = tl_hvx_load<true>(bias + j * 32);
      for (int t = 0; t < 2; t++) {
        auto z = tl_hvx_add_sf(t ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair), add);
        if (Skip && base + i + t < 901)
          z = tl_hvx_add_sf(
              z, tl_hvx_load<true>(skip + (base + i + t) * 256 + j * 32));
        row[t][j] = z;
      }
    }
    for (int t = 0; t < 2 && base + i + t < 901; t++) {
      sd_normalize<256>(row[t], g, b);
      for (int j = 0; j < 8; j++)
        tl_hvx_store<true>(dst + (base + i + t) * 256 + j * 32, row[t][j]);
    }
  }
}
#endif
