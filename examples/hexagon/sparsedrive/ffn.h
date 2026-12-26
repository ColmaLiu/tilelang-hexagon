#ifndef TL_SPARSEDRIVE_FFN
#define TL_SPARSEDRIVE_FFN

// Normalize one row in registers, keeping centered variance and affine math
// in FP32. Each butterfly stage halves the period of the sum.
TL_HEXAGON_VECTOR_INLINE static inline HVX_Vector sd_horizontal(HVX_Vector v) {
  for (int i = 64; i >= 4; i /= 2)
    v = tl_hvx_add_sf(v, Q6_V_vror_VR(v, i));
  return v;
}

template <int N>
TL_HEXAGON_VECTOR_INLINE static inline void
sd_normalize(HVX_Vector *v, const float *g, const float *b) {
  auto sum = Q6_V_vzero();
  for (int j = 0; j < N / 32; j++)
    sum = tl_hvx_add_sf(sum, v[j]);
  auto inv = tl_hvx_splat_f(1.f / N);
  auto mean = tl_hvx_mul_sf(sd_horizontal(sum), inv);
  sum = Q6_V_vzero();
  for (int j = 0; j < N / 32; j++) {
    v[j] = tl_hvx_sub_sf(v[j], mean);
    sum = tl_hvx_add_sf(sum, tl_hvx_mul_sf(v[j], v[j]));
  }
  auto scale = tl_hvx_rsqrt_vsf(tl_hvx_add_sf(
      tl_hvx_mul_sf(sd_horizontal(sum), inv), tl_hvx_splat_f(1.e-5f)));
  for (int j = 0; j < N / 32; j++) {
    auto a = tl_hvx_mul_sf(v[j], scale);
    v[j] = tl_hvx_add_sf(tl_hvx_mul_sf(a, tl_hvx_load<true>(g + 32 * j)),
                         tl_hvx_load<true>(b + 32 * j));
  }
}

// A vector holds one partial sum per row, repeated in contiguous lanes.
// Fold upper and lower halves in the same order as sd_horizontal.
template <int Rows, int Count = Rows>
TL_HEXAGON_VECTOR_INLINE static inline HVX_Vector sd_fold(HVX_Vector *v) {
  if constexpr (Count > 1) {
    constexpr int bytes = 64 * Count / Rows;
#pragma unroll
    for (int i = 0; i < Count / 2; ++i) {
      auto pair = Q6_W_vdeal_VVR(v[2 * i + 1], v[2 * i], -bytes);
      v[i] = tl_hvx_add_sf(Q6_V_lo_W(pair), Q6_V_hi_W(pair));
    }
    return sd_fold<Rows, Count / 2>(v);
  } else {
    HVX_Vector sum = v[0];
#pragma unroll
    for (int stride = 64 / Rows; stride >= 4; stride /= 2)
      sum = tl_hvx_add_sf(sum, Q6_V_vdelta_VV(sum, Q6_Vb_vsplat_R(stride)));
    return sum;
  }
}

template <int Rows>
TL_HEXAGON_VECTOR_INLINE static inline void sd_expand(HVX_Vector *v,
                                                      HVX_Vector value) {
  if constexpr (Rows == 1) {
    *v = value;
  } else {
    auto pair = Q6_W_vshuff_VVR(value, value, -128 / Rows);
    sd_expand<Rows / 2>(v, Q6_V_lo_W(pair));
    sd_expand<Rows / 2>(v + Rows / 2, Q6_V_hi_W(pair));
  }
}

template <int N, int Rows>
TL_HEXAGON_VECTOR_INLINE static inline void
sd_group_norm(HVX_Vector (&v)[Rows][N / 32], const float *gain,
              const float *bias) {
  HVX_Vector sum[Rows];
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    sum[i] = Q6_V_vzero();
#pragma unroll
    for (int j = 0; j < N / 32; ++j)
      sum[i] = tl_hvx_add_sf(sum[i], v[i][j]);
  }
  auto inv = tl_hvx_splat_f(1.f / N);
  auto mean = tl_hvx_mul_sf(sd_fold<Rows>(sum), inv);
  sd_expand<Rows>(sum, mean);
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    auto part = Q6_V_vzero();
#pragma unroll
    for (int j = 0; j < N / 32; ++j) {
      v[i][j] = tl_hvx_sub_sf(v[i][j], sum[i]);
      part = tl_hvx_add_sf(part, tl_hvx_mul_sf(v[i][j], v[i][j]));
    }
    sum[i] = part;
  }
  auto scale = tl_hvx_rsqrt_vsf(tl_hvx_add_sf(
      tl_hvx_mul_sf(sd_fold<Rows>(sum), inv), tl_hvx_splat_f(1.e-5f)));
  sd_expand<Rows>(sum, scale);
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
#pragma unroll
    for (int j = 0; j < N / 32; ++j) {
      auto a = tl_hvx_mul_sf(v[i][j], sum[i]);
      v[i][j] =
          tl_hvx_add_sf(tl_hvx_mul_sf(a, tl_hvx_load<true>(gain + j * 32)),
                        tl_hvx_load<true>(bias + j * 32));
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_ffn_inputs(half *dst, const float *x, const float *g, const float *b,
              int base, int rows, int m) {
  for (int i = 0; i < m; i += 2) {
    HVX_Vector values[2][8];
    for (int j = 0; j < 2; j++) {
      int r = base + i + j;
      for (int c = 0; c < 8; c++) {
        values[j][c] =
            r < rows ? tl_hvx_load<true>(x + r * 256 + c * 32) : Q6_V_vzero();
      }
      sd_normalize<256>(values[j], g, b);
    }
    auto out =
        reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * 128 + (i & 31) / 2;
    for (int c = 0; c < 8; c++)
      out[c * 16] = tl_hvx_convert_sf_to_hf(values[0][c], values[1][c]);
  }
}

// The first half of the row is still an HMX result. Apply the projection
// bias in float and append the residual before normalizing all 512 channels.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_projected_ffn(half *dst, const half *project, const float *bias,
                 const float *res, const float *g, const float *b, int base,
                 int rows, int m) {
  for (int i = 0; i < m; i += 2) {
    HVX_Vector values[2][16];
    int off = (i >> 5) * 128 + (i & 31) / 2;
    for (int c = 0; c < 8; c++) {
      auto pair = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(project)[off + c * 16]);
      auto add = tl_hvx_load<true>(bias + c * 32);
      for (int j = 0; j < 2; j++) {
        int r = base + i + j;
        auto x = j ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair);
        values[j][c] = tl_hvx_add_sf(x, add);
        values[j][c + 8] =
            r < rows ? tl_hvx_load<true>(res + r * 256 + c * 32) : Q6_V_vzero();
      }
    }
    for (int j = 0; j < 2; j++)
      sd_normalize<512>(values[j], g, b);
    auto out =
        reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * 256 + (i & 31) / 2;
    for (int c = 0; c < 16; c++)
      out[c * 16] = tl_hvx_convert_sf_to_hf(values[0][c], values[1][c]);
  }
}

template <int N>
TL_HEXAGON_IEEE_ARITHMETIC static inline void sd_hidden(half *src,
                                                        const float *b, int m) {
  for (int i = 0; i < m / 32; i++)
    for (int j = 0; j < N; j += 32) {
      auto bias = tl_hvx_load<true>(b + j);
      auto tile = reinterpret_cast<HVX_Vector *>(src) + (i * N + j) / 2;
      for (int r = 0; r < 16; r++) {
        auto v = tl_hvx_convert_hf_to_sf(tile[r]);
        auto a =
            Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_lo_W(v), bias), Q6_V_vzero());
        auto d =
            Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(Q6_V_hi_W(v), bias), Q6_V_vzero());
        tile[r] = tl_hvx_convert_sf_to_hf(a, d);
      }
    }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_residual(float *dst, const half *a, const half *skip, const float *bias,
            const float *id_bias, const float *gamma, const float *beta,
            int base, int rows, int m) {
  for (int i = 0; i < m && base + i < rows; i += 2) {
    HVX_Vector val[2][8];
    for (int j = 0; j < 8; j++) {
      int off = (i >> 5) * 128 + (i % 32) / 2 + j * 16;
      auto x =
          tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(a)[off]);
      auto y = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(skip)[off]);
      auto add = [&](HVX_Vector u, HVX_Vector v)
                     TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        return tl_hvx_add_sf(
            tl_hvx_add_sf(u, tl_hvx_load<true>(bias + j * 32)),
            tl_hvx_add_sf(v, tl_hvx_load<true>(id_bias + j * 32)));
      };
      val[0][j] = add(Q6_V_lo_W(x), Q6_V_lo_W(y));
      val[1][j] = add(Q6_V_hi_W(x), Q6_V_hi_W(y));
    }
    for (int r = 0; r < 2 && base + i + r < rows; r++) {
      sd_normalize<256>(val[r], gamma, beta);
      for (int j = 0; j < 8; j++)
        tl_hvx_store<true>(dst + (base + i + r) * 256 + j * 32, val[r][j]);
    }
  }
}
#endif
#ifndef TL_SPARSEDRIVE_ANCHOR
#define TL_SPARSEDRIVE_ANCHOR

template <int Width>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_anchor_input(half *dst, float *scales, const float *x, int base, int rows,
                int m, int start, int size) {
  for (int i = 0; i < m; i += 2) {
    auto target = reinterpret_cast<HVX_Vector *>(dst) + (i >> 5) * (Width / 2) +
                  (i & 31) / 2;
    auto read = [&](int t) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
      int r = base + i + t;
      if (r >= rows) {
        if constexpr (Width == 128)
          tl_hvx_store<true>(scales + (i + t) * 32, tl_hvx_splat_f(1.f));
        return Q6_V_vzero();
      }
      auto src = x + r * 11 + start;
      auto vals = Q6_V_vmux_QVV(Q6_Q_vsetq_R(size * 4),
                                tl_hvx_load_bytes(src, size * 4), Q6_V_vzero());
      // Only the center branch has width 128 and can receive a long-gap pose.
      if constexpr (Width == 128) {
        float scale = sd_center_scale(src);
        tl_hvx_store<true>(scales + (i + t) * 32, tl_hvx_splat_f(scale));
        if (scale > 1)
          vals = tl_hvx_mul_sf(vals, tl_hvx_splat_f(1.f / scale));
      }
      return vals;
    };
    target[0] = tl_hvx_convert_sf_to_hf(read(0), read(1));
    for (int j = 1; j < Width / 32; j++)
      target[j * 16] = Q6_V_vzero();
  }
}

template <int N, int Offset = -1>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_anchor_layer(half *dst, float *out, const half *x, const float *scales,
                const float *params, int base, int rows, int m, int layer,
                int last) {
  const float *b = params + layer * N * 3;
  constexpr int R = N <= 128 ? 4 : 2;
  for (int i = 0; i < m; i += R) {
    HVX_Vector values[R][N / 32];
    auto off = (i >> 5) * (N / 2) + (i & 31) / 2;
#pragma unroll
    for (int j = 0; j < N / 32; j++) {
      auto bias = tl_hvx_load<true>(b + 32 * j);
#pragma unroll
      for (int a = 0; a < R; a += 2) {
        auto pair = tl_hvx_convert_hf_to_sf(
            reinterpret_cast<const HVX_Vector *>(x)[off + j * 16 + a / 2]);
        for (int t = 0; t < 2; t++) {
          auto y = t ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair);
          // Keep the unit multiply for qfloat rounding on narrow branches.
          if (!layer && scales) {
            auto scale = N == 128 ? tl_hvx_load<true>(scales + (i + a + t) * 32)
                                  : tl_hvx_splat_f(1.f);
            y = tl_hvx_mul_sf(y, scale);
          }
          values[a + t][j] =
              Q6_Vsf_vmax_VsfVsf(tl_hvx_add_sf(y, bias), Q6_V_vzero());
        }
      }
    }
    sd_group_norm<N, R>(values, b + N, b + 2 * N);
    if (last) {
#pragma unroll
      for (int t = 0; t < R; ++t)
        if (base + i + t < rows)
          for (int j = 0; j < N / 32; ++j)
            tl_hvx_store<true>(out + (base + i + t) * (Offset < 0 ? N : 256) +
                                   (Offset < 0 ? 0 : Offset) + j * 32,
                               values[t][j]);
    } else {
#pragma unroll
      for (int j = 0; j < N / 32; ++j)
        for (int a = 0; a < R; a += 2)
          reinterpret_cast<HVX_Vector *>(dst)[off + j * 16 + a / 2] =
              tl_hvx_convert_sf_to_hf(values[a][j], values[a + 1][j]);
    }
  }
}
#endif
