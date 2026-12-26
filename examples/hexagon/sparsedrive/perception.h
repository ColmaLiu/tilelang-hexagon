#ifndef TL_SPARSEDRIVE_PERCEPTION
#define TL_SPARSEDRIVE_PERCEPTION
#include <math.h>

static inline float sd_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static inline float sd_max(const float *a, int n) {
  float m = a[0];
  for (int j = 1; j < n; j++)
    if (a[j] > m)
      m = a[j];
  return m;
}
static inline void sd_warp(float *dst, const float *src, const float *pose,
                           int n) {
  if (n == 40) {
    for (int i = 0; i < 40; i += 2)
      for (int j = 0; j < 2; j++) {
        auto p = pose + 4 * j;
        dst[i + j] = p[0] * src[i] + p[1] * src[i + 1] + p[3];
      }
    return;
  }
  for (int j = 0; j < 3; j++) {
    auto p = pose + 4 * j;
    float v = 0, x = 0;
    for (int k = 0; k < 3; k++) {
      v += p[k] * src[k + 8];
      x += p[k] * (src[k] + pose[16] * src[k + 8]);
    }
    dst[j] = x + p[3];
    dst[j + 3] = src[j + 3];
    dst[j + 8] = v;
    if (j < 2)
      dst[7 - j] = p[0] * src[7] + p[1] * src[6];
  }
}

template <bool Centered = false>
static inline void sd_points(float *dst, const float *a, const float *off,
                             const float *prior, int p) {
  if (p == 13) {
    float dim[3] = {expf(a[3]), expf(a[4]), expf(a[5])};
    for (int j = 0; j < 13; j++) {
      auto component = [&](int k) {
        if (j < 7)
          return dim[k] * prior[j * 3 + k];
        float value = off[(j - 7) * 3 + k];
        return dim[k] * (Centered ? value : sd_sigmoid(value) - .5f);
      };
      float x = component(0), y = component(1);
      dst[3 * j] = a[0] + x * a[7] - y * a[6];
      dst[3 * j + 1] = a[1] + x * a[6] + y * a[7];
      dst[3 * j + 2] = a[2] + component(2);
    }
  } else {
    for (int j = 0; j < 300; j++) {
      dst[3 * j] = a[j / 15 * 2] + off[2 * j];
      dst[3 * j + 1] = a[j / 15 * 2 + 1] + off[2 * j + 1];
      dst[3 * j + 2] = prior[j / 3 % 5];
    }
  }
}

// Each vector contains four points and eight independent feature groups.
// Include every camera and level in the denominator before masking samples.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_probability(float *out, const float *src, int p, HVX_Vector *tmp) {
  auto in = reinterpret_cast<const HVX_Vector *>(src);
  int count = 6 * 4 * p / 4;
  HVX_Vector m = in[0];
  for (int j = 1; j < count; j++)
    m = Q6_Vsf_vmax_VsfVsf(m, in[j]);
  for (int i = 64; i >= 32; i /= 2)
    m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, i));
  auto sum = Q6_V_vzero();
  for (int j = 0; j < count; j++) {
    auto e = tl_hvx_exp_vsf(tl_hvx_sub_sf(in[j], m));
    sum = tl_hvx_add_sf(sum, e);
    tmp[j] = e;
  }
  for (int i = 64; i >= 32; i /= 2)
    sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, i));
  auto inv = tl_hvx_recip_vsf(sum);
  for (int j = 0; j < count; j++)
    tmp[j] = tl_hvx_mul_sf(tmp[j], inv);
  for (int j = 0; j < p; j++)
    for (int k = 0; k < 24; k++)
      __builtin_memcpy(out + (j * 24 + k) * 8,
                       reinterpret_cast<float *>(tmp) + (k * p + j) * 8, 32);
}

static inline float sd_sum(HVX_Vector x) {
  for (int k = 64; k >= 4; k /= 2)
    x = tl_hvx_add_sf(x, Q6_V_vror_VR(x, k));
  float t;
  __builtin_memcpy(&t, &x, 4);
  return t;
}
static inline void sd_norm(float *out, const float *x, const float *gamma,
                           const float *beta, int n) {
  HVX_Vector v[16];
  auto sum = Q6_V_vzero();
  for (int j = 0; j < n; j += 32) {
    v[j / 32] = tl_hvx_load<true>(x + j);
    sum = tl_hvx_add_sf(sum, v[j / 32]);
  }
  auto mean = tl_hvx_splat_f(sd_sum(sum) / n);
  sum = Q6_V_vzero();
  for (int j = 0; j < n / 32; j++) {
    v[j] = tl_hvx_sub_sf(v[j], mean);
    sum = tl_hvx_add_sf(sum, tl_hvx_mul_sf(v[j], v[j]));
  }
  auto scale = tl_hvx_splat_f(1.f / sqrtf(sd_sum(sum) / n + 1.e-5f));
  for (int j = 0; j < n; j += 32) {
    auto y = tl_hvx_mul_sf(tl_hvx_mul_sf(v[j / 32], scale),
                           tl_hvx_load<true>(gamma + j));
    tl_hvx_store<true>(out + j, tl_hvx_add_sf(y, tl_hvx_load<true>(beta + j)));
  }
}

enum SdRow {
  Norm,
  Add,
  Cat,
  Split,
  Join,
  Camera,
  Points,
  Probability,
  Refine,
  Warp,
  Select,
  Insert,
  Keep,
  Ids,
  Embed
};
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_rows(float *y, const float *a, const float *b, const float *c,
        const float *d, const float *e, int op, int rows, int n, int k,
        int start, int count, int worker, int workers, void *scratch) {
  auto idx = reinterpret_cast<const int32_t *>(c);
  if (op == Select) {
    if (worker)
      return;
    // Heap traversal uses dependent scalar loads. Keep both arrays in L1.
    float buf[900];
    int32_t order[900];
    for (int r = 0; r < rows; r++) {
      float s = sd_max(a + r * n, n);
      if (start) {
        s = sd_sigmoid(s);
        if (r < k && c[18])
          s = fmaxf(s, .6f * b[r]);
      }
      buf[r] = s;
    }
    sd_top(buf, order, reinterpret_cast<int32_t *>(y), rows, k);
    if (start)
      for (int r = 0; r < rows; r++)
        y[k + r] = buf[r];
    return;
  }
  if (op == Ids) {
    if (worker)
      return;
    auto old = reinterpret_cast<const int32_t *>(a + k);
    auto out = reinterpret_cast<int32_t *>(y);
    int begin = b[18] ? k : 0;
    int next = b[19] ? old[k] : 0;
    for (int i = 0; i < rows; i++)
      out[i] = i < begin ? old[i] : next++;
    out[rows] = next;
    return;
  }
  for (int r = start + worker; r < start + count; r += workers) {
    auto out = y + r * n;
    switch (op) {
    case Norm:
      sd_norm(out, a + r * n, b, c, n);
      break;
    case Add:
    case Camera:
      for (int j = 0; j < n; j += 32) {
        int u = op == Camera ? r / 6 : r, v = op == Camera ? r % 6 : r;
        tl_hvx_store<true>(out + j,
                           tl_hvx_add_sf(tl_hvx_load<true>(a + u * n + j),
                                         tl_hvx_load<true>(b + v * n + j)));
      }
      break;
    case Cat:
      __builtin_memcpy(out, a + r * k, k * 4);
      __builtin_memcpy(out + k, b + r * (n - k), (n - k) * 4);
      break;
    case Embed:
      __builtin_memcpy(out, a + r * 128, 512);
      __builtin_memcpy(out + 128, b + r * 32, 128);
      __builtin_memcpy(out + 160, c + r * 32, 128);
      __builtin_memcpy(out + 192, d + r * 64, 256);
      break;
    case Split:
      for (int h = 0; h < 8; h++) {
        auto x = a + r * 8 * n + h * n;
        auto t = r < rows ? sd_half(tl_hvx_load<true>(x),
                                    n == 64 ? tl_hvx_load<true>(x + 32)
                                            : Q6_V_vzero())
                          : Q6_V_vzero();
        tl_hvx_store_bytes(reinterpret_cast<half *>(y) + (h * k + r) * n, t,
                           n * 2);
      }
      break;
    case Join:
      for (int h = 0; h < 8; h++)
        __builtin_memcpy(y + (8 * r + h) * n, a + (k * h + r) * n, n * 4);
      break;
    case Points:
      sd_points(out, a + r * (k == 13 ? 11 : 40), b + r * (k == 13 ? 18 : 600),
                c, k);
      break;
    case Probability:
      sd_probability(out, a + r * n, k, static_cast<HVX_Vector *>(scratch));
      break;
    case Refine:
      for (int j = 0; j < n; j++) {
        float val = b[r * n + j] * c[j];
        if (n == 11 && j >= 8)
          val /= d[17];
        out[j] = a[r * n + j] + val;
      }
      break;
    case Warp:
      sd_warp(out, a + r * n, b, n);
      break;
    case Insert:
      __builtin_memcpy(
          out, d[18] ? (r < k ? b + r * n : a + idx[r - k] * n) : a + r * n,
          n * 4);
      break;
    case Keep:
      if (n)
        __builtin_memcpy(out, a + idx[r] * n, n * 4);
      else {
        y[r] = c[k + idx[r]];
        if (rows == 600) {
          auto ids = reinterpret_cast<int32_t *>(y + rows);
          auto cur = reinterpret_cast<const int32_t *>(a);
          ids[r] = cur[idx[r]];
          if (!r)
            ids[rows] = cur[900];
        }
      }
      break;
    default:
      break;
    }
  }
}
#endif
