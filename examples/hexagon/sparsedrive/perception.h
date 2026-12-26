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

static inline void sd_points(float *dst, const float *a, const float *off,
                             const float *prior) {
  float dim[3] = {expf(a[3]), expf(a[4]), expf(a[5])};
  for (int j = 0; j < 13; j++) {
    auto component = [&](int k) {
      return dim[k] * (j < 7 ? prior[j * 3 + k] : off[(j - 7) * 3 + k]);
    };
    float x = component(0), y = component(1);
    dst[3 * j] = a[0] + x * a[7] - y * a[6];
    dst[3 * j + 1] = a[1] + x * a[6] + y * a[7];
    dst[3 * j + 2] = a[2] + component(2);
  }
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

enum SdRow { Norm, Add, Refine, Warp, Select, Insert, Keep, Ids };
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_rows(float *y, const float *a, const float *b, const float *c,
        const float *d, const float *e, int op, int rows, int n, int k,
        int start, int count, int worker, int workers) {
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
      for (int j = 0; j < n; j += 32)
        tl_hvx_store<true>(out + j,
                           tl_hvx_add_sf(tl_hvx_load<true>(a + r * n + j),
                                         tl_hvx_load<true>(b + r * n + j)));
      break;
    case Refine:
      for (int j = 0; j < n; j++) {
        float val = b[r * n + j] * c[j];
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
