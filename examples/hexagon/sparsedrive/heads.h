#ifndef TL_SPARSEDRIVE_HEADS
#define TL_SPARSEDRIVE_HEADS
#include <tl_templates/hexagon/hvx_math.h>

static inline void sd_top(const float *scores, int32_t *order, int32_t *indices,
                          int n, int keep) {
  auto better = [&](int a, int b) {
    return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
  };
  for (int i = 0; i < n; ++i)
    order[i] = i;
  auto sink = [&](int i, int limit) {
    int x = order[i];
    for (int c = 2 * i + 1; c < limit; c = 2 * i + 1) {
      if (c + 1 < limit && better(order[c + 1], order[c]))
        ++c;
      if (!better(order[c], x))
        break;
      order[i] = order[c];
      i = c;
    }
    order[i] = x;
  };
  for (int i = n / 2 - 1; i >= 0; --i)
    sink(i, n);
  for (int j = 0; j < keep; ++j) {
    indices[j] = order[0];
    order[0] = order[n - 1 - j];
    sink(0, n - 1 - j);
  }
}

static inline void sd_project(float *uv, const float *xyz,
                              const float *projection, int start, int count,
                              int p, int worker) {
  for (int r = worker; r < count; r += 4) {
    for (int cam = 0; cam < 6; ++cam) {
      auto m = projection + cam * 16;
      for (int j = 0; j < p; ++j) {
        const auto a = xyz + ((start + r) * p + j) * 3;
        auto coord = [&](int t) {
          return m[t] * a[0] + m[t + 1] * a[1] + m[t + 2] * a[2] + m[t + 3];
        };
        float z = coord(8);
        z = z > 1e-5f ? z : 1e-5f;
        float *out = uv + ((r * p + j) * 6 + cam) * 2;
        out[0] = (coord(0) / z) / 704.f;
        out[1] = (coord(4) / z) / 256.f;
      }
    }
  }
}

static inline void sd_add_pixel(HVX_Vector *out, const HVX_Vector *pixel,
                                const float *weights, float coeff) {
#pragma clang loop unroll(full)
  for (int pair = 0; pair < 4; ++pair) {
    HVX_VectorPair split = tl_hvx_convert_hf_to_sf(pixel[pair]);
    HVX_VectorPair ordered =
        Q6_W_vshuff_VVR(Q6_V_hi_W(split), Q6_V_lo_W(split), -4);
    int i = 2 * pair;
    out[i] =
        tl_hvx_add_sf(out[i], tl_hvx_mul_sf(tl_hvx_splat_f(weights[i] * coeff),
                                            Q6_V_lo_W(ordered)));
    out[i + 1] = tl_hvx_add_sf(
        out[i + 1], tl_hvx_mul_sf(tl_hvx_splat_f(weights[i + 1] * coeff),
                                  Q6_V_hi_W(ordered)));
  }
}

template <class Emit>
static inline void sd_corners(const float *uv, int w, int h, Emit emit) {
  float u = uv[0], v = uv[1];
  if (!(u > 0 && u < 1 && v > 0 && v < 1))
    return;
  float x = u * w - .5f, y = v * h - .5f;
  int col = x < 0 ? -1 : int(x), row = y < 0 ? -1 : int(y);
  float fx = x - col, fy = y - row;
  for (int dy = 0; dy < 2; dy++)
    for (int dx = 0; dx < 2; dx++) {
      if (unsigned(row + dy) < unsigned(h) && unsigned(col + dx) < unsigned(w))
        emit(row + dy, col + dx, (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx));
    }
}

static inline void sd_direct(float *dst, const void *src, const float *uv,
                             const float *weight, int start, int count, int p,
                             int worker) {
  const int offsets[] = {0, 11264, 14080, 14784};
  for (int r = worker; r < count; r += 4) {
    HVX_Vector sums[8] = {};
    for (int j = r * p; j < (r + 1) * p; ++j)
      for (int cam = 0; cam < 6; ++cam) {
        int a = j * 6 + cam;
        auto pt = uv + a * 2;
        if (!(pt[0] > 0 && pt[0] < 1 && pt[1] > 0 && pt[1] < 1))
          continue;
        for (int level = 0; level < 4; ++level) {
          int w = 176 >> level;
          sd_corners(pt, w, 64 >> level, [&](int row, int col, float coeff) {
            int index = cam * 14960 + offsets[level] + row * w + col;
            sd_add_pixel(sums, static_cast<const HVX_Vector *>(src) + index * 4,
                         weight + ((start * p * 6 + a) * 4 + level) * 8, coeff);
          });
        }
      }
    for (int i = 0; i < 8; i++)
      reinterpret_cast<HVX_Vector *>(dst)[(r + start) * 8 + i] = sums[i];
  }
}

// One list per 8x8 patch, at most four corners per point for a camera and
// level.
struct SdCorner {
  int next;
  int packed;
  float alpha;
};
static inline void sd_bins(int32_t *bins, void *records, const float *uv,
                           int count, int p, int cam, int level) {
  int w = 176 >> level, h = 64 >> level, stride = (w + 7) / 8;
  for (int i = 0; i < stride * (h / 8); ++i)
    bins[i] = -1;
  auto events = static_cast<SdCorner *>(records);
  int tail = 0;
  for (int j = 0; j < count * p; ++j) {
    sd_corners(uv + (j * 6 + cam) * 2, w, h, [&](int y, int x, float coeff) {
      int key = y / 8 * stride + x / 8;
      int base = x / 8 * 8;
      int pixel = y % 8 * 8 + x - (base + 8 > w ? w - 8 : base);
      events[tail] = {bins[key], j * 64 + pixel, coeff};
      bins[key] = tail++;
    });
  }
}
static inline void sd_patch(float *partial, const void *tile,
                            const void *records, int entry, const float *weight,
                            int start, int p, int cam, int level) {
  auto events = static_cast<const SdCorner *>(records);
  while (entry >= 0) {
    SdCorner a = events[entry];
    int j = a.packed / 64;
    sd_add_pixel(reinterpret_cast<HVX_Vector *>(partial) + (j / p) * 8,
                 static_cast<const HVX_Vector *>(tile) + (a.packed % 64) * 4,
                 weight + (((start * p + j) * 6 + cam) * 4 + level) * 8,
                 a.alpha);
    entry = a.next;
  }
}
#endif
