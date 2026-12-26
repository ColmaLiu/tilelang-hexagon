#ifndef TL_SPARSEDRIVE_POINTS
#define TL_SPARSEDRIVE_POINTS

struct SdTap {
  int pixel;
  const float *w;
  float factor;
};

static inline void sd_fetch(const void *src, int bytes) {
  uint64_t shape = (uint64_t(bytes) << 32) | (uint64_t(bytes) << 16) | 1;
  asm volatile("l2fetch(%0,%1)" : : "r"(src), "r"(shape));
}

// A camera can contribute at most four pixels per level and point. Pixel
// indices include the level, so overlapping levels never share coefficients.
template <bool Merge>
static inline void sd_query(float *dst, const void *features, const float *xyz,
                            const float *weights, const float *proj,
                            void *scratch, int first, int count, int p,
                            int worker, int workers, int ahead) {
  const int offsets[] = {0, 11264, 14080, 14784};
  auto slot = static_cast<int *>(scratch);
  auto list = reinterpret_cast<SdTap *>(slot + 14960);
  auto coeff = reinterpret_cast<float *>(list + p * 16);
  if constexpr (Merge)
    __builtin_memset(slot, 0, sizeof(int) * 14960);
  for (int i = worker; i < count; i += workers) {
    int r = i + first;
    HVX_Vector sums[8] = {};
    for (int cam = 0; cam < 6; cam++) {
      auto m = proj + cam * 16;
      auto image = static_cast<const HVX_Vector *>(features) + cam * 14960 * 4;
      int end = 0;
      for (int j = 0; j < p; j++) {
        auto pt = xyz + (r * p + j) * 3;
        auto dot = [&](int t) {
          return m[t] * pt[0] + m[t + 1] * pt[1] + m[t + 2] * pt[2] + m[t + 3];
        };
        float z = dot(8);
        z = z > 1e-5f ? z : 1e-5f;
        float x = dot(0), y = dot(4);
        if (x <= 0 || y <= 0 || x > z * 704 || y > z * 256)
          continue;
        float uv[] = {x / z / 704, y / z / 256};
        for (int l = 0; l < 4; l++) {
          int w = 176 >> l;
          auto values = weights + (((r * p + j) * 6 + cam) * 4 + l) * 8;
          sd_corners(uv, w, 64 >> l, [&](int row, int col, float alpha) {
            int ix = offsets[l] + row * w + col;
            if constexpr (Merge) {
              int key = slot[ix];
              if (!key) {
                float *target = coeff + end * 8;
                list[end] = {ix, target, 1.f};
                slot[ix] = ++end;
                for (int g = 0; g < 8; g++)
                  target[g] = alpha * values[g];
              } else {
                float *target = coeff + (key - 1) * 8;
                for (int g = 0; g < 8; g++)
                  target[g] += alpha * values[g];
              }
            } else
              list[end++] = {ix, values, alpha};
          });
        }
      }
      int next = 0;
      for (int t = 0; t < end; t++) {
        while (ahead > 0 && next < end && next < t + ahead) {
          int ix = list[next++].pixel;
          bool pair = next < end && list[next].pixel == ix + 1;
          sd_fetch(image + 4 * ix, pair ? 1024 : 512);
          next += pair;
        }
        auto a = list[t];
        if constexpr (Merge)
          slot[a.pixel] = 0;
        sd_add_pixel(sums, image + a.pixel * 4, a.w, a.factor);
      }
    }
    for (int j = 0; j < 8; ++j)
      reinterpret_cast<HVX_Vector *>(dst)[r * 8 + j] = sums[j];
  }
}
static inline void sd_gather(float *dst, const void *features, const float *xyz,
                             const float *weights, const float *proj,
                             void *scratch, int first, int count, int p,
                             int worker, int workers, int ahead, int merge) {
  if (merge)
    sd_query<true>(dst, features, xyz, weights, proj, scratch, first, count, p,
                   worker, workers, ahead);
  else
    sd_query<false>(dst, features, xyz, weights, proj, scratch, first, count, p,
                    worker, workers, ahead);
}
#endif
