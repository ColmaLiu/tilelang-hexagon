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

static inline void sd_window(float *dst, const float *src, int r, int stride) {
  int width = 22 / stride;
  for (int i = 0; i < 9; i++) {
    int y = r / width * stride + i / 3 - 1, x = r % width * stride + i % 3 - 1;
    int base = (y * 22 + x) * 256;
    if (y < 0 || y >= 8 || x < 0 || x >= 22) {
      for (int j = 0; j < 256; j++)
        dst[j * 9 + i] = 0;
    } else if (stride == 1) {
      auto p = reinterpret_cast<const half *>(src) + 14784 * 256 + base;
      for (int j = 0; j < 256; j++)
        dst[j * 9 + i] = float(p[j]);
    } else {
      for (int j = 0; j < 256; j++)
        dst[j * 9 + i] = src[base + j];
    }
  }
}

static inline void sd_modes(float *out, int r, const float *prior,
                            const float *wave, const float *cls,
                            const float *box, bool ego) {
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
    for (int j = 0; j < 128; j += 2) {
      float t = z / wave[j];
      out[128 * axis + j] = sinf(t);
      out[128 * axis + j + 1] = cosf(t);
    }
  }
}

static inline void sd_short(float *out, const float *q, const float *k,
                            const float *v, int length) {
  for (int h = 0; h < 8; h++) {
    float score[4], peak = -1.e30f;
    for (int i = 4 - length; i < 4; i++) {
      auto off = i * 512 + h * 64;
      float val = sd_sum(tl_hvx_add_sf(
                      tl_hvx_mul_sf(tl_hvx_load<true>(q + h * 64),
                                    tl_hvx_load<true>(k + off)),
                      tl_hvx_mul_sf(tl_hvx_load<true>(q + h * 64 + 32),
                                    tl_hvx_load<true>(k + off + 32)))) *
                  .125f;
      score[i] = val;
      if (val > peak)
        peak = val;
    }
    float sum = 0;
    for (int i = 4 - length; i < 4; i++) {
      score[i] = expf(score[i] - peak);
      sum += score[i];
    }
    for (int j = h * 64; j < h * 64 + 64; j += 32) {
      auto t = Q6_V_vzero();
      for (int i = 4 - length; i < 4; i++)
        t = tl_hvx_add_sf(t, tl_hvx_mul_sf(tl_hvx_splat_f(score[i] / sum),
                                           tl_hvx_load<true>(v + i * 512 + j)));
      tl_hvx_store<true>(out + j, t);
    }
  }
}

enum SdJoint {
  Window,
  Pool,
  Ego,
  Tracks,
  History,
  Append,
  Save,
  Short,
  Modes,
  Expand,
  Last,
  Widen
};
static inline void sd_joint(float *y, const float *a, const float *b,
                            const float *c, const float *d, const float *e,
                            int op, int rows, int n, int k, int start,
                            int count, int worker, int workers, void *) {
  for (int r = start + worker; r < start + count; r += workers) {
    auto out = y + r * n;
    switch (op) {
    case Window:
      sd_window(out, a, r, k);
      break;
    case Widen:
      for (int i = 0; i < n; i++)
        out[i] = float(reinterpret_cast<const half *>(a)[i]);
      break;
    case Pool:
      for (int j = 0; j < 256; j += 32) {
        auto sum = Q6_V_vzero();
        for (int i = 0; i < 44; i++)
          sum = tl_hvx_add_sf(sum, tl_hvx_load<true>(a + i * 256 + j));
        tl_hvx_store<true>(out + j,
                           tl_hvx_mul_sf(sum, tl_hvx_splat_f(1.f / 44)));
      }
      break;
    case Ego:
      __builtin_memcpy(out, a, 44);
      out[9] = c[18] ? b[6] : 0;
      break;
    case Tracks:
      reinterpret_cast<SdTrack *>(y)[r] =
          sd_track(r, a, reinterpret_cast<const int32_t *>(b),
                   reinterpret_cast<const SdTrack *>(c), d);
      break;
    case History: {
      int src = reinterpret_cast<const SdTrack *>(c)[r / 4].source;
      if (r % 4 == 3)
        __builtin_memcpy(out, a + (r / 4) * n, 4 * n);
      else if (src < 0)
        __builtin_memset(out, 0, 4 * n);
      else {
        auto item = b + (4 * src + r % 4 + 1) * n;
        if (n == 256)
          __builtin_memcpy(out, item, 1024);
        else {
          float transform[17];
          __builtin_memcpy(transform, d, 64);
          transform[16] = 0;
          sd_warp(out, item, transform, 11);
        }
      }
      break;
    }
    case Append:
      __builtin_memcpy(out, r == rows - 1 ? b : a + r * n, n * 4);
      break;
    case Save:
      __builtin_memcpy(out, r == rows - 1 ? b + 900 * n : a + r * n, n * 4);
      break;
    case Short:
      sd_short(out, a + 512 * r, b + 2048 * r, c + 2048 * r,
               reinterpret_cast<const SdTrack *>(d)[r].length);
      break;
    case Modes:
      sd_modes(out, r, a, b, c, d, rows == 18);
      break;
    case Expand:
      for (int j = 0; j < n; j += 32)
        tl_hvx_store<true>(
            out + j,
            tl_hvx_add_sf(
                tl_hvx_load<true>(a + r * n + j),
                tl_hvx_load<true>(b + (rows == 18 ? 900 : r / 6) * n + j)));
      break;
    case Last:
      __builtin_memcpy(out, a + 900 * n, n * 4);
      break;
    }
  }
}
#endif
