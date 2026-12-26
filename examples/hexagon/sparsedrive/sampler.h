#ifndef TL_SPARSEDRIVE_SAMPLER
#define TL_SPARSEDRIVE_SAMPLER

#include <tl_templates/hexagon/hvx_math.h>

struct SdVisible {
  float u, v;
  int point;
};

static inline void sd_visible(int32_t *data, const float *xyz,
                              const float *proj, int first, int count, int p,
                              int n, int id, int workers) {
  for (int cam = id; cam < 6; cam += workers) {
    int32_t *head = data + cam * (n * 3 + 1);
    auto hits = reinterpret_cast<SdVisible *>(head + 1);
    int valid = 0;
    auto m = proj + cam * 16;
    for (int j = 0; j < count * p; j++) {
      auto pt = xyz + (first * p + j) * 3;
      auto dot = [&](int k) {
        return m[k] * pt[0] + m[k + 1] * pt[1] + m[k + 2] * pt[2] + m[k + 3];
      };
      float z = dot(8);
      z = z > 1e-5f ? z : 1e-5f;
      float x = dot(0), y = dot(4);
      if (x <= 0 || x > 704 * z || y <= 0 || y > 256 * z)
        continue;
      float u = x / z / 704, v = y / z / 256;
      if (u > 0 && u < 1 && v > 0 && v < 1)
        hits[valid++] = {u, v, j};
    }
    *head = valid;
  }
}

static inline void sd_init(float *partial, int count) {
  auto out = reinterpret_cast<HVX_Vector *>(partial);
  for (int j = 0; j < count * 8; j++)
    out[j] = Q6_V_vzero();
}

struct SdSample {
  uint16_t prev, point, row, pixel;
  uint16_t coeff[4];
};

static_assert(sizeof(SdSample) == 16);

static inline uint16_t sd_coeff(float f) {
  uint32_t b;
  __builtin_memcpy(&b, &f, 4);
  if (b < 0x38800000u) {
    float x = f + .5f;
    __builtin_memcpy(&b, &x, 4);
    return b;
  }
  return (b - 0x38000000u + 4095 + ((b >> 13) & 1)) >> 13;
}
static inline void sd_partition(int32_t *jobs, void *scratch,
                                const int32_t *data, int cam, int level,
                                int p) {
  const int offsets[] = {0, 11264, 14080, 14784};
  const int h = 64 >> level, w = 176 >> level;
  const int nx = w / 11;
  auto hits = reinterpret_cast<const SdVisible *>(data + 1);
  auto taps = static_cast<SdSample *>(scratch);
  auto heads = jobs + 640;
  for (int i = 0; i < nx * (h / 4); i++)
    heads[i] = 0;
  for (int i = 0; i < data[0]; i++) {
    auto hit = hits[i];
    float x = hit.u * w - .5f, y = hit.v * h - .5f;
    int col = x < 0 ? -1 : int(x), row = y < 0 ? -1 : int(y);
    float fx = x - col, fy = y - row;
    float l = 1 - fx, r = fx, t = 1 - fy, b = fy;
    if (col < 0) {
      l = fx;
      r = 0;
      col = 0;
    }
    if (row < 0) {
      t = fy;
      b = 0;
      row = 0;
    }
    if (col == w - 1) {
      l = 0;
      r = 1 - fx;
      --col;
    }
    if (row == h - 1) {
      t = 0;
      b = 1 - fy;
      --row;
    }
    int bx = col / 11, by = row / 4, k = by * nx + bx;
    int ox = bx * 11, oy = by * 4;
    ox = ox > w - 12 ? w - 12 : ox;
    oy = oy > h - 5 ? h - 5 : oy;
    auto &a = taps[i];
    a.prev = heads[k];
    a.point = hit.point;
    a.row = hit.point / p;
    a.pixel = (row - oy) * 12 + col - ox;
    a.coeff[0] = sd_coeff(l * t);
    a.coeff[1] = sd_coeff(r * t);
    a.coeff[2] = sd_coeff(l * b);
    a.coeff[3] = sd_coeff(r * b);
    heads[k] = i + 1;
  }
  int size = 0;
  for (int y = 0; y < h; y += 4)
    for (int x = 0; x < w; x += 11) {
      int start = heads[y / 4 * nx + x / 11];
      if (!start)
        continue;
      int origin = (y > h - 5 ? h - 5 : y) * w + (x > w - 12 ? w - 12 : x);
      jobs[2 + size * 2] = cam * 14960 + offsets[level] + origin;
      jobs[3 + size * 2] = start;
      ++size;
    }
  jobs[0] = size;
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_apply(float *partial, const void *tile, const void *scratch,
         const float *weights, int entry, int cam, int level, int first,
         int p) {
  auto taps = static_cast<const SdSample *>(scratch);
  auto lookup = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_Vh_vsplat_R(0x0200),
                              Q6_Vh_vsplat_R(0x0301));
  lookup = Q6_Vb_vadd_VbVb(lookup, Q6_Vb_vsplat_R(level * 8));
  int ahead = entry;
  auto prefetch = [&]() __attribute__((always_inline)) {
    auto &a = taps[ahead - 1];
    auto address = weights + ((first * p + a.point) * 6 + cam) * 32;
    uint64_t shape = (uint64_t(128) << 32) | (128 << 16) | 1;
    asm volatile("l2fetch(%0,%1)" ::"r"(address), "r"(shape));
    ahead = a.prev;
  };
  for (int i = 0; i < 9 && ahead; ++i)
    prefetch();
  while (entry) {
    if (ahead)
      prefetch();
    auto a = taps[entry - 1];
    entry = a.prev;
    auto pix = static_cast<const HVX_Vector *>(tile) + 4 * a.pixel;
    auto out = reinterpret_cast<HVX_Vector *>(partial) + a.row * 8;
    auto w = reinterpret_cast<const HVX_Vector *>(
        weights)[(first * p + a.point) * 6 + cam];
    auto values = Q6_Vhf_vcvt_VsfVsf(w, w);
    auto a01 = Q6_Wh_vlut16_VbVhR_nomatch(lookup, values, level >> 1);
    auto a23 = Q6_Wh_vlut16_VbVhR_nomatch(
        Q6_Vb_vadd_VbVb(lookup, Q6_Vb_vsplat_R(4)), values, level >> 1);
    HVX_Vector scale[] = {Q6_V_lo_W(a01), Q6_V_hi_W(a01), Q6_V_lo_W(a23),
                          Q6_V_hi_W(a23)};
    auto coeff = reinterpret_cast<const uint16_t *>(a.coeff);
    auto c0 = Q6_Vh_vsplat_R(coeff[0]), c1 = Q6_Vh_vsplat_R(coeff[1]);
    auto c2 = Q6_Vh_vsplat_R(coeff[2]), c3 = Q6_Vh_vsplat_R(coeff[3]);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) {
#if __HVX_ARCH__ < 79
      auto top = Q6_Vhf_vmpyacc_VhfVhfVhf(Q6_Vhf_vmpy_VhfVhf(pix[k], c0),
                                          pix[4 + k], c1);
      auto bot = Q6_Vhf_vmpyacc_VhfVhfVhf(Q6_Vhf_vmpy_VhfVhf(pix[48 + k], c2),
                                          pix[52 + k], c3);
      auto acc = Q6_W_vcombine_VV(out[k * 2 + 1], out[k * 2]);
      auto add =
          Q6_Wsf_vmpyacc_WsfVhfVhf(acc, Q6_Vhf_vadd_VhfVhf(top, bot), scale[k]);
      out[k * 2] = Q6_V_lo_W(add);
      out[k * 2 + 1] = Q6_V_hi_W(add);
#else
      auto top = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(pix[k], c0),
                                          Q6_Vqf16_vmpy_VhfVhf(pix[4 + k], c1));
      auto bot =
          Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(pix[48 + k], c2),
                                   Q6_Vqf16_vmpy_VhfVhf(pix[52 + k], c3));
      auto v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(top, bot));
      auto term = Q6_Wqf32_vmpy_VhfVhf(v, scale[k]);
      out[k * 2] = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(term), out[k * 2]));
      out[k * 2 + 1] = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(term), out[k * 2 + 1]));
#endif
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_combine(float *output, const float *part, int first, int count, int rows,
           int id, int workers) {
  for (int r = id; r < count; r += workers) {
    auto dst = reinterpret_cast<HVX_Vector *>(output) + (first + r) * 8;
    auto src = reinterpret_cast<const HVX_Vector *>(part) + r * 8;
    for (int k = 0; k < 8; k += 2) {
      auto a = src[k], b = src[k + 1];
      for (int j = 1; j < workers; j++) {
        auto t = src + rows * j * 8;
#if __HVX_ARCH__ < 79
        a = Q6_Vsf_vadd_VsfVsf(a, t[k]);
        b = Q6_Vsf_vadd_VsfVsf(b, t[k + 1]);
#else
        a = tl_hvx_add_sf(a, t[k]);
        b = tl_hvx_add_sf(b, t[k + 1]);
#endif
      }
      auto pair = Q6_W_vshuff_VVR(b, a, -4);
      dst[k] = Q6_V_lo_W(pair);
      dst[k + 1] = Q6_V_hi_W(pair);
    }
  }
}
#endif
