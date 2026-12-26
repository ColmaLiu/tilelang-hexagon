#ifndef TL_SPARSEDRIVE_SAMPLER
#define TL_SPARSEDRIVE_SAMPLER

#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_math.h>

// A triple of vectors keeps the coordinates and the original probability row.
struct SdVisible {
  float u[32], v[32];
  uint32_t index[32];
};

// Deinterleave the XYZ triples. Lane i holds point (11*i)%32.
TL_HEXAGON_IEEE_ARITHMETIC static inline uint32_t
sd_screen(const float *pt, const float *m, float guard, float *out) {
  alignas(128) static constexpr int groups[32] = {
      0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
      1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1};
  HVX_Vector input[3];
  __builtin_memcpy(input, pt, sizeof input);
  auto a = input[0], b = input[1], c = input[2];
  auto g = *reinterpret_cast<const HVX_Vector *>(groups);
  auto first = Q6_Q_vcmp_eq_VwVw(g, Q6_V_vzero()),
       second = Q6_Q_vcmp_eq_VwVw(g, Q6_V_vsplat_R(1));
  auto x = Q6_V_vmux_QVV(first, a, Q6_V_vmux_QVV(second, b, c));
  auto y =
      Q6_V_vror_VR(Q6_V_vmux_QVV(first, c, Q6_V_vmux_QVV(second, a, b)), 4);
  auto z =
      Q6_V_vror_VR(Q6_V_vmux_QVV(first, b, Q6_V_vmux_QVV(second, c, a)), 8);
  auto dot = [&](int k) __attribute__((always_inline)) {
    auto s = tl_hvx_mul_sf(x, tl_hvx_splat_f(m[k]));
    auto t = tl_hvx_mul_sf(y, tl_hvx_splat_f(m[k + 1]));
    auto u = tl_hvx_mul_sf(z, tl_hvx_splat_f(m[k + 2]));
    return tl_hvx_add_sf(tl_hvx_add_sf(tl_hvx_add_sf(s, t), u),
                         tl_hvx_splat_f(m[k + 3]));
  };
  HVX_Vector px = dot(0), py = dot(4),
             d = Q6_Vsf_vmax_VsfVsf(dot(8), tl_hvx_splat_f(1.e-5f));
  auto xmax = tl_hvx_mul_sf(tl_hvx_splat_f(704), d),
       ymax = tl_hvx_mul_sf(tl_hvx_splat_f(256), d);
  auto m1 = Q6_Vsf_vmin_VsfVsf(px, tl_hvx_sub_sf(xmax, px));
  auto m2 = Q6_Vsf_vmin_VsfVsf(py, tl_hvx_sub_sf(ymax, py));
  auto margin = Q6_Vsf_vmin_VsfVsf(m1, m2);
  auto recip = tl_hvx_recip_vsf(d);
  auto tmp = reinterpret_cast<HVX_Vector *>(out);
  // Revisit a narrow band around each gate in scalar FP32. Scale the
  // band with the inputs to cover cancellation in the matrix product.
  auto mask = Q6_V_vsplat_R(0x7fffffff);
  auto magnitude =
      Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x, mask), Q6_V_vand_VV(y, mask));
  magnitude = Q6_Vsf_vmax_VsfVsf(magnitude, Q6_V_vand_VV(z, mask));
  auto tol = tl_hvx_mul_sf(tl_hvx_splat_f(guard),
                           Q6_Vsf_vmax_VsfVsf(magnitude, tl_hvx_splat_f(1.f)));
  auto accepted = Q6_Q_vcmp_gt_VsfVsf(margin, tol);
  auto rejected =
      Q6_Q_vcmp_gt_VsfVsf(Q6_V_vxor_VV(margin, Q6_V_vsplat_R(0x80000000)), tol);
  // One bit per candidate. Preserve the old lane order, including
  // uncertain projections that still need the scalar check.
  alignas(128) static constexpr uint32_t laneBits[32] = {
      1U,          2U,         4U,        8U,         16U,        32U,
      64U,         128U,       256U,      512U,       1024U,      2048U,
      4096U,       8192U,      16384U,    32768U,     65536U,     131072U,
      262144U,     524288U,    1048576U,  2097152U,   4194304U,   8388608U,
      16777216U,   33554432U,  67108864U, 134217728U, 268435456U, 536870912U,
      1073741824U, 2147483648U};
  auto bit = Q6_V_vmux_QVV(rejected, Q6_V_vzero(),
                           *reinterpret_cast<const HVX_Vector *>(laneBits));
#pragma clang loop unroll(full)
  for (int d = 64; d >= 4; d /= 2)
    bit = Q6_V_vor_VV(bit, Q6_V_vror_VR(bit, d));
  tmp[0] =
      Q6_V_vmux_QVV(accepted, tl_hvx_splat_f(1),
                    Q6_V_vmux_QVV(rejected, tl_hvx_splat_f(-1), Q6_V_vzero()));
  tmp[1] = tl_hvx_mul_sf(tl_hvx_mul_sf(px, recip), tl_hvx_splat_f(1.f / 704));
  tmp[2] = tl_hvx_mul_sf(tl_hvx_mul_sf(py, recip), tl_hvx_splat_f(1.f / 256));
  return Q6_R_vextract_VR(bit, 0);
}

static inline void sd_visible(int32_t *data, const float *xyz,
                              const float *proj, int first, int count, int p,
                              int n, int id, int workers) {
  auto base = xyz + first * p * 3;
  for (int cam = id; cam < 6; cam += workers) {
    int32_t *head = data + cam * (n * 3 + 32);
    auto hits = reinterpret_cast<SdVisible *>(head + 32);
    int valid = 0;
    auto m = proj + cam * 16;
    float guard = 0;
    for (int j = 0; j < 12; j++) {
      float scale = __builtin_fabsf(m[j]) * (j < 8 ? 1.f : 704.f);
      guard = guard > scale ? guard : scale;
    }
    guard *= 0x1p-16f;
    // Collect 32 visible points on the stack, then write three vectors to
    // VTCM. The padding loop below also flushes the last partial group.
    alignas(128) SdVisible line;
    auto append = [&](int j, float u, float v) __attribute__((always_inline)) {
      line.u[valid % 32] = u;
      line.v[valid % 32] = v;
      line.index[valid % 32] = j + ((p == 13 ? j / 13 : j / 300) << 16);
      ++valid;
      if (valid % 32 == 0) {
        auto dst = reinterpret_cast<HVX_Vector *>(hits + valid / 32 - 1);
        auto src = reinterpret_cast<const HVX_Vector *>(&line);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
      }
    };
    auto exact = [&](int j) {
      auto pt = base + j * 3;
      auto dot = [&](int k) {
        return m[k] * pt[0] + m[k + 1] * pt[1] + m[k + 2] * pt[2] + m[k + 3];
      };
      float z = dot(8);
      z = z > 1e-5f ? z : 1e-5f;
      float x = dot(0), y = dot(4);
      if (x <= 0 || y <= 0)
        return;
      float u = x / z / 704, v = y / z / 256;
      if (u > 0 && u < 1 && v > 0 && v < 1)
        append(j, u, v);
    };
    int j = 0;
    for (; j + 32 <= count * p; j += 32) {
      alignas(128) float tmp[96];
      auto keep = sd_screen(base + j * 3, m, guard, tmp);
      while (keep) {
        int i = __builtin_ctz(keep);
        keep &= keep - 1;
        int index = j + ((11 * i) & 31);

        float u = tmp[32 + i], v = tmp[64 + i];
        if (tmp[i] > 0 && u > 0 && u < 1 && v > 0 && v < 1)
          append(index, u, v);
        else
          exact(index);
      }
    }
    for (; j < count * p; j++)
      exact(j);
    *head = valid;
    while (valid % 32)
      append(0, 0, 0);
  }
}
static inline void sd_init(float *partial, int count) {
  auto out = reinterpret_cast<HVX_Vector *>(partial);
  for (int j = 0; j < count * 8; j++)
    out[j] = Q6_V_vzero();
}

static inline void sd_assign(int32_t *jobs, const int32_t *points, int n,
                             int id, int workers) {
  // Slots 0..513 are reused for patch descriptors. The final 64 words
  // hold a stable per-worker schedule shared by all partition calls.
  if (workers == 4) {
    for (int c = 0; c < 6; c++) {
      jobs[960 + 2 * c] = c;
      jobs[961 + 2 * c] = (c + id) % 4;
    }
    jobs[1023] = 6;
    return;
  }
  // Start with the busiest camera. Charge each task one unit per
  // visible point and a small allowance for DMA proportional to area
  // (roughly two point costs per P2 patch). Every worker computes the
  // same assignment independently and keeps only its own tasks.
  int count[6], load[6] = {}, size = 0;
  for (int c = 0; c < 6; c++)
    count[c] = points[c * (3 * n + 32)];
  for (int j = 0; j < 6; j++) {
    int next = 0;
    for (int c = 1; c < 6; c++)
      if (count[c] > count[next])
        next = c;
    for (int l = 0; l < 4; l++) {
      int best = 0;
      for (int k = 1; k < workers; k++)
        if (load[k] < load[best])
          best = k;
      load[best] += count[next] + (480 >> (2 * l));
      if (id == best) {
        jobs[960 + size * 2] = next;
        jobs[961 + size * 2] = l;
        ++size;
      }
    }
    count[next] = -1;
  }
  jobs[1023] = size;
}

struct alignas(16) SdSample {
  uint16_t prev, pixel, point, row;
  uint16_t coeff[4];
};
static_assert(sizeof(SdSample) == 16);

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_partition(int32_t *jobs, void *scratch, const int32_t *data, int cam,
             int level, int offset, int block) {
  const int offsets[] = {0, 11264, 14080, 14784};
  const int h = 64 >> level, w = 176 >> level;
  const int nx = w / 11;
  auto hits =
      reinterpret_cast<const HVX_Vector *>(data + 32) + 3 * (offset / 32);
  auto packed = static_cast<HVX_Vector *>(scratch);
  // 16 by 16 bins at P2. One-based links leave zero for an empty bin.
  int heads[256] = {};
  HVX_Vector zero = Q6_V_vzero(), one = tl_hvx_splat_f(1.f),
             half = tl_hvx_splat_f(.5f);
  HVX_Vector limitX = Q6_V_vsplat_R(w - 2), limitY = Q6_V_vsplat_R(h - 2);
  HVX_Vector width = tl_hvx_splat_f(w), height = tl_hvx_splat_f(h);
  HVX_Vector mx = Q6_V_vsplat_R(nx - 1), my = Q6_V_vsplat_R(h / 4 - 1);
  int valid = data[0] - offset;
  if (valid > block)
    valid = block;
  for (int i = 0; i < valid; i += 32) {
    HVX_Vector x = tl_hvx_sub_sf(tl_hvx_mul_sf(hits[0], width), half);
    HVX_Vector y = tl_hvx_sub_sf(tl_hvx_mul_sf(hits[1], height), half);
    auto col =
        Q6_Vw_vmin_VwVw(limitX, Q6_Vw_vmax_VwVw(zero, Q6_Vw_equals_Vsf(x)));
    auto row =
        Q6_Vw_vmin_VwVw(limitY, Q6_Vw_vmax_VwVw(zero, Q6_Vw_equals_Vsf(y)));
    auto dx = tl_hvx_sub_sf(x, Q6_Vsf_equals_Vw(col)),
         dy = tl_hvx_sub_sf(y, Q6_Vsf_equals_Vw(row));
    // Tent functions decay to zero across the half-pixel image boundary.
    auto tent = [&](HVX_Vector v) __attribute__((always_inline)) {
      return Q6_Vsf_vmax_VsfVsf(
          zero, tl_hvx_sub_sf(one, Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff))));
    };
    auto l = tent(dx), r = tent(tl_hvx_sub_sf(one, dx)), t = tent(dy),
         b = tent(tl_hvx_sub_sf(one, dy));
    auto top = Q6_Vhf_vcvt_VsfVsf(tl_hvx_mul_sf(l, t), tl_hvx_mul_sf(r, t));
    auto bot = Q6_Vhf_vcvt_VsfVsf(tl_hvx_mul_sf(l, b), tl_hvx_mul_sf(r, b));
    // 1490/16384 gives floor(x/11) on [0,175].
    auto bx = Q6_Vuw_vlsr_VuwR(Q6_Vw_vmpyi_VwRh(col, 0x05d205d2), 14);
    auto by = Q6_Vuw_vlsr_VuwR(row, 2);
    auto key = Q6_Vw_vadd_VwVw(bx, Q6_Vw_vasl_VwR(by, 4 - level));
    auto ox = Q6_Vw_vmpyi_VwRh(bx, 0x000b000b);
    auto hrem = Q6_Vw_vsub_VwVw(
        Q6_Vw_vsub_VwVw(col, ox),
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(bx, mx), Q6_V_vsplat_R(-1), zero));
    auto vrem = Q6_Vw_vsub_VwVw(
        Q6_V_vand_VV(row, Q6_V_vsplat_R(3)),
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(by, my), Q6_V_vsplat_R(-1), zero));
    auto pixel = Q6_Vw_vadd_VwVw(hrem, Q6_Vw_vmpyi_VwRh(vrem, 0x000c000c));
    // Link the live lanes on the stack before the vector store. Scalar
    // reads of the previous records from VTCM are expensive on both DSPs.
    alignas(128) int indices[32];
    *reinterpret_cast<HVX_Vector *>(indices) = key;
    int live = valid - i;
    if (live > 32)
      live = 32;
    for (int q = 0; q < live; ++q) {
      int idx = indices[q];
      indices[q] = heads[idx];
      heads[idx] = i + q + 1;
    }
    key = *reinterpret_cast<const HVX_Vector *>(indices);
    auto pos = Q6_V_vor_VV(key, Q6_Vw_vasl_VwR(pixel, 16));
    auto a = Q6_W_vshuff_VVR(hits[2], pos, -4);
    auto c = Q6_W_vshuff_VVR(bot, top, -4);
    auto lo = Q6_W_vshuff_VVR(Q6_V_lo_W(c), Q6_V_lo_W(a), -8);
    auto hi = Q6_W_vshuff_VVR(Q6_V_hi_W(c), Q6_V_hi_W(a), -8);
    packed[0] = Q6_V_lo_W(lo);
    packed[1] = Q6_V_hi_W(lo);
    packed[2] = Q6_V_lo_W(hi);
    packed[3] = Q6_V_hi_W(hi);
    packed += 4;
    hits += 3;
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

// Read the probabilities of each visible point once for all four levels.
// Each vector holds a pair of complete rows, interleaved by group.
// Round up to pairs using the padding left by sd_visible. An unusually
// dense camera can use the direct path without overflowing the cache.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_stage(void *dest, int32_t *points, const float *weight, int n, int capacity,
         int first, int p, int id, int workers) {
  int offset = 0;
  for (int c = 0; c < 6; ++c) {
    auto head = points + c * (3 * n + 32);
    auto hits = reinterpret_cast<const SdVisible *>(head + 32);
    int pairs = (head[0] + 1) / 2;
    bool fits = offset + pairs <= capacity;
    if (id == 0)
      head[1] = fits ? offset : -1;
    if (!fits)
      continue;
    auto row = [&](int i) __attribute__((always_inline)) {
      int index = hits[i / 32].index[i % 32] & 65535;
      return reinterpret_cast<const HVX_Vector *>(weight) +
             (index + first * p) * 6 + c;
    };
    auto prefetch = [&](int i) __attribute__((always_inline)) {
      uint64_t shape = (uint64_t(128) << 32) | (128 << 16) | 1;
      asm volatile("l2fetch(%0,%1)" ::"r"(row(2 * i)), "r"(shape));
      asm volatile("l2fetch(%0,%1)" ::"r"(row(2 * i + 1)), "r"(shape));
    };
    int begin = pairs * id / workers, end = pairs * (id + 1) / workers;
    for (int j = begin; j < begin + 8 && j < end; ++j)
      prefetch(j);
    for (int j = begin; j < end; ++j) {
      if (j + 8 < end)
        prefetch(j + 8);
      static_cast<HVX_Vector *>(dest)[offset + j] =
          Q6_Vhf_vcvt_VsfVsf(*row(2 * j), *row(2 * j + 1));
    }
    offset += pairs;
  }
}

// Camera logits contribute exp(C - max(C)) separately for each point,
// level and group. The softmax denominator uses the sum over all cameras.
// Bias was already included once in each of the two affine projections.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_camera_table(void *memory, const float *logits, const float *bias, int rows,
                int p, int id, int workers) {
  auto table = static_cast<HVX_Vector *>(memory);
  auto camera = reinterpret_cast<const HVX_Vector *>(logits) + rows * p;
  auto b = reinterpret_cast<const HVX_Vector *>(bias);
  for (int j = id; j < p; j += workers) {
    auto peak = tl_hvx_splat_f(-3e38f);
    for (int c = 0; c < 6; ++c)
      peak = Q6_Vsf_vmax_VsfVsf(peak, camera[c * p + j]);
    auto sum = Q6_V_vzero();
    for (int c = 0; c < 6; ++c) {
      auto v = tl_hvx_exp_vsf(tl_hvx_sub_sf(camera[c * p + j], peak));
      table[(2 + c) * p + j] = v;
      sum = tl_hvx_add_sf(sum, v);
    }
    table[j] = tl_hvx_sub_sf(peak, b[j]);
    table[p + j] = sum;
  }
}

// Transpose [level, point, group] to [point, level, group] in pairs.
// Odd point counts are padded independently for each row.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_pack_terms(HVX_Vector *dst, const HVX_Vector *src, int p) {
  auto data = reinterpret_cast<const float *>(src);
  int j = 0;
  for (; j + 4 <= p; j += 4) {
    auto read = [&](int i) TL_HEXAGON_VECTOR_INLINE {
      return tl_hvx_loadu(data + (i * p + j) * 8);
    };
    auto ab = Q6_W_vshuff_VVR(read(1), read(0), -32);
    auto cd = Q6_W_vshuff_VVR(read(3), read(2), -32);
    auto lo = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), -64);
    auto hi = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), -64);
    dst[j / 2] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(lo), Q6_V_hi_W(lo));
    dst[j / 2 + 1] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(hi), Q6_V_hi_W(hi));
  }
  // Only P=13 has a tail, with one remaining point.
  if (j < p) {
    alignas(128) float a[32];
    for (int i = 0; i < 4; ++i)
      __builtin_memcpy(a + i * 8, data + (i * p + j) * 8, 32);
    auto t = *reinterpret_cast<HVX_Vector *>(a);
    dst[j / 2] = Q6_Vhf_vcvt_VsfVsf(t, t);
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_factors_for_samples(void *dest, const void *memory, void *scratch,
                       const float *logits, int first, int count, int p, int id,
                       int workers) {
  auto table = static_cast<const HVX_Vector *>(memory);
  auto q = static_cast<HVX_Vector *>(scratch);
  auto dst = static_cast<HVX_Vector *>(dest);
  int stride = (p + 1) / 2;
  for (int c = id; c < 6; c += workers)
    sd_pack_terms(dst + c * stride, table + (2 + c) * p, p);
  for (int r = id; r < count; r += workers) {
    auto row = reinterpret_cast<const HVX_Vector *>(logits) + (r + first) * p;
    auto peak = tl_hvx_splat_f(-3e38f);
    for (int j = 0; j < p; ++j) {
      q[j] = tl_hvx_add_sf(row[j], table[j]);
      peak = Q6_Vsf_vmax_VsfVsf(peak, q[j]);
    }
    for (int k = 64; k >= 32; k /= 2)
      peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, k));
    auto sum = Q6_V_vzero();
    for (int j = 0; j < p; ++j) {
      q[j] = tl_hvx_exp_vsf(tl_hvx_sub_sf(q[j], peak));
      sum = tl_hvx_add_sf(sum, tl_hvx_mul_sf(q[j], table[p + j]));
    }
    for (int k = 64; k >= 32; k /= 2)
      sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, k));
    // Keep small map probabilities away from the half subnormal range.
    // Both factors are at most one. Undo 2^14 in the FP32 reduction.
    auto inv = tl_hvx_mul_sf(tl_hvx_recip_vsf(sum), tl_hvx_splat_f(16384.f));
    for (int j = 0; j < p; ++j)
      q[j] = tl_hvx_mul_sf(q[j], inv);
    sd_pack_terms(dst + (6 + r) * stride, q, p);
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_apply(float *partial, const void *tile, const void *scratch,
         const float *weights, int entry, int cam, int level, int first, int p,
         const void *packed, int start, int index, int fused) {
  auto taps = static_cast<const SdSample *>(scratch);
  // Each 128-byte row holds all 4x8 weights. Duplicate converted
  // half lanes for vlut16. Each pair of groups shares one vector.
  auto lookup = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_Vh_vsplat_R(0x0200),
                              Q6_Vh_vsplat_R(0x0301));
  lookup = Q6_Vb_vadd_VbVb(lookup, Q6_Vb_vsplat_R(level * 8));
  // Lists are in reverse point order. The next probability row
  // usually belongs to another query, several cache lines away.
  int ahead = fused || start >= 0 ? 0 : entry;
  auto prefetch = [&]() __attribute__((always_inline)) {
    auto &a = taps[ahead - 1];
    auto address = weights + ((first * p + a.point) * 6 + cam) * 32;
    uint64_t shape = (uint64_t(128) << 32) | (128 << 16) | 1;
    asm volatile("l2fetch(%0,%1)" ::"r"(address), "r"(shape));
    ahead = a.prev;
  };
  for (int i = 0; i < 9 && ahead; ++i)
    prefetch();
  HVX_Vector out[8];
  int row = -1;
  auto write = [&]() __attribute__((always_inline)) {
    auto dest = reinterpret_cast<HVX_Vector *>(partial) + row * 8;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++)
      dest[j] = out[j];
  };
  while (entry) {
    if (ahead)
      prefetch();
    int local = entry - 1;
    // Keep both halves in scalar register pairs. Without this constraint
    // Clang extracts the fields with eight separate halfword loads from
    // VTCM instead of issuing two doubleword loads together.
    uint64_t u, v;
    __builtin_memcpy(&u, taps + local, 8);
    __builtin_memcpy(&v, taps[local].coeff, 8);
    asm volatile("" : "+r"(u), "+r"(v));
    SdSample a;
    __builtin_memcpy(&a, &u, 8);
    __builtin_memcpy(a.coeff, &v, 8);
    entry = a.prev;
    auto pix = static_cast<const HVX_Vector *>(tile) + 4 * a.pixel;
    if (row != a.row) {
      if (row >= 0)
        write();
      row = a.row;
      auto src = reinterpret_cast<HVX_Vector *>(partial) + row * 8;
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++)
        out[j] = src[j];
    }
    HVX_Vector values;
    if (fused || start >= 0) {
      auto v = static_cast<const HVX_Vector *>(packed);
      int j;
      if (fused) {
        int stride = (p + 1) / 2;
        j = a.point - a.row * p;
        auto camera = v[cam * stride + j / 2];
        auto query = v[(6 + a.row) * stride + j / 2];
#if __HVX_ARCH__ < 79
        values = Q6_Vhf_vmpy_VhfVhf(query, camera);
#else
        values = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(query, camera));
#endif
      } else {
        j = local + index;
        values = v[start + j / 2];
      }
      // Select the even or odd point, then repeat for both table halves.
      values = Q6_V_vror_VR(values, 2 * (j & 1));
      values = Q6_Vh_vshuffe_VhVh(values, values);
    } else {
      auto w = reinterpret_cast<const HVX_Vector *>(
          weights)[(first * p + a.point) * 6 + cam];
      values = Q6_Vhf_vcvt_VsfVsf(w, w);
    }
    auto a01 = Q6_Wh_vlut16_VbVhR_nomatch(lookup, values, level >> 1);
    auto a23 = Q6_Wh_vlut16_VbVhR_nomatch(
        Q6_Vb_vadd_VbVb(lookup, Q6_Vb_vsplat_R(4)), values, level >> 1);
    HVX_Vector scale[] = {Q6_V_lo_W(a01), Q6_V_hi_W(a01), Q6_V_lo_W(a23),
                          Q6_V_hi_W(a23)};
    auto coeff = a.coeff;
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
  if (row >= 0)
    write();
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_combine(float *output, const float *part, int first, int count, int rows,
           int id, int workers, int fused) {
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
      if (fused) {
        auto scale = tl_hvx_splat_f(0x1p-14f);
        a = tl_hvx_mul_sf(a, scale);
        b = tl_hvx_mul_sf(b, scale);
      }
      auto pair = Q6_W_vshuff_VVR(b, a, -4);
      dst[k] = Q6_V_lo_W(pair);
      dst[k + 1] = Q6_V_hi_W(pair);
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_expand(void *out, const void *in, const float *quant, int level) {
  auto dst = static_cast<HVX_Vector *>(out);
  auto src = static_cast<const HVX_Vector *>(in);
  auto z = Q6_Vh_vsplat_R(int(quant[level + 4]));
  auto scale = tl_hvx_splat_hf(quant[level]);
  for (int k = 0; k < 120; k++) {
    HVX_VectorPair pair = Q6_Wuh_vunpack_Vub(src[k]);
    auto a = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_lo_W(pair), z));
    auto b = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_hi_W(pair), z));
#if __HVX_ARCH__ < 79
    dst[2 * k] = Q6_Vhf_vmpy_VhfVhf(a, scale);
    dst[2 * k + 1] = Q6_Vhf_vmpy_VhfVhf(b, scale);
#else
    dst[2 * k] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, scale));
    dst[2 * k + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b, scale));
#endif
  }
}
#endif
