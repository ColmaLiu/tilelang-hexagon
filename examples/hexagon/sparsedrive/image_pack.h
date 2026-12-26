#ifndef TL_SPARSEDRIVE_IMAGE_PACK
#define TL_SPARSEDRIVE_IMAGE_PACK

#include <tl_templates/hexagon/hvx_lanes.h>

// Write HMX activation tiles directly. A row is one output pixel. Each vector
// interleaves two half rows or four byte rows across 32 input channels.
template <class E>
static inline void sd_windows(E *a, const E *image, int start, int rows,
                              int height, int width, int channels, int size,
                              int stride, int zero) {
  constexpr int group = 4 / sizeof(E);
  constexpr int lanes = 32 * group;
  const int k = size * size * channels;
  const int ow = width / stride;
  const int pixels = height / stride * ow;
  const HVX_Vector pad = Q6_Vb_vsplat_R(zero);
  for (int row = 0; row < rows; row += group) {
    int ys[group], xs[group];
#pragma clang loop unroll(full)
    for (int r = 0; r < group; ++r) {
      int p = start + row + r;
      ys[r] = p < pixels ? p / ow * stride - size / 2 : height;
      xs[r] = p % ow * stride - size / 2;
    }
    auto *dst = reinterpret_cast<HVX_Vector *>(a) +
                row / (16 * group) * (k / 32) * 16 + row / group % 16;
    for (int dy = 0; dy < size; ++dy) {
      for (int dx = 0; dx < size; ++dx) {
        const E *src[group];
#pragma clang loop unroll(full)
        for (int r = 0; r < group; ++r) {
          int y = ys[r] + dy, x = xs[r] + dx;
          src[r] =
              unsigned(y) < unsigned(height) && unsigned(x) < unsigned(width)
                  ? image + (y * width + x) * channels
                  : nullptr;
        }
        for (int c = 0; c < channels; c += lanes) {
          HVX_Vector v[group];
#pragma clang loop unroll(full)
          for (int r = 0; r < group; ++r) {
            v[r] = !src[r] ? pad
                   : channels < lanes
                       ? tl_hvx_load_bytes(src[r], channels * sizeof(E))
                       : tl_hvx_load<true>(src[r] + c);
          }
          HVX_VectorPair pair = Q6_W_vshuff_VVR(v[1], v[0], -int(sizeof(E)));
          if constexpr (group == 2) {
            dst[0] = Q6_V_lo_W(pair);
            dst[16] = Q6_V_hi_W(pair);
            dst += 32;
          } else {
            HVX_VectorPair other = Q6_W_vshuff_VVR(v[3], v[2], -1);
            HVX_VectorPair lo =
                Q6_W_vshuff_VVR(Q6_V_lo_W(other), Q6_V_lo_W(pair), -2);
            dst[0] = Q6_V_lo_W(lo);
            dst[16] = Q6_V_hi_W(lo);
            dst += 32;
            if (channels >= lanes) {
              HVX_VectorPair hi =
                  Q6_W_vshuff_VVR(Q6_V_hi_W(other), Q6_V_hi_W(pair), -2);
              dst[0] = Q6_V_lo_W(hi);
              dst[16] = Q6_V_hi_W(hi);
              dst += 32;
            }
          }
        }
      }
    }
  }
}

// The first layer has only three channels. Pad its entire 7x7 window to
// five K tiles. Border elements and the last 13 columns are real zero.
static inline void sd_rgb(half *a, const half *image, int start, int rows) {
  for (int i = 0; i < rows; ++i) {
    int y = (start + i) / 352 * 2 - 3, x = (start + i) % 352 * 2 - 3;
    half *dst = a + i / 32 * 5120 + i % 32 / 2 * 64 + i % 2;
    for (int t = 0; t < 5; ++t) {
      for (int j = 0; j < 32; ++j) {
        int k = t * 32 + j;
        int r = y + k / 21, col = x + k % 21 / 3;
        dst[t * 1024 + j * 2] =
            k < 147 && unsigned(r) < 256 && unsigned(col) < 704
                ? image[(r * 704 + col) * 3 + k % 3]
                : half(0);
      }
    }
  }
}

// All inputs are finite nonnegative halves after the stem ReLU. Their
// unsigned bit order agrees with the numeric order.
static inline void sd_pool(half *out, const half *in, int row) {
  for (int x = 0; x < 176; ++x) {
    HVX_Vector best = Q6_V_vzero();
    for (int r = 2 * row - 1; r <= 2 * row + 1; ++r) {
      for (int col = 2 * x - 1; col <= 2 * x + 1; ++col) {
        if (unsigned(r) < 128 && unsigned(col) < 352)
          best = Q6_Vuh_vmax_VuhVuh(
              best, tl_hvx_load<true>(in + (r * 352 + col) * 64));
      }
    }
    tl_hvx_store<true>(out + (row * 176 + x) * 64, best);
  }
}
#endif
