#ifndef TL_SD_MOTION_HISTORY
#define TL_SD_MOTION_HISTORY

// Rows with multiple valid keys come first. A tile of 32 queries has
// at most 128 keys. The slot order within each row remains chronological.
struct SdOrder {
  int32_t past, multi, rows, padding[29];
  int32_t row[928], begin[928], slot[3604];
};

static inline void sd_order(int32_t *index, float *tracks, const float *scores,
                            const int32_t *ids, const float *previous,
                            const float *pose, int32_t *table, int first,
                            int stop) {
  auto *order = reinterpret_cast<SdOrder *>(index);
  auto *out = reinterpret_cast<SdTrack *>(tracks);
  auto *old = reinterpret_cast<const SdTrack *>(previous);
  // Keep the first confident occurrence, including when IDs repeat.
  __builtin_memset(table, -1, 2048 * sizeof(int));
  auto lookup = [&](int id) {
    unsigned h = unsigned(id) & 2047;
    while (table[h] >= 0 && old[table[h]].id != id)
      h = (h + 1) & 2047;
    return h;
  };
  if (pose[19])
    for (int i = 0; i < 900; i++)
      if (old[i].score > .2f) {
        auto h = lookup(old[i].id);
        if (table[h] < 0)
          table[h] = i;
      }
  // A track may have crossed the partition since the preceding frame.
  // Search the full previous bank, then compact only the owned rows.
  order->rows = stop - first;
  int n = 0;
  for (int r = first; r < stop && r < 900; r++) {
    int src = table[lookup(ids[r])];
    int length = src < 0 ? 1 : old[src].length + 1;
    out[r] = {ids[r], sd_sigmoid(sd_max(scores + 10 * r, 10)),
              length > 4 ? 4 : length, src};
    if (length > 1)
      order->row[n++] = r;
  }
  if (stop == 901) {
    // The ego row never moves. A long gap resets its valid period.
    int src = pose[19] ? 900 : -1;
    int length = src < 0 || !pose[18] ? 1 : old[900].length + 1;
    out[900] = {-1, 1.f, length > 4 ? 4 : length, src};
    if (out[900].length > 1)
      order->row[n++] = 900;
  }
  order->multi = n;
  for (int r = first; r < stop; r++)
    if (out[r].length == 1)
      order->row[n++] = r;
  int count = 0;
  for (int i = 0; i < order->rows; i++) {
    int r = order->row[i];
    order->begin[i] = count;
    for (int j = 4 - out[r].length; j < 4; j++)
      order->slot[count++] = 4 * r + j;
  }
  order->begin[order->rows] = count;
  order->past = count - order->rows;
}

static inline void sd_queue(float *features, float *boxes, float *past,
                            const float *tracks, const int32_t *index,
                            const float *x, const float *now,
                            const float *old_x, const float *old_boxes,
                            const float *pose, int worker, int workers) {
  const auto *order = reinterpret_cast<const SdOrder *>(index);
  const auto *state = reinterpret_cast<const SdTrack *>(tracks);
  float transform[17];
  __builtin_memcpy(transform, pose, 64);
  transform[16] = 0;
  for (int i = worker; i < order->rows; i += workers) {
    int r = order->row[i], src = state[r].source;
    for (int j = 0; j < 4; j++) {
      int slot = 4 * r + j;
      int prev = 4 * src + j + 1;
      float *box = boxes + 11 * slot;
      if (j == 3)
        __builtin_memcpy(box, now + r * 11, 44);
      else if (src < 0)
        __builtin_memset(box, 0, 44);
      else
        sd_warp(box, old_boxes + 11 * prev, transform, 11);
      if (j < 3 && j >= 4 - state[r].length) {
        // There is exactly one current slot for each preceding row.
        int offset = order->begin[i] - i + j - (4 - state[r].length);
        __builtin_memcpy(past + 11 * offset, box, 44);
      }
      for (int c = 0; c < 256; c += 32) {
        auto data = j == 3    ? tl_hvx_load<true>(x + r * 256 + c)
                    : src < 0 ? Q6_V_vzero()
                              : tl_hvx_load<true>(old_x + prev * 256 + c);
        tl_hvx_store<true>(features + slot * 256 + c, data);
      }
    }
  }
}

template <int Width>
static inline void sd_scatter_anchor(float *dst, const float *tile, int start,
                                     int rows, int column) {
  for (int i = 0; i < 64 && start + i < rows; i++)
    for (int j = 0; j < Width; j += 32)
      tl_hvx_store<true>(dst + (start + i) * 256 + column + j,
                         tl_hvx_load<true>(tile + i * Width + j));
}

// Pack each valid slot once. Features feed the shared value projection.
// The current box embedding already came from the detection head.
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_live(half *a, half *keys, const float *history, const float *pos,
        const float *past, const int32_t *index, int base, int chunk, int count,
        bool multi) {
  auto *order = reinterpret_cast<const SdOrder *>(index);
  auto *feat = reinterpret_cast<HVX_Vector *>(a);
  auto *k = reinterpret_cast<HVX_Vector *>(keys);
  int agent = base;
  for (int i = 0; i < 32; i += 2) {
    const float *x[2] = {}, *emb[2] = {};
    for (int t = 0; t < 2; t++) {
      int s = i + t + chunk * 32;
      if (s >= count)
        continue;
      int ix = order->begin[base] + s;
      int slot = order->slot[ix];
      x[t] = history + 256 * slot;
      if (multi) {
        while (order->begin[agent + 1] <= ix)
          agent++;
        emb[t] =
            slot % 4 == 3 ? pos + 256 * (slot / 4) : past + 256 * (ix - agent);
      }
    }
    for (int j = 0; j < 8; j++) {
      auto pack = [&](const float **data)
                      TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        auto lo = data[0] ? tl_hvx_load<true>(data[0] + j * 32) : Q6_V_vzero();
        auto hi = data[1] ? tl_hvx_load<true>(data[1] + j * 32) : Q6_V_vzero();
        return tl_hvx_convert_sf_to_hf(lo, hi);
      };
      int off = j * 16 + i / 2;
      feat[off] = pack(x);
      if (multi) {
        k[off] = feat[off];
        k[off + 128] = pack(emb);
      }
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_query(half *dst, const float *x, const float *pos, const int32_t *index,
         int base) {
  auto *order = reinterpret_cast<const SdOrder *>(index);
  auto *a = reinterpret_cast<HVX_Vector *>(dst);
  for (int i = 0; i < 32; i += 2)
    for (int j = 0; j < 16; j++) {
      auto read = [&](int t) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        if (base + i + t >= order->rows)
          return Q6_V_vzero();
        int r = order->row[base + i + t];
        return tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32);
      };
      a[j * 16 + i / 2] = tl_hvx_convert_sf_to_hf(read(0), read(1));
    }
}

// Interleave two score vectors while summing their low and high halves.
// Two such stages leave slots 0,1,2,3 repeated eight times in a register.
TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector sd_dot_pair(HVX_Vector a,
                                                                HVX_Vector b) {
  auto p = Q6_W_vshuff_VVR(b, a, -4);
  return tl_hvx_add_sf(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_short_vector(float *q, const float *k, const float *v, int len) {
  for (int h = 0; h < 512; h += 64) {
    auto x = tl_hvx_load<true>(q + h);
    auto y = tl_hvx_load<true>(q + h + 32);
    HVX_Vector dot[4];
#pragma clang loop unroll(full)
    for (int t = 0; t < 4; t++) {
      if (t < len) {
        auto p = k + t * 512 + h;
        dot[t] = tl_hvx_add_sf(tl_hvx_mul_sf(x, tl_hvx_load<true>(p)),
                               tl_hvx_mul_sf(y, tl_hvx_load<true>(p + 32)));
      } else {
        dot[t] = tl_hvx_splat_f(-1.e30f);
      }
    }
    auto a =
        sd_dot_pair(sd_dot_pair(dot[0], dot[2]), sd_dot_pair(dot[1], dot[3]));
    for (int r = 64; r >= 16; r /= 2)
      a = tl_hvx_add_sf(a, Q6_V_vror_VR(a, r));
    auto peak = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 8));
    peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, 4));
    auto e = tl_hvx_exp_vsf(
        tl_hvx_mul_sf(tl_hvx_sub_sf(a, peak), tl_hvx_splat_f(.125f)));
    auto sum = tl_hvx_add_sf(e, Q6_V_vror_VR(e, 8));
    sum = tl_hvx_add_sf(sum, Q6_V_vror_VR(sum, 4));
    auto p = tl_hvx_mul_sf(e, tl_hvx_recip_vsf(sum));
    auto split = Q6_W_vdeal_VVR(p, p, -4);
    auto even = Q6_W_vdeal_VVR(Q6_V_lo_W(split), Q6_V_lo_W(split), -4);
    auto odd = Q6_W_vdeal_VVR(Q6_V_hi_W(split), Q6_V_hi_W(split), -4);
    HVX_Vector prob[4] = {Q6_V_lo_W(even), Q6_V_lo_W(odd), Q6_V_hi_W(even),
                          Q6_V_hi_W(odd)};
    for (int j = 0; j < 64; j += 32) {
      auto z = Q6_V_vzero();
#pragma clang loop unroll(full)
      for (int t = 0; t < 4; t++)
        if (t < len)
          z = tl_hvx_add_sf(
              z,
              tl_hvx_mul_sf(prob[t], tl_hvx_load<true>(v + t * 512 + h + j)));
      tl_hvx_store<true>(q + h + j, z);
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_reduce_slots(float *q, const float *k, const float *v, const int32_t *index,
                int base) {
  auto *order = reinterpret_cast<const SdOrder *>(index);
  for (int i = 0; i < 32 && base + i < order->rows; i++) {
    int start = order->begin[base + i];
    int len = order->begin[base + i + 1] - start;
    int off = (start - order->begin[base]) * 512;
    auto *z = q + i * 512;
    if (len > 1)
      sd_short_vector(z, k + off, v + off, len);
    else
      __builtin_memcpy(z, v + off, 2048);
  }
}

template <bool Residual>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_projected(half *dst, const float *bias, const float *x, const float *pos,
             const int32_t *index, int base) {
  auto *order = reinterpret_cast<const SdOrder *>(index);
  auto *tile = reinterpret_cast<HVX_Vector *>(dst);
  for (int j = 0; j < 16; j++) {
    auto b = tl_hvx_load<true>(bias + 32 * j);
    for (int i = 0; i < 32; i += 2) {
      auto *p = tile + j * 16 + i / 2;
      auto pair = tl_hvx_convert_hf_to_sf(*p);
      auto add = [&](HVX_Vector data, int t)
                     TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        auto z = tl_hvx_add_sf(data, b);
        if (Residual && base + i + t < order->rows) {
          int r = order->row[base + i + t];
          z = tl_hvx_add_sf(
              z, tl_hvx_load<true>((j < 8 ? x : pos) + r * 256 + (j % 8) * 32));
        }
        return z;
      };
      *p = tl_hvx_convert_sf_to_hf(add(Q6_V_lo_W(pair), 0),
                                   add(Q6_V_hi_W(pair), 1));
    }
  }
}

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_restore(float *dst, const half *tile, const float *bias,
           const int32_t *index, int base) {
  auto *order = reinterpret_cast<const SdOrder *>(index);
  for (int i = 0; i < 32 && base + i < order->rows; i += 2)
    for (int j = 0; j < 8; j++) {
      auto pair = tl_hvx_convert_hf_to_sf(
          reinterpret_cast<const HVX_Vector *>(tile)[j * 16 + i / 2]);
      auto b = tl_hvx_load<true>(bias + 32 * j);
      tl_hvx_store<true>(dst + order->row[base + i] * 256 + 32 * j,
                         tl_hvx_add_sf(Q6_V_lo_W(pair), b));
      if (base + i + 1 < order->rows)
        tl_hvx_store<true>(dst + order->row[base + i + 1] * 256 + 32 * j,
                           tl_hvx_add_sf(Q6_V_hi_W(pair), b));
    }
}
#endif
#ifndef TL_SD_COPY_LIVE
#define TL_SD_COPY_LIVE
static inline void sd_live_copy(half *dest, const half *src) {
  for (int j = 0; j < 256; j++)
    reinterpret_cast<HVX_Vector *>(dest)[j] =
        reinterpret_cast<const HVX_Vector *>(src)[j];
}
#endif
