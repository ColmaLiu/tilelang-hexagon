#ifndef TL_SPARSEDRIVE_DECODE
#define TL_SPARSEDRIVE_DECODE

static inline void sd_box(float *out, const float *a) {
  for (int j = 0; j < 3; j++) {
    out[j] = a[j];
    out[j + 3] = expf(a[3 + j]);
    out[j + 7] = a[j + 8];
  }
  out[6] = atan2f(a[6], a[7]);
}

static inline void sd_path(float *out, const float *input, int steps, float x,
                           float y) {
  float dx = 0, dy = 0;
  for (int j = 0; j < steps; j++) {
    dx += input[2 * j];
    dy += input[2 * j + 1];
    out[2 * j] = x + dx;
    out[2 * j + 1] = y + dy;
  }
}

struct SdBox {
  float x, y, w, l, angle;
};
static inline void sd_vehicle(SdBox *boxes, const float *path, float w, float l,
                              float initial) {
  float dx = path[12] - path[0], dy = path[13] - path[1];
  bool fixed = dx * dx + dy * dy < .25f;
  for (int j = 1; j <= 6; j++) {
    auto a = path + 2 * (j - 1);
    auto b = path + 2 * (j == 6 ? 6 : j + 1);
    float angle = fixed ? initial : atan2f(b[1] - a[1], b[0] - a[0]);
    boxes[j - 1] = {a[2], a[3], w, l, angle};
  }
}

static inline bool sd_corner(const SdBox &a, const SdBox &b) {
  float x = b.x - a.x, y = b.y - a.y;
  float c = cosf(a.angle), s = sinf(a.angle);
  float px = x * c + y * s, py = y * c - x * s;
  float u = cosf(b.angle - a.angle), v = sinf(b.angle - a.angle);
  for (int i = -1; i <= 1; i += 2)
    for (int j = -1; j <= 1; j += 2) {
      float xx = px + .5f * (u * i * b.w - v * j * b.l),
            yy = py + .5f * (v * i * b.w + u * j * b.l);
      if (fabsf(xx) <= a.w * .5f && fabsf(yy) <= a.l * .5f)
        return true;
    }
  return false;
}

// Upstream offsets the first two flattened rows with the components of
// rows 6 and 7. Only the first agent's first mode can observe that change.
static inline bool sd_collision(SdBox ego, const SdBox &other, const SdBox *all,
                                int row) {
  if (row <= 1) {
    auto b = all[6 + row];
    auto f = [&](float t) { return .5f * (row ? sinf(t) : cosf(t)); };
    ego.x += f(b.x);
    ego.y += f(b.y);
    ego.w += f(b.w);
    ego.l += f(b.l);
    ego.angle += f(b.angle);
  }
  return sd_corner(ego, other) || sd_corner(other, ego);
}

static inline void sd_rank(float *out, const float *score, const float *quality,
                           const int32_t *ids, void *scratch) {
  auto order = static_cast<int32_t *>(scratch);
  auto first = order + 900;
  auto second = first + 300;
  auto values = reinterpret_cast<float *>(second + 300);
  auto adjusted = values + 900;
  for (int i = 0; i < 900; i++)
    values[i] = sd_sigmoid(sd_max(score + i * 10, 10));
  sd_top(values, order, first, 900, 300);
  for (int i = 0; i < 300; i++)
    adjusted[i] = values[first[i]] * sd_sigmoid(quality[first[i] * 2]);
  sd_top(adjusted, order, second, 300, 300);
  for (int i = 0; i < 300; i++) {
    int row = first[second[i]];
    out[i * 5] = row;
    out[i * 5 + 1] = adjusted[second[i]];
    out[i * 5 + 2] = sd_argmax(score + row * 10, 10);
    out[i * 5 + 3] = ids[row];
    // The tracking gate sees the original ranking before centerness.
    out[i * 5 + 4] = values[first[i]];
  }
}

enum SdDecode {
  Rank,
  Objects,
  Trajectories,
  Lines,
  Paths,
  EgoBoxes,
  Collision,
  Choose
};
static inline void sd_decode(float *y, const float *a, const float *b,
                             const float *c, const float *d, const float *e,
                             int op, int rows, int n, int k, int start,
                             int count, int worker, int workers,
                             void *scratch) {
  for (int r = worker; r < rows; r += workers) {
    auto out = y + r * n;
    switch (op) {
    case Rank:
      sd_rank(y, a, b, reinterpret_cast<const int32_t *>(c), scratch);
      break;
    case Objects: {
      int ix = r == 300 ? 900 : int(a[5 * r]);
      if (r != 300)
        sd_box(out, b + ix * 11);
      else
        __builtin_memset(out, 0, 40);
      out[10] = reinterpret_cast<const SdTrack *>(d)[ix].length;
      for (int i = 0; i < 4; i++)
        sd_box(out + 11 + i * 10, c + (ix * 4 + i) * 11);
      break;
    }
    case Trajectories: {
      int ix = int(a[r * 5]);
      for (int m = 0; m < 6; m++) {
        int j = ix * 6 + m;
        sd_path(out + m * 24, c + 24 * j, 12, b[ix * 11], b[ix * 11 + 1]);
        out[144 + m] = sd_sigmoid(d[j]);
      }
      break;
    }
    case Lines: {
      auto order = static_cast<int32_t *>(scratch);
      auto sel = order + 300;
      auto vals = reinterpret_cast<float *>(sel + 100);
      for (int i = 0; i < 300; i++)
        vals[i] = sd_sigmoid(a[i]);
      sd_top(vals, order, sel, 300, 100);
      for (int i = 0; i < 100; i++) {
        __builtin_memcpy(y + i * 42, b + (sel[i] / 3) * 40, 160);
        y[i * 42 + 40] = vals[sel[i]];
        y[i * 42 + 41] = sel[i] % 3;
      }
      break;
    }
    case Paths:
      sd_path(out, a + r * 12, 6, 0, 0);
      break;
    case EgoBoxes: {
      int cmd = sd_argmax(b + 20, 3);
      float path[14] = {};
      __builtin_memcpy(path + 2, a + (cmd * 6 + r) * 12, 48);
      sd_vehicle(reinterpret_cast<SdBox *>(out), path, 4.08f * 1.1f,
                 1.73f * 1.1f, 1.5707963268f);
      break;
    }
    case Collision: {
      __builtin_memset(out, 0, 24);
      if (reinterpret_cast<const SdTrack *>(e)[r].score < .5f)
        break;
      auto box = b + 11 * r;
      int mode = sd_argmax(c + 6 * r, 6);
      float path[14] = {box[0], box[1]};
      sd_path(path + 2, d + (6 * r + mode) * 24, 6, box[0], box[1]);
      SdBox other[6];
      sd_vehicle(other, path, expf(box[3]), expf(box[4]),
                 atan2f(box[6], box[7]));
      auto ego = reinterpret_cast<const SdBox *>(a);
      for (int m = 0; m < 6; m++)
        for (int i = 0; i < 6; i++) {
          if (sd_collision(ego[m * 6 + i], other[i], ego, r * 36 + m * 6 + i)) {
            out[m] = 1;
            break;
          }
        }
      break;
    }
    case Choose: {
      int cmd = sd_argmax(d + 20, 3);
      int mask = 0;
      for (int i = 0; i < 900; i++)
        for (int m = 0; m < 6; m++)
          if (c[i * 6 + m])
            mask |= 1 << m;
      if (mask == 63)
        mask = 0;
      float raw[18];
      for (int i = 0; i < 18; i++) {
        raw[i] = a[i] - (i / 6 == cmd && (mask & (1 << (i % 6))) ? 999.f : 0.f);
        // Avoid an out-of-range expf after the collision penalty.
        out[i] = raw[i] < -89.f ? 0.f : sd_sigmoid(raw[i]);
      }
      int best = 6 * cmd + sd_argmax(raw + 6 * cmd, 6);
      __builtin_memcpy(out + 18, b + 12 * best, 48);
      break;
    }
    }
  }
}
#endif
