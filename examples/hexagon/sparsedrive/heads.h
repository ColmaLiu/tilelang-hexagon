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

#endif
