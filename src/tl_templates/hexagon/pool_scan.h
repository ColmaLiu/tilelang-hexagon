#pragma once
// Scans of a record pool: requests for nearly all records of a pool once, in
// order, as when a batch of rows goes through all experts of a model. Such a
// request says nothing about which records are used often. If the pool cannot
// hold the whole scan, replacing the least recently used record would push out
// every record before the next scan comes back to it.
//
//   tl_pool_request_scan(control, ids, n)   tl_pool_request for a scan
//   tl_pool_prefetch_scan(control, ids, n)  tl_pool_prefetch for a scan
//
// Waits, releases and all rules are those of pool.h. Only what the agent
// replaces differs (host/pool_service.h).
#include <tl_templates/hexagon/pool.h>
#include <tl_templates/hexagon/pool_scan_protocol.h>

namespace tl_records {
// Marks the ticket after `last` as a scan's. Returns its word.
static inline page mark_scan(page p, unsigned index, uint32_t last,
                             uint32_t group = 0) {
  uint32_t ticket = last + 1;
  ticket += !ticket;
  page marks = line(p, index);
  marks[ticket & 1] = ticket;
  marks[2 + (ticket & 1)] = group;
  write_back(marks, 16);
  written_back();
  return marks + (ticket & 1);
}
// The request was not made, and its ticket goes to the next one.
static inline void unmark_scan(page word) {
  *word = 0;
  write_back(word, 4);
  written_back();
}
} // namespace tl_records

static __attribute__((noinline, unused)) int32_t tl_pool_request_scan(
    void *control, const int32_t *ids, int32_t n, uint32_t group = 0) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p))
    return -1;
  page word = mark_scan(p, TL_POOL_SCAN, state(p).ticket, group);
  int32_t status = tl_pool_request(control, ids, n);
  if (status)
    unmark_scan(word);
  return status;
}

static __attribute__((noinline, unused)) int32_t
tl_pool_prefetch_scan(void *control, const int32_t *ids, int32_t n) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p))
    return 1;
  page word = mark_scan(p, TL_POOL_HINT_SCAN, state(p).hint);
  int32_t dropped = tl_pool_prefetch(control, ids, n);
  if (dropped)
    unmark_scan(word);
  return dropped;
}
