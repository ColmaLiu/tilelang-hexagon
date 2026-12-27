#pragma once
// The kernel side of a Session's record pool (Session.pool): a file holds more
// records than memory has slots, a kernel asks for records while it runs, and
// the agent on the device's CPU answers with the slots that hold them.
//
//   tl_pool_request(control, ids, n)   one worker, up to 256 ids
//   tl_pool_wait(control, i)           any worker: the slot of the i-th id
//   tl_pool_release(control, i)        ids up to i are no longer used
//   tl_pool_prefetch(control, ids, n)  a hint, one worker at a time
//
// The workers that wait must know that the request was made, for instance by a
// barrier. A slot keeps its record until the pool's next request, the end of
// the call or a release. Kernels only read slots.
//
// A wait always ends, with the index of a slot. When a record could not be read
// or the agent did not answer, the slot holds other bytes and the Session
// raises an error after the call, so a kernel need not check anything.
#include <tl_templates/hexagon/gang.h>
#include <tl_templates/hexagon/pool_protocol.h>

// The Session's dispatcher defines these: the DSP address of a piece's buffer,
// and a note that `control` was no pool, which fails the call.
__attribute__((visibility("hidden"))) uint8_t *tl_pool_address(int fd);
__attribute__((visibility("hidden"))) void tl_pool_wrong_control();

namespace tl_records {
using tl_gang::line;
using tl_gang::load;
using tl_gang::page;

constexpr uint64_t ticks_per_ms = 19200;
// Longer than a read takes. A kernel keeps its DSP resources while it waits.
// The SA8650 (v73) runs a safety self-test on each cDSP every 170 ms. When that
// cannot finish within 200 ms, the board shuts the cDSP down until a reboot.
#ifndef TL_POOL_LIMIT_MS
#if defined(TL_POOL_YIELD) ||                                                  \
    (defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ == 73)
#define TL_POOL_LIMIT_MS 12
#else
#define TL_POOL_LIMIT_MS 5000
#endif
#endif
constexpr uint64_t limit = TL_POOL_LIMIT_MS * ticks_per_ms;

#ifdef TL_POOL_YIELD
// One dispatch at a time per PD. The next cooperative barrier can wait
// outside the resource grant. Other polls share the grant's deadline.
TL_HEXAGON_SESSION_STATE page pending;
TL_HEXAGON_SESSION_STATE uint64_t acquired;
static inline void begin_kernel() {
  pending = nullptr;
  acquired = HAP_perf_get_qtimer_count();
}
#endif

static inline bool expired(uint64_t start, uint64_t waited) {
#ifdef TL_POOL_YIELD
  return start + waited - acquired >= limit;
#else
  return waited >= limit;
#endif
}

// A peer entering the call or the agent taking the previous ids may
// still be publishing at the grant deadline. Allow 100 us for either
// handshake. This does not extend a wait for a record.
static inline bool handshake_expired(uint64_t start, uint64_t waited) {
#ifdef TL_POOL_YIELD
  if (waited < ticks_per_ms / 10)
    return false;
#endif
  return expired(start, waited);
}

// In DSP cache only, one per pool. Workers of one process share it.
struct local {
  uint32_t ticket, hint; // the last ones published
  uint32_t count, base;  // ids of the last request and of all before it
  uint32_t open;         // the ones to wait for, none in a new call
  uint32_t released;     // see TL_POOL_RELEASE
  uint32_t call, failed;
  uint32_t entering; // the call whose first worker resets these
  uint64_t waited;   // timer ticks
};

template <class T> static inline T get(T &x) {
  return __atomic_load_n(&x, __ATOMIC_ACQUIRE);
}
static inline void set(uint32_t &x, uint32_t value) {
  __atomic_store_n(&x, value, __ATOMIC_RELEASE);
}

static inline local &state(page p) {
  return *(local *)(uintptr_t)line(p, TL_POOL_LOCAL);
}
static inline bool valid(page p) {
  if (p && p[0] == TL_POOL_MAGIC) // written before any kernel ran
    return true;
  tl_pool_wrong_control();
  return false;
}

static inline void idle(uint64_t waited) {
  // Reading a record takes about a millisecond. A sleep lasts at least 100 us,
  // so leave it for when something is slow.
  if (waited < 10 * ticks_per_ms) {
#ifdef __hexagon__
    asm volatile("pause(#64)");
#endif
  } else {
    qurt_sleep(QURT_TIMER_MIN_DURATION);
  }
}

// Write `bytes` of a line back to memory without publishing anything yet.
static inline void write_back(page p, uint32_t bytes) {
#ifdef __hexagon__
  for (uint32_t i = 0; i < bytes; i += 64)
    asm volatile("dccleaninva(%0)" : : "r"((uintptr_t)p + i) : "memory");
#else
  (void)p;
  (void)bytes;
#endif
}
static inline void written_back() {
#ifdef __hexagon__
  asm volatile("syncht" : : : "memory");
#endif
}

// Several workers may raise a counter. Whoever stores last must store the
// highest value, so look again after each store.
template <class T, class Word>
static inline void publish_shared(page p, T &counter, Word word) {
  T seen, now = get(counter);
  do {
    seen = now;
    tl_gang::publish(p, word(seen));
    // The store must be out before the look, or an old value can come last.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    now = get(counter);
  } while (now != seen);
}

static __attribute__((noinline)) void give_up(page p, uint32_t why) {
  auto &s = state(p);
  // One writer for the line.
  if (__atomic_exchange_n(&s.failed, 1u, __ATOMIC_ACQ_REL))
    return;
  page out = line(p, TL_POOL_FAILED);
  out[1] = why;
  tl_gang::publish(out, get(s.call));
}

// Requests and hints meet a new call first. The failure of the last one ends.
// One worker may request while another gives a hint, so only one resets.
static inline void enter(page p) {
  auto &s = state(p);
  page agent = line(p, TL_POOL_STATE);
  load(agent);
  uint32_t call = agent[2], before = get(s.entering);
  if (get(s.call) == call)
    return;
  if (before != call &&
      __atomic_compare_exchange_n(&s.entering, &before, call, false,
                                  __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    set(s.failed, 0);
    set(s.open, 0);
    set(s.call, call);
    return;
  }
  const uint64_t start = HAP_perf_get_qtimer_count();
  uint64_t waited = 0;
  while (get(s.call) != call && !handshake_expired(start, waited)) {
    idle(waited);
    waited = HAP_perf_get_qtimer_count() - start;
  }
}

static inline void post(page p, const int32_t *ids, uint32_t n, uint32_t base,
                        unsigned ids_line, unsigned count_line,
                        unsigned ticket_line, uint32_t ticket) {
  page out = line(p, ids_line);
  for (uint32_t i = 0; i < n; ++i)
    out[i] = (uint32_t)ids[i];
  write_back(out, 4 * n);
  page count = line(p, count_line);
  count[0] = n;
  count[1] = base;
  write_back(count, 8);
  written_back();
  tl_gang::publish(line(p, ticket_line), ticket);
}

// Drop what the caches hold of the slot from before its record was read. This
// must come after the agent's answer: a cache can load lines of a slot at any
// time, also while the agent writes it.
static __attribute__((noinline)) bool invalidate(page p, uint32_t slot) {
#ifdef __hexagon__
  asm volatile("" : : : "memory");
#endif
  for (uint32_t k = 0; k < p[3]; ++k) {
    uint32_t bytes = p[TL_POOL_PIECES_WORD + 2 * k + 1];
    uint8_t *base = tl_pool_address((int)p[TL_POOL_PIECES_WORD + 2 * k]);
    if (!base || qurt_mem_cache_clean(
                     (qurt_addr_t)(uintptr_t)(base + slot * bytes), bytes,
                     QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE) != QURT_EOK)
      return false;
  }
  return true;
}

static inline bool clean(page p, uint32_t slot, uint32_t generation) {
  uint32_t *word =
      (uint32_t *)(uintptr_t)line(p, TL_POOL_CLEAN) + 2 * (uintptr_t)slot;
  uint32_t &claimed = word[0], &done = word[1];
  if (get(done) == generation)
    return true;
  uint32_t before = get(claimed);
  if (before == generation ||
      !__atomic_compare_exchange_n(&claimed, &before, generation, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    // Another worker does it, in some 40 us. Do it again rather than wait
    // without end: the slot holds no dirty lines.
    const uint64_t start = HAP_perf_get_qtimer_count();
    uint64_t waited = 0;
    while (!expired(start, waited)) {
      if (get(done) == generation)
        return true;
      if (get(state(p).failed))
        return false;
      idle(waited);
      waited = HAP_perf_get_qtimer_count() - start;
    }
  }
  if (!invalidate(p, slot))
    return false;
  set(done, generation);
  return true;
}

// Until the agent answered id i. False when the call has failed.
static __attribute__((noinline)) bool
answered(page p, page reply, uint32_t ticket, uint64_t outside = 0) {
  auto &s = state(p);
  const uint64_t start = HAP_perf_get_qtimer_count();
  uint64_t waited = 0;
  bool ok = true;
  for (uint32_t polls = 1; load(reply) != ticket; ++polls) {
    if (get(s.failed)) {
      ok = false;
      break;
    }
    if (outside ? start + waited >= outside : expired(start, waited)) {
      give_up(p, TL_POOL_EXPIRED);
      ok = false;
      break;
    }
    if (polls % 256 == 0) {
      page agent = line(p, TL_POOL_STATE);
      load(agent);
      if (agent[2] != get(s.call)) {
        // The last request belongs to a call that has ended.
        enter(p);
        give_up(p, TL_POOL_MISUSED);
        ok = false;
        break;
      }
    }
    if (outside)
      qurt_sleep(QURT_TIMER_MIN_DURATION);
    else
      idle(waited);
    waited = HAP_perf_get_qtimer_count() - start;
  }
  waited = HAP_perf_get_qtimer_count() - start;
  __atomic_fetch_add(&s.waited, waited, __ATOMIC_ACQ_REL);
  publish_shared(line(p, TL_POOL_WAITED), s.waited,
                 [](uint64_t ticks) { return (uint32_t)(ticks >> 4); });
  return ok;
}

#ifdef TL_POOL_YIELD
// Only look ahead as far as free slots allow. A longer list can advance
// again after a release. No worker changes the list during a checkpoint.
static inline bool ready(page p, uint64_t deadline) {
  auto &s = state(p);
  if (get(s.failed))
    return true;
  const uint32_t first = get(s.released) - s.base;
  for (uint32_t i = first; i < s.count && i - first < p[1]; ++i) {
    page reply = line(p, TL_POOL_REPLIES) + TL_POOL_REPLY_WORDS * i;
    if (load(reply) != s.ticket &&
        (!deadline || !answered(p, reply, s.ticket, deadline)))
      return false;
  }
  return true;
}

static inline bool needs_yield() {
  if (pending && !ready(pending, 0)) {
    // The barrier can beat even an all-hit reply. Give the whole
    // window 16 us before paying for a VTCM save and restore.
    const uint64_t start = HAP_perf_get_qtimer_count();
    const uint64_t grace = 16 * ticks_per_ms / 1000;
    do {
      uint64_t now = HAP_perf_get_qtimer_count();
      if (now - start >= grace || now - acquired >= limit)
        return true;
      idle(0);
    } while (!ready(pending, 0));
  }
  pending = nullptr;
  return HAP_perf_get_qtimer_count() - acquired >= limit;
}

// Only the owner calls this, after every worker has unlocked and VTCM
// has been returned. The normal wait still checks and invalidates the slot.
static inline void wait_unlocked() {
  if (pending)
    ready(pending, HAP_perf_get_qtimer_count() + 5000 * ticks_per_ms);
  begin_kernel();
}
#endif
} // namespace tl_records

// Ask for the records `ids`. Ends the use of the last request's slots. Returns
// nonzero when the call has failed already.
static __attribute__((noinline, unused)) int32_t
tl_pool_request(void *control, const int32_t *ids, int32_t n) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p))
    return -1;
  auto &s = state(p);
  enter(p);
  // The agent copies the ids at once. Until then their lines are taken.
  const uint64_t start = HAP_perf_get_qtimer_count();
  uint64_t waited = 0;
  while (!get(s.failed) && load(line(p, TL_POOL_STATE)) != s.ticket) {
    if (handshake_expired(start, waited))
      give_up(p, TL_POOL_EXPIRED);
    idle(waited);
    waited = HAP_perf_get_qtimer_count() - start;
  }
  if (n < 0 || n > TL_POOL_MAX_IDS)
    give_up(p, TL_POOL_MISUSED);
  if (get(s.failed))
    return -1;
  s.base += s.count;
  set(s.released, s.base);
  s.count = (uint32_t)n;
  uint32_t ticket = s.ticket + 1;
  ticket += !ticket; // zero marks replies that belong to no request
  post(p, ids, (uint32_t)n, s.base, TL_POOL_REQUEST_IDS, TL_POOL_REQUEST_COUNT,
       TL_POOL_REQUEST, ticket);
  set(s.ticket, ticket);
  set(s.open, (uint32_t)n);
#ifdef TL_POOL_YIELD
  __atomic_store_n(&pending, p, __ATOMIC_RELEASE);
#endif
  return 0;
}

// The slot of the i-th id of the last request, as soon as it holds the record.
// Its bytes can then be read by loads and by any DMA.
static __attribute__((noinline, unused)) int32_t tl_pool_wait(void *control,
                                                              int32_t i) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p))
    return 0;
  auto &s = state(p);
  if (get(s.failed)) {
    page agent = line(p, TL_POOL_STATE);
    load(agent);
    if (agent[2] == get(s.call))
      return 0;
    // An older call failed, and this one has made no request.
    enter(p);
  }
  if (i < 0 || (uint32_t)i >= get(s.open)) {
    enter(p); // the failure belongs to this call
    give_up(p, TL_POOL_MISUSED);
    return 0;
  }
  page reply = line(p, TL_POOL_REPLIES) + TL_POOL_REPLY_WORDS * i;
  const uint32_t ticket = get(s.ticket);
  if (load(reply) != ticket && !answered(p, reply, ticket))
    return 0;
  // The agent wrote the ticket last. Read the line again for the rest of it.
  load(reply);
  uint32_t slot = reply[1], generation = reply[2];
  if (!generation) {
    give_up(p, TL_POOL_EXPIRED); // the agent knows the actual reason
    return 0;
  }
  if (slot >= p[1] || !clean(p, slot, generation)) {
    give_up(p, TL_POOL_CACHE);
    return 0;
  }
  return (int32_t)slot;
}

// No worker uses the ids up to and including the i-th any more. Lets a kernel
// walk through a list that is longer than the pool.
static __attribute__((noinline, unused)) int32_t tl_pool_release(void *control,
                                                                 int32_t i) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p) || i < 0)
    return 0;
  auto &s = state(p);
  uint32_t count = get(s.open);
  if (get(s.failed) || !count)
    return 0;
  uint32_t end = s.base + ((uint32_t)i < count ? (uint32_t)i + 1 : count);
  uint32_t before = get(s.released);
  while ((int32_t)(end - before) > 0) {
    if (!__atomic_compare_exchange_n(&s.released, &before, end, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      continue;
    publish_shared(line(p, TL_POOL_RELEASE), s.released,
                   [](uint32_t value) { return value; });
#ifdef TL_POOL_YIELD
    if (count > p[1])
      __atomic_store_n(&pending, p, __ATOMIC_RELEASE);
#endif
    break;
  }
  return 0;
}

// These records will be asked for soon. The agent reads them when it has
// nothing else to do, into slots that nothing uses. A new hint replaces what is
// left of the last one. Returns 1 when the agent has not seen that one yet and
// this one is dropped.
static __attribute__((noinline, unused)) int32_t
tl_pool_prefetch(void *control, const int32_t *ids, int32_t n) {
  using namespace tl_records;
  page p = (page)control;
  if (!valid(p))
    return 1;
  auto &s = state(p);
  enter(p);
  if (n <= 0 || get(s.failed) || load(line(p, TL_POOL_STATE) + 1) != s.hint)
    return 1;
  if (n > TL_POOL_MAX_IDS)
    n = TL_POOL_MAX_IDS;
  uint32_t ticket = s.hint + 1;
  ticket += !ticket;
  post(p, ids, (uint32_t)n, 0, TL_POOL_HINT_IDS, TL_POOL_HINT_COUNT,
       TL_POOL_HINT, ticket);
  s.hint = ticket;
  return 0;
}
