// Record pools in the Session agent (pool.py, Session.pool). The agent's source
// includes this text after its buffers and its event service, when a kernel of
// the Session uses a pool. It needs g_buffers, g_handles, MAX_PROCESSES, the
// schedule page's TL_CANCEL and TL_SINGLE_ABORT, service_cpu, service_sleep and
// the constants that pool.py defines before it.
//
// One mutex guards all state. A service thread polls the kernels' lines while a
// call runs in a process that has a pool, assigns slots and writes the answers.
// Reader threads fill the slots. All of them block between calls.
// TL_POOL_SCANS is 1 when a kernel of the Session makes scans (pool_scan.h).
#include <fcntl.h>
#include <stdarg.h>
#include <sys/stat.h>

#ifndef O_DIRECT
#define O_DIRECT __O_DIRECT // glibc hides the name without _GNU_SOURCE
#endif
#ifndef TL_POOL_CANCEL_MS
// After a cancel the step that runs still gets its records, so that it ends
// with a valid result. A step that takes longer than this fails.
#define TL_POOL_CANCEL_MS 1000
#endif
#ifndef TL_POOL_STOP_MS
#define TL_POOL_STOP_MS 5000 // for reads that run when a pool is emptied
#endif
#define TL_POOL_PAGE 4096 // of files, for O_DIRECT

// ---- which record is in which slot ------------------------------------------
// Least recently used order, without threads or files.
struct tl_pool;
enum { TL_SLOT_EMPTY, TL_SLOT_READING, TL_SLOT_READY };
struct tl_slot {
  int32_t record;       // -1 for none
  int32_t newer, older; // slots, -1 at the ends
  uint32_t pins;        // ids of the current request that use it
  uint32_t generation;  // counts the records read into it, never zero in use
  uint32_t hint;        // the last hint that named its record
#if TL_POOL_SCANS
  uint32_t scan; // the last scan that named it, until the scan got the slot
#endif
  int state;
  // While READING:
  struct tl_pool *pool;
  struct tl_slot *next; // in a read queue
  int queued, wanted;   // wanted: by a request, not only by a hint
  uint32_t started, running;
  int error;
  uint64_t error_at; // file offset
};

struct tl_lru {
  int32_t *slot_of; // of each record, -1 for none
  struct tl_slot *slot;
  uint32_t records, slots;
  int32_t newest, oldest;
};

static void tl_lru_unlink(struct tl_lru *l, int32_t s) {
  struct tl_slot *x = &l->slot[s];
  *(x->newer < 0 ? &l->newest : &l->slot[x->newer].older) = x->older;
  *(x->older < 0 ? &l->oldest : &l->slot[x->older].newer) = x->newer;
}
static void tl_lru_newest(struct tl_lru *l, int32_t s) {
  if (l->newest == s)
    return;
  tl_lru_unlink(l, s);
  l->slot[s].newer = -1;
  l->slot[s].older = l->newest;
  l->slot[l->newest].newer = s;
  l->newest = s;
}
static void tl_lru_oldest(struct tl_lru *l, int32_t s) {
  if (l->oldest == s)
    return;
  tl_lru_unlink(l, s);
  l->slot[s].older = -1;
  l->slot[s].newer = l->oldest;
  l->slot[l->oldest].older = s;
  l->oldest = s;
}

#if TL_POOL_SCANS
// What a scan read is the first to be replaced, before what earlier scans read:
// the next scan needs this record later than those. Empty slots still go first.
static void tl_lru_scanned(struct tl_lru *l, int32_t s) {
  struct tl_slot *x = &l->slot[s];
  int32_t at = l->oldest;
  while (at >= 0 && (at == s || l->slot[at].record < 0))
    at = l->slot[at].newer;
  tl_lru_unlink(l, s);
  x->newer = at;
  x->older = at < 0 ? l->newest : l->slot[at].older;
  *(x->newer < 0 ? &l->newest : &l->slot[x->newer].older) = s;
  *(x->older < 0 ? &l->oldest : &l->slot[x->older].newer) = s;
}

#endif
// The record leaves the slot, which becomes the first to be used again.
static void tl_lru_drop(struct tl_lru *l, int32_t s) {
  struct tl_slot *x = &l->slot[s];
  if (x->record >= 0)
    l->slot_of[x->record] = -1;
  x->record = -1;
  x->hint = 0;
#if TL_POOL_SCANS
  x->scan = 0;
#endif
  x->state = TL_SLOT_EMPTY;
  tl_lru_oldest(l, s);
}

// The least recently used slot that nothing uses, or -1.
static int32_t tl_lru_victim(const struct tl_lru *l) {
  int32_t s = l->oldest;
  while (s >= 0 && (l->slot[s].pins || l->slot[s].state == TL_SLOT_READING))
    s = l->slot[s].newer;
  return s;
}

// `record` replaces what slot s held, as the newest.
static void tl_lru_assign(struct tl_lru *l, int32_t s, int32_t record) {
  struct tl_slot *x = &l->slot[s];
  if (x->record >= 0)
    l->slot_of[x->record] = -1;
  x->record = record;
  x->hint = 0;
#if TL_POOL_SCANS
  x->scan = 0;
#endif
  l->slot_of[record] = s;
  tl_lru_newest(l, s);
}

// Protect the resident records of a new list from its other records. The last
// one becomes the oldest of them, so in a list longer than the pool the record
// that is needed last goes first.
static void tl_lru_expect(struct tl_lru *l, const int32_t *ids, uint32_t n,
                          uint32_t hint) {
  while (n--) {
    int32_t s =
        ids[n] < 0 || (uint32_t)ids[n] >= l->records ? -1 : l->slot_of[ids[n]];
    if (s < 0)
      continue;
    tl_lru_newest(l, s);
    if (hint)
      l->slot[s].hint = hint;
  }
}

#if TL_POOL_SCANS
// The same for a scan, whose resident records keep their place.
static void tl_lru_expect_scan(struct tl_lru *l, const int32_t *ids, uint32_t n,
                               uint32_t scan, uint32_t hint) {
  for (uint32_t i = 0; i < n; ++i) {
    int32_t s =
        ids[i] < 0 || (uint32_t)ids[i] >= l->records ? -1 : l->slot_of[ids[i]];
    if (s >= 0 && scan)
      l->slot[s].scan = scan;
    if (s >= 0 && hint)
      l->slot[s].hint = hint;
  }
}

#endif
static void tl_lru_free(struct tl_lru *l) {
  free(l->slot_of);
  free(l->slot);
  l->slot_of = NULL;
  l->slot = NULL;
}
static int tl_lru_init(struct tl_lru *l, uint32_t records, uint32_t slots) {
  l->records = records;
  l->slots = slots;
  l->slot_of = (int32_t *)malloc(4 * (size_t)records);
  l->slot = (struct tl_slot *)calloc(slots, sizeof(struct tl_slot));
  if (!l->slot_of || !l->slot) {
    tl_lru_free(l);
    return -1;
  }
  memset(l->slot_of, 0xff, 4 * (size_t)records);
  // Slot 0 is the oldest and used first.
  for (uint32_t s = 0; s < slots; ++s) {
    l->slot[s].record = -1;
    l->slot[s].older = (int32_t)s - 1;
    l->slot[s].newer = s + 1 < slots ? (int32_t)s + 1 : -1;
  }
  l->oldest = 0;
  l->newest = (int32_t)slots - 1;
  return 0;
}

// ---- pools ------------------------------------------------------------------
struct tl_pool {
  int used, process;
  int control_id, piece_id[TL_POOL_MAX_PIECES];
  uint32_t *control;
  uint32_t pieces;
  uint8_t *data[TL_POOL_MAX_PIECES];
  uint64_t offset[TL_POOL_MAX_PIECES], bytes[TL_POOL_MAX_PIECES];
  int fd, direct;
  char path[1024];
  uint64_t start, stride, span; // span: of a record, to the end of its pieces
  uint64_t part;                // bytes that one reader takes at a time
  uint32_t parts;
  struct tl_lru lru;

  int active; // a call runs in its process
  uint32_t call;
  uint32_t finished; // reads, so that the service notices them without a lock
  uint32_t finished_seen;

  // The current request.
  uint32_t ticket, base, n;
  uint32_t assigned, released; // ids, from the first on
  uint32_t first_open;         // all ids before it are answered
  int32_t ids[TL_POOL_MAX_IDS], slots[TL_POOL_MAX_IDS];
  uint8_t answered[TL_POOL_MAX_IDS];
  uint32_t release_seen;
  int stalled; // the next id waits for a slot

  // The current hint, and how much of it was looked at.
  uint32_t hint_ticket, hint_n, hint_at;
  int32_t hint_ids[TL_POOL_MAX_IDS];

#if TL_POOL_SCANS
  int scan, hint_scan; // whether these two are scans
  uint32_t group_first, group_size;
#endif
  int failed; // in this call
  uint32_t waited_seen;
  uint64_t requests, hits, misses, hinted, bytes_read, waited;
};

struct tl_read_queue {
  struct tl_slot *head, *tail;
};
// What can end the call of a process early, from the agent's other threads.
struct tl_pool_call {
  int active;
  uint32_t *schedule_page; // of a dynamic pipeline
  uint32_t *abort;
  int64_t cancelled_at; // ms, 0 before
};

static struct {
  pthread_mutex_t mutex;
  // For readers, for the service, and for who waits until those are done.
  pthread_cond_t work, call, idle;
  struct tl_pool pool[TL_POOL_MAX_POOLS];
  struct tl_pool_call calls[MAX_PROCESSES];
  struct tl_read_queue wanted, hinted;
  int hint_readers; // readers that work for hints
  int active;       // calls in processes that have a pool
  int threads, started, stopping;
  int parked; // the service waits for a call and looks at no pool
  pthread_t thread[1 + TL_POOL_READERS];
  int client;
  char cause[1536]; // of the first failure of the current operation
} g_pools = {.mutex = PTHREAD_MUTEX_INITIALIZER, .client = -1};

static int64_t tl_pool_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// The DSP reads memory, not the CPU's caches. Pools are uncached here, so all
// earlier writes need only leave the write buffers before the next one.
static void tl_pool_drain_writes(void) {
#ifdef __aarch64__
  __asm__ volatile("dsb st" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static uint32_t *tl_pool_line(const struct tl_pool *p, unsigned index) {
  return p->control + (size_t)TL_POOL_LINE_WORDS * index;
}
static uint32_t tl_pool_load(const uint32_t *word) {
  return __atomic_load_n(word, __ATOMIC_ACQUIRE);
}
static void tl_pool_store(uint32_t *word, uint32_t value) {
  __atomic_store_n(word, value, __ATOMIC_RELEASE);
}

static void tl_read_push(struct tl_read_queue *q, struct tl_slot *x) {
  x->next = NULL;
  x->queued = 1;
  if (q->head)
    q->tail->next = x;
  else
    q->head = x;
  q->tail = x;
}
static void tl_read_remove(struct tl_slot *x) {
  struct tl_read_queue *q = x->wanted ? &g_pools.wanted : &g_pools.hinted;
  struct tl_slot *before = NULL;
  if (!x->queued)
    return;
  for (struct tl_slot *s = q->head; s != x; s = s->next)
    before = s;
  if (before)
    before->next = x->next;
  else
    q->head = x->next;
  if (q->tail == x)
    q->tail = before;
  x->queued = 0;
}

static void tl_pool_start_read(struct tl_pool *p, int32_t s, int32_t record,
                               int wanted) {
  struct tl_slot *x = &p->lru.slot[s];
  tl_lru_assign(&p->lru, s, record);
  x->state = TL_SLOT_READING;
  x->pool = p;
  x->generation += 1 + (x->generation == UINT32_MAX);
  x->started = x->running = 0;
  x->error = 0;
  x->wanted = wanted;
  tl_read_push(wanted ? &g_pools.wanted : &g_pools.hinted, x);
  pthread_cond_broadcast(&g_pools.work);
}

static void tl_pool_unpin(struct tl_pool *p, int32_t s) {
  struct tl_slot *x = &p->lru.slot[s];
  // Nobody waits any more for a read that has not started.
  if (!--x->pins && x->state == TL_SLOT_READING && !x->started) {
    tl_read_remove(x);
    tl_lru_drop(&p->lru, s);
  }
}

// The first `count` ids are no longer used.
static void tl_pool_release_to(struct tl_pool *p, uint32_t count) {
  if (count > p->n)
    count = p->n;
  for (; p->released < count; ++p->released) {
    if (p->released < p->assigned && p->slots[p->released] >= 0)
      tl_pool_unpin(p, p->slots[p->released]);
    p->answered[p->released] = 1;
  }
  if (p->assigned < p->released)
    p->assigned = p->released;
}

// The kernel gets answers without delay from here on, and the caller an error
// after the call.
static void tl_pool_fail(struct tl_pool *p, const char *format, ...) {
  if (p->failed)
    return;
  p->failed = 1;
  p->hint_at = p->hint_n;
  if (!g_pools.cause[0]) {
    int n = snprintf(g_pools.cause, sizeof(g_pools.cause),
                     "pool %d: ", (int)(p - g_pools.pool));
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(g_pools.cause + n, sizeof(g_pools.cause) - (size_t)n, format,
              arguments);
    va_end(arguments);
  }
  // Slots that the kernel was given stay pinned until it returns.
  for (uint32_t i = p->released; i < p->assigned; ++i)
    if (!p->answered[i]) {
      tl_pool_unpin(p, p->slots[i]);
      p->slots[i] = -1;
    }
  // The rest of the pipeline would work on wrong data.
  uint32_t *page = g_pools.calls[p->process].schedule_page;
  if (page)
    tl_pool_store(page + TL_CANCEL, 1);
}

// Answers what can be answered. In a failed call that is everything, with a
// slot that exists.
static void tl_pool_answer(struct tl_pool *p) {
  uint32_t *reply = tl_pool_line(p, TL_POOL_REPLIES);
  uint8_t ready[TL_POOL_MAX_IDS];
  uint32_t end = p->failed ? p->n : p->assigned, count = 0;
  for (uint32_t i = p->first_open; i < end; ++i) {
    ready[i] = 0;
    if (p->answered[i])
      continue;
    const struct tl_slot *x = p->failed ? NULL : &p->lru.slot[p->slots[i]];
    if (x && x->state != TL_SLOT_READY)
      continue;
    reply[TL_POOL_REPLY_WORDS * i + 1] = x ? (uint32_t)p->slots[i] : 0;
    reply[TL_POOL_REPLY_WORDS * i + 2] = x ? x->generation : 0;
    ready[i] = 1;
    ++count;
  }
  if (count) {
    tl_pool_drain_writes();
    for (uint32_t i = p->first_open; i < end; ++i)
      if (ready[i]) {
        tl_pool_store(reply + TL_POOL_REPLY_WORDS * i, p->ticket);
        p->answered[i] = 1;
      }
    tl_pool_drain_writes();
  }
  while (p->first_open < p->n && p->answered[p->first_open])
    ++p->first_open;
}

#if TL_POOL_SCANS
static int tl_pool_marked(const struct tl_pool *p, unsigned index,
                          uint32_t ticket) {
  return tl_pool_load(tl_pool_line(p, index) + (ticket & 1)) == ticket;
}

// Several scans of a group can reuse its records between releases.
static int tl_pool_in_group(const struct tl_pool *p, const struct tl_slot *x) {
  return x->record >= 0 && (uint32_t)x->record - p->group_first < p->group_size;
}

// A slot for a scan. Not that of a record which the scan still has to come to,
// unless there is no other. Then the one that it needs last.
static int32_t tl_pool_scan_victim(const struct tl_pool *p) {
  const struct tl_lru *l = &p->lru;
  int32_t fallback = -1, hinted = -1;
  for (int32_t s = l->oldest; s >= 0; s = l->slot[s].newer) {
    const struct tl_slot *x = &l->slot[s];
    if (x->pins || x->state == TL_SLOT_READING || x->scan == p->ticket)
      continue;
    if (tl_pool_in_group(p, x)) {
      if (fallback < 0)
        fallback = s;
    } else if (p->group_size && p->hint_scan && p->hint_n &&
               x->hint == p->hint_ticket) {
      if (hinted < 0)
        hinted = s;
    } else {
      return s;
    }
  }
  if (hinted >= 0)
    return hinted;
  if (fallback >= 0)
    return fallback;
  for (uint32_t i = p->n; i-- > p->assigned;) {
    int32_t s = l->slot_of[p->ids[i]];
    if (s >= 0 && !l->slot[s].pins && l->slot[s].state != TL_SLOT_READING)
      return s;
  }
  return tl_lru_victim(l); // one that was released before it got its slot
}

// Whether enough reads of a scan are under way. More of them would only
// replace records that the next scan or a decode can still find.
static int tl_pool_scan_waits(const struct tl_pool *p) {
  int reads = 0;
  for (uint32_t i = p->released; i < p->assigned; ++i)
    reads +=
        p->slots[i] >= 0 && p->lru.slot[p->slots[i]].state == TL_SLOT_READING;
  return reads >= TL_POOL_SCAN_READS;
}

#endif
static void tl_pool_take_request(struct tl_pool *p, uint32_t ticket) {
  const uint32_t *count = tl_pool_line(p, TL_POOL_REQUEST_COUNT);
  const uint32_t *ids = tl_pool_line(p, TL_POOL_REQUEST_IDS);
  uint32_t n = count[0];
  int32_t wrong = 0;
  int bad = 0;
  tl_pool_release_to(p, p->n);
  if (n > TL_POOL_MAX_IDS)
    n = 0; // the kernel checked it
  for (uint32_t i = 0; i < n; ++i) {
    p->ids[i] = (int32_t)ids[i];
    p->answered[i] = 0;
    if (!bad && ids[i] >= p->lru.records) {
      bad = 1;
      wrong = p->ids[i];
    }
  }
  p->n = n;
  p->base = count[1];
  p->assigned = p->released = p->first_open = 0;
  p->stalled = 0;
#if TL_POOL_SCANS
  p->scan = tl_pool_marked(p, TL_POOL_SCAN, ticket);
  uint32_t group = tl_pool_line(p, TL_POOL_SCAN)[2 + (ticket & 1)];
  p->group_size = p->scan && n && group <= TL_POOL_MAX_IDS ? group : 0;
  p->group_first = p->group_size ? ids[0] / group * group : 0;
#endif
  ++p->requests;
  tl_pool_store(&p->ticket, ticket);
  tl_pool_store(tl_pool_line(p, TL_POOL_STATE), ticket);
  if (bad)
    tl_pool_fail(p, "a kernel asked for record %d, the pool has %u", wrong,
                 p->lru.records);
#if TL_POOL_SCANS
  else if (p->scan)
    tl_lru_expect_scan(&p->lru, p->ids, n, ticket, 0);
#endif
  else
    tl_lru_expect(&p->lru, p->ids, n, 0);
}

static void tl_pool_take_hint(struct tl_pool *p, uint32_t ticket) {
  const uint32_t *ids = tl_pool_line(p, TL_POOL_HINT_IDS);
  uint32_t n = tl_pool_line(p, TL_POOL_HINT_COUNT)[0];
  if (n > TL_POOL_MAX_IDS)
    n = 0;
  for (uint32_t i = 0; i < n; ++i)
    p->hint_ids[i] = (int32_t)ids[i];
  p->hint_n = n;
  p->hint_at = p->failed ? n : 0;
  tl_pool_store(&p->hint_ticket, ticket);
  tl_pool_store(tl_pool_line(p, TL_POOL_STATE) + 1, ticket);
#if TL_POOL_SCANS
  p->hint_scan = tl_pool_marked(p, TL_POOL_HINT_SCAN, ticket);
  if (p->hint_scan)
    tl_lru_expect_scan(&p->lru, p->hint_ids, n, 0, ticket);
  else
    tl_lru_expect(&p->lru, p->hint_ids, n, ticket);
#else
  tl_lru_expect(&p->lru, p->hint_ids, n, ticket);
#endif
  pthread_cond_broadcast(&g_pools.work);
}

// Gives slots to the ids of the request, in their order. An id whose record
// needs a slot when all are in use holds up the ones after it.
static void tl_pool_assign(struct tl_pool *p) {
  while (!p->failed && p->assigned < p->n) {
    int32_t record = p->ids[p->assigned], s = p->lru.slot_of[record];
    if (s < 0) {
#if TL_POOL_SCANS
      s = p->scan ? tl_pool_scan_victim(p) : tl_lru_victim(&p->lru);
#else
      s = tl_lru_victim(&p->lru);
#endif
      p->stalled = s < 0;
      if (p->stalled)
        return;
#if TL_POOL_SCANS
      if (p->scan && p->lru.slot[s].record >= 0 && tl_pool_scan_waits(p))
        return; // the end of a read brings us back
#endif
      tl_pool_start_read(p, s, record, 1);
#if TL_POOL_SCANS
      if (p->scan)
        tl_lru_scanned(&p->lru, s);
#endif
      ++p->misses;
    } else {
      struct tl_slot *x = &p->lru.slot[s];
#if TL_POOL_SCANS
      x->scan = 0; // the pin protects it now, and nothing after the release
      if (!p->scan)
        tl_lru_newest(&p->lru, s);
#else
      tl_lru_newest(&p->lru, s);
#endif
      if (x->state == TL_SLOT_READY) {
        ++p->hits;
      } else {
        ++p->misses;
        if (!x->wanted) {
          // A hint began to read it. Now it is urgent.
          int queued = x->queued;
          tl_read_remove(x);
          x->wanted = 1;
          if (queued) {
            tl_read_push(&g_pools.wanted, x);
            pthread_cond_broadcast(&g_pools.work);
          }
        }
      }
    }
    ++p->lru.slot[s].pins;
    p->slots[p->assigned++] = s;
  }
}

// Whether the kernel or a reader did something. Without the lock.
static int tl_pool_pending(const struct tl_pool *p) {
  return tl_pool_load(tl_pool_line(p, TL_POOL_REQUEST)) !=
             tl_pool_load(&p->ticket) ||
         tl_pool_load(tl_pool_line(p, TL_POOL_RELEASE)) !=
             tl_pool_load(&p->release_seen) ||
         tl_pool_load(tl_pool_line(p, TL_POOL_HINT)) !=
             tl_pool_load(&p->hint_ticket) ||
         tl_pool_load(&p->finished) != tl_pool_load(&p->finished_seen);
}

static void tl_pool_step(struct tl_pool *p) {
  uint32_t ticket = tl_pool_load(tl_pool_line(p, TL_POOL_REQUEST));
  uint32_t release = tl_pool_load(tl_pool_line(p, TL_POOL_RELEASE));
  tl_pool_store(&p->finished_seen, tl_pool_load(&p->finished));
  if (ticket != p->ticket)
    tl_pool_take_request(p, ticket);
  tl_pool_store(&p->release_seen, release);
  int32_t released = (int32_t)(release - p->base);
  if (released > 0)
    tl_pool_release_to(p, (uint32_t)released);
  uint32_t hint = tl_pool_load(tl_pool_line(p, TL_POOL_HINT));
  if (hint != p->hint_ticket)
    tl_pool_take_hint(p, hint);
  tl_pool_assign(p);
  tl_pool_answer(p);
}

// ---- reading ----------------------------------------------------------------
// The next record of a hint, for a reader with nothing else to do.
static struct tl_slot *tl_pool_start_hint(void) {
  for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
    struct tl_pool *p = &g_pools.pool[k];
    if (!p->active || p->assigned < p->n)
      continue;
    while (p->hint_at < p->hint_n) {
      int32_t record = p->hint_ids[p->hint_at++];
      if (record < 0 || (uint32_t)record >= p->lru.records ||
          p->lru.slot_of[record] >= 0)
        continue;
      int32_t s = tl_lru_victim(&p->lru);
#if TL_POOL_SCANS
      // What this hint named has kept its place, which can be the first.
      while (p->hint_scan && s >= 0 &&
             (p->lru.slot[s].pins || p->lru.slot[s].state == TL_SLOT_READING ||
              tl_pool_in_group(p, &p->lru.slot[s]) ||
              p->lru.slot[s].hint == p->hint_ticket))
        s = p->lru.slot[s].newer;
#endif
      if (s < 0 || p->lru.slot[s].hint == p->hint_ticket) {
        // Nothing to evict but what this hint asked for.
        p->hint_at = p->hint_n;
        break;
      }
      ++p->hinted;
      tl_pool_start_read(p, s, record, 0);
      p->lru.slot[s].hint = p->hint_ticket;
#if TL_POOL_SCANS
      if (p->hint_scan)
        tl_lru_scanned(&p->lru, s);
#endif
      return g_pools.hinted.head;
    }
  }
  return NULL;
}

struct tl_pool_job {
  struct tl_slot *slot;
  uint32_t part;
  int hint;
};

static int tl_pool_next_job(struct tl_pool_job *job) {
  struct tl_slot *x = g_pools.wanted.head;
  job->hint = 0;
  if (!x && g_pools.hint_readers < TL_POOL_HINT_READERS) {
    x = g_pools.hinted.head ? g_pools.hinted.head : tl_pool_start_hint();
    job->hint = x != NULL;
  }
  if (!x)
    return 0;
  job->slot = x;
  job->part = x->started++;
  ++x->running;
  g_pools.hint_readers += job->hint;
  if (x->started == x->pool->parts)
    tl_read_remove(x);
  return 1;
}

static void tl_pool_finish_job(const struct tl_pool_job *job, int error,
                               uint64_t error_at, uint64_t bytes) {
  struct tl_slot *x = job->slot;
  struct tl_pool *p = x->pool;
  g_pools.hint_readers -= job->hint;
  p->bytes_read += bytes;
  if (error && !x->error) {
    x->error = error;
    x->error_at = error_at;
    tl_read_remove(x); // the other parts are of no use
    x->started = p->parts;
  }
  if (--x->running || x->started < p->parts)
    return;
  if (!x->error) {
    x->state = TL_SLOT_READY;
  } else {
    if (x->pins && p->active)
      tl_pool_fail(p, "reading record %d at byte %llu of %s failed: %s",
                   x->record, (unsigned long long)x->error_at, p->path,
                   x->error == ENODATA ? "the file ends there"
                                       : strerror(x->error));
    tl_lru_drop(&p->lru, (int32_t)(x - p->lru.slot));
  }
  __atomic_add_fetch(&p->finished, 1, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&g_pools.idle);
}

// Bytes [from, to) of a record, `from` on a page. 0 or an errno.
static int tl_pool_read(const struct tl_pool *p, uint8_t *data, int32_t record,
                        uint64_t from, uint64_t to, uint64_t *error_at) {
  uint64_t at = p->start + p->stride * (uint64_t)record + from;
  uint64_t need = to - from, got = 0;
  // Whole pages, also past the last piece. The file may end before that.
  uint64_t size = (need + TL_POOL_PAGE - 1) / TL_POOL_PAGE * TL_POOL_PAGE;
  int error = 0;
  while (got < need) {
    ssize_t n =
        pread(p->fd, data + got, (size_t)(size - got), (off_t)(at + got));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      error = n ? errno : ENODATA;
      break;
    }
    got += (uint64_t)n;
    // O_DIRECT continues on a page only. Less than one is the file's end.
    if (p->direct && got < need && got % TL_POOL_PAGE) {
      if (n < TL_POOL_PAGE) {
        error = ENODATA;
        break;
      }
      got -= got % TL_POOL_PAGE;
    }
  }
  *error_at = at + got;
  // Records are too large for the page cache, and it would push out memory
  // that is needed.
  if (!p->direct)
    (void)posix_fadvise(p->fd, (off_t)at, (off_t)size, POSIX_FADV_DONTNEED);
  return error;
}

static void tl_pool_copy(const struct tl_pool *p, int32_t s,
                         const uint8_t *data, uint64_t from, uint64_t to) {
  for (uint32_t k = 0; k < p->pieces; ++k) {
    uint64_t low = p->offset[k] > from ? p->offset[k] : from;
    uint64_t high = p->offset[k] + p->bytes[k];
    if (high > to)
      high = to;
    if (low < high)
      memcpy(p->data[k] + (uint64_t)s * p->bytes[k] + (low - p->offset[k]),
             data + (low - from), (size_t)(high - low));
  }
  tl_pool_drain_writes();
}

// The event service spins on one CPU. Keep every thread of the pools off it.
static void tl_pool_leave_service_cpu(void) {
#ifdef __linux__
  uint64_t allowed[TL_CPU_WORDS] = {0}, others = 0;
  if (service_cpu < 0 ||
      syscall(SYS_sched_getaffinity, 0, sizeof(allowed), allowed) < 0)
    return;
  allowed[service_cpu / 64] &= ~(1ULL << (service_cpu % 64));
  for (int i = 0; i < TL_CPU_WORDS; ++i)
    others |= allowed[i];
  if (others)
    (void)syscall(SYS_sched_setaffinity, 0, sizeof(allowed), allowed);
#endif
}

static void *tl_pool_reader(void *unused) {
  (void)unused;
  tl_pool_leave_service_cpu();
  uint8_t *data = NULL;
  uint64_t capacity = 0;
  struct tl_pool_job job;
  pthread_mutex_lock(&g_pools.mutex);
  while (!g_pools.stopping) {
    if (!tl_pool_next_job(&job)) {
      pthread_cond_wait(&g_pools.work, &g_pools.mutex);
      continue;
    }
    // Its slot cannot change before finish_job, and the pool stays.
    const struct tl_pool *p = job.slot->pool;
    int32_t record = job.slot->record;
    pthread_mutex_unlock(&g_pools.mutex);
    uint64_t from = job.part * p->part, to = from + p->part, error_at = 0;
    int error = 0;
    if (to > p->span)
      to = p->span;
    if (capacity < p->part) {
      free(data);
      data = NULL;
      capacity = 0;
      error = posix_memalign((void **)&data, TL_POOL_PAGE, (size_t)p->part);
      if (error)
        data = NULL;
      else
        capacity = p->part;
    }
    if (!error)
      error = tl_pool_read(p, data, record, from, to, &error_at);
    if (!error)
      tl_pool_copy(p, (int32_t)(job.slot - p->lru.slot), data, from, to);
    pthread_mutex_lock(&g_pools.mutex);
    tl_pool_finish_job(&job, error, error_at, error ? 0 : to - from);
  }
  pthread_mutex_unlock(&g_pools.mutex);
  free(data);
  return NULL;
}

// Whether a kernel gave up, and why.
static void tl_pool_kernel_failure(struct tl_pool *p) {
  const uint32_t *kernel = tl_pool_line(p, TL_POOL_FAILED);
  if (tl_pool_load(kernel) == p->call) {
    uint32_t why = kernel[1];
    if (why == TL_POOL_MISUSED)
      tl_pool_fail(p,
                   "a kernel asked for more than %d ids, or waited for "
                   "an id that this call's last request does not have",
                   TL_POOL_MAX_IDS);
    else if (why == TL_POOL_CACHE)
      tl_pool_fail(p, "cache maintenance failed on the DSP");
    else if (p->stalled && p->first_open >= p->assigned)
      tl_pool_fail(p,
                   "a kernel waited too long: its request needs more "
                   "than the %u slots at once and releases none",
                   p->lru.slots);
    else
      tl_pool_fail(p,
                   "a kernel waited too long for a record, %u of %u ids "
                   "are answered",
                   p->first_open, p->n);
  }
}

// ---- the service ------------------------------------------------------------
// What ends a call early. Cancels and aborts come from the agent's other
// threads. Nobody else looks for a lost client in a call that is not dynamic.
static void tl_pool_watch(void) {
  int64_t now = tl_pool_ms();
  uint8_t byte;
  ssize_t n = recv(g_pools.client, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  int lost = n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
                        errno != EINTR);
  for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
    struct tl_pool *p = &g_pools.pool[k];
    if (!p->active || p->failed)
      continue;
    struct tl_pool_call *c = &g_pools.calls[p->process];
    tl_pool_kernel_failure(p); // so that a pipeline stops
    if (c->schedule_page && !c->cancelled_at &&
        tl_pool_load(c->schedule_page + TL_CANCEL))
      c->cancelled_at = now;
    if (lost)
      tl_pool_fail(p, "the client disconnected");
    else if (c->abort && tl_pool_load(c->abort))
      tl_pool_fail(p, "the call was aborted");
    else if (c->cancelled_at && p->first_open < p->n &&
             now - c->cancelled_at >= TL_POOL_CANCEL_MS)
      tl_pool_fail(p,
                   "the call was cancelled, and a step still waited for "
                   "records %d ms later",
                   TL_POOL_CANCEL_MS);
    if (p->failed)
      tl_pool_answer(p);
  }
}

static void tl_pool_pause(void) {
  if (service_sleep) {
    nanosleep(&(const struct timespec){0, 20000}, NULL);
    return;
  }
  // Spin in user space, as the event service does and for its reasons, but
  // look all the time: a kernel waits for the answer.
#ifdef __aarch64__
  for (int i = 0; i < 16; ++i)
    __asm__ volatile("yield" ::: "memory");
#endif
}

static void *tl_pool_service(void *unused) {
  (void)unused;
  tl_pool_leave_service_cpu();
  int64_t watched = 0;
  for (unsigned loops = 0;; ++loops) {
    if (!__atomic_load_n(&g_pools.active, __ATOMIC_ACQUIRE)) {
      pthread_mutex_lock(&g_pools.mutex);
      g_pools.parked = 1;
      pthread_cond_broadcast(&g_pools.idle);
      while (!g_pools.active && !g_pools.stopping)
        pthread_cond_wait(&g_pools.call, &g_pools.mutex);
      g_pools.parked = 0;
      int stopping = g_pools.stopping;
      pthread_mutex_unlock(&g_pools.mutex);
      if (stopping)
        return NULL;
    }
    int busy = 0;
    for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
      struct tl_pool *p = &g_pools.pool[k];
      if (!__atomic_load_n(&p->active, __ATOMIC_ACQUIRE) || !tl_pool_pending(p))
        continue;
      pthread_mutex_lock(&g_pools.mutex);
      if (p->active)
        tl_pool_step(p);
      pthread_mutex_unlock(&g_pools.mutex);
      busy = 1;
    }
    if (loops % 64 == 0) {
      int64_t now = tl_pool_ms();
      if (now - watched >= 2) {
        watched = now;
        pthread_mutex_lock(&g_pools.mutex);
        if (g_pools.active)
          tl_pool_watch();
        pthread_mutex_unlock(&g_pools.mutex);
      }
    }
    if (!busy)
      tl_pool_pause();
  }
}

// ---- calls ------------------------------------------------------------------
static void tl_pool_begin(int process, uint32_t *schedule_page,
                          uint32_t *abort_word) {
  int any = 0;
  pthread_mutex_lock(&g_pools.mutex);
  for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
    struct tl_pool *p = &g_pools.pool[k];
    if (!p->used || p->process != process)
      continue;
    any = 1;
    p->failed = 0;
#if TL_POOL_SCANS
    p->group_size = 0;
#endif
    ++p->call;
    // Forget what the last call left behind.
    tl_pool_store(&p->ticket, tl_pool_load(tl_pool_line(p, TL_POOL_REQUEST)));
    tl_pool_store(&p->hint_ticket, tl_pool_load(tl_pool_line(p, TL_POOL_HINT)));
    uint32_t *state = tl_pool_line(p, TL_POOL_STATE);
    state[1] = p->hint_ticket;
    state[2] = p->call;
    tl_pool_store(state, p->ticket);
    __atomic_store_n(&p->active, 1, __ATOMIC_RELEASE);
  }
  if (any) {
    tl_pool_drain_writes();
    g_pools.calls[process] =
        (struct tl_pool_call){1, schedule_page, abort_word, 0};
    __atomic_store_n(&g_pools.active, g_pools.active + 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&g_pools.call);
  }
  pthread_mutex_unlock(&g_pools.mutex);
}

// Returns the call's result, or the failure of a pool.
static AEEResult tl_pool_end(int process, AEEResult result) {
  int failed = 0;
  pthread_mutex_lock(&g_pools.mutex);
  if (g_pools.calls[process].active) {
    for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
      struct tl_pool *p = &g_pools.pool[k];
      if (!p->active || p->process != process)
        continue;
      tl_pool_kernel_failure(p);
      failed |= p->failed;
      __atomic_store_n(&p->active, 0, __ATOMIC_RELEASE);
      tl_pool_release_to(p, p->n);
      p->n = p->assigned = p->released = p->first_open = 0;
      p->hint_n = p->hint_at = 0;
      p->stalled = 0;
      // A wait in a later call must not find these answers.
      uint32_t *reply = tl_pool_line(p, TL_POOL_REPLIES);
      for (int i = 0; i < TL_POOL_MAX_IDS; ++i)
        reply[TL_POOL_REPLY_WORDS * i] = 0;
      tl_pool_drain_writes();
      uint32_t waited = tl_pool_load(tl_pool_line(p, TL_POOL_WAITED));
      p->waited += waited - p->waited_seen;
      p->waited_seen = waited;
    }
    g_pools.calls[process].active = 0;
    __atomic_store_n(&g_pools.active, g_pools.active - 1, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&g_pools.mutex);
  if (result == TL_POOL_STATUS_BASE + TL_POOL_STATUS) {
    pthread_mutex_lock(&g_pools.mutex);
    if (!g_pools.cause[0])
      snprintf(g_pools.cause, sizeof(g_pools.cause),
               "a kernel called a pool's helper with something else than the "
               "control buffer of a pool");
    pthread_mutex_unlock(&g_pools.mutex);
  }
  // An error of the kernel can follow from wrong data. One that leaves the
  // process in an unknown state, or a peer's, counts more.
  if (failed && (result == AEE_SUCCESS ||
                 (result > TL_POOL_STATUS_BASE &&
                  result < TL_POOL_STATUS_BASE + TL_POOL_STATUS)))
    return TL_POOL_STATUS_BASE + TL_POOL_STATUS;
  return result;
}

// ---- requests of the client -------------------------------------------------
static void tl_pool_deadline(struct timespec *t, int ms) {
  clock_gettime(CLOCK_MONOTONIC, t);
  t->tv_sec += ms / 1000;
  t->tv_nsec += (long)(ms % 1000) * 1000000L;
  if (t->tv_nsec >= 1000000000L) {
    ++t->tv_sec;
    t->tv_nsec -= 1000000000L;
  }
}

// Between calls, with the lock. After the last call the service may still be
// about to look at a pool, which must not go away under it.
static void tl_pool_park(void) {
  while (g_pools.threads && !g_pools.parked)
    pthread_cond_wait(&g_pools.idle, &g_pools.mutex);
}

// Between calls, with the lock. Drops every record. -1 when a read does not
// end: its memory must stay.
static int tl_pool_empty(struct tl_pool *p) {
  struct timespec end;
  tl_pool_park();
  tl_pool_deadline(&end, TL_POOL_STOP_MS);
  p->hint_n = p->hint_at = 0;
  for (uint32_t s = 0; s < p->lru.slots; ++s) {
    struct tl_slot *x = &p->lru.slot[s];
    if (x->state == TL_SLOT_READING && !x->started) {
      tl_read_remove(x);
      tl_lru_drop(&p->lru, (int32_t)s);
    }
    while (x->state == TL_SLOT_READING)
      if (pthread_cond_timedwait(&g_pools.idle, &g_pools.mutex, &end) &&
          x->state == TL_SLOT_READING)
        return -1;
  }
  for (uint32_t s = 0; s < p->lru.slots; ++s)
    if (p->lru.slot[s].state != TL_SLOT_EMPTY)
      tl_lru_drop(&p->lru, (int32_t)s);
  return 0;
}

static void tl_pool_stop_threads(void) {
  pthread_mutex_lock(&g_pools.mutex);
  g_pools.stopping = 1;
  pthread_cond_broadcast(&g_pools.work);
  pthread_cond_broadcast(&g_pools.call);
  pthread_mutex_unlock(&g_pools.mutex);
  while (g_pools.started)
    pthread_join(g_pools.thread[--g_pools.started], NULL);
  pthread_cond_destroy(&g_pools.work);
  pthread_cond_destroy(&g_pools.call);
  pthread_cond_destroy(&g_pools.idle);
  g_pools.stopping = g_pools.threads = g_pools.parked = 0;
}

static int tl_pool_start_threads(void) {
  if (g_pools.threads)
    return 0;
#ifdef __linux__
  // The choice of pin_service, which may not have run yet.
  if (service_cpu == -2) {
    uint64_t allowed[TL_CPU_WORDS] = {0};
    service_cpu =
        syscall(SYS_sched_getaffinity, 0, sizeof(allowed), allowed) < 0
            ? -1
            : smallest_cpu("/sys/devices/system/cpu", allowed);
  }
#endif
  pthread_condattr_t attr;
  pthread_condattr_init(&attr);
  pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
  pthread_cond_init(&g_pools.work, NULL);
  pthread_cond_init(&g_pools.call, NULL);
  pthread_cond_init(&g_pools.idle, &attr);
  pthread_condattr_destroy(&attr);
  g_pools.threads = 1;
  while (g_pools.started < 1 + TL_POOL_READERS) {
    int error = pthread_create(
        &g_pools.thread[g_pools.started], NULL,
        g_pools.started ? tl_pool_reader : tl_pool_service, NULL);
    if (error) {
      tl_pool_stop_threads();
      return error;
    }
    ++g_pools.started;
  }
  return 0;
}

static int tl_pool_owns(int id) {
  for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
    const struct tl_pool *p = &g_pools.pool[k];
    if (!p->used)
      continue;
    if (p->control_id == id)
      return 1;
    for (uint32_t i = 0; i < p->pieces; ++i)
      if (p->piece_id[i] == id)
        return 1;
  }
  return 0;
}

// A buffer that only process `process` maps, of at least `size` bytes.
static int tl_pool_buffer_fits(int id, int process, uint64_t size) {
  return id >= 0 && id < MAX_BUFFERS && g_buffers[id].ptr &&
         !g_buffers[id].streamed && !g_buffers[id].quarantined &&
         g_buffers[id].procs == 1u << process && g_buffers[id].size >= size &&
         !tl_pool_owns(id);
}

// Opens the file and checks that it holds every record. Prefers O_DIRECT.
static int tl_pool_open_file(struct tl_pool *p, char *error, size_t n) {
  struct stat st;
  if (!stat(p->path, &st) && !S_ISREG(st.st_mode)) {
    // Opening a pipe or a device can block or have effects.
    snprintf(error, n, "%s is not a regular file", p->path);
    return -1;
  }
  uint64_t end = p->start + (p->lru.records - 1) * p->stride + p->span;
  p->direct = 1;
  p->fd = open(p->path, O_RDONLY | O_CLOEXEC | O_DIRECT);
  if (p->fd >= 0) {
    void *page = NULL;
    ssize_t got = -1;
    if (!posix_memalign(&page, TL_POOL_PAGE, TL_POOL_PAGE))
      got = pread(p->fd, page, TL_POOL_PAGE, (off_t)p->start);
    free(page);
    if (got < 0) {
      close(p->fd);
      p->fd = -1;
    }
  }
  if (p->fd < 0) {
    p->direct = 0;
    p->fd = open(p->path, O_RDONLY | O_CLOEXEC);
    if (p->fd >= 0)
      (void)posix_fadvise(p->fd, 0, 0, POSIX_FADV_RANDOM);
  }
  if (p->fd < 0 || fstat(p->fd, &st)) {
    snprintf(error, n, "cannot open %s on the device: %s", p->path,
             strerror(errno));
    return -1;
  }
  if (!S_ISREG(st.st_mode)) {
    snprintf(error, n, "%s is not a regular file", p->path);
    return -1;
  }
  if ((uint64_t)st.st_size < end) {
    snprintf(error, n, "%s has %llu bytes, its %u records need %llu", p->path,
             (unsigned long long)st.st_size, p->lru.records,
             (unsigned long long)end);
    return -1;
  }
  return 0;
}

static void tl_pool_forget(struct tl_pool *p) {
  if (p->fd >= 0)
    close(p->fd);
  tl_lru_free(&p->lru);
  memset(p, 0, sizeof(*p));
  p->fd = -1;
}

struct tl_pool_request {
  int32_t process, control;
  uint32_t records, slots, pieces;
  uint64_t start, stride;
};

// Everything but the wire. Nonzero with an error text.
static int tl_pool_create(struct tl_pool *p, const struct tl_pool_request *r,
                          char *error, size_t n) {
  p->process = r->process;
  p->start = r->start;
  p->stride = r->stride;
  p->pieces = r->pieces;
  for (uint32_t k = 0; k < r->pieces; ++k)
    if (p->offset[k] + p->bytes[k] > p->span)
      p->span = p->offset[k] + p->bytes[k];
  // Several readers share a large record.
  p->part = (p->span + TL_POOL_READERS - 1) / TL_POOL_READERS;
  if (p->part < TL_POOL_MIN_PART)
    p->part = TL_POOL_MIN_PART;
#ifdef __ANDROID__
  // Keep the phone's readers busy while earlier parts are copied. Split
  // each reader's share evenly into pieces close to half a MiB.
  uint64_t waves = (p->part + TL_POOL_MIN_PART / 2) / TL_POOL_MIN_PART;
  p->part = (p->part + waves - 1) / waves;
#endif
  p->part = (p->part + TL_POOL_PAGE - 1) / TL_POOL_PAGE * TL_POOL_PAGE;
  p->parts = (uint32_t)((p->span + p->part - 1) / p->part);
  if (tl_lru_init(&p->lru, r->records, r->slots)) {
    snprintf(error, n, "no memory for the table of %u records", r->records);
    return -1;
  }
  if (tl_pool_open_file(p, error, n))
    return -1;
  // The first use of each address also enters it into the DSP's table, which
  // several workers then read. No line may be left from an earlier owner of
  // the memory.
  p->control_id = r->control;
  p->control = (uint32_t *)g_buffers[r->control].ptr;
  int failed = sync_buffer(r->control, 0, g_buffers[r->control].size, 0);
  for (uint32_t k = 0; k < r->pieces; ++k) {
    p->data[k] = g_buffers[p->piece_id[k]].ptr;
    failed |= sync_buffer(p->piece_id[k], 0, g_buffers[p->piece_id[k]].size, 0);
  }
  if (failed) {
    snprintf(error, n, "the DSP cannot use the buffers");
    return -1;
  }
  memset(p->control, 0, g_buffers[r->control].size);
  p->control[1] = r->slots;
  p->control[2] = r->records;
  p->control[3] = r->pieces;
  for (uint32_t k = 0; k < r->pieces; ++k) {
    p->control[TL_POOL_PIECES_WORD + 2 * k] =
        (uint32_t)g_buffers[p->piece_id[k]].fd;
    p->control[TL_POOL_PIECES_WORD + 2 * k + 1] = (uint32_t)p->bytes[k];
  }
  p->control[0] = TL_POOL_MAGIC;
  tl_pool_drain_writes();
  // Again: the DSP may have loaded some of the old bytes since.
  if (sync_buffer(r->control, 0, g_buffers[r->control].size, 0)) {
    snprintf(error, n, "the DSP cannot use the buffers");
    return -1;
  }
  int status = tl_pool_start_threads();
  if (status) {
    snprintf(error, n, "cannot start the pool's threads: %s", strerror(status));
    return -1;
  }
  return 0;
}

static int tl_pool_serve_create(int cli) {
  uint32_t head[5], length;
  uint64_t place[2];
  char error[1280] = "";
  int32_t answer[3] = {-1, 0, 0}; // id, whether reads are direct, text length
  if (read_full(cli, head, sizeof(head)) ||
      read_full(cli, place, sizeof(place)) || read_full(cli, &length, 4))
    return 1;
  struct tl_pool_request r = {(int32_t)head[0], (int32_t)head[1], head[2],
                              head[3],          head[4],          place[0],
                              place[1]};
  if (!r.pieces || r.pieces > TL_POOL_MAX_PIECES || r.process < 0 ||
      r.process >= g_processes || !r.records ||
      r.records > TL_POOL_MAX_RECORDS || !r.slots || r.slots > r.records ||
      length >= sizeof(g_pools.pool->path))
    return 1;
  int k = 0;
  while (k < TL_POOL_MAX_POOLS && g_pools.pool[k].used)
    ++k;
  if (k == TL_POOL_MAX_POOLS)
    return 1; // the client counts them
  struct tl_pool *p = &g_pools.pool[k];
  pthread_mutex_lock(&g_pools.mutex);
  tl_pool_park();
  pthread_mutex_unlock(&g_pools.mutex);
  memset(p, 0, sizeof(*p));
  p->fd = -1;
  int ok = tl_pool_buffer_fits(r.control, r.process,
                               128ULL * TL_POOL_CLEAN + 8ULL * r.slots);
  for (uint32_t i = 0; i < r.pieces; ++i) {
    int32_t id;
    if (read_full(cli, &id, 4) || read_full(cli, &p->offset[i], 8) ||
        read_full(cli, &p->bytes[i], 8))
      return 1;
    p->piece_id[i] = id;
    ok = ok && id != r.control && p->bytes[i] && p->bytes[i] % 128 == 0 &&
         p->bytes[i] < INT32_MAX && p->offset[i] < 1ULL << 40 &&
         tl_pool_buffer_fits(id, r.process, p->bytes[i] * r.slots);
  }
  if (read_full(cli, p->path, length))
    return 1;
  if (!ok || r.start % TL_POOL_PAGE || r.stride % TL_POOL_PAGE ||
      r.start >= 1ULL << 60 || r.stride >= 1ULL << 32)
    return 1;
  // No call runs, so the threads leave this entry alone until it is used.
  if (tl_pool_create(p, &r, error, sizeof(error))) {
    tl_pool_forget(p);
    answer[2] = (int32_t)strlen(error);
  } else {
    pthread_mutex_lock(&g_pools.mutex);
    p->used = 1;
    pthread_mutex_unlock(&g_pools.mutex);
    answer[0] = k;
    answer[1] = p->direct;
  }
  return write_full(cli, answer, sizeof(answer)) ||
         write_full(cli, error, (size_t)answer[2]);
}

// The operations on pools. -1 for any other.
static int tl_pool_serve(int cli, unsigned char op) {
  g_pools.client = cli;
  if (op == TL_OP_POOL_ERROR) {
    uint32_t n = (uint32_t)strlen(g_pools.cause);
    return write_full(cli, &n, 4) || write_full(cli, g_pools.cause, n);
  }
  g_pools.cause[0] = 0;
  if (op == TL_OP_POOL)
    return tl_pool_serve_create(cli);
  if (op != TL_OP_POOL_FREE && op != TL_OP_POOL_CLEAR && op != TL_OP_POOL_STATS)
    return -1;
  int32_t id;
  if (read_full(cli, &id, 4) || id < 0 || id >= TL_POOL_MAX_POOLS ||
      !g_pools.pool[id].used)
    return 1;
  struct tl_pool *p = &g_pools.pool[id];
  if (op == TL_OP_POOL_STATS) {
    pthread_mutex_lock(&g_pools.mutex);
    uint64_t stats[6] = {p->requests, p->hits,       p->misses,
                         p->hinted,   p->bytes_read, p->waited};
    pthread_mutex_unlock(&g_pools.mutex);
    return write_full(cli, stats, sizeof(stats));
  }
  pthread_mutex_lock(&g_pools.mutex);
  int stuck = tl_pool_empty(p) != 0;
  if (!stuck && op == TL_OP_POOL_FREE)
    tl_pool_forget(p);
  pthread_mutex_unlock(&g_pools.mutex);
  return reply(cli, (unsigned char)stuck, 0, 0) || stuck;
}

// Before the buffers are released. Nonzero when a read is stuck. Its buffers
// and threads then stay until the program exits.
static int tl_pool_close(void) {
  int stuck = 0;
  pthread_mutex_lock(&g_pools.mutex);
  for (int k = 0; k < TL_POOL_MAX_POOLS; ++k) {
    struct tl_pool *p = &g_pools.pool[k];
    if (!p->used)
      continue;
    if (!tl_pool_empty(p)) {
      tl_pool_forget(p);
      continue;
    }
    fprintf(stderr, "pool %d: a read of %s does not end\n", k, p->path);
    stuck = 1;
    for (uint32_t i = 0; i < p->pieces; ++i)
      g_buffers[p->piece_id[i]].quarantined = 1;
  }
  pthread_mutex_unlock(&g_pools.mutex);
  if (!stuck && g_pools.threads)
    tl_pool_stop_threads();
  return stuck;
}
