// The slots of a pool against a slow model of their rules, over random
// requests, scans, releases, hints and orders in which reads end. No threads:
// this program plays the kernel, the service and the readers in turn.
#define _DEFAULT_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

// What the agent has before the pools.
#define MAX_PROCESSES 1
#define MAX_BUFFERS 1
#define AEE_SUCCESS 0
#define TL_CANCEL 0
typedef int AEEResult;
static struct {
  uint8_t *ptr;
  int fd;
  uint64_t size;
  uint32_t procs;
  int streamed, quarantined;
} g_buffers[MAX_BUFFERS];
static int g_processes = 1, service_sleep;
static int read_full(int fd, void *data, size_t n) {
  return read(fd, data, n) != (ssize_t)n;
}
static int write_full(int fd, const void *data, size_t n) {
  return write(fd, data, n) != (ssize_t)n;
}
static int reply(int fd, unsigned char status, const void *data, size_t n) {
  (void)data, (void)n;
  return write_full(fd, &status, 1);
}
static int sync_buffer(int id, uint64_t offset, uint64_t size, int writeback) {
  (void)id, (void)offset, (void)size, (void)writeback;
  return 0;
}
#undef __linux__ // no CPU affinity
// GENERATED_POOL

#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "seed %u step %u: %s\n", seed, step_index, #x);          \
      abort();                                                                 \
    }                                                                          \
  } while (0)

enum { RECORDS = 60, MAX_SLOTS = 40, JOBS = 4 };
static unsigned seed, step_index;
static unsigned below(unsigned n) { return (unsigned)rand() % n; }

// The model: a time stamp for each resident record, and lists of ids. The
// lowest one is replaced first. What a scan read gets one below all others.
static struct {
  int resident, reading, started, wanted, pins, needed;
  int64_t used;
  uint32_t hint;
} model[RECORDS];
static int64_t now;
static int model_scan, hint_scan;
static uint32_t slots, model_n, model_assigned, model_released, hint_n, hint_at,
    hint_number;
static int model_ids[TL_POOL_MAX_IDS], hint_ids[TL_POOL_MAX_IDS];
static uint64_t hits, misses, hinted;

static int model_count(void) {
  int n = 0;
  for (int r = 0; r < RECORDS; ++r)
    n += model[r].resident;
  return n;
}
static int model_free(int r) {
  return model[r].resident && !model[r].reading && !model[r].pins;
}
// Makes room for a record. 0 when everything is in use.
static int model_room(uint32_t not_this_hint) {
  const int scan = not_this_hint ? hint_scan : model_scan;
  int oldest = -1;
  if (model_count() < (int)slots)
    return 1;
  for (int r = 0; r < RECORDS; ++r)
    if (model_free(r) &&
        !(scan &&
          (not_this_hint ? model[r].hint == not_this_hint : model[r].needed)) &&
        (oldest < 0 || model[r].used < model[oldest].used))
      oldest = r;
  if (scan && !not_this_hint) {
    int reads = 0;
    for (uint32_t i = model_released; i < model_assigned; ++i)
      reads += model[model_ids[i]].reading;
    if (reads >= TL_POOL_SCAN_READS)
      return 0;
    for (uint32_t i = model_n; oldest < 0 && i-- > model_assigned;)
      if (model_free(model_ids[i]))
        oldest = model_ids[i];
    for (int r = 0, any = oldest < 0; any && r < RECORDS; ++r)
      if (model_free(r) && (oldest < 0 || model[r].used < model[oldest].used))
        oldest = r;
  }
  if (oldest < 0 || (not_this_hint && model[oldest].hint == not_this_hint))
    return 0;
  memset(&model[oldest], 0, sizeof(model[oldest]));
  return 1;
}
static void model_unpin(int r) {
  if (!--model[r].pins && model[r].reading && !model[r].started)
    memset(&model[r], 0, sizeof(model[r]));
}
static void model_release(uint32_t count) {
  if (count > model_n)
    count = model_n;
  for (; model_released < count; ++model_released)
    if (model_released < model_assigned)
      model_unpin(model_ids[model_released]);
  if (model_assigned < model_released)
    model_assigned = model_released;
}
static void model_expect(const int *ids, uint32_t n, uint32_t hint) {
  const int scan = hint ? hint_scan : model_scan;
  for (int r = 0; r < RECORDS; ++r)
    if (!hint)
      model[r].needed = 0;
  for (uint32_t i = n; i-- > 0;)
    if (model[ids[i]].resident) {
      if (!scan)
        model[ids[i]].used = ++now;
      else if (!hint)
        model[ids[i]].needed = 1;
      if (hint)
        model[ids[i]].hint = hint;
    }
}
static void model_assign(void) {
  for (; model_assigned < model_n; ++model_assigned) {
    int r = model_ids[model_assigned];
    if (!model[r].resident) {
      if (!model_room(0))
        return;
      model[r].resident = model[r].reading = 1;
      model[r].used = -++now;
      ++misses;
    } else if (model[r].reading) {
      ++misses;
    } else {
      ++hits;
    }
    if (model[r].reading)
      model[r].wanted = 1;
    if (!model_scan)
      model[r].used = ++now;
    model[r].needed = 0;
    ++model[r].pins;
  }
}

static struct tl_pool *pool;
static uint32_t *control, ticket, hint_ticket, base, count;
static struct tl_pool_job jobs[JOBS];
static int running;

static void compare(void) {
  const struct tl_lru *l = &pool->lru;
  int32_t before = -1, n = 0;
  int64_t used = INT64_MAX;
  for (int32_t s = l->newest; s >= 0; before = s, s = l->slot[s].older, ++n) {
    const struct tl_slot *x = &l->slot[s];
    CHECK(x->newer == before);
    if (x->record < 0) {
      CHECK(x->state == TL_SLOT_EMPTY && !x->pins);
      used = INT64_MIN; // only empty slots may follow
      continue;
    }
    CHECK(l->slot_of[x->record] == s && model[x->record].resident);
    CHECK(model[x->record].used < used);
    used = model[x->record].used;
    CHECK(model[x->record].pins == (int)x->pins);
    CHECK(model[x->record].reading == (x->state == TL_SLOT_READING));
  }
  CHECK(before == l->oldest && n == (int32_t)slots);
  n = 0;
  for (int r = 0; r < RECORDS; ++r)
    n += l->slot_of[r] >= 0;
  CHECK(n == model_count());
  CHECK(pool->assigned == model_assigned && pool->released == model_released);
  CHECK(pool->hits == hits && pool->misses == misses && pool->hinted == hinted);
  // Every id whose record is there has an answer, and no other.
  const uint32_t *reply = tl_pool_line(pool, TL_POOL_REPLIES);
  for (uint32_t i = model_released; i < model_n; ++i) {
    int r = model_ids[i], there = i < model_assigned && !model[r].reading;
    CHECK((reply[4 * i] == ticket) == there);
    if (there)
      CHECK(l->slot[reply[4 * i + 1]].record == r && reply[4 * i + 2] &&
            reply[4 * i + 2] == l->slot[reply[4 * i + 1]].generation);
  }
}

static void post(unsigned ids_line, unsigned count_line, unsigned line,
                 uint32_t value, const int *ids, uint32_t n, uint32_t sum,
                 int scan) {
  if (scan)
    tl_pool_line(pool, line == TL_POOL_HINT ? TL_POOL_HINT_SCAN
                                            : TL_POOL_SCAN)[value & 1] = value;
  memcpy(tl_pool_line(pool, ids_line), ids, 4 * n);
  tl_pool_line(pool, count_line)[0] = n;
  tl_pool_line(pool, count_line)[1] = sum;
  *tl_pool_line(pool, line) = value;
}

static void start_job(void) {
  // The model's reader: a wanted record, else a hinted one.
  uint32_t generation[MAX_SLOTS];
  for (uint32_t s = 0; s < slots; ++s)
    generation[s] = pool->lru.slot[s].generation;
  if (!tl_pool_next_job(&jobs[running])) {
    for (int r = 0; r < RECORDS; ++r)
      CHECK(!model[r].reading || model[r].started || !model[r].wanted);
    // A hint may have ended without a record.
    int busy = g_pools.hint_readers >= TL_POOL_HINT_READERS;
    while (!busy && model_assigned == model_n && hint_at < hint_n) {
      if (model[hint_ids[hint_at++]].resident)
        continue;
      CHECK(!model_room(hint_number));
      hint_at = hint_n;
    }
    return;
  }
  int32_t r = jobs[running].slot->record;
  int32_t s = (int32_t)(jobs[running].slot - pool->lru.slot);
  if (!model[r].resident) {
    CHECK(jobs[running].hint && model_assigned == model_n);
    while (hint_ids[hint_at] != r) {
      CHECK(model[hint_ids[hint_at]].resident);
      ++hint_at;
      CHECK(hint_at < hint_n);
    }
    ++hint_at;
    CHECK(model_room(hint_number));
    model[r].resident = model[r].reading = 1;
    model[r].hint = hint_number;
    model[r].used = hint_scan ? -++now : ++now;
    ++hinted;
    CHECK(pool->lru.slot[s].generation == generation[s] + 1);
  }
  if (jobs[running].hint)
    for (int o = 0; o < RECORDS; ++o)
      CHECK(!model[o].reading || model[o].started || !model[o].wanted);
  CHECK(model[r].reading);
  model[r].started = 1;
  ++running;
}

static void end_job(int error) {
  int k = (int)below((unsigned)running);
  struct tl_pool_job job = jobs[k];
  int32_t r = job.slot->record;
  jobs[k] = jobs[--running];
  if (model[r].pins || pool->parts > 1)
    error = 0; // failures of a call have their own tests
  tl_pool_finish_job(&job, error, 0, 0);
  if (job.slot->state == TL_SLOT_READING)
    return;
  if (error || job.slot->state == TL_SLOT_EMPTY)
    memset(&model[r], 0, sizeof(model[r]));
  else
    model[r].reading = model[r].started = model[r].wanted = 0;
}

static void run(void) {
  static struct tl_pool empty;
  srand(seed);
  slots = 1 + below(MAX_SLOTS);
  pool = &g_pools.pool[0];
  *pool = empty;
  memset(model, 0, sizeof(model));
  now = running = 0;
  hits = misses = hinted = 0;
  ticket = hint_ticket = base = count = 0;
  model_n = model_assigned = model_released = hint_n = hint_at = 0;
  hint_number = 0;
  model_scan = hint_scan = 0;
  CHECK(!tl_lru_init(&pool->lru, RECORDS, slots));
  pool->used = pool->active = 1;
  pool->parts = 1 + below(3);
  pool->control = control;
  memset(control, 0, 128 * 64);
  const int longest = below(2) ? 8 : 60, scans = (int)below(3);
  for (step_index = 0; step_index < 400; ++step_index) {
    unsigned what = below(10);
    int ids[TL_POOL_MAX_IDS];
    if (what < 2) {
      uint32_t n = below((unsigned)longest + 1);
      const int near = below(2);
      for (uint32_t i = 0; i < n; ++i)
        ids[i] = (int)(near ? below(12) : below(RECORDS));
      base += count;
      count = n;
      const int scan = below(2) < (unsigned)scans;
      post(TL_POOL_REQUEST_IDS, TL_POOL_REQUEST_COUNT, TL_POOL_REQUEST,
           ++ticket, ids, n, base, scan);
      model_release(model_n);
      model_scan = scan;
      model_n = n;
      model_assigned = model_released = 0;
      memcpy(model_ids, ids, sizeof(ids));
      model_expect(ids, n, 0);
      model_assign();
    } else if (what < 4 && count) {
      uint32_t end = 1 + below(count),
               before = *tl_pool_line(pool, TL_POOL_RELEASE);
      if ((int32_t)(base + end - before) > 0) {
        *tl_pool_line(pool, TL_POOL_RELEASE) = base + end;
        model_release(end);
        model_assign();
      }
    } else if (what == 4) {
      uint32_t n = 1 + below(20);
      for (uint32_t i = 0; i < n; ++i)
        ids[i] = (int)below(RECORDS);
      post(TL_POOL_HINT_IDS, TL_POOL_HINT_COUNT, TL_POOL_HINT, ++hint_ticket,
           ids, n, 0, (hint_scan = below(2) < (unsigned)scans));
      hint_n = n;
      hint_at = 0;
      hint_number = hint_ticket;
      memcpy(hint_ids, ids, sizeof(ids));
      model_expect(ids, n, hint_number);
      model_assign();
    } else if (what < 7 && running < JOBS) {
      start_job();
    } else if (running) {
      end_job(below(12) ? 0 : 5);
      model_assign();
    }
    if (tl_pool_pending(pool))
      tl_pool_step(pool);
    CHECK(!pool->failed && !tl_pool_pending(pool));
    compare();
  }
  // Without another request everything asked for arrives, as ids are released.
  while (model_released < model_n) {
    // A hint's unfinished read can hold the slot that the next id needs.
    int before = -1;
    while (before < running && running < JOBS &&
           (g_pools.wanted.head || g_pools.hinted.head)) {
      before = running;
      start_job();
    }
    if (running)
      end_job(0);
    else {
      CHECK(model_assigned > model_released);
      *tl_pool_line(pool, TL_POOL_RELEASE) = base + model_released + 1;
      model_release(model_released + 1);
    }
    model_assign();
    tl_pool_step(pool);
    compare();
  }
  while (running)
    end_job(0);
  g_pools.wanted = g_pools.hinted = (struct tl_read_queue){NULL, NULL};
  tl_lru_free(&pool->lru);
}

// The kernel's part of a request whose ids it uses and releases one by one,
// faster than they are read. Returns the hits.
static uint64_t walk(const int *ids, uint32_t n, int scan) {
  const uint64_t before = pool->hits;
  base += count;
  count = n;
  post(TL_POOL_REQUEST_IDS, TL_POOL_REQUEST_COUNT, TL_POOL_REQUEST, ++ticket,
       ids, n, base, scan);
  for (uint32_t i = 0; i < n; ++i) {
    struct tl_pool_job job;
    const uint32_t *reply = tl_pool_line(pool, TL_POOL_REPLIES) + 4 * i;
    tl_pool_step(pool);
    while (reply[0] != ticket) {
      CHECK(tl_pool_next_job(&job));
      tl_pool_finish_job(&job, 0, 0, 0);
      tl_pool_step(pool);
    }
    CHECK(pool->lru.slot[reply[1]].record == ids[i]);
    *tl_pool_line(pool, TL_POOL_RELEASE) = base + i + 1;
  }
  tl_pool_step(pool);
  return pool->hits - before;
}

// All records in order, ten a request.
static uint64_t walk_all(int scan) {
  uint64_t found = 0;
  for (int first = 0; first < RECORDS; first += 10) {
    int ids[10];
    for (int i = 0; i < 10; ++i)
      ids[i] = first + i;
    found += walk(ids, 10, scan);
  }
  return found;
}

// Scans of all records with a pool of two thirds of them. What a decode used
// stays, and so does most of what the scan read first.
static void scans_keep_records(void) {
  static struct tl_pool empty;
  const int used[] = {50, 7, 33};
  seed = step_index = 0;
  slots = 40;
  pool = &g_pools.pool[0];
  *pool = empty;
  ticket = base = count = 0;
  CHECK(!tl_lru_init(&pool->lru, RECORDS, slots));
  pool->used = pool->active = pool->parts = 1;
  pool->control = control;
  memset(control, 0, 128 * 64);
  CHECK(walk_all(1) == 0);
  for (int k = 0; k < 3; ++k) {
    ++step_index;
    // Its reads and the record in use take turns in the other slots.
    CHECK(walk_all(1) >= slots - TL_POOL_SCAN_READS - 1);
    walk(used, 3, 0);
    CHECK(walk(used, 3, 0) == 3);
    walk_all(1);
    for (int i = 0; i < 3; ++i)
      CHECK(pool->lru.slot_of[used[i]] >= 0);
  }
  // As ordinary requests they would leave nothing for each other.
  walk_all(0);
  CHECK(walk_all(0) == 0);
  tl_lru_free(&pool->lru);
}

// Two batches of one group, a hint for the next group while the first
// still runs, and a pool smaller than one group.
static void group_scans(void) {
  const int first[] = {20, 21, 23, 25, 26, 27, 28, 29};
  const int next[] = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
  const int rest[] = {22, 24};
  for (slots = 3; slots <= 20; slots += 17) {
    *pool = (struct tl_pool){0};
    ticket = base = count = 0;
    CHECK(!tl_lru_init(&pool->lru, RECORDS, slots));
    pool->used = pool->active = pool->parts = 1;
    pool->control = control;
    memset(control, 0, 128 * TL_POOL_LOCAL);
    walk_all(0); // fill the pool with other records
    uint32_t *groups = tl_pool_line(pool, TL_POOL_SCAN) + 2;
    groups[0] = groups[1] = 10;
    walk(first, 8, 1);
    post(TL_POOL_HINT_IDS, TL_POOL_HINT_COUNT, TL_POOL_HINT, 1, next, 10, 0, 1);
    tl_pool_step(pool);
    struct tl_pool_job job;
    while (tl_pool_next_job(&job)) {
      tl_pool_finish_job(&job, 0, 0, 0);
      tl_pool_step(pool);
    }
    walk(rest, 2, 1);
    uint64_t repeat = walk(first, 8, 1);
    uint64_t ahead = walk(next, 10, 1);
    if (slots == 20)
      CHECK(repeat == 8 && ahead == 10);
    else
      CHECK(repeat <= slots && ahead <= slots);
    walk(rest, 2, 0);
    CHECK(!pool->group_size);
    tl_lru_free(&pool->lru);
  }
}

int main(int argc, char **argv) {
  const unsigned runs = argc > 1 ? (unsigned)atoi(argv[1]) : 1000;
  control = (uint32_t *)calloc(TL_POOL_LOCAL, 128);
  uint64_t all = 0, found = 0, ahead = 0;
  for (seed = 1; seed <= runs; ++seed) {
    run();
    all += hits + misses;
    found += hits;
    ahead += hinted;
  }
  scans_keep_records();
  group_scans();
  free(control);
  (void)tl_pool_serve;
  (void)tl_pool_close;
  (void)tl_pool_begin;
  (void)tl_pool_end;
  printf("%u traces, %llu ids, %llu hits, %llu read for hints\n", runs,
         (unsigned long long)all, (unsigned long long)found,
         (unsigned long long)ahead);
  return 0;
}
