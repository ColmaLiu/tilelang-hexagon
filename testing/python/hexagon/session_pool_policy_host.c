// The slots of a pool against a slow model of their rules, over random
// requests, releases, hints and orders in which reads end. No threads: this
// program plays the kernel, the service and the readers in turn.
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

// The model: a time stamp for each resident record, and lists of ids.
static struct {
  int resident, reading, started, wanted, pins;
  int64_t used;
  uint32_t hint;
} model[RECORDS];
static int64_t now;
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
// Makes room for a record. 0 when everything is in use.
static int model_room(uint32_t not_this_hint) {
  int oldest = -1;
  if (model_count() < (int)slots)
    return 1;
  for (int r = 0; r < RECORDS; ++r)
    if (model[r].resident && !model[r].reading && !model[r].pins &&
        (oldest < 0 || model[r].used < model[oldest].used))
      oldest = r;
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
  for (uint32_t i = n; i-- > 0;)
    if (model[ids[i]].resident) {
      model[ids[i]].used = ++now;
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
      ++misses;
    } else if (model[r].reading) {
      ++misses;
    } else {
      ++hits;
    }
    if (model[r].reading)
      model[r].wanted = 1;
    model[r].used = ++now;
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
      used = 0; // only empty slots may follow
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
                 uint32_t value, const int *ids, uint32_t n, uint32_t sum) {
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
    model[r].used = ++now;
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
  CHECK(!tl_lru_init(&pool->lru, RECORDS, slots));
  pool->used = pool->active = 1;
  pool->parts = 1 + below(3);
  pool->control = control;
  memset(control, 0, 128 * 64);
  const int longest = below(2) ? 8 : 60;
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
      post(TL_POOL_REQUEST_IDS, TL_POOL_REQUEST_COUNT, TL_POOL_REQUEST,
           ++ticket, ids, n, base);
      model_release(model_n);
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
           ids, n, 0);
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
    while (running < JOBS && g_pools.wanted.head)
      start_job();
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
