// The kernel's side of a pool on the instruction simulator, with its actual
// cache instructions. There is one thread: reading the timer lets the agent's
// part, played here, go on, and normally moves the time by 1 ms.
#include <HAP_perf.h>
#include <qurt.h>
#include <stdio.h>

static uint64_t ticks, cleaned;
static uint32_t tick_step = 19200;
static unsigned cleans, wrong;
static bool cache_fails;
static uint64_t sim_time();
static void sim_sleep(unsigned) {}
static int sim_clean(qurt_addr_t, qurt_size_t bytes, qurt_mem_cache_op_t,
                     qurt_mem_cache_type_t) {
  ++cleans;
  cleaned += bytes;
  return cache_fails ? QURT_EINVALID : QURT_EOK;
}
#define HAP_perf_get_qtimer_count sim_time
#define qurt_sleep sim_sleep
#define qurt_mem_cache_clean sim_clean
#include <tl_templates/hexagon/pool_scan.h>

static uint8_t buffer[1024];
uint8_t *tl_pool_address(int fd) { return buffer + fd; }
void tl_pool_wrong_control() { ++wrong; }

enum { SLOTS = 4 };
alignas(128) static uint32_t control[32 * TL_POOL_CLEAN + 2 * SLOTS];
static uint32_t generation, asked, hinted, answers = TL_POOL_MAX_IDS;
static bool agent = true, fails;

static uint32_t *at(unsigned line) { return control + 32 * line; }

static void agent_step() {
  using tl_gang::load;
  using tl_gang::publish;
  const uint32_t ticket = load(at(TL_POOL_REQUEST));
  if (ticket != asked) {
    asked = ticket;
    const uint32_t n = load(at(TL_POOL_REQUEST_COUNT));
    for (uint32_t i = 0; i < n && i < answers; ++i) {
      uint32_t *reply = at(TL_POOL_REPLIES) + 4 * i;
      load(at(TL_POOL_REQUEST_IDS) + i);
      reply[1] = at(TL_POOL_REQUEST_IDS)[i] % SLOTS;
      reply[2] = fails ? 0 : generation;
      publish(reply, ticket);
    }
  }
  at(TL_POOL_STATE)[1] = hinted = load(at(TL_POOL_HINT));
  publish(at(TL_POOL_STATE), asked);
}
#ifdef TL_POOL_YIELD
static unsigned peer_after, agent_after;
#endif
static uint64_t sim_time() {
#ifdef TL_POOL_YIELD
  if (peer_after && !--peer_after) {
    auto &s = tl_records::state(control);
    tl_records::set(s.failed, 0);
    tl_records::set(s.call, at(TL_POOL_STATE)[2]);
  }
  if (agent_after && !--agent_after)
    agent = true;
#endif
  if (agent)
    agent_step();
  return ticks += tick_step;
}
static void begin(uint32_t call) {
  at(TL_POOL_STATE)[2] = call;
  tl_gang::publish(at(TL_POOL_STATE), asked);
}

static int bad;
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      printf("line %d: %s\n", __LINE__, #x);                                   \
      bad = 1;                                                                 \
    }                                                                          \
  } while (0)

int main() {
  control[1] = SLOTS;
  control[2] = 100;
  control[3] = 2;
  control[TL_POOL_PIECES_WORD + 1] = 128;
  control[TL_POOL_PIECES_WORD + 3] = 256;
  CHECK(tl_pool_wait(control, 0) == 0 && wrong == 1);
  control[0] = TL_POOL_MAGIC;
  int32_t ids[300];
  for (int i = 0; i < 300; ++i)
    ids[i] = 3 * i + 1;

#ifdef TL_POOL_YIELD
  begin(1);
  generation = 7;
  tl_records::begin_kernel();
  // The agent hasn't seen the list at the barrier. The owner waits for
  // only one window of it, and the workers still do the invalidations.
  answers = SLOTS;
  CHECK(tl_pool_request(control, ids, 8) == 0);
  agent = false;
  CHECK(tl_records::needs_yield());
  agent = true;
  tl_records::wait_unlocked();
  CHECK(!tl_records::needs_yield() && cleans == 0);
  CHECK(tl_pool_wait(control, 0) == ids[0] % SLOTS && cleans == 2);
  tl_pool_release(control, SLOTS - 1);
  CHECK(tl_records::needs_yield());
  // A slow read times out outside the grant.
  uint64_t start = ticks;
  tl_records::wait_unlocked();
  CHECK(ticks - start >= 5000 * 19200ull);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 1);
  begin(2);
  tl_records::begin_kernel();
  answers = 0;
  CHECK(tl_pool_request(control, ids, 1) == 0);
  ticks += 9 * 19200;
  start = ticks;
  CHECK(tl_pool_wait(control, 0) == 0);
  CHECK(ticks - start < 6 * 19200ull);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 2);

  // Arrive after the grant deadline. A peer is entering the call and
  // the agent needs a few us to take a list before it can be reused.
  begin(3);
  tick_step = 96; // 5 us
  tl_records::begin_kernel();
  ticks += tl_records::limit;
  auto &s = tl_records::state(control);
  s.entering = 3;
  peer_after = 3;
  tl_records::enter(control);
  CHECK(s.call == 3 && !s.failed);
  CHECK(tl_pool_request(control, ids, 1) == 0);
  agent = false;
  agent_after = 3;
  CHECK(tl_pool_request(control, ids + 1, 1) == 0 && agent);
  // A missing acknowledgement still times out promptly.
  agent = false;
  start = ticks;
  CHECK(tl_pool_request(control, ids + 2, 1) != 0);
  CHECK(ticks - start >= 1920 && ticks - start < 3840);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 3);

  // The last worker arrives before the agent publishes the hits.
  begin(4);
  agent = true;
  answers = SLOTS;
  tl_records::begin_kernel();
  CHECK(tl_pool_request(control, ids, SLOTS) == 0);
  agent = false;
  agent_after = 3;
  CHECK(!tl_records::needs_yield() && agent);
  CHECK(tl_pool_wait(control, 1) == ids[1] % SLOTS);

  // A missing reply yields without failing the call. Even an all-hit
  // request must give back the grant once its deadline has passed.
  CHECK(tl_pool_request(control, ids, SLOTS) == 0);
  agent = false;
  start = ticks;
  CHECK(tl_records::needs_yield() && !s.failed);
  CHECK(ticks - start < 1920);
  agent = true;
  tl_records::wait_unlocked();
  CHECK(tl_pool_request(control, ids, SLOTS) == 0);
  agent_step();
  ticks += tl_records::limit;
  CHECK(tl_records::needs_yield() && !s.failed);
#else
  begin(1);
  generation = 7;
  CHECK(tl_pool_request(control, ids, 200) == 0);
  for (int i = 0; i < 200; ++i)
    CHECK(tl_pool_wait(control, i) == ids[i] % SLOTS);
  // Once for each slot and piece.
  CHECK(cleans == 2 * SLOTS && cleaned == SLOTS * 384);
  tl_pool_release(control, 9);
  tl_pool_release(control, 4);
  CHECK(tl_gang::load(at(TL_POOL_RELEASE)) == 10);
  tl_pool_release(control, 1000);
  CHECK(tl_gang::load(at(TL_POOL_RELEASE)) == 200);
  CHECK(tl_pool_request(control, ids + 1, 2) == 0);
  CHECK(tl_pool_wait(control, 1) == ids[2] % SLOTS && cleans == 2 * SLOTS);
  ++generation;
  CHECK(tl_pool_request(control, ids + 1, 2) == 0);
  CHECK(tl_pool_wait(control, 1) == ids[2] % SLOTS);
  CHECK(cleans == 2 * SLOTS + 2);
  tl_pool_release(control, 0);
  CHECK(tl_gang::load(at(TL_POOL_RELEASE)) == 203);
  CHECK(tl_pool_prefetch(control, ids, 5) == 0);
  CHECK(tl_pool_prefetch(control, ids, 5) == 1); // not seen yet
  agent_step();
  CHECK(tl_pool_prefetch(control, ids, 5) == 0 && hinted == 1);
  agent_step();

  // A scan leaves its ticket in the word that the last one did not use.
  uint32_t *marks = at(TL_POOL_SCAN), *hints = at(TL_POOL_HINT_SCAN);
  for (int i = 0; i < 2; ++i) {
    CHECK(tl_pool_request_scan(control, ids, 2, i ? 32 : 0) == 0);
    CHECK(tl_gang::load(marks + ((asked + 1) & 1)) == asked + 1);
    CHECK(marks[2 + ((asked + 1) & 1)] == (i ? 32 : 0));
    CHECK(tl_pool_wait(control, 1) == ids[1] % SLOTS);
  }
  CHECK(tl_gang::load(marks + ((asked - 1) & 1)) == asked - 1);
  CHECK(tl_pool_request(control, ids, 2) == 0);
  CHECK(tl_pool_wait(control, 1) == ids[1] % SLOTS);
  CHECK(tl_gang::load(marks + (asked & 1)) == asked - 2);
  CHECK(tl_pool_prefetch_scan(control, ids, 5) == 0);
  CHECK(tl_gang::load(hints + ((hinted + 1) & 1)) == hinted + 1);
  CHECK(tl_pool_prefetch_scan(control, ids, 5) == 1); // not seen yet
  CHECK(tl_gang::load(hints + (hinted & 1)) == 0);
  agent_step();

  // No answer. The wait ends, and so do all others at once.
  answers = 1;
  tl_pool_request(control, ids, 3);
  CHECK(tl_pool_wait(control, 0) == ids[0] % SLOTS);
  uint64_t start = ticks;
  CHECK(tl_pool_wait(control, 1) == 0);
  CHECK(ticks - start < (TL_POOL_LIMIT_MS + 5) * 19200ull);
  start = ticks;
  CHECK(tl_pool_wait(control, 2) == 0 && tl_pool_request(control, ids, 1));
  CHECK(ticks - start <= 19200);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 1 &&
        at(TL_POOL_FAILED)[1] == TL_POOL_EXPIRED);
  CHECK(tl_gang::load(at(TL_POOL_WAITED)) >= TL_POOL_LIMIT_MS * 1200);

  // The next calls start afresh.
  answers = TL_POOL_MAX_IDS;
  begin(2);
  CHECK(tl_pool_request(control, ids, 3) == 0);
  CHECK(tl_pool_wait(control, 2) == ids[2] % SLOTS);
  CHECK(tl_pool_wait(control, 3) == 0);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 2 &&
        at(TL_POOL_FAILED)[1] == TL_POOL_MISUSED);
  begin(3);
  CHECK(tl_pool_wait(control, 0) == 0); // of the last call
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 3);
  begin(4);
  CHECK(tl_pool_request(control, ids, 257) != 0);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 4);
  begin(5);
  cache_fails = true;
  ++generation;
  CHECK(tl_pool_request(control, ids, 1) == 0);
  CHECK(tl_pool_wait(control, 0) == 0);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 5 &&
        at(TL_POOL_FAILED)[1] == TL_POOL_CACHE);
  cache_fails = false;
  begin(6);
  fails = true;
  CHECK(tl_pool_request(control, ids, 1) == 0);
  CHECK(tl_pool_wait(control, 0) == 0);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 6);
  begin(7);
  fails = agent = false; // the agent does not even take the request
  CHECK(tl_pool_request(control, ids, 1) == 0);
  CHECK(tl_pool_request(control, ids, 1) != 0);
  CHECK(tl_gang::load(at(TL_POOL_FAILED)) == 7);
#endif
  puts(bad ? "FAILED" : "passed");
  return bad;
}
