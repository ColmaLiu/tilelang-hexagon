// A fake DSP for the generated agent, to test pools without a device. Its
// kernels run the real pool.h on several threads. Each process has its own copy
// of a buffer, as the DSP has its caches, and only invalidating a range fetches
// it from the memory that the agent writes: a slot that is read too early, too
// late or without cache maintenance shows other bytes than its record has.
// The control buffer has one copy, its accesses are atomic.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <random>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>

using qurt_addr_t = uintptr_t;
enum { QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE, QURT_EOK = 0 };
#define QURT_TIMER_MIN_DURATION 100
static uint64_t HAP_perf_get_qtimer_count() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 19200000 + uint64_t(t.tv_nsec) * 12 / 625;
}
static void qurt_sleep(int us) { usleep((useconds_t)us); }
static int qurt_mem_cache_clean(qurt_addr_t, uint32_t, int, int);
#include <tl_templates/hexagon/pool_scan.h>

#include "pool_test.h" // the interface and constants of the generated agent

enum { PROCESSES = 4 };
struct allocation {
  uint8_t *host = nullptr, *dsp[PROCESSES] = {};
  size_t size = 0;
  int fd = -1;
  unsigned mapped = 0;
};
static allocation memory[600];
static std::mutex memory_mutex;
static int next_fd = 100;
static std::atomic<int> cache_faults{0};
static std::atomic<int> wrong_controls{0};
static thread_local int process;

static allocation *by_fd(int fd) {
  std::lock_guard<std::mutex> lock(memory_mutex);
  for (auto &m : memory)
    if (m.host && m.fd == fd)
      return &m;
  return nullptr;
}

uint8_t *tl_pool_address(int fd) {
  allocation *m = by_fd(fd);
  return m ? m->dsp[process] : nullptr;
}
void tl_pool_wrong_control() { ++wrong_controls; }
static int qurt_mem_cache_clean(qurt_addr_t at, uint32_t bytes, int how,
                                int what) {
  assert(how == QURT_MEM_CACHE_INVALIDATE && what == QURT_MEM_DCACHE);
  assert(at % 128 == 0 && bytes % 128 == 0);
  if (cache_faults.load() > 0 && --cache_faults == 0)
    return 1;
  std::unique_lock<std::mutex> lock(memory_mutex);
  for (auto &m : memory)
    if (m.host && m.dsp[process] && at >= (uintptr_t)m.dsp[process] &&
        at + bytes <= (uintptr_t)m.dsp[process] + m.size) {
      lock.unlock();
      const size_t offset = at - (uintptr_t)m.dsp[process];
      memcpy(m.dsp[process] + offset, m.host + offset, bytes);
      return QURT_EOK;
    }
  abort();
}

// ---- files
// ------------------------------------------------------------------- Set by a
// kernel: from read `after` on, `count` reads fail in this way.
enum fault { NONE, EIO_READ, SHORT_READ, INTERRUPTED, SLOW, END };
static std::atomic<int> fault_kind{0}, fault_after{0}, fault_count{0},
    fault_us{0};
static std::atomic<int> reads{0}, reading{0}, most_reading{0};

extern "C" int test_open(const char *path, int flags, ...) {
#ifndef O_DIRECT
#define O_DIRECT __O_DIRECT
#endif
  if ((flags & O_DIRECT) && getenv("TL_TEST_NO_DIRECT")) {
    errno = EINVAL;
    return -1;
  }
  return open(path, flags);
}
extern "C" ssize_t test_pread(int fd, void *data, size_t n, off_t at) {
  ++reads;
  int now = ++reading, most = most_reading.load();
  while (now > most && !most_reading.compare_exchange_weak(most, now))
    ;
  int kind = NONE;
  if (fault_kind.load() && --fault_after < 0 && --fault_count >= 0)
    kind = fault_kind.load();
  ssize_t got = -1;
  if (kind == EIO_READ) {
    errno = EIO;
  } else if (kind == INTERRUPTED) {
    errno = EINTR;
  } else if (kind == END) {
    got = 0;
  } else {
    if (kind == SLOW)
      usleep((useconds_t)fault_us.load());
    if (kind == SHORT_READ && n > 4096)
      n = 4096;
    got = pread(fd, data, n, at);
  }
  --reading;
  return got;
}

// ---- memory and processes
// ----------------------------------------------------
extern "C" {
void *rpcmem_alloc(int, int, int size) {
  std::lock_guard<std::mutex> lock(memory_mutex);
  for (auto &m : memory)
    if (!m.host) {
      m.size = (size_t)size;
      m.host = (uint8_t *)aligned_alloc(4096, (m.size + 4095) / 4096 * 4096);
      memset(m.host, 0x5a, m.size);
      m.fd = next_fd++;
      m.mapped = 0;
      return m.host;
    }
  return nullptr;
}
int rpcmem_to_fd(void *p) {
  std::lock_guard<std::mutex> lock(memory_mutex);
  for (auto &m : memory)
    if (m.host == p)
      return m.fd;
  return -1;
}
void rpcmem_free(void *p) {
  std::lock_guard<std::mutex> lock(memory_mutex);
  for (auto &m : memory)
    if (p && m.host == p) {
      assert(!m.mapped);
      free(m.host);
      for (auto &copy : m.dsp)
        free(copy);
      m = allocation();
    }
}
static int g_domain[PROCESSES] = {3, 11, 12, 13};
static int rank(int domain) {
  for (int p = 0; p < PROCESSES; ++p)
    if (g_domain[p] == domain)
      return p;
  abort();
}
int fastrpc_mmap(int domain, int fd, void *p, int, uint64_t n, int) {
  allocation *m = by_fd(fd);
  int r = rank(domain);
  assert(m && m->host == p && m->size == n && !m->dsp[r]);
  m->dsp[r] = (uint8_t *)aligned_alloc(4096, (n + 4095) / 4096 * 4096);
  memset(m->dsp[r], 0xa5, n); // stale
  m->mapped |= 1u << r;
  return 0;
}
int fastrpc_munmap(int domain, int fd, void *, uint64_t) {
  by_fd(fd)->mapped &= ~(1u << rank(domain));
  return 0;
}
int remote_session_control(int op, void *arg, unsigned) {
  static int next;
  if (op == FASTRPC_RESERVE_NEW_SESSION) {
    auto *r = (remote_rpc_reserve_new_session_t *)arg;
    r->session_id = 1 + next % (PROCESSES - 1);
    r->effective_domain_id = g_domain[r->session_id];
    ++next;
  } else if (op == FASTRPC_GET_URI) {
    ((remote_rpc_get_uri_t *)arg)->uri[0] = 0;
  }
  return 0;
}
static int opened;
static bool voted[PROCESSES];
int remote_handle64_control(remote_handle64 h, uint32_t what, void *arg,
                            uint32_t size) {
  const auto *vote = static_cast<remote_rpc_control_latency *>(arg);
  assert(what == DSPRPC_CONTROL_LATENCY && size == sizeof(*vote));
  assert(h < (unsigned)opened);
  assert(vote->enable == (voted[h] ? RPC_DISABLE_QOS : RPC_PM_QOS));
  assert(vote->latency == (voted[h] ? 0 : 100));
  voted[h] = !voted[h];
  return 0;
}
int pool_test_open(const char *, remote_handle64 *h) {
  *h = (remote_handle64)opened++;
  return 0;
}
int pool_test_close(remote_handle64 h) {
  assert(!voted[h]);
  --opened;
  return 0;
}
int pool_test_release(remote_handle64, int32_t) { return 0; }
int pool_test_stream(remote_handle64, int32_t, uint32_t, int32_t) { return 0; }
int pool_test_worker_capacity(remote_handle64, int32_t *workers) {
  *workers = 4;
  return 0;
}
int pool_test_sync(remote_handle64 h, int32_t fd, uint32_t offset,
                   uint32_t size, int32_t writeback) {
  allocation *m = by_fd(fd);
  assert(m && m->dsp[h] && offset + (uint64_t)size <= m->size);
  // Only the control buffer is ever written, in its one copy.
  if (!writeback)
    memcpy(m->dsp[h] + offset, m->host + offset, size);
  return 0;
}
}

// ---- kernels
// ----------------------------------------------------------------- As the
// tests fill the file: a word follows from its place in the file.
static uint64_t content(uint64_t offset) {
  uint64_t x = offset / 8 * 0x9e3779b97f4a7c15ull;
  return x ^ x >> 29;
}

struct view {
  allocation *m;
  size_t offset;
};
struct arguments {
  void *control;
  std::vector<view> pieces;
  int32_t *out;
  int32_t mode, n, workers, seed;
};
enum mode {
  RANDOM,
  RELEASE_IN_ORDER,
  RELEASE_BY_WORKER,
  PREFETCH,
  NO_WAIT,
  TOO_MANY_IDS,
  WRONG_INDEX,
  NO_REQUEST,
  WRONG_RECORD,
  HINTS_ONLY,
  SAME_ID,
  SCAN,
  SCAN_AND_HINT,
  SCAN_WITHOUT_RELEASES,
};

static int pieces_of(const arguments &a) {
  return (int)((uint32_t *)a.control)[3];
}

// The record in `slot` against the file: how many words differ.
static int wrong_words(const arguments &a, int32_t record, int32_t slot) {
  const uint32_t *header = (const uint32_t *)a.control;
  int wrong = 0;
  assert(slot >= 0 && (uint32_t)slot < header[1]);
  for (int k = 0; k < pieces_of(a); ++k) {
    const size_t bytes = header[8 + 2 * k + 1];
    const uint64_t *data =
        (const uint64_t *)(a.pieces[k].m->dsp[process] + slot * bytes);
    // The test keeps the layout of the file in the output buffer.
    const uint64_t at = (uint64_t)a.out[8] * 4096 +
                        (uint64_t)record * a.out[9] * 4096 +
                        (uint64_t)a.out[10 + k];
    for (size_t i = 0; i < bytes / 8; ++i)
      wrong += data[i] != content(at + 8 * i);
  }
  return wrong;
}

static void kernel_pool(const arguments &a, int p, int step) {
  const uint32_t records = ((uint32_t *)a.control)[2];
  const uint32_t slots = ((uint32_t *)a.control)[1];
  std::mt19937 random((unsigned)(a.seed * 1000 + step));
  std::vector<int32_t> ids((size_t)std::max(a.n, 1));
  for (auto &id : ids)
    id = (int32_t)(random() % records);
  if (a.mode == SAME_ID)
    std::fill(ids.begin(), ids.end(), ids[0]);
  const bool walk = a.mode == SCAN || a.mode == SCAN_AND_HINT;
  std::vector<int32_t> next = ids;
  for (int i = 0; walk && i < a.n; ++i) {
    ids[(size_t)i] = (int32_t)((uint32_t)(a.n * step + i) % records);
    next[(size_t)i] = (int32_t)((uint32_t)(a.n * (step + 1) + i) % records);
  }
  if (a.mode == WRONG_RECORD)
    ids[ids.size() / 2] = (int32_t)records;
  std::atomic<int> wrong{0}, checked{0};
  pthread_barrier_t barrier;
  pthread_barrier_init(&barrier, nullptr, (unsigned)a.workers);
  auto work = [&](int w) {
    process = p;
    std::mt19937 mine((unsigned)(a.seed * 77 + step * 13 + w));
    auto check = [&](int i) {
      const int32_t slot = tl_pool_wait(a.control, i);
      // After a failure all get a slot that others may still prepare.
      if (__atomic_load_n(&tl_records::state((uint32_t *)a.control).failed,
                          __ATOMIC_ACQUIRE))
        return;
      wrong += wrong_words(a, ids[(size_t)i], slot) != 0;
      ++checked;
    };
    // Also by another worker than the one that makes the request.
    if (w == step % 2 % a.workers &&
        (a.mode == PREFETCH || a.mode == HINTS_ONLY))
      tl_pool_prefetch(a.control, ids.data(), a.n);
    if (a.mode == HINTS_ONLY)
      return;
    if (w == 0 && a.mode == PREFETCH && step % 2)
      usleep(2000);
    if (w == 0 && (walk || a.mode == SCAN_WITHOUT_RELEASES))
      tl_pool_request_scan(a.control, ids.data(), a.n);
    else if (w == 0 && a.mode != NO_REQUEST)
      tl_pool_request(a.control, ids.data(), a.n);
    if (w == 0 && a.mode == SCAN_AND_HINT)
      tl_pool_prefetch_scan(a.control, next.data(), a.n);
    pthread_barrier_wait(&barrier);
    switch (a.mode) {
    case RELEASE_IN_ORDER:
      if (w == 0)
        for (int i = 0; i < a.n; ++i) {
          check(i);
          tl_pool_release(a.control, i);
        }
      break;
    case RELEASE_BY_WORKER: {
      // Rounds of as many ids as slots at most, each checked by all.
      const int round = (int)std::min<uint32_t>(slots, 5);
      for (int from = 0; from < a.n; from += round) {
        for (int i = from; i < std::min(a.n, from + round); ++i)
          check(i);
        pthread_barrier_wait(&barrier);
        tl_pool_release(a.control, from + round - 1 - w % 2);
        pthread_barrier_wait(&barrier);
        tl_pool_release(a.control, from + round - 1);
      }
      break;
    }
    case SCAN:
    case SCAN_AND_HINT:
      // As a prefill's kernel: all use a record, meet, and one releases it.
      for (int i = 0; i < a.n; ++i) {
        check(i);
        pthread_barrier_wait(&barrier);
        if (w == 0)
          tl_pool_release(a.control, i);
      }
      break;
    case NO_WAIT:
      break;
    case WRONG_INDEX:
      if (w == 0)
        tl_pool_wait(a.control, a.n);
      break;
    case NO_REQUEST:
      if (w == 0)
        tl_pool_wait(a.control, 0);
      break;
    default: {
      std::vector<int> order;
      for (int i = 0; i < std::min(a.n, 256); ++i)
        if (mine() % 2 || i % a.workers == w || a.mode == SAME_ID)
          order.push_back(i);
      std::shuffle(order.begin(), order.end(), mine);
      for (int i : order)
        check(i);
    }
    }
  };
  std::vector<std::thread> workers;
  for (int w = 0; w < a.workers; ++w)
    workers.emplace_back([&, w] { work(w); });
  for (auto &t : workers)
    t.join();
  pthread_barrier_destroy(&barrier);
  a.out[0] += wrong;
  a.out[1] += checked;
}

static int run_kernel(int p, int kernel, const int32_t *args, int n, int step) {
  process = p;
  std::vector<view> arrays;
  std::vector<int32_t> scalars;
  for (int i = 0; i < n; i += 3) {
    if (args[i] == TEST_RESIDENT)
      arrays.push_back({by_fd(args[i + 1]), (size_t)(uint32_t)args[i + 2]});
    else
      scalars.push_back(args[i + 1]);
  }
  if (kernel == 1) { // faults
    fault_kind = 0;
    fault_after = scalars[1];
    fault_count = scalars[2];
    fault_us = scalars[3];
    if (scalars[0] == 100)
      cache_faults = scalars[1];
    else
      fault_kind = scalars[0];
    int32_t *out = (int32_t *)arrays[0].m->host;
    out[2] = reads;
    out[3] = most_reading;
    most_reading = 0;
    return 0;
  }
  arguments a;
  a.control = arrays[0].m->host + arrays[0].offset;
  a.pieces = {arrays[1], arrays[2]};
  a.out = (int32_t *)(arrays[3].m->host + arrays[3].offset);
  a.mode = scalars[0];
  a.n = scalars[1];
  a.workers = scalars[2];
  a.seed = scalars[3];
  if (*(uint32_t *)a.control != TL_POOL_MAGIC) {
    tl_pool_request(a.control, nullptr, 0);
    const int slot = tl_pool_wait(a.control, 0);
    assert(slot == 0);
  } else {
    kernel_pool(a, p, step);
  }
  return wrong_controls.exchange(0) ? TEST_POOL_FAILED : 0;
}

extern "C" {
int pool_test_run(remote_handle64 h, int32_t kernel, const int32_t *args, int n,
                  const uint8_t *, int, uint8_t *, int) {
  return run_kernel((int)h, kernel, args, n, 0);
}
int pool_test_pipeline(remote_handle64 h, int32_t kernel, const int32_t *args,
                       int n, int32_t steps, int32_t stage, int32_t stages,
                       int32_t) {
  int status = 0;
  for (int k = 0; k < steps && !status; ++k)
    status = run_kernel((int)h, kernel, args, n, k * stages + stage);
  return status;
}
int pool_test_stages(remote_handle64 h, const int32_t *schedule, int words,
                     int32_t steps, int32_t, int32_t, uint32_t, int32_t flags) {
  if (getenv("TL_TEST_POOL_PM_QOS"))
    assert(voted[h]);
  uint32_t *events = nullptr;
  if (flags & TEST_DYNAMIC) {
    events = (uint32_t *)by_fd(schedule[0])->host;
    schedule += 3;
    words -= 3;
  }
  int done = 0;
  for (int k = 0; k < steps; ++k, ++done) {
    if (events && __atomic_load_n(events + TEST_CANCEL, __ATOMIC_ACQUIRE))
      break;
    for (int i = 0; i < words; i += 3 + 3 * schedule[i + 2]) {
      const int32_t *s = schedule + i;
      const int status =
          run_kernel((int)h, s[1], s + 3, 3 * s[2], k * 16 + s[0]);
      if (status)
        return status;
      if (!events)
        continue;
      uint32_t *write = events + 32 * (16 + h);
      const uint32_t at = *write;
      uint32_t *record = events + 32 * 32 + h * 1024 + at % 256 * 4;
      record[0] = (uint32_t)k;
      record[1] = (uint32_t)s[0];
      record[2] = record[3] = 0;
      __atomic_store_n(write, at + 1, __ATOMIC_RELEASE);
    }
  }
  if (events)
    __atomic_store_n(events + 32 * (1 + h), (uint32_t)(done < steps ? done : 0),
                     __ATOMIC_RELEASE);
  return 0;
}
}

#ifdef TL_AGENT_EMBEDDED
// Serves sessions one after another in this process, over TCP as the agent's
// own main does.
extern "C" int tl_agent_serve(int fd, int processes, const char *domains,
                              int pm_qos);
int main(int argc, char **argv) {
  int server = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t size = sizeof(address);
  if (bind(server, (sockaddr *)&address, size) || listen(server, 4))
    return 2;
  getsockname(server, (sockaddr *)&address, &size);
  printf("AGENT_READY port=%d\n", ntohs(address.sin_port));
  fflush(stdout);
  int result = 0;
  for (int i = 0; i < 2 && !result; ++i)
    result = tl_agent_serve(accept(server, nullptr, nullptr),
                            argc > 2 ? atoi(argv[2]) : 1, nullptr, 0);
  return result;
}
#endif
