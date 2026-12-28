// Drives the package client (session_client.h) where its command-line tool
// cannot: threads, signals, repeated opens and wrong uses. Linked with the
// generated agent over the fake DSP of session_sequence_host.c.
//
//   client_test CASE PACKAGE
//
// The package is the one test_tilelang_hexagon_client.py exports. Its program
// `hold` emits an event, waits for a cancel and emits another. `dynamic`
// emits `x` events.
#include <assert.h>
#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "session_client.h"

static const char *package;
static char error[1024];

static int entries(const char *path) {
  DIR *d = opendir(path);
  int n = 0;
  assert(d);
  while (readdir(d))
    ++n;
  closedir(d);
  return n;
}

// A joined thread can stay listed for a moment.
static void expect_resources(int fds, int threads) {
  for (int i = 0; i < 1000 && entries("/proc/self/task") != threads; ++i)
    usleep(1000);
  assert(entries("/proc/self/task") == threads);
  assert(entries("/proc/self/fd") == fds);
}

static tl_session *open_package(void) {
  tl_session *s = tl_session_open(package, NULL, error, sizeof(error));
  if (!s) {
    fprintf(stderr, "%s\n", error);
    exit(1);
  }
  return s;
}

static void close_package(tl_session *s) {
  int status = tl_session_close(s, error, sizeof(error));
  if (status) {
    fprintf(stderr, "%s\n", error);
    exit(1);
  }
}

static int run(tl_session *s, const char *program, int64_t x, int64_t steps,
               tl_event_fn on_event, void *user, tl_program_result *result) {
  const tl_param params[] = {tl_param_integer("x", x),
                             tl_param_integer("steps", steps)};
  // Only pipelines have steps.
  int count = strcmp(program, "dynamic") && strcmp(program, "hold") &&
                      strcmp(program, "fatal")
                  ? 1
                  : 2;
  int status =
      tl_program_run(s, program, params, count, on_event, user, result);
  if (status)
    fprintf(stderr, "%s\n", tl_session_error(s));
  return status;
}

static void pause_ns(long ns) {
  const struct timespec delay = {0, ns};
  nanosleep(&delay, NULL);
}

// ---- cancel ----------------------------------------------------------------

struct canceller {
  tl_session *session;
  pthread_t thread;
  int started, stop;
  tl_event last;
  int events;
};

static void *cancel_later(void *arg) {
  pause_ns(20000000); // the call is waiting for its next frame by now
  tl_session_cancel(((struct canceller *)arg)->session);
  return NULL;
}

static tl_session *signalled;
static void on_signal(int number) {
  (void)number;
  tl_session_cancel(signalled);
}

static void *signal_later(void *arg) {
  pause_ns(20000000);
  pthread_kill(*(pthread_t *)arg, SIGUSR1);
  return NULL;
}

static int note(const tl_event *event, void *user) {
  struct canceller *c = (struct canceller *)user;
  c->last = *event;
  return ++c->events == 1 && !c->started;
}

static int start_canceller(const tl_event *event, void *user) {
  struct canceller *c = (struct canceller *)user;
  c->last = *event;
  if (++c->events == 1)
    assert(!pthread_create(&c->thread, NULL, cancel_later, c));
  return 0;
}

static int start_signal(const tl_event *event, void *user) {
  static pthread_t self;
  struct canceller *c = (struct canceller *)user;
  c->last = *event;
  if (++c->events == 1) {
    self = pthread_self();
    assert(!pthread_create(&c->thread, NULL, signal_later, &self));
  }
  return 0;
}

static void *cancel_always(void *arg) {
  struct canceller *c = (struct canceller *)arg;
  for (unsigned i = 0; !__atomic_load_n(&c->stop, __ATOMIC_RELAXED); ++i) {
    tl_session_cancel(c->session);
    if (i % 8 == 0)
      pause_ns(1000 * (i % 100));
  }
  return NULL;
}

static void check_hold(const tl_program_result *result,
                       const struct canceller *c) {
  assert(result->steps == 1 && result->stopped && result->cancelled);
  assert(c->events == 2 && c->last.value == -2 && c->last.step == 0);
}

static void check_whole(tl_session *s) {
  struct canceller c = {.started = 1};
  tl_program_result result;
  assert(!run(s, "dynamic", 5, 3, note, &c, &result));
  assert(result.steps == 3 && !result.stopped && !result.cancelled);
  assert(c.events == 5);
}

static void cancels(void) {
  tl_session *s = open_package();
  tl_program_result result;
  struct canceller c = {.session = s};
  assert(!run(s, "hold", -1, 3, note, &c, &result)); // the callback's request
  check_hold(&result, &c);
  check_whole(s);

  c = (struct canceller){.session = s};
  assert(!run(s, "hold", -1, 3, start_canceller, &c, &result));
  pthread_join(c.thread, NULL);
  check_hold(&result, &c);

  struct sigaction action = {.sa_handler = on_signal};
  sigaction(SIGUSR1, &action, NULL);
  signalled = s;
  c = (struct canceller){.session = s};
  assert(!run(s, "hold", -1, 3, start_signal, &c, &result));
  pthread_join(c.thread, NULL);
  check_hold(&result, &c);

  for (int i = 0; i < 100000; ++i) // more than the wake pipe holds
    tl_session_cancel(s);
  check_whole(s);
  tl_session_cancel(NULL);

  // At every point of a call, also after its last frame. The steps all ran,
  // whether or not the cancel was in time.
  c = (struct canceller){.session = s};
  assert(!pthread_create(&c.thread, NULL, cancel_always, &c));
  int seen = 0;
  for (int i = 0; i < 1000; ++i) {
    assert(!run(s, "dynamic", i % 40, 3, NULL, NULL, &result));
    assert(result.steps == 3 || result.stopped);
    seen += result.cancelled;
    if (i % 4 == 0)
      assert(!run(s, "run", 1, -1, NULL, NULL, NULL));
  }
  __atomic_store_n(&c.stop, 1, __ATOMIC_RELAXED);
  pthread_join(c.thread, NULL);
  printf("cancelled %d of 1000\n", seen);
  check_whole(s);
  close_package(s);
}

// ---- opens and closes ------------------------------------------------------

// A sanitizer may start its own thread on the first pthread_create. Count
// while this probe is still live and exclude exactly the probe itself.
static void *count_threads(void *arg) {
  *(int *)arg = entries("/proc/self/task") - 1;
  return NULL;
}

static void opens(void) {
  pthread_t probe;
  int threads;
  assert(!pthread_create(&probe, NULL, count_threads, &threads));
  assert(!pthread_join(probe, NULL));
  int fds = entries("/proc/self/fd");
  expect_resources(fds, threads);
  sigset_t before, after;
  pthread_sigmask(SIG_SETMASK, NULL, &before);
  for (int i = 0; i < 20; ++i) {
    tl_session *s = open_package();
    assert(entries("/proc/self/task") > threads);
    check_whole(s);
    if (atoi(getenv("TEST_FAIL_AT"))) {
      assert(!tl_program_run(s, "resident", NULL, 0, NULL, NULL, NULL));
      assert(entries("/proc/self/task") >= threads + 3);
    }
    // One at a time.
    assert(!tl_session_open(package, NULL, error, sizeof(error)));
    assert(strstr(error, "another session is open"));
    check_whole(s);
    close_package(s);
    expect_resources(fds, threads);
  }
  assert(!tl_session_open("/nonexistent", NULL, error, sizeof(error)));
  assert(!tl_session_open(NULL, NULL, error, sizeof(error)));
  // The second process of the pair does not open.
  setenv("TL_TEST_FAIL_OPEN", getenv("TEST_FAIL_AT"), 1);
  for (int i = 0; i < 5; ++i) {
    assert(!tl_session_open(package, NULL, error, sizeof(error)));
    assert(strstr(error, "could not open the DSP processes"));
    expect_resources(fds, threads);
  }
  unsetenv("TL_TEST_FAIL_OPEN");
  tl_session *s = open_package(); // a failed open does not prevent another
  close_package(s);
  assert(!tl_session_close(NULL, NULL, 0));

  // DSP memory that was not released stays, and with it the process.
  s = open_package();
  setenv("TL_TEST_CLOSE_ERROR", "1", 1);
  assert(tl_session_close(s, error, sizeof(error)) == TL_SESSION_BROKEN);
  unsetenv("TL_TEST_CLOSE_ERROR");
  assert(strstr(error, "could not release"));
  assert(!tl_session_open(package, NULL, error, sizeof(error)));
  assert(strstr(error, "Start a new process"));
  expect_resources(fds, threads);
  pthread_sigmask(SIG_SETMASK, NULL, &after);
  for (int i = 1; i < 32; ++i)
    assert(sigismember(&before, i) == sigismember(&after, i));
}

// ---- wrong uses and broken sessions ----------------------------------------

static int reenter(const tl_event *event, void *user) {
  tl_session *s = (tl_session *)user;
  int32_t word;
  (void)event;
  assert(tl_program_run(s, "run", NULL, 0, NULL, NULL, NULL) ==
         TL_SESSION_BUSY);
  assert(tl_view_read(s, "a", 0, &word, 4) == TL_SESSION_BUSY);
  assert(tl_session_close(s, NULL, 0) == TL_SESSION_BUSY);
  return 0;
}

static void expect(tl_session *s, int got, int status, const char *text) {
  if (got == status && strstr(tl_session_error(s), text))
    return;
  fprintf(stderr, "status %d, not %d, or not '%s' in: %s\n", got, status, text,
          tl_session_error(s));
  exit(1);
}

static void fill(void *dest, size_t size, void *user) {
  tl_session *s = user;
  assert(size == 256);
  assert(tl_session_close(s, error, sizeof(error)) == TL_SESSION_BUSY);
  memset(dest, 7, size);
}

static void uses(void) {
  tl_session *s = open_package();
  assert(tl_view_fill(s, "a", 256, NULL, s) == TL_SESSION_INVALID);
  assert(tl_view_fill(s, "a", 255, fill, s) == TL_SESSION_INVALID);
  assert(tl_view_fill(s, "c", 256, fill, s) == TL_SESSION_INVALID);
  assert(tl_view_fill(s, "unknown", 256, fill, s) == TL_SESSION_INVALID);
  uint8_t saved[256], observed[256];
  assert(!tl_view_read(s, "a", 0, saved, sizeof(saved)));
  assert(!tl_view_fill(s, "a", sizeof(observed), fill, s));
  assert(!tl_view_read(s, "a", 0, observed, sizeof(observed)));
  for (size_t i = 0; i < sizeof(observed); ++i)
    assert(observed[i] == 7);
  // Copy unaligned slices in both directions. The streamed path must still
  // go through the agent, even in a package that also has resident views.
  for (const char *names[] = {"a", "c", NULL}, **v = names; *v; ++v) {
    assert(!tl_view_write(s, *v, 9, saved, 57));
    memset(observed, 0xff, sizeof(observed));
    assert(!tl_view_read(s, *v, 9, observed + 3, 57));
    assert(!memcmp(observed + 3, saved, 57));
    assert(observed[2] == 0xff && observed[60] == 0xff);
  }
  assert(!tl_view_write(s, "a", 0, saved, sizeof(saved)));

  tl_param x = tl_param_integer("x", 5), steps = tl_param_integer("steps", 3);
  int32_t word = 0;
  int64_t ns;
#define RUN(name, ...)                                                         \
  tl_program_run(s, name, (const tl_param[]){__VA_ARGS__},                     \
                 sizeof((const tl_param[]){__VA_ARGS__}) / sizeof(tl_param),   \
                 NULL, NULL, NULL)
  const int invalid = TL_SESSION_INVALID;
  expect(s, RUN("none", x), invalid, "no program 'none'");
  expect(s, RUN("dynamic", x, steps, tl_param_integer("y", 1)), invalid,
         "no parameter 'y'");
  expect(s, RUN("dynamic", x), invalid, "needs parameter 'steps'");
  expect(s, RUN("dynamic", x, x, steps), invalid, "'x' twice");
  expect(s, RUN("dynamic", tl_param_float("x", 1), steps), invalid,
         "must be an integer");
  expect(s, RUN("dynamic", tl_param_integer("x", 1LL << 31), steps), invalid,
         "from -2147483648 to 2147483647");
  expect(s, RUN("dynamic", x, tl_param_integer("steps", -1)), invalid,
         "from 0 to");
  expect(s, RUN("dynamic", x, tl_param_integer("steps", 9)), invalid,
         "to 8, not 9");
  expect(s, tl_view_read(s, "none", 0, &word, 4), invalid, "no view 'none'");
  expect(s, tl_view_read(s, "a", 253, &word, 4), invalid, "4 bytes at 253");
  expect(s, tl_view_write(s, "a", SIZE_MAX, &word, 4), invalid, "4 bytes at");
  assert(!tl_view_read(s, "a", 256, NULL, 0));
  assert(tl_view_size(s, "a") == 256 && tl_view_size(s, "none") == -1);
  assert(!run(s, "dynamic", 5, 3, reenter, s, NULL));
  assert(!tl_session_last_run_ns(s, &ns) && ns >= 0);
  assert(tl_session_file(s, "weights") && !tl_session_file(s, "setup.bin"));
  assert(!strcmp(tl_json_string(tl_json_get(tl_session_user(s), "model"), ""),
                 "test"));

  // A kernel's status leaves the session usable, a failed pipeline does not.
  expect(s, run(s, "fail", 0x1004, 0, NULL, NULL, NULL), TL_SESSION_FAILED,
         "program fail failed");
  assert(!run(s, "run", 5, -1, NULL, NULL, NULL));
  tl_program_result result;
  assert(run(s, "sequence_fail", 0x1004, 0, NULL, NULL, &result) ==
         TL_SESSION_FAILED);
  assert(result.operations == 1);
  check_whole(s);
  expect(s, run(s, "fatal", 0, 3, NULL, NULL, NULL), TL_SESSION_BROKEN,
         "a pipeline mapping or RPC failed");
  expect(s, run(s, "run", 5, -1, NULL, NULL, NULL), TL_SESSION_BROKEN,
         "program fatal failed");
  expect(s, tl_view_read(s, "a", 0, &word, 4), TL_SESSION_BROKEN,
         "program fatal failed");
  tl_session_cancel(s);
  close_package(s);
  s = open_package(); // the DSP side was released
  check_whole(s);
  close_package(s);
}

int main(int argc, char **argv) {
  assert(argc == 3);
  package = argv[2];
  if (!strcmp(argv[1], "cancels"))
    cancels();
  else if (!strcmp(argv[1], "opens"))
    opens();
  else if (!strcmp(argv[1], "failed_join")) {
    tl_session *s = open_package();
    assert(!tl_program_run(s, "resident", NULL, 0, NULL, NULL, NULL));
    assert(tl_session_close(s, error, sizeof(error)) == TL_SESSION_BROKEN);
    assert(strstr(error, "did not finish"));
    assert(!tl_session_open(package, NULL, error, sizeof(error)));
    assert(strstr(error, "another session is open"));
  } else if (!strcmp(argv[1], "uses"))
    uses();
  else
    return 2;
  puts("ok");
  return 0;
}
