// tl_package: runs a package from the command line. See usage().
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "session_client.h"

enum { MAX_PARAMS = 64 };

static void usage(void) {
  fputs(
      "usage: tl_package DIR [--file NAME=PATH]... OPERATION...\n"
      "\n"
      "Opens the package in DIR and does the operations in order:\n"
      "  --write VIEW=FILE[@OFFSET]     write a file's bytes to a view\n"
      "  --run PROGRAM [NAME=VALUE]...  run a program with its parameters\n"
      "  --read VIEW=FILE               write a view's bytes to a file\n"
      "  --ping N                       time N requests that do no DSP work\n"
      "  --reopen                       close the session and open it again\n"
      "These change the --run operations after them:\n"
      "  --events     print every event\n"
      "  --cancel S   cancel a dynamic pipeline at its first event of step S\n"
      "  --repeat N   run N times\n"
      "  --time       print each run's time, or a summary of repeated runs\n"
      "--file replaces the path of a file that the package loads.\n"
      "Ctrl-C cancels a dynamic pipeline and closes the session, a second one\n"
      "exits at once.\n",
      stderr);
}

// Only the main thread handles signals: the agent's threads block them.
static tl_session *volatile current;
static volatile sig_atomic_t interrupted;

static void on_interrupt(int number) {
  (void)number;
  if (interrupted)
    _exit(130);
  interrupted = 1;
  tl_session_cancel(current);
}

static int64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

// ---- timing ----------------------------------------------------------------

struct samples {
  int64_t *ns;
  size_t count, room;
};

static void add_sample(struct samples *samples, int64_t ns) {
  if (samples->count == samples->room) {
    size_t room = samples->room ? 2 * samples->room : 1024;
    int64_t *grown = (int64_t *)realloc(samples->ns, room * sizeof(*grown));
    if (!grown)
      return;
    samples->ns = grown;
    samples->room = room;
  }
  samples->ns[samples->count++] = ns;
}

static int by_value(const void *a, const void *b) {
  int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
  return (x > y) - (x < y);
}

static void print_samples(const char *what, struct samples *samples) {
  size_t n = samples->count;
  if (n) {
    qsort(samples->ns, n, sizeof(*samples->ns), by_value);
    printf("%s us: n=%zu median=%.1f p99=%.1f max=%.1f\n", what, n,
           samples->ns[n / 2] / 1e3, samples->ns[n * 99 / 100] / 1e3,
           samples->ns[n - 1] / 1e3);
  }
  free(samples->ns);
  *samples = (struct samples){0};
}

// ---- operations ------------------------------------------------------------

struct settings {
  int events, time;
  long repeat, cancel;
};

struct run {
  const struct settings *settings;
  int64_t last, cancelled;
  struct samples intervals;
};

static int on_event(const tl_event *event, void *user) {
  struct run *run = (struct run *)user;
  int64_t now = now_ns();
  if (run->last && run->settings->time)
    add_sample(&run->intervals, now - run->last);
  run->last = now;
  if (run->settings->events)
    printf("event process=%u step=%u stage=%u tag=%d value=%d\n",
           event->process, event->step, event->stage, event->tag, event->value);
  if (run->cancelled || run->settings->cancel < 0 ||
      event->step < (unsigned long)run->settings->cancel)
    return 0;
  run->cancelled = now_ns();
  return 1;
}

static int fail(const char *what) {
  fprintf(stderr, "tl_package: %s: %s\n", what, tl_session_error(current));
  return 1;
}

static int bad_argument(const char *what, const char *argument) {
  fprintf(stderr, "tl_package: %s: %s\n", what,
          argument ? argument : "nothing");
  return 2;
}

// NAME=VALUE: an integer in any C base, or a float.
static int parse_param(const char *text, char **name, tl_param *param) {
  const char *equals = strchr(text, '=');
  if (!equals || equals == text || !equals[1])
    return -1;
  *name = strdup(text);
  if (!*name)
    return -1;
  (*name)[equals - text] = 0;
  char *rest;
  errno = 0;
  long long integer = strtoll(equals + 1, &rest, 0);
  if (!*rest && !errno) {
    *param = tl_param_integer(*name, integer);
    return 0;
  }
  double real = strtod(equals + 1, &rest);
  *param = tl_param_float(*name, real);
  return *rest ? -1 : 0;
}

static int run(const char *program, char **arguments, int count,
               const struct settings *settings) {
  tl_param params[MAX_PARAMS];
  char *names[MAX_PARAMS] = {0};
  int status = 0, parsed = 0;
  struct samples calls = {0}, cancels = {0};
  struct run state = {settings, 0, 0, {0}};
  if (count > MAX_PARAMS)
    status = bad_argument("too many parameters for", program);
  for (; !status && parsed < count; ++parsed)
    if (parse_param(arguments[parsed], &names[parsed], &params[parsed]))
      status = bad_argument("expected NAME=VALUE, got", arguments[parsed]);
  for (long i = 0; !status && i < settings->repeat && !interrupted; ++i) {
    tl_program_result result;
    state.last = state.cancelled = 0;
    int64_t start = now_ns();
    status = tl_program_run(current, program, params, count, on_event, &state,
                            &result);
    int64_t end = now_ns();
    if (status) {
      status = fail("--run");
      break;
    }
    if (settings->time && settings->repeat > 1)
      add_sample(&calls, end - start);
    if (state.cancelled)
      add_sample(&cancels, end - state.cancelled);
    if (i && settings->repeat > 1)
      continue; // one line for all
    printf("run %s: steps=%u stopped=%d cancelled=%d operations=%u", program,
           result.steps, result.stopped, result.cancelled, result.operations);
    if (result.items)
      printf(" items=%u batch_ns=%lld", result.items,
             (long long)result.batch_ns);
    if (settings->time)
      printf(" us=%.1f", (end - start) / 1e3);
    putchar('\n');
  }
  if (settings->time) {
    print_samples("calls", &calls);
    print_samples("event intervals", &state.intervals);
    print_samples("cancel to reply", &cancels);
  }
  free(calls.ns);
  free(cancels.ns);
  free(state.intervals.ns);
  for (int i = 0; i < count && i < MAX_PARAMS; ++i)
    free(names[i]);
  return status;
}

static int ping(long count) {
  struct samples samples = {0};
  for (long i = 0; i < count && !interrupted; ++i) {
    int64_t ns, start = now_ns();
    if (tl_session_last_run_ns(current, &ns)) {
      free(samples.ns);
      return fail("--ping");
    }
    add_sample(&samples, now_ns() - start);
  }
  print_samples("empty requests", &samples);
  return 0;
}

static int file_error(const char *path) {
  fprintf(stderr, "tl_package: %s: %s\n", path, strerror(errno));
  return 1;
}

static int write_view(const char *view, char *path) {
  size_t offset = 0;
  char *at = strrchr(path, '@'), *rest;
  if (at && at[1] >= '0' && at[1] <= '9') {
    unsigned long long value = strtoull(at + 1, &rest, 0);
    if (!*rest) {
      offset = (size_t)value;
      *at = 0;
    }
  }
  FILE *f = fopen(path, "rb");
  if (!f)
    return file_error(path);
  static char chunk[1 << 20];
  int status = 0;
  size_t n;
  while (!status && (n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
    status = tl_view_write(current, view, offset, chunk, n);
    offset += n;
  }
  if (status)
    status = fail("--write");
  else if (ferror(f))
    status = file_error(path);
  fclose(f);
  return status;
}

static int read_view(const char *view, const char *path) {
  static char chunk[1 << 20];
  int64_t size = tl_view_size(current, view);
  if (size < 0)
    return bad_argument("the package has no view", view);
  FILE *f = fopen(path, "wb");
  if (!f)
    return file_error(path);
  int status = 0;
  for (int64_t at = 0; !status && at < size;) {
    size_t n = size - at < (int64_t)sizeof(chunk) ? (size_t)(size - at)
                                                  : sizeof(chunk);
    if (tl_view_read(current, view, (size_t)at, chunk, n))
      status = fail("--read");
    else if (fwrite(chunk, 1, n, f) != n)
      status = file_error(path);
    at += (int64_t)n;
  }
  if (fclose(f) && !status)
    status = file_error(path);
  return status;
}

static int open_package(const char *dir, const tl_open_options *options) {
  char error[1200];
  current = tl_session_open(dir, options, error, sizeof(error));
  if (!current)
    fprintf(stderr, "tl_package: %s\n", error);
  return !current;
}

static int close_package(void) {
  char error[1200];
  tl_session *session = current;
  current = NULL; // no cancel from here on
  if (!tl_session_close(session, error, sizeof(error)))
    return 0;
  fprintf(stderr, "tl_package: close: %s\n", error);
  return 1;
}

// Split NAME=REST in place.
static char *split(char *text) {
  char *equals = text ? strchr(text, '=') : NULL;
  if (!equals || equals == text || !equals[1])
    return NULL;
  *equals = 0;
  return equals + 1;
}

static int parse_count(const char *text, long minimum, long *value) {
  char *rest;
  if (!text || !*text)
    return -1;
  errno = 0;
  *value = strtol(text, &rest, 10);
  return *rest || errno || *value < minimum ? -1 : 0;
}

static int run_operations(int argc, char **argv,
                          const tl_open_options *options) {
  struct settings settings = {0, 0, 1, -1};
  int status = 0;
  for (int i = 2; !status && !interrupted && i < argc; ++i) {
    const char *op = argv[i];
    if (!strcmp(op, "--events")) {
      settings.events = 1;
    } else if (!strcmp(op, "--time")) {
      settings.time = 1;
    } else if (!strcmp(op, "--reopen")) {
      status = close_package() || open_package(argv[1], options);
    } else if (!strcmp(op, "--run") && i + 1 < argc) {
      const char *program = argv[++i];
      int count = 0;
      while (i + 1 + count < argc && strncmp(argv[i + 1 + count], "--", 2))
        ++count;
      status = run(program, argv + i + 1, count, &settings);
      i += count;
    } else if (!strcmp(op, "--repeat") || !strcmp(op, "--cancel") ||
               !strcmp(op, "--ping")) {
      const char *text = ++i < argc ? argv[i] : NULL;
      int cancel = op[2] == 'c';
      long value;
      if (parse_count(text, !cancel, &value))
        status = bad_argument("expected a count, got", text);
      else if (cancel)
        settings.cancel = value;
      else if (op[2] == 'r')
        settings.repeat = value;
      else
        status = ping(value);
    } else if (!strcmp(op, "--file")) {
      ++i; // taken before the open
    } else if (!strcmp(op, "--write") || !strcmp(op, "--read")) {
      char *view = ++i < argc ? argv[i] : NULL, *path = split(view);
      status = !path          ? bad_argument("expected VIEW=FILE, got", view)
               : op[2] == 'w' ? write_view(view, path)
                              : read_view(view, path);
    } else {
      status = bad_argument("unknown operation", op);
    }
    fflush(stdout);
  }
  return status;
}

int main(int argc, char **argv) {
  if (argc < 2 || argv[1][0] == '-') {
    usage();
    return 2;
  }
  tl_file *files = (tl_file *)calloc((size_t)argc, sizeof(*files));
  tl_open_options options = {files, 0, 0};
  if (!files)
    return bad_argument("out of memory", argv[1]);
  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--file"))
      continue;
    char *name = ++i < argc ? argv[i] : NULL, *path = split(name);
    if (!path) {
      free(files);
      return bad_argument("expected NAME=PATH, got", name);
    }
    files[options.file_count++] = (tl_file){name, path};
  }
  struct sigaction action = {0};
  action.sa_handler = on_interrupt;
  sigaction(SIGINT, &action, NULL);
  sigaction(SIGTERM, &action, NULL);
  int status = open_package(argv[1], &options);
  if (!status)
    status = run_operations(argc, argv, &options);
  // --reopen may have failed.
  if (current && close_package() && !status)
    status = 1;
  free(files);
  return interrupted && !status ? 130 : status;
}
