// Runs a package (tilelang.hexagon.runtime.package) on the device it was
// exported for, in the caller's process and without Python. The package's
// agent serves the DSP on a thread of its own.
//
// Calls on a session must not overlap, from other threads or from an event
// callback: a call that does returns TL_SESSION_BUSY. tl_session_cancel is the
// exception.
//
// One session is open per process at a time, and another can follow after a
// clean close. The library neither exits nor changes signal dispositions. It
// does set the variables that name the DSP library path (ADSP_LIBRARY_PATH,
// and on Linux CDSP_LIBRARY_PATH and CDSP1_LIBRARY_PATH) with setenv, so open
// a session before other threads read the environment.
#ifndef TL_HEXAGON_HOST_SESSION_CLIENT_H_
#define TL_HEXAGON_HOST_SESSION_CLIENT_H_

#include <stddef.h>
#include <stdint.h>

#include "json.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tl_session tl_session;

typedef enum tl_session_status {
  TL_SESSION_OK = 0,
  TL_SESSION_FAILED,  // the device reported an error, the session stays usable
  TL_SESSION_INVALID, // a wrong argument, nothing was sent
  TL_SESSION_BUSY,    // another call is running, tl_session_error is unchanged
  TL_SESSION_BROKEN,  // the session is unusable, only close it. So is every
                      // later call, and tl_session_error keeps the reason.
} tl_session_status;

// ---- open and close --------------------------------------------------------

typedef struct tl_file {
  const char *name; // in the manifest's `files`
  const char *path; // on this device
} tl_file;

typedef struct tl_open_options {
  // Paths to use in place of the manifest's.
  const tl_file *files;
  size_t file_count;
  // The longest wait for the agent within one request, 0 for ten minutes. A
  // kernel that exceeds it keeps running, but the session is broken.
  int timeout_ms;
} tl_open_options;

// Checks the package and its files, opens the DSP processes and replays the
// setup. `options` may be NULL. Returns NULL after an error, whose message goes
// to `error` unless that is NULL. The agent's own diagnostics go to stderr.
tl_session *tl_session_open(const char *package_dir,
                            const tl_open_options *options, char *error,
                            size_t error_size);

// Releases the session, also a broken one, and invalidates `session` unless a
// call is still running (TL_SESSION_BUSY). `error` may be NULL. When the DSP
// does not finish within ten seconds, or its memory cannot be released, this
// returns TL_SESSION_BROKEN, what is left is reclaimed at process exit, and
// this process cannot open another session.
int tl_session_close(tl_session *session, char *error, size_t error_size);

// The message of the last call that failed.
const char *tl_session_error(const tl_session *session);

// ---- programs --------------------------------------------------------------

typedef enum tl_param_type { TL_PARAM_INTEGER, TL_PARAM_FLOAT } tl_param_type;

typedef struct tl_param {
  const char *name;
  tl_param_type type;
  int64_t integer;
  double real;
} tl_param;

static inline tl_param tl_param_integer(const char *name, int64_t value) {
  tl_param param = {name, TL_PARAM_INTEGER, value, 0};
  return param;
}
static inline tl_param tl_param_float(const char *name, double value) {
  tl_param param = {name, TL_PARAM_FLOAT, 0, value};
  return param;
}

// One tl_sched_emit of a kernel, with zero-based indices.
typedef struct tl_event {
  uint32_t process, step, stage;
  int32_t tag, value;
} tl_event;

// Called on the thread that runs the program, once per event in arrival order.
// Nonzero requests a cancel. Events that follow are still delivered.
typedef int (*tl_event_fn)(const tl_event *event, void *user);

typedef struct tl_program_result {
  uint32_t steps;       // a pipeline: steps completed
  int stopped;          // a kernel or a cancel ended it early
  int cancelled;        // the DSP side saw a cancel before the end
  uint32_t operations;  // a sequence: operations completed
  int64_t operation_ns; // a sequence: their time, measured by the agent
  // A batch: one duration per item and the total time on the device.
  // On failure failed_item is one-based and later times are zero.
  // The array stays valid until the next run or close on this session.
  uint32_t items, failed_item;
  int64_t batch_ns;
  const int64_t *item_ns;
} tl_program_result;

// Runs a program with all its parameters, in any order. Integer parameters
// take integers, float parameters either kind. Only dynamic pipelines call
// `on_event` (NULL discards the events). `result` may be NULL. It is filled
// in when the reply was complete, also for TL_SESSION_FAILED.
int tl_program_run(tl_session *session, const char *program,
                   const tl_param *params, int count, tl_event_fn on_event,
                   void *user, tl_program_result *result);

// Asks the dynamic pipeline that is running to stop after its current step.
// Callable from any thread and from a signal handler while the session is
// open. The request belongs to the call that runs when it is made: without
// one, or when that call already has its last reply, it does nothing, and it
// never reaches a later call. `cancelled` in the result tells whether it came
// in time. Other programs run to their end.
void tl_session_cancel(tl_session *session);

// The DSP time of the last kernel or pipeline call, measured by the agent.
int tl_session_last_run_ns(tl_session *session, int64_t *ns);

// ---- views and the manifest ------------------------------------------------

// Fill an entire nonempty resident view directly, after the same cache
// synchronization as a write. The size must match the exported view.
// The writer runs on the calling thread and must finish all writes and
// relinquish the address before returning. It must not read the old bytes.
typedef void (*tl_fill_fn)(void *destination, size_t bytes, void *user);
int tl_view_fill(tl_session *session, const char *view, size_t bytes,
                 tl_fill_fn write, void *user);

int tl_view_write(tl_session *session, const char *view, size_t offset,
                  const void *data, size_t bytes);
int tl_view_read(tl_session *session, const char *view, size_t offset,
                 void *data, size_t bytes);
// The bytes of a view, or -1 when the package has no such view.
int64_t tl_view_size(const tl_session *session, const char *view);

// The `user` object given to write_package. Valid until the session closes.
const tl_json *tl_session_user(const tl_session *session);
// The path in use for a file of the manifest, or NULL.
const char *tl_session_file(const tl_session *session, const char *name);
// The package's absolute directory.
const char *tl_session_directory(const tl_session *session);

#ifdef __cplusplus
}
#endif

#endif // TL_HEXAGON_HOST_SESSION_CLIENT_H_
