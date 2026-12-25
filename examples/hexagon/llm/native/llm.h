// Token generation on the device from a package of export.py, without Python.
//
// The tokens equal those of the Python Decoder (engine/runtime/decoder.py) with
// the package's options, greedy and sampled. Text is up to the caller:
// prompts and replies are token ids.
//
// One model is open per process at a time. Calls on a model must not overlap,
// from other threads or from a token callback: a call that does returns
// LLM_BUSY. llm_cancel is the exception.
#ifndef LLM_H_
#define LLM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llm llm;

typedef enum llm_status {
  LLM_OK = 0,
  LLM_CANCELLED, // on request. The next call starts from an empty context.
  LLM_INVALID,   // a wrong argument, the model is unchanged
  LLM_FAILED,    // the device reported an error or an unexpected result. The
                 // next call starts from an empty context.
  LLM_BUSY,      // another call is running, llm_error is unchanged
  LLM_BROKEN,    // the DSP state is unknown, only close the model
} llm_status;

// Opens the package in `package_dir` and loads the weights. `bundle` is the
// path of the bundle on this device, or NULL for the one given at export.
// Returns NULL after an error, whose message goes to `error` unless that is
// NULL.
llm *llm_open(const char *package_dir, const char *bundle, char *error,
              size_t error_size);

// Releases the model, also a broken one, unless a call is running (LLM_BUSY).
// After LLM_BROKEN this process cannot open another.
int llm_close(llm *model, char *error, size_t error_size);

// The message of the last call that failed.
const char *llm_error(const llm *model);

typedef struct llm_info {
  const char *family;   // qwen3, lfm2_moe, lfm2 or lfm3. Valid until the close.
  int32_t vocab, bos;   // bos is -1 without one
  int32_t max_pos;      // the context, prompt and reply together
  int32_t max_tokens;   // the tokens of one call. Longer requests take several.
  int32_t prefill_rows; // 0 when prompts run through the decode
} llm_info;

void llm_get_info(const llm *model, llm_info *info);

typedef struct llm_request {
  const int32_t *prompt;
  size_t prompt_size;   // at least one token
  int64_t max_new;      // prompt_size - 1 + max_new must fit the context
  double temperature;   // 0 is greedy
  int32_t seed;         // from 0 to 2^24 - 1
  const int32_t *stops; // the reply ends with the first of these, at most 8
  size_t stop_count;
  // Keep the context after this request, and first look for a prefix of the
  // prompt in the context that the last such request kept. Otherwise, and
  // after a call without `reuse`, the prompt starts from an empty context.
  int reuse;
} llm_request;

// Called on the thread of llm_generate with each token as it is sampled,
// also the stopping one. The DSP computes the next token meanwhile. Nonzero
// cancels.
typedef int (*llm_token_fn)(int32_t token, void *user);

// Times are of the DSP calls, measured on this device around each.
typedef struct llm_timings {
  int64_t reused_tokens; // of the prompt, already in the context
  int64_t prefill_tokens, decode_steps;
  double prefill_seconds, decode_seconds;
} llm_timings;

// `timings` may be NULL. It also covers the finished calls of a failed request.
int llm_generate(llm *model, const llm_request *request, llm_token_fn on_token,
                 void *user, llm_timings *timings);

// Asks the llm_generate or measurement that is running to end. Without one it
// does nothing. Callable from any thread and from a signal handler while the
// model is open. A token stream stops after its current step, other work after
// its current call, of at most 128 steps.
void llm_cancel(llm *model);

// ---- measurements, as bench.py makes them ----

// The DSP time of a prefill of context[depth .. depth + n) at position `depth`,
// after an untimed prefill of context[0 .. depth).
int llm_measure_prefill(llm *model, const int32_t *context, size_t depth,
                        size_t n, double *seconds);

// The DSP time of n decode steps from the token `start` at position `depth`,
// after the same untimed prefill. With `events`, each token is reported to the
// host as in llm_generate, without a stop.
int llm_measure_decode(llm *model, const int32_t *context, size_t depth,
                       int32_t start, size_t n, double temperature, int events,
                       double *seconds);

#ifdef __cplusplus
}
#endif

#endif // LLM_H_
