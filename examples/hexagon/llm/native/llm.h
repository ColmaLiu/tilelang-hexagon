// Token generation on the device from a package of export.py, without Python.
//
// The tokens equal those of the Python Decoder (engine/runtime/decoder.py) with
// the package's options, greedy and sampled. Prompts and replies are token ids.
// Packages exported with a checkpoint also have its tokenizer and chat format,
// an llm_text, which needs no open model and no DSP.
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

// ---- text ----

typedef struct llm_text llm_text;

// Loads the package's tokenizer. Returns NULL after an error, as llm_open.
// The functions below may be called on it from several threads.
llm_text *llm_text_open(const char *package_dir, char *error,
                        size_t error_size);
void llm_text_close(llm_text *text);

typedef struct llm_text_info {
  const int32_t *stops; // of a reply, for llm_request. Valid until the close.
  size_t stop_count;
  int32_t max_pos; // as in llm_info
} llm_text_info;

void llm_text_get_info(const llm_text *text, llm_text_info *info);

// Both encoders return the number of ids and store the first `capacity` of
// them, so a call with a capacity of 0 gives the size to allocate. They return
// -1 for a wrong argument or without memory. Text is UTF-8. Each invalid
// sequence counts as U+FFFD.

// The ids of `size` bytes, without a BOS. Special tokens that the text spells
// become their ids only with `special`. Use that for trusted text alone.
int64_t llm_encode(const llm_text *text, const char *data, size_t size,
                   int special, int32_t *ids, size_t capacity);

typedef enum llm_role { LLM_SYSTEM = 0, LLM_USER, LLM_ASSISTANT } llm_role;

typedef struct llm_message {
  int role; // an llm_role
  const char *content;
  size_t content_size;
} llm_message;

// The prompt for the reply to a conversation, in the model's chat format. What
// the messages say is ordinary text, also when it spells a special token.
// Without `think`, a model that reasons first is asked for the answer alone.
int64_t llm_encode_chat(const llm_text *text, const llm_message *messages,
                        size_t count, int think, int32_t *ids, size_t capacity);

// Turns the ids of a reply into text as they arrive. Special tokens are
// skipped. One stream must not be used from two threads at once, and must be
// closed before its text.
typedef struct llm_text_stream llm_text_stream;

llm_text_stream *llm_text_stream_open(const llm_text *text); // NULL: no memory
void llm_text_stream_close(llm_text_stream *stream);

// The text that the ids add, always whole UTF-8 characters: a character whose
// bytes are split between ids waits for the rest. It is terminated, `size` (or
// NULL) receives its length, and it is valid until the next call on the
// stream. NULL without memory.
const char *llm_text_stream_add(llm_text_stream *stream, const int32_t *ids,
                                size_t count, size_t *size);

// The end of the text: U+FFFD if bytes still wait, or nothing. The stream can
// then take another reply.
const char *llm_text_stream_finish(llm_text_stream *stream, size_t *size);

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
