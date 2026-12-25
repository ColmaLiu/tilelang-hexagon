// The Python Decoder's execution (engine/runtime/decoder.py) on a package.
#ifndef LLM_DECODER_H_
#define LLM_DECODER_H_

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm.h"
#include "session_client.h"

namespace llm_native {

struct Error : std::runtime_error {
  Error(llm_status status, const std::string &message)
      : std::runtime_error(message), status(status) {}
  llm_status status;
};

// The manifest's `user` object, written by engine/runtime/export.py.
struct Config {
  // How prompts are split depends on the kernels: the Q4 stages of Qwen3 and
  // LFM2-MoE, the fp16 stages of LFM2 and LFM3, or LFM2 Q4's two kernels.
  enum Kernels { STAGES, FP16, Q4 } kernels;
  std::string family;
  int32_t vocab, bos, max_pos, max_tokens;
  int32_t prefill_rows; // 0 without a prefill kernel
  bool adaptive_prefill, w8a8;
  int32_t window, ring; // 0 without sliding-window layers
  int32_t call_steps, max_stops;
  int32_t control_process, control_stage, control_tag;
  bool prefill_step; // a call of one batch has a program of its own
  std::vector<std::string> conv_states;
};

typedef std::vector<int32_t> Tokens;

class Decoder {
public:
  Decoder(const char *package_dir, const char *bundle);
  ~Decoder();
  Decoder(const Decoder &) = delete;
  Decoder &operator=(const Decoder &) = delete;

  // Releases the session. Its status, and the message in `error`.
  llm_status close(char *error, size_t error_size);

  const Config &config() const { return config_; }

  // Every method below throws Error. Afterwards the context is unknown, so the
  // next generate starts from an empty one.
  void generate(const llm_request &request, llm_token_fn on_token, void *user,
                llm_timings *timings);
  double measure_prefill(const Tokens &context, size_t depth);
  double measure_decode(const Tokens &context, int32_t start, size_t n,
                        double temperature, bool events);

  // Brackets one call. False while another runs. In between, cancel makes the
  // methods above throw LLM_CANCELLED.
  bool start();
  void finish() { state_ = IDLE; }
  void cancel(); // async-signal-safe

private:
  struct Sampling {
    float scale; // 1 / temperature, or 0
    float seed;
  };
  struct Param {
    const char *name;
    int64_t value;
  };
  struct Window; // of a token stream
  static int on_event(const tl_event *event, void *window);

  Sampling sampling(double temperature, int64_t seed) const;
  void check_tokens(const int32_t *tokens, size_t count) const;
  void check_cancel() const;
  [[noreturn]] void fail(int status, const std::string &what) const;
  void write(const std::string &view, const void *data, size_t bytes);
  void write_stops(const Tokens &stops);
  void run(const char *program, std::initializer_list<Param> params,
           Window *window = nullptr, tl_program_result *result = nullptr);
  double last_run_seconds();

  void reset();
  void copy_chat(const char *program);
  size_t chat_position(const Tokens &prompt);
  void prepare_decode(const int32_t *tokens, int64_t pos0, int64_t n,
                      int64_t n_forced, Sampling sampling);
  double staged_steps(int64_t pos0, int64_t n, int64_t n_forced);
  double decode(const int32_t *tokens, int64_t pos0, int64_t n,
                int64_t n_forced, Sampling sampling);
  double prefill(const int32_t *tokens, int64_t n, int64_t pos0);
  double prefill_batches(int64_t pos0, int64_t n, int64_t rows);
  Tokens stream_window(const Tokens &forced, int64_t pos0, int64_t n_new,
                       Sampling sampling, const Tokens &stops,
                       llm_token_fn on_token, void *user, double *seconds);
  int64_t run_window(Window *window, int64_t pos0, int64_t steps,
                     const Tokens &stops);
  void check_measurement(size_t depth, size_t n, bool decodes) const;
  void fill_context(const Tokens &context, size_t depth);

  Config config_;
  tl_session *session_ = nullptr;
  // The inputs that the KV cache and the conv states have consumed, if
  // chat_valid_, and the position of the checkpoint of the conv states.
  Tokens chat_tokens_;
  bool chat_valid_ = false;
  size_t chat_saved_ = 0;
  enum State { IDLE, RUNNING, CANCELLED };
  std::atomic<int> state_{IDLE};
};

} // namespace llm_native

#endif // LLM_DECODER_H_
