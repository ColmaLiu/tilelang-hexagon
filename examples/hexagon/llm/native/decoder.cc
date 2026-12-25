#include "decoder.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

#include "sha256.h"

namespace llm_native {
namespace {

constexpr int VERSION = 1; // engine/runtime/export.py

[[noreturn]] void invalid(const std::string &message) {
  throw Error(LLM_INVALID, message);
}

std::string text(int64_t value) { return std::to_string(value); }

// The first bytes of a file, at most `limit`.
std::vector<uint8_t> read_file(const std::string &path, size_t limit) {
  std::unique_ptr<FILE, int (*)(FILE *)> file(std::fopen(path.c_str(), "rb"),
                                              std::fclose);
  if (!file)
    throw Error(LLM_FAILED, path + ": " + std::strerror(errno));
  std::vector<uint8_t> data;
  while (data.size() < limit) {
    size_t at = data.size(), room = std::min<size_t>(limit - at, 1 << 20);
    data.resize(at + room);
    size_t got = std::fread(data.data() + at, 1, room, file.get());
    data.resize(at + got);
    if (got < room) {
      if (std::ferror(file.get()))
        throw Error(LLM_FAILED, path + ": " + std::strerror(errno));
      break;
    }
  }
  return data;
}

int64_t batches(int64_t n, int64_t rows) { return (n + rows - 1) / rows; }

// ---- the manifest ----
class Fields {
public:
  Fields(const tl_json *object, const std::string &where)
      : object_(object), where_(where) {}

  int32_t integer(const char *key, int32_t low, int32_t high) const {
    const tl_json *value = tl_json_get(object_, key);
    int64_t got = tl_json_integer(value, INT64_MIN);
    if (got < low || got > high)
      bad(key);
    return int32_t(got);
  }
  bool boolean(const char *key) const {
    int got = tl_json_boolean(tl_json_get(object_, key), -1);
    if (got < 0)
      bad(key);
    return got;
  }
  std::string string(const char *key) const {
    const char *got = tl_json_string(tl_json_get(object_, key), nullptr);
    if (!got)
      bad(key);
    return got;
  }
  Fields object(const char *key) const {
    return Fields(tl_json_get(object_, key), where_ + "." + key);
  }
  std::vector<std::string> strings(const char *key) const {
    const tl_json *array = tl_json_get(object_, key);
    if (tl_json_typeof(array) != TL_JSON_ARRAY)
      bad(key);
    std::vector<std::string> out;
    for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v)) {
      const char *name = tl_json_string(v, nullptr);
      if (!name)
        bad(key);
      out.push_back(name);
    }
    return out;
  }

private:
  [[noreturn]] void bad(const char *key) const {
    invalid("the package's manifest has no valid " + where_ + "." + key);
  }
  const tl_json *object_;
  std::string where_;
};

Config read_config(const tl_json *manifest) {
  const tl_json *user = tl_json_get(manifest, "user");
  if (std::strcmp(tl_json_string(tl_json_get(user, "kind"), ""), "llm"))
    invalid("this package holds no language model");
  if (tl_json_integer(tl_json_get(user, "version"), -1) != VERSION)
    invalid("the package was exported for another version of this program. "
            "Export it again");
  Fields fields(user, "user");
  Config c;
  std::string kernels = fields.string("kernels");
  if (kernels != "stages" && kernels != "fp16" && kernels != "q4")
    invalid("unknown kernels '" + kernels + "' in the package");
  c.kernels = kernels == "stages" ? Config::STAGES
              : kernels == "fp16" ? Config::FP16
                                  : Config::Q4;
  c.family = fields.string("family");
  c.vocab = fields.integer("vocab", 1, INT_MAX);
  c.bos = fields.integer("bos", -1, INT_MAX);
  c.max_pos = fields.integer("max_pos", 1, INT_MAX / 2);
  c.max_tokens = fields.integer("max_tokens", 2, INT_MAX / 8);
  c.prefill_rows = fields.integer("prefill_rows", 0, INT_MAX / 2);
  c.adaptive_prefill = fields.boolean("adaptive_prefill");
  c.w8a8 = fields.boolean("w8a8");
  c.window = fields.integer("window", 0, INT_MAX);
  c.ring = fields.integer("ring", c.window, INT_MAX);
  c.call_steps = fields.integer("call_steps", 1, INT_MAX);
  c.max_stops = fields.integer("max_stops", 0, 1024);
  Fields control = fields.object("control");
  c.control_process = control.integer("process", 0, INT_MAX);
  c.control_stage = control.integer("stage", 0, INT_MAX);
  c.control_tag = control.integer("tag", INT_MIN, INT_MAX);
  c.conv_states = fields.strings("conv_states");
  std::vector<std::string> programs = fields.strings("programs");
  c.prefill_step = std::count(programs.begin(), programs.end(), "prefill_step");
  return c;
}

// The bundle's name in `files`. The client compares the file's size. Here its
// header is compared, which names every tensor, before the weights load.
std::string check_bundle(const tl_json *manifest, const char *path) {
  Fields bundle =
      Fields(tl_json_get(manifest, "user"), "user").object("bundle");
  std::string name = bundle.string("file"), used = path ? path : "";
  const tl_json *files = tl_json_get(manifest, "files");
  for (const tl_json *f = tl_json_first(files); f; f = tl_json_next(f))
    if (!path && tl_json_string(tl_json_get(f, "name"), "") == name)
      used = tl_json_string(tl_json_get(f, "path"), "");
  std::vector<uint8_t> header =
      read_file(used, bundle.integer("header_size", 1, INT_MAX));
  if (sha256_hex(header.data(), header.size()) !=
      bundle.string("header_sha256"))
    invalid(used + " is not the bundle that the package was exported for");
  return name;
}

} // namespace

// ---- open and close ----
Decoder::Decoder(const char *package_dir, const char *bundle) {
  char error[1200];
  std::vector<uint8_t> manifest =
      read_file(std::string(package_dir) + "/manifest.json", 1 << 30);
  std::unique_ptr<tl_json_document, void (*)(tl_json_document *)> document(
      tl_json_parse(reinterpret_cast<const char *>(manifest.data()),
                    manifest.size(), error, sizeof(error)),
      tl_json_free);
  if (!document)
    invalid(std::string("manifest.json: ") + error);
  const tl_json *root = tl_json_root(document.get());
  config_ = read_config(root);
  std::string name = check_bundle(root, bundle);

  tl_file file = {name.c_str(), bundle};
  tl_open_options options = {&file, bundle ? size_t(1) : size_t(0), 0};
  session_ = tl_session_open(package_dir, &options, error, sizeof(error));
  if (!session_)
    throw Error(LLM_FAILED, error);
}

Decoder::~Decoder() { close(nullptr, 0); }

llm_status Decoder::close(char *error, size_t error_size) {
  tl_session *session = session_;
  session_ = nullptr;
  if (!session || !tl_session_close(session, error, error_size))
    return LLM_OK;
  return LLM_BROKEN;
}

// ---- cancel ----
bool Decoder::start() {
  int idle = IDLE;
  return state_.compare_exchange_strong(idle, RUNNING);
}

void Decoder::cancel() {
  int running = RUNNING;
  if (state_.compare_exchange_strong(running, CANCELLED))
    tl_session_cancel(session_);
}

void Decoder::check_cancel() const {
  if (state_ == CANCELLED)
    throw Error(LLM_CANCELLED, "cancelled");
}

// ---- requests ----
void Decoder::fail(int status, const std::string &what) const {
  throw Error(status == TL_SESSION_BROKEN ? LLM_BROKEN
              : status == TL_SESSION_BUSY ? LLM_BUSY
                                          : LLM_FAILED,
              what + ": " + tl_session_error(session_));
}

void Decoder::write(const std::string &view, const void *data, size_t bytes) {
  if (int status = tl_view_write(session_, view.c_str(), 0, data, bytes))
    fail(status, "writing " + view);
}

void Decoder::write_stops(const Tokens &stops) {
  Tokens ids(size_t(config_.max_stops), -1);
  std::copy(stops.begin(), stops.end(), ids.begin());
  write("stops", ids.data(), ids.size() * sizeof(int32_t));
}

void Decoder::run(const char *program, std::initializer_list<Param> params,
                  Window *window, tl_program_result *result) {
  check_cancel();
  std::vector<tl_param> given;
  for (const Param &param : params)
    given.push_back(tl_param_integer(param.name, param.value));
  if (int status =
          tl_program_run(session_, program, given.data(), int(given.size()),
                         window ? on_event : nullptr, window, result))
    fail(status, program);
}

double Decoder::last_run_seconds() {
  int64_t ns = 0;
  if (int status = tl_session_last_run_ns(session_, &ns))
    fail(status, "reading a call's time");
  return double(ns) * 1e-9;
}

// ---- arguments ----
void Decoder::check_tokens(const int32_t *tokens, size_t count) const {
  for (size_t i = 0; i < count; ++i)
    if (tokens[i] < 0 || tokens[i] >= config_.vocab)
      invalid("token " + text(int64_t(i)) + " is " + text(tokens[i]) +
              ", the vocabulary has the ids 0 to " + text(config_.vocab - 1));
}

Decoder::Sampling Decoder::sampling(double temperature, int64_t seed) const {
  if (seed < 0 || seed >= 1 << 24)
    invalid("the seed must be from 0 to 16777215");
  double scale = temperature > 0 ? 1 / temperature : 0;
  if (!std::isfinite(temperature) ||
      scale > double(std::numeric_limits<float>::max()))
    invalid("the temperature must be a finite number, 0 for greedy decoding");
  return {float(scale), float(seed)};
}

// ---- the context ----
void Decoder::reset() {
  chat_valid_ = false;
  for (const std::string &view : config_.conv_states) {
    int64_t bytes = tl_view_size(session_, view.c_str());
    if (bytes < 0)
      throw Error(LLM_FAILED, "the package has no view " + view);
    std::vector<uint8_t> zeros(size_t(bytes), 0);
    write(view, zeros.data(), zeros.size());
  }
}

void Decoder::copy_chat(const char *program) {
  if (!config_.conv_states.empty())
    run(program, {});
}

// The number of prompt inputs that the retained KV and conv states represent.
size_t Decoder::chat_position(const Tokens &prompt) {
  const Tokens &seen = chat_tokens_;
  if (chat_valid_) {
    chat_valid_ = false;
    if (seen.size() < prompt.size() &&
        std::equal(seen.begin(), seen.end(), prompt.begin()))
      return seen.size();
    // The caller may have changed the last reply. The states can go back to the
    // checkpoint before it, unless the reply has overwritten keys in a
    // sliding-window layer's ring that the prompt's next token sees.
    size_t pos = chat_saved_;
    if (pos > 0 && pos < prompt.size() &&
        std::equal(seen.begin(), seen.begin() + ptrdiff_t(pos),
                   prompt.begin()) &&
        (!config_.window ||
         int64_t(seen.size() - pos) <= config_.ring - config_.window)) {
      copy_chat("chat_restore");
      return pos;
    }
  }
  reset();
  return 0;
}

// ---- decode ----
struct Decoder::Window {
  Window(Decoder &decoder, int64_t n_forced, int64_t n_new, const Tokens &stops,
         llm_token_fn on_token, void *user)
      : decoder(decoder), n_forced(n_forced), n_new(n_new), stops(stops),
        on_token(on_token), user(user) {
    ids.reserve(size_t(n_new));
  }
  Decoder &decoder;
  const int64_t n_forced, n_new;
  const Tokens stops;
  const llm_token_fn on_token;
  void *const user;
  Tokens ids; // the predictions so far
  bool stopped = false, broken = false;
  tl_event unexpected = {};
};

void Decoder::prepare_decode(const int32_t *tokens, int64_t pos0, int64_t n,
                             int64_t n_forced, Sampling sampling) {
  if (pos0 < 0 || pos0 + n > config_.max_pos || n_forced < 1 ||
      n_forced > n + 1 || n + 1 > config_.max_tokens)
    invalid("a decode exceeds the context or token capacity");
  chat_valid_ = false;
  write("tokens", tokens, size_t(n_forced) * sizeof(int32_t));
  float words[2] = {sampling.scale, sampling.seed};
  write("sampling", words, sizeof(words));
}

double Decoder::staged_steps(int64_t pos0, int64_t n, int64_t n_forced) {
  double seconds = 0;
  for (int64_t first = 0; first < n; first += config_.call_steps) {
    run("decode",
        {{"pos0", pos0},
         {"n_forced", n_forced},
         {"first", first},
         {"steps", std::min<int64_t>(config_.call_steps, n - first)}});
    seconds += last_run_seconds();
  }
  return seconds;
}

// Steps pos0 .. pos0 + n - 1 from tokens[0 .. n_forced), without events or
// stops.
double Decoder::decode(const int32_t *tokens, int64_t pos0, int64_t n,
                       int64_t n_forced, Sampling sampling) {
  prepare_decode(tokens, pos0, n, n_forced, sampling);
  if (config_.kernels != Config::Q4)
    return staged_steps(pos0, n, n_forced);
  // LFM2 Q4's kernel always emits its predictions.
  Window window(*this, n_forced, n - n_forced + 1, {}, nullptr, nullptr);
  run_window(&window, pos0, n, {});
  return last_run_seconds();
}

// Runs inside the client's C code: no allocation, no exception.
int Decoder::on_event(const tl_event *event, void *user) {
  Window &w = *static_cast<Window *>(user);
  const Config &c = w.decoder.config_;
  if (w.broken || w.decoder.state_ == CANCELLED)
    return 1; // the rest is discarded
  // LFM2 Q4's kernel decodes all tokens in one step.
  int64_t step =
      c.kernels == Config::Q4 ? 0 : w.n_forced - 1 + int64_t(w.ids.size());
  if (int64_t(event->process) != c.control_process || event->step != step ||
      int64_t(event->stage) != c.control_stage || event->tag != c.control_tag ||
      event->value < 0 || event->value >= c.vocab || w.stopped ||
      int64_t(w.ids.size()) >= w.n_new) {
    w.broken = true;
    w.unexpected = *event;
    return 1;
  }
  w.ids.push_back(event->value); // within the reserved size
  w.stopped = std::count(w.stops.begin(), w.stops.end(), event->value) != 0;
  if (w.on_token && w.on_token(event->value, w.user)) {
    int running = RUNNING;
    w.decoder.state_.compare_exchange_strong(running, CANCELLED);
  }
  return w.decoder.state_ == CANCELLED;
}

// The dynamic call of a prepared window, and its checks. Returns the inputs
// that it consumed.
int64_t Decoder::run_window(Window *w, int64_t pos0, int64_t steps,
                            const Tokens &stops) {
  bool q4 = config_.kernels == Config::Q4;
  write_stops(stops);
  tl_program_result result = {};
  if (q4)
    run("decode_stream",
        {{"pos0", pos0}, {"steps", steps}, {"n_forced", w->n_forced}}, w,
        &result);
  else
    run("decode_stream",
        {{"pos0", pos0},
         {"n_forced", w->n_forced},
         {"n_new", w->n_new},
         {"steps", steps}},
        w, &result);
  if (w->broken) {
    const tl_event &e = w->unexpected;
    throw Error(LLM_FAILED,
                "unexpected decode event: process " + text(e.process) +
                    ", step " + text(e.step) + ", stage " + text(e.stage) +
                    ", tag " + text(e.tag) + ", value " + text(e.value) +
                    " after " + text(int64_t(w->ids.size())) + " predictions");
  }
  check_cancel();
  if (result.cancelled)
    throw Error(LLM_CANCELLED, "cancelled");
  // LFM2 Q4's kernel leaves its loop at a stop and completes its one step. The
  // control stage of the others stops the pipeline, also after the last token.
  int64_t count = int64_t(w->ids.size()), consumed = w->n_forced - 1 + count;
  if (int64_t(result.steps) != (q4 ? 1 : consumed) ||
      bool(result.stopped) == q4 || (count < w->n_new && !w->stopped))
    throw Error(LLM_FAILED,
                "inconsistent decode result: " + text(result.steps) +
                    " steps, stopped " + text(result.stopped) + ", for " +
                    text(count) + " of " + text(w->n_new) + " predictions");
  return consumed;
}

// One token window: the inputs `forced`, then up to n_new predictions.
Tokens Decoder::stream_window(const Tokens &forced, int64_t pos0, int64_t n_new,
                              Sampling sampling, const Tokens &stops,
                              llm_token_fn on_token, void *user,
                              double *seconds) {
  int64_t n_forced = int64_t(forced.size()), steps = n_forced - 1 + n_new;
  prepare_decode(forced.data(), pos0, steps, n_forced, sampling);
  Window window(*this, n_forced, n_new, stops, on_token, user);
  run_window(&window, pos0, steps, stops);
  *seconds = last_run_seconds();
  return std::move(window.ids);
}

// ---- prefill ----
double Decoder::prefill_batches(int64_t pos0, int64_t n, int64_t rows) {
  double seconds = 0;
  int64_t total = batches(n, rows);
  for (int64_t first = 0; first < total; first += config_.call_steps) {
    int64_t steps = std::min<int64_t>(config_.call_steps, total - first);
    if (steps == 1 && config_.prefill_step)
      run("prefill_step", {{"pos0", pos0}, {"n", n}, {"first", first}});
    else
      run("prefill",
          {{"pos0", pos0}, {"n", n}, {"first", first}, {"steps", steps}});
    seconds += last_run_seconds();
  }
  return seconds;
}

// Positions pos0 .. pos0 + n - 1 from `tokens`.
double Decoder::prefill(const int32_t *tokens, int64_t n, int64_t pos0) {
  const Config &c = config_;
  int64_t rows = c.prefill_rows;
  if (pos0 < 0 || n < 1 || n > c.max_tokens || pos0 + n > c.max_pos)
    invalid("a prompt exceeds the context or token capacity");
  chat_valid_ = false;
  if (c.kernels == Config::STAGES) {
    write("tokens", tokens, size_t(n) * sizeof(int32_t));
    // LFM2-MoE's kernel converts every expert's weights a batch. Forced decode
    // reads only the selected ones.
    if (rows && (c.family == "qwen3" || n > 2)) {
      if (c.adaptive_prefill)
        rows = n < 1024 ? 512 : 1024; // the kernel's batch for n rows
      return prefill_batches(pos0, n, rows);
    }
    const float greedy[2] = {0, 0};
    write("sampling", greedy, sizeof(greedy));
    return staged_steps(pos0, n, n);
  }
  if (!rows)
    invalid("the package has no prefill kernel");
  bool fits = pos0 + batches(n, rows) * rows <= c.max_pos;
  if (c.kernels == Config::Q4) {
    if (!fits && !c.w8a8)
      invalid("a prefill batch exceeds the context");
    write("tokens", tokens, size_t(n) * sizeof(int32_t));
    run("prefill", {{"pos0", pos0}, {"n", n}});
    return last_run_seconds();
  }
  // An fp16 step accesses whole batches of KV rows. One that would cross the
  // end of the cache runs through the decode.
  int64_t batched = fits ? n : (batches(n, rows) - 1) * rows;
  double seconds = 0;
  if (batched) {
    write("tokens", tokens, size_t(batched) * sizeof(int32_t));
    seconds = prefill_batches(pos0, batched, rows);
  }
  if (batched < n) {
    write("tokens", tokens + batched, size_t(n - batched) * sizeof(int32_t));
    seconds += staged_steps(pos0 + batched, n - batched, n - batched);
  }
  return seconds;
}

// ---- generation ----
void Decoder::generate(const llm_request &request, llm_token_fn on_token,
                       void *user, llm_timings *timings) {
  const Config &c = config_;
  if (request.max_new < 0)
    invalid("the number of new tokens must not be negative");
  if (!request.max_new)
    return;
  if (!request.prompt_size || !request.prompt)
    invalid("the prompt is empty");
  if (request.max_new > c.max_pos ||
      request.prompt_size > size_t(c.max_pos) + 1 - size_t(request.max_new))
    invalid("the prompt of " + std::to_string(request.prompt_size) +
            " tokens and " + text(request.max_new) +
            " new ones exceed the context of " + text(c.max_pos));
  check_tokens(request.prompt, request.prompt_size);
  if (request.stop_count > size_t(c.max_stops))
    invalid("expected at most " + text(c.max_stops) + " stop tokens");
  check_tokens(request.stops, request.stop_count);
  const Sampling sampled = sampling(request.temperature, request.seed);
  const Tokens prompt(request.prompt, request.prompt + request.prompt_size);
  const Tokens stops(request.stops, request.stops + request.stop_count);

  size_t start = 0;
  if (request.reuse)
    start = chat_position(prompt);
  else
    reset();
  timings->reused_tokens = int64_t(start);
  auto prefilled = [&](int64_t tokens, double seconds) {
    timings->prefill_tokens += tokens;
    timings->prefill_seconds += seconds;
  };
  auto decoded = [&](int64_t steps, double seconds) {
    timings->decode_steps += steps;
    timings->decode_seconds += seconds;
  };

  // All but the last prompt token, which the first decode step takes.
  int64_t pos = int64_t(start), end = int64_t(prompt.size()) - 1;
  const int64_t rows = c.prefill_rows, capacity = c.max_tokens;
  while (rows && pos < end) {
    // Between calls the prompt is cut at whole batches where the token buffer
    // holds one.
    int64_t n = end - pos;
    if (n > capacity)
      n = capacity >= rows ? capacity / rows * rows : capacity;
    if (c.kernels == Config::Q4 && !c.w8a8 &&
        pos + batches(n, rows) * rows > c.max_pos) {
      // The 4-bit prefill stores whole batches of rows. The decode takes the
      // tokens that remain at the end of the cache.
      n = (c.max_pos - pos) / rows * rows;
      if (!n)
        break;
    }
    prefilled(n, prefill(&prompt[size_t(pos)], n, pos));
    pos += n;
  }
  // The last token of a full window is forced again as the next one's first
  // input, so that every position advances the cache once.
  while (int64_t(prompt.size()) - pos >= capacity) {
    decoded(capacity - 1,
            decode(&prompt[size_t(pos)], pos, capacity - 1, capacity, sampled));
    pos += capacity - 1;
  }

  Tokens consumed;
  if (request.reuse) {
    consumed.reserve(prompt.size() + size_t(request.max_new));
    if (pos < end) {
      // The checkpoint lies just before the prompt's last token.
      decoded(end - pos, decode(&prompt[size_t(pos)], pos, end - pos,
                                end - pos + 1, sampled));
    }
    pos = end;
    if (pos)
      copy_chat("chat_save");
    consumed.assign(prompt.begin(), prompt.begin() + ptrdiff_t(pos));
    chat_saved_ = size_t(pos);
    chat_tokens_ = consumed;
    chat_valid_ = true;
  }

  Tokens forced(prompt.begin() + ptrdiff_t(pos), prompt.end());
  for (int64_t done = 0; done < request.max_new;) {
    int64_t n =
        std::min(request.max_new - done, capacity - int64_t(forced.size()));
    double seconds = 0;
    Tokens ids =
        stream_window(forced, pos, n, sampled, stops, on_token, user, &seconds);
    int64_t steps = int64_t(forced.size()) - 1 + int64_t(ids.size());
    if (request.reuse) {
      // The last prediction has not advanced the state, even at a stop.
      consumed.insert(consumed.end(), forced.begin(), forced.end());
      consumed.insert(consumed.end(), ids.begin(), ids.end() - 1);
      chat_tokens_ = consumed;
      chat_valid_ = true;
    }
    decoded(steps, seconds);
    pos += steps;
    done += int64_t(ids.size());
    forced.assign(1, ids.back());
    if (std::count(stops.begin(), stops.end(), ids.back()))
      return;
  }
}

// ---- measurements ----

// Checked before the model changes: LLM_INVALID leaves it as it was.
void Decoder::check_measurement(size_t depth, size_t n, bool decodes) const {
  size_t positions = size_t(config_.max_pos),
         tokens = size_t(config_.max_tokens);
  // A forced decode has a slot for its last prediction.
  bool slot = !config_.prefill_rows && config_.kernels != Config::STAGES;
  bool fits = n && n <= positions && depth <= positions - n &&
              depth + slot <= tokens && n + (slot || decodes) <= tokens;
  // The 4-bit prefill stores whole batches of rows.
  if (fits && config_.kernels == Config::Q4 && !config_.w8a8 && !slot) {
    int64_t rows = config_.prefill_rows, d = int64_t(depth);
    fits = batches(d, rows) * rows <= config_.max_pos &&
           (decodes || d + batches(int64_t(n), rows) * rows <= config_.max_pos);
  }
  if (!fits)
    invalid("a measurement of " + std::to_string(n) + " tokens at position " +
            std::to_string(depth) + " exceeds the context or token capacity");
}

void Decoder::fill_context(const Tokens &context, size_t depth) {
  reset();
  if (!depth)
    return;
  int64_t n = int64_t(depth);
  if (config_.prefill_rows || config_.kernels == Config::STAGES)
    prefill(context.data(), n, 0);
  else
    decode(context.data(), 0, n, n, sampling(0, 0));
}

double Decoder::measure_prefill(const Tokens &context, size_t depth) {
  if (depth >= context.size())
    invalid("a measured prefill needs a token");
  check_measurement(depth, context.size() - depth, false);
  check_tokens(context.data(), context.size());
  const int32_t *tokens = context.data() + depth;
  int64_t n = int64_t(context.size() - depth);
  fill_context(context, depth);
  if (config_.prefill_rows || config_.kernels == Config::STAGES)
    return prefill(tokens, n, int64_t(depth));
  return decode(tokens, int64_t(depth), n, n, sampling(0, 0));
}

double Decoder::measure_decode(const Tokens &context, int32_t start, size_t n,
                               double temperature, bool events) {
  check_measurement(context.size(), n, true);
  check_tokens(context.data(), context.size());
  check_tokens(&start, 1);
  Sampling sampled = sampling(temperature, 0);
  fill_context(context, context.size());
  int64_t pos0 = int64_t(context.size());
  if (!events)
    return decode(&start, pos0, int64_t(n), 1, sampled);
  double seconds = 0;
  stream_window({start}, pos0, int64_t(n), sampled, {}, nullptr, nullptr,
                &seconds);
  return seconds;
}

} // namespace llm_native
