// The C interface over Decoder. No exception leaves it.
#include "llm.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <new>
#include <string>

#include "decoder.h"
#include "text.h"

using llm_native::Decoder;
using llm_native::Detokenizer;
using llm_native::Error;
using llm_native::Text;
using llm_native::Tokens;

struct llm {
  llm(const char *package_dir, const char *bundle)
      : decoder(package_dir, bundle) {}
  Decoder decoder;
  char error[1200] = "";
};

struct llm_text {
  explicit llm_text(const char *package_dir) : text(package_dir) {}
  Text text;
};

struct llm_text_stream {
  explicit llm_text_stream(const Text &text) : detokenizer(text.tokenizer()) {}
  Detokenizer detokenizer;
  std::string added;
};

namespace {

void set_error(char *error, size_t size, const char *message) {
  if (error && size)
    std::snprintf(error, size, "%s", message);
}

// Runs `call`, and returns what it threw as a status and a message.
template <typename Call>
int guarded(char *error, size_t size, const Call &call) {
  try {
    call();
    return LLM_OK;
  } catch (const Error &e) {
    set_error(error, size, e.what());
    return e.status;
  } catch (const std::bad_alloc &) {
    set_error(error, size, "out of memory");
  } catch (const std::exception &e) {
    set_error(error, size, e.what());
  } catch (...) {
    set_error(error, size, "unknown error");
  }
  return LLM_FAILED;
}

// One call at a time on a model.
template <typename Call> int exclusive(llm *model, const Call &call) {
  if (!model->decoder.start())
    return LLM_BUSY;
  int status = guarded(model->error, sizeof(model->error), call);
  model->decoder.finish();
  return status;
}

// Stores what `call` returns.
template <typename Call>
int64_t store_ids(int32_t *ids, size_t capacity, const Call &call) {
  int64_t count = -1;
  guarded(nullptr, 0, [&] {
    const Tokens found = call();
    std::copy_n(found.begin(), std::min(found.size(), capacity), ids);
    count = int64_t(found.size());
  });
  return count;
}

template <typename Call>
const char *store_text(llm_text_stream *stream, size_t *size,
                       const Call &call) {
  if (guarded(nullptr, 0, [&] { stream->added = call(); }))
    return nullptr;
  if (size)
    *size = stream->added.size();
  return stream->added.c_str();
}

} // namespace

llm *llm_open(const char *package_dir, const char *bundle, char *error,
              size_t error_size) {
  set_error(error, error_size, "");
  llm *model = nullptr;
  guarded(error, error_size, [&] { model = new llm(package_dir, bundle); });
  return model;
}

int llm_close(llm *model, char *error, size_t error_size) {
  if (!model)
    return LLM_OK;
  if (!model->decoder.start())
    return LLM_BUSY;
  set_error(error, error_size, "");
  int status = model->decoder.close(error, error_size);
  delete model;
  return status;
}

const char *llm_error(const llm *model) { return model->error; }

void llm_get_info(const llm *model, llm_info *info) {
  const llm_native::Config &c = model->decoder.config();
  *info = {c.family.c_str(), c.vocab,      c.bos,
           c.max_pos,        c.max_tokens, c.prefill_rows};
}

int llm_generate(llm *model, const llm_request *request, llm_token_fn on_token,
                 void *user, llm_timings *timings) {
  llm_timings unused;
  if (!timings)
    timings = &unused;
  return exclusive(model, [&] {
    *timings = {};
    model->decoder.generate(*request, on_token, user, timings);
  });
}

void llm_cancel(llm *model) { model->decoder.cancel(); }

llm_text *llm_text_open(const char *package_dir, char *error,
                        size_t error_size) {
  set_error(error, error_size, "");
  llm_text *text = nullptr;
  guarded(error, error_size, [&] { text = new llm_text(package_dir); });
  return text;
}

void llm_text_close(llm_text *text) { delete text; }

void llm_text_get_info(const llm_text *text, llm_text_info *info) {
  const Tokens &stops = text->text.stops();
  *info = {stops.data(), stops.size(), text->text.max_pos()};
}

int64_t llm_encode(const llm_text *text, const char *data, size_t size,
                   int special, int32_t *ids, size_t capacity) {
  return store_ids(ids, capacity, [&] {
    return text->text.tokenizer().encode({data, size}, special);
  });
}

int64_t llm_encode_chat(const llm_text *text, const llm_message *messages,
                        size_t count, int think, int32_t *ids,
                        size_t capacity) {
  return store_ids(ids, capacity, [&] {
    return text->text.encode_chat(messages, count, think);
  });
}

llm_text_stream *llm_text_stream_open(const llm_text *text) {
  return new (std::nothrow) llm_text_stream(text->text);
}

void llm_text_stream_close(llm_text_stream *stream) { delete stream; }

const char *llm_text_stream_add(llm_text_stream *stream, const int32_t *ids,
                                size_t count, size_t *size) {
  return store_text(stream, size,
                    [&] { return stream->detokenizer.add(ids, count); });
}

const char *llm_text_stream_finish(llm_text_stream *stream, size_t *size) {
  return store_text(stream, size, [&] { return stream->detokenizer.finish(); });
}

int llm_measure_prefill(llm *model, const int32_t *context, size_t depth,
                        size_t n, double *seconds) {
  return exclusive(model, [&] {
    *seconds = model->decoder.measure_prefill(
        Tokens(context, context + depth + n), depth);
  });
}

int llm_measure_decode(llm *model, const int32_t *context, size_t depth,
                       int32_t start, size_t n, double temperature, int events,
                       double *seconds) {
  return exclusive(model, [&] {
    *seconds = model->decoder.measure_decode(Tokens(context, context + depth),
                                             start, n, temperature, events);
  });
}
