// The C interface over Decoder. No exception leaves it.
#include "llm.h"

#include <cstdio>
#include <exception>
#include <new>

#include "decoder.h"

using llm_native::Decoder;
using llm_native::Error;
using llm_native::Tokens;

struct llm {
  llm(const char *package_dir, const char *bundle)
      : decoder(package_dir, bundle) {}
  Decoder decoder;
  char error[1200] = "";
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
