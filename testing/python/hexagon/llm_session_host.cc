// A scripted stand-in for the package client: the interface of
// session_client.h over a package's real manifest, without a DSP. It appends
// every call to the file LLM_HOST_LOG, and its token streams make the
// predictions of llm_wire_utils.Wire. With LLM_HOST_DELAY_US they take that
// long each, and a cancel ends them, unless LLM_HOST_DEAF is set.
#include "llm_session_host.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "session_client.h"

struct tl_session {
  tl_json_document *document;
  const tl_json *root;
  std::vector<int32_t> stops;
  std::string error;
  int64_t predictions;
  bool running, broken;
  volatile bool cancel;
};

namespace {

std::string script; // a fault, in the run that `countdown` names
int countdown = 0;
void (*interrupt)() = nullptr;

int fail(tl_session *s, int status, const std::string &message) {
  s->error = message;
  s->broken = s->broken || status == TL_SESSION_BROKEN;
  return status;
}

const tl_json *find(const tl_json *array, const char *name) {
  for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v))
    if (!std::strcmp(tl_json_string(tl_json_get(v, "name"), ""), name))
      return v;
  return nullptr;
}

int64_t user(const tl_session *s, const char *key) {
  return tl_json_integer(tl_json_get(tl_json_get(s->root, "user"), key), 0);
}

// One token window: predictions until a stop, or `count` of them.
void stream(tl_session *s, const std::map<std::string, int64_t> &params,
            const std::string &fault, tl_event_fn on_event, void *data,
            tl_program_result *result) {
  const tl_json *info = tl_json_get(s->root, "user");
  const tl_json *control = tl_json_get(info, "control");
  bool q4 =
      !std::strcmp(tl_json_string(tl_json_get(info, "kernels"), ""), "q4");
  int64_t forced = params.at("n_forced"), steps = params.at("steps");
  int64_t count = q4 ? steps - forced + 1 : params.at("n_new"), i = 0;
  bool stopped = false;
  const char *delay = std::getenv("LLM_HOST_DELAY_US");
  s->cancel = false;
  auto emit = [&](int64_t value) {
    tl_event event = {
        uint32_t(tl_json_integer(tl_json_get(control, "process"), 0)),
        uint32_t(q4 ? 0 : forced - 1 + i),
        uint32_t(tl_json_integer(tl_json_get(control, "stage"), 0)),
        int32_t(tl_json_integer(tl_json_get(control, "tag"), 0)),
        int32_t(value)};
    if (i == 1) {
      event.process += fault == "process";
      event.step += fault == "step";
      event.stage += fault == "stage";
      event.tag += fault == "tag";
      event.value = fault == "value"      ? int32_t(user(s, "vocab"))
                    : fault == "negative" ? -1
                                          : event.value;
    }
    if (on_event && on_event(&event, data))
      s->cancel = true;
  };
  for (; i < count && !stopped; ++i) {
    if (fault == "short" && i == count - 1)
      break;
    int64_t token = (s->predictions++ * 7919 + 13) % user(s, "vocab");
    for (int32_t stop : s->stops)
      stopped = stopped || token == stop;
    emit(token);
    if (delay) {
      usleep(useconds_t(std::atoi(delay)));
      if (s->cancel && !std::getenv("LLM_HOST_DEAF")) {
        *result = {};
        result->steps = uint32_t(q4 ? 1 : forced + i);
        result->stopped = result->cancelled = 1;
        return;
      }
    }
  }
  if (fault == "extra")
    emit(1);
  result->steps = uint32_t(q4 ? 1 : forced - 1 + i) + (fault == "steps");
  result->stopped = !q4 != (fault == "stopped");
  result->cancelled = fault == "cancelled";
}

} // namespace

void host_log(const std::string &line) {
  static FILE *file = std::fopen(std::getenv("LLM_HOST_LOG"), "a");
  std::fprintf(file, "%s\n", line.c_str());
  std::fflush(file);
}

void host_script(const char *fault, int runs) {
  script = fault;
  countdown = runs;
}

void host_interrupt(void (*call)()) { interrupt = call; }

tl_session *tl_session_open(const char *dir, const tl_open_options *options,
                            char *error, size_t error_size) {
  std::ifstream file(std::string(dir) + "/manifest.json");
  std::string text((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
  tl_json_document *document =
      tl_json_parse(text.data(), text.size(), error, error_size);
  if (!document)
    return nullptr;
  const tl_json *root = tl_json_root(document);
  for (size_t i = 0; options && i < options->file_count; ++i)
    if (!find(tl_json_get(root, "files"), options->files[i].name))
      std::abort();
  if (std::getenv("LLM_HOST_OPEN_ERROR")) {
    std::snprintf(error, error_size, "%s", std::getenv("LLM_HOST_OPEN_ERROR"));
    tl_json_free(document);
    return nullptr;
  }
  return new tl_session{document, root, {}, "", 0, false, false, false};
}

int tl_session_close(tl_session *s, char *error, size_t error_size) {
  bool broken = s->broken;
  if (broken)
    std::snprintf(error, error_size, "the DSP was not released");
  tl_json_free(s->document);
  delete s;
  return broken ? TL_SESSION_BROKEN : TL_SESSION_OK;
}

const char *tl_session_error(const tl_session *s) { return s->error.c_str(); }

int tl_program_run(tl_session *s, const char *name, const tl_param *params,
                   int count, tl_event_fn on_event, void *data,
                   tl_program_result *result) {
  if (s->broken)
    return TL_SESSION_BROKEN;
  if (s->running)
    return TL_SESSION_BUSY;
  const tl_json *program = find(tl_json_get(s->root, "programs"), name);
  if (!program)
    return fail(s, TL_SESSION_INVALID, std::string("no program ") + name);
  std::map<std::string, int64_t> given;
  std::string line = std::string("run ") + name;
  for (int i = 0; i < count; ++i)
    given[params[i].name] = params[i].integer;
  const tl_json *declared = tl_json_get(program, "params");
  if (given.size() != size_t(count) || given.size() != tl_json_length(declared))
    return fail(s, TL_SESSION_INVALID, "wrong parameters");
  for (const auto &[key, value] : given) {
    const tl_json *param = find(declared, key.c_str());
    if (!param || value < tl_json_integer(tl_json_get(param, "min"), 0) ||
        value > tl_json_integer(tl_json_get(param, "max"), 0))
      return fail(s, TL_SESSION_INVALID, "wrong parameter " + key);
    line += " " + key + "=" + std::to_string(value);
  }
  host_log(line);

  std::string fault;
  if (!script.empty() && countdown-- == 0)
    fault.swap(script);
  if (fault == "interrupt")
    interrupt();
  if (fault == "fail")
    return fail(s, TL_SESSION_FAILED, "scripted failure");
  if (fault == "broken")
    return fail(s, TL_SESSION_BROKEN, "scripted break");
  bool dynamic = !std::strcmp(tl_json_string(tl_json_get(program, "reply"), ""),
                              "dynamic");
  // As the client: only dynamic pipelines take events and need a result.
  tl_program_result unused = {};
  s->running = true;
  if (dynamic)
    stream(s, given, fault, on_event, data, result ? result : &unused);
  s->running = false;
  return TL_SESSION_OK;
}

void tl_session_cancel(tl_session *s) { s->cancel = true; }

int tl_session_last_run_ns(tl_session *s, int64_t *ns) {
  if (s->broken)
    return TL_SESSION_BROKEN;
  host_log("time");
  *ns = 250000000;
  return TL_SESSION_OK;
}

int tl_view_write(tl_session *s, const char *name, size_t offset,
                  const void *data, size_t bytes) {
  if (s->broken)
    return TL_SESSION_BROKEN;
  int64_t size = tl_view_size(s, name);
  if (size < 0 || offset + bytes > size_t(size))
    return fail(s, TL_SESSION_INVALID, std::string("bad write to ") + name);
  // FNV-1a
  uint64_t hash = 0xcbf29ce484222325;
  for (size_t i = 0; i < bytes; ++i)
    hash = (hash ^ static_cast<const uint8_t *>(data)[i]) * 0x100000001b3;
  char digest[17];
  std::snprintf(digest, sizeof(digest), "%016llx", (unsigned long long)hash);
  host_log(std::string("write ") + name + " " + std::to_string(offset) + " " +
           std::to_string(bytes) + " " + digest);
  if (!std::strcmp(name, "stops")) {
    s->stops.resize(bytes / sizeof(int32_t));
    std::memcpy(s->stops.data(), data, bytes);
  }
  return TL_SESSION_OK;
}

int64_t tl_view_size(const tl_session *s, const char *name) {
  return tl_json_integer(
      tl_json_get(find(tl_json_get(s->root, "views"), name), "size"), -1);
}
