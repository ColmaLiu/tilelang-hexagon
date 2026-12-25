// Runs commands from stdin on llm.h, one a line, and prints a result line for
// each. The command's calls to the client follow "--" in LLM_HOST_LOG.
//
//   generate MAX_NEW TEMPERATURE SEED REUSE CANCEL COUNT STOPS... COUNT
//   PROMPT...
//       CANCEL: the callback cancels at this token, -1 for never
//   nested, a generate whose callback calls the model
//   prefill DEPTH N COUNT CONTEXT...
//   decode DEPTH N START TEMPERATURE EVENTS COUNT CONTEXT...
//   script FAULT RUNS
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "llm.h"
#include "llm_session_host.h"

namespace {

llm *model = nullptr;

struct Reply {
  std::vector<int32_t> tokens;
  long long cancel;
  bool nested;
  int inner = -1;
};

int on_token(int32_t token, void *user) {
  Reply &reply = *static_cast<Reply *>(user);
  reply.tokens.push_back(token);
  if (reply.nested) {
    llm_request request = {};
    request.prompt = &token;
    request.prompt_size = 1;
    request.max_new = 1;
    char error[8];
    reply.inner =
        llm_generate(model, &request, nullptr, nullptr, nullptr) * 10 +
        llm_close(model, error, sizeof(error));
  }
  return (long long)(reply.tokens.size()) - 1 == reply.cancel;
}

std::vector<int32_t> ids(std::istream &in) {
  size_t count = 0;
  in >> count;
  std::vector<int32_t> out(count);
  for (int32_t &id : out)
    in >> id;
  return out;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  char error[600];
  model = llm_open(argv[1], argv[2], error, sizeof(error));
  if (!model) {
    std::printf("open: %s\n", error);
    return 1;
  }
  host_interrupt([] { llm_cancel(model); });
  llm_info info;
  llm_get_info(model, &info);
  std::printf("%s %d %d %d %d %d\n", info.family, info.vocab, info.bos,
              info.max_pos, info.max_tokens, info.prefill_rows);
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string command;
    in >> command;
    if (command == "script") {
      std::string fault;
      int runs = 0;
      in >> fault >> runs;
      host_script(fault.c_str(), runs);
      continue;
    }
    host_log("--");
    int status = 0;
    if (command == "generate" || command == "nested") {
      llm_request request = {};
      Reply reply = {};
      reply.nested = command == "nested";
      in >> request.max_new >> request.temperature >> request.seed >>
          request.reuse >> reply.cancel;
      std::vector<int32_t> stops = ids(in), prompt = ids(in);
      request.stops = stops.data(), request.stop_count = stops.size();
      request.prompt = prompt.data(), request.prompt_size = prompt.size();
      llm_timings t;
      status = llm_generate(model, &request, on_token, &reply, &t);
      std::printf("%d %lld %lld %lld %.6f %.6f", status,
                  (long long)t.reused_tokens, (long long)t.prefill_tokens,
                  (long long)t.decode_steps, t.prefill_seconds,
                  t.decode_seconds);
      if (reply.nested)
        std::printf(" inner %d", reply.inner);
      for (int32_t token : reply.tokens)
        std::printf(" %d", token);
    } else {
      size_t depth = 0, n = 0;
      double seconds = 0, temperature = 0;
      int32_t start = 0;
      int events = 0;
      in >> depth >> n;
      if (command == "decode")
        in >> start >> temperature >> events;
      std::vector<int32_t> context = ids(in);
      status =
          command == "decode"
              ? llm_measure_decode(model, context.data(), depth, start, n,
                                   temperature, events, &seconds)
              : llm_measure_prefill(model, context.data(), depth, n, &seconds);
      std::printf("%d %.6f", status, seconds);
    }
    std::printf(" | %s\n", status ? llm_error(model) : "");
  }
  int status = llm_close(model, error, sizeof(error));
  std::printf("close %d %s\n", status, error);
}
