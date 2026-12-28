// Opens damaged packages, and gives the client damaged replies. The agent is
// a stub that sends the bytes of DIR/replies whatever is asked, so the cases
// cost microseconds and nothing but the client can fail.
//
//   client_fuzz DIR once           open, run every program, close
//   client_fuzz DIR FILE N SEED    N mutations of FILE in DIR, one at a time
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "session_client.h"
#include "tl_session_wire.h"

static uint8_t *replies;
static size_t reply_bytes;

int tl_agent_serve(int fd, int processes, const char *domains, int pm_qos) {
  (void)pm_qos;
  uint8_t request[4096];
  ssize_t n;
  (void)processes;
  assert(domains && strlen(domains) < 128);
  for (size_t at = 0; at < reply_bytes;) {
    n = send(fd, replies + at, reply_bytes - at, MSG_NOSIGNAL);
    if (n <= 0)
      break;
    at += (size_t)n;
  }
  while ((n = read(fd, request, sizeof(request))) > 0)
    if (request[n - 1] == TL_WIRE_OP_CLOSE_STREAM)
      send(fd, "", 1, MSG_NOSIGNAL);
  close(fd);
  if (getenv("TEST_AGENT_HANGS"))
    sleep(11);
  return 0;
}

static uint8_t *load(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  assert(f && !fseek(f, 0, SEEK_END));
  *size = (size_t)ftell(f);
  rewind(f);
  uint8_t *data = malloc(*size + 1);
  assert(data && fread(data, 1, *size, f) == *size);
  fclose(f);
  return data;
}

static int on_event(const tl_event *event, void *user) {
  *(int *)user += event->process < 8;
  return event->value == 1;
}

// 0 when everything worked.
static int use(const char *dir, int timeout_ms) {
  static const char *const programs[] = {"run", "sequence", "static",
                                         "dynamic"};
  char error[1024] = "";
  tl_open_options options = {NULL, 0, timeout_ms};
  tl_session *s = tl_session_open(dir, &options, error, sizeof(error));
  if (!s) {
    assert(*error);
    if (timeout_ms > 1000)
      fprintf(stderr, "%s\n", error);
    return 1;
  }
  int failed = 0, events = 0;
  for (int i = 0; i < 4; ++i) {
    const tl_param params[] = {tl_param_integer("x", 5),
                               tl_param_integer("steps", i == 2 ? 0 : 3)};
    if (tl_program_run(s, programs[i], params, i < 2 ? 1 : 2, on_event, &events,
                       NULL)) {
      assert(*tl_session_error(s));
      if (timeout_ms > 1000)
        fprintf(stderr, "%s\n", tl_session_error(s));
      failed = 2;
    }
  }
  return tl_session_close(s, error, sizeof(error)) ? 3 : failed;
}

static uint32_t next(uint32_t *state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  return *state ^= *state << 5;
}

int main(int argc, char **argv) {
  char path[4096];
  assert(argc == 3 || argc == 5);
  snprintf(path, sizeof(path), "%s/replies", argv[1]);
  replies = load(path, &reply_bytes);
  if (argc == 3) {
    int status = use(argv[1], 10000);
    if (getenv("TEST_AGENT_HANGS"))
      sleep(2); // the thread ends and frees what is its own
    free(replies);
    return status;
  }
  int in_memory = !strcmp(argv[2], "replies");
  size_t size;
  snprintf(path, sizeof(path), "%s/%s", argv[1], argv[2]);
  uint8_t *original = load(path, &size), *mutated = malloc(size + 1);
  uint32_t state = (uint32_t)strtoul(argv[4], NULL, 10);
  int outcomes[4] = {0};
  // What a manifest is made of, so that more of the mutations still parse.
  static const char tokens[] = "0123456789-{}[]\",:\\tfn e";
  for (int i = 0; i < atoi(argv[3]); ++i) {
    memcpy(mutated, original, size);
    size_t bytes = size;
    for (uint32_t n = next(&state) % 3 + 1; n; --n) {
      size_t at = next(&state) % size;
      uint32_t kind = next(&state) % 8;
      if (kind == 0)
        mutated[at] = (uint8_t)next(&state);
      else if (kind < 3)
        mutated[at] ^= (uint8_t)(1 << next(&state) % 8);
      else if (kind < 7)
        mutated[at] = (uint8_t)tokens[next(&state) % (sizeof(tokens) - 1)];
      else if (next(&state) % 4 == 0)
        bytes = at; // truncated
    }
    if (in_memory) {
      free(replies);
      reply_bytes = bytes;
      replies = malloc(bytes + 1);
      memcpy(replies, mutated, bytes);
    } else {
      // requests.bin and setup.bin keep their declared size unless truncated.
      FILE *f = fopen(path, "wb");
      assert(f && fwrite(mutated, 1, bytes, f) == bytes && !fclose(f));
    }
    ++outcomes[use(argv[1], 20)];
  }
  if (!in_memory) {
    FILE *f = fopen(path, "wb");
    assert(f && fwrite(original, 1, size, f) == size && !fclose(f));
  }
  printf("used %d refused %d failed %d close %d\n", outcomes[0], outcomes[1],
         outcomes[2], outcomes[3]);
  free(replies);
  free(mutated);
  free(original);
  return 0;
}
