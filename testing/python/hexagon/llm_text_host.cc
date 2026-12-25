// Runs commands from stdin on the text functions of llm.h, for the package or
// the tokenizer.bin of the first argument. Numbers are little-endian int32,
// and strings follow their size in bytes.
//
//   'e' special string                -> count ids
//   'c' think count (role string)...  -> count ids
//   'd' count ids                     -> the strings of a stream that gets one
//                                        id at a time, then its finish()
//   'D' count ids                     -> the strings of a stream that gets
//                                        them at once, then its finish()
// `time N` as further arguments encodes stdin N times and prints the
// milliseconds of loading and of one encoding.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "llm.h"
#include "manifest.h"
#include "tokenizer.h"

namespace {

int32_t get() {
  int32_t value = 0;
  if (std::fread(&value, 4, 1, stdin) != 1)
    std::exit(3);
  return value;
}

std::string get_string() {
  std::string out(size_t(get()), '\0');
  if (std::fread(&out[0], 1, out.size(), stdin) != out.size())
    std::exit(3);
  return out;
}

void put(const std::vector<int32_t> &ids) {
  int32_t count = int32_t(ids.size());
  std::fwrite(&count, 4, 1, stdout);
  if (count)
    std::fwrite(ids.data(), 4, ids.size(), stdout);
}

void put(const char *text, size_t size) {
  int32_t count = text ? int32_t(size) : -1;
  std::fwrite(&count, 4, 1, stdout);
  if (text)
    std::fwrite(text, 1, size, stdout);
}

template <typename Call> std::vector<int32_t> ids_of(const Call &call) {
  int64_t size = call(nullptr, 0);
  if (size < 0)
    return {-1};
  std::vector<int32_t> out(size_t(size), -1);
  // One call that is cut short, and one that is not.
  if (call(out.data(), out.size() / 2) != size ||
      call(out.data(), out.size()) != size)
    std::abort();
  return out;
}

double now() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int measure(const char *path, int repeat) {
  double start = now();
  std::vector<uint8_t> tables = llm_native::read_file(path, 1 << 30);
  llm_native::Tokenizer tokenizer(tables.data(), tables.size());
  double loaded = now();
  std::string text;
  char buffer[4096];
  while (size_t size = std::fread(buffer, 1, sizeof(buffer), stdin))
    text.append(buffer, size);
  size_t count = 0;
  double encode = now();
  for (int i = 0; i < repeat; ++i)
    count = tokenizer.encode(text, true).size();
  std::printf("%.3f %.3f %zu\n", loaded - start, (now() - encode) / repeat,
              count);
  return 0;
}

// A tokenizer.bin that may be damaged: an error or some ids, but no crash.
int try_tables(const char *path) {
  try {
    std::vector<uint8_t> tables = llm_native::read_file(path, 1 << 30);
    // A copy of the exact size, for the address sanitizer.
    std::unique_ptr<uint8_t[]> copy(new uint8_t[tables.size()]);
    if (!tables.empty())
      std::memcpy(copy.get(), tables.data(), tables.size());
    llm_native::Tokenizer tokenizer(copy.get(), tables.size());
    std::string text = get_string();
    for (bool special : {false, true}) {
      std::vector<int32_t> ids = tokenizer.encode(text, special);
      llm_native::Detokenizer stream(tokenizer);
      stream.add(ids.data(), ids.size());
      stream.finish();
    }
    std::puts("ok");
  } catch (const llm_native::Error &error) {
    std::puts(error.what());
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 4 && !std::strcmp(argv[2], "time"))
    return measure(argv[1], std::atoi(argv[3]));
  if (argc == 3 && !std::strcmp(argv[2], "try"))
    return try_tables(argv[1]);
  char error[600];
  llm_text *text = llm_text_open(argv[1], error, sizeof(error));
  if (!text) {
    std::puts(error);
    return 1;
  }
  for (int command; (command = std::getchar()) != EOF;) {
    if (command == 'e') {
      int special = get();
      std::string data = get_string();
      put(ids_of([&](int32_t *ids, size_t capacity) {
        return llm_encode(text, data.data(), data.size(), special, ids,
                          capacity);
      }));
    } else if (command == 'c') {
      int think = get();
      std::vector<int> roles;
      roles.resize(size_t(get()));
      std::vector<std::string> contents;
      for (int &role : roles) {
        role = get();
        contents.push_back(get_string());
      }
      std::vector<llm_message> messages;
      for (size_t i = 0; i < roles.size(); ++i)
        messages.push_back({roles[i], contents[i].data(), contents[i].size()});
      put(ids_of([&](int32_t *ids, size_t capacity) {
        return llm_encode_chat(text, messages.data(), messages.size(), think,
                               ids, capacity);
      }));
    } else {
      std::vector<int32_t> ids;
      ids.resize(size_t(get()));
      for (int32_t &id : ids)
        id = get();
      llm_text_stream *stream = llm_text_stream_open(text);
      size_t size = 0;
      for (size_t i = 0; command == 'd' && i < ids.size(); ++i) {
        const char *added = llm_text_stream_add(stream, &ids[i], 1, &size);
        put(added, size);
      }
      if (command == 'D') {
        const char *added =
            llm_text_stream_add(stream, ids.data(), ids.size(), &size);
        put(added, size);
      }
      const char *rest = llm_text_stream_finish(stream, &size);
      put(rest, size);
      llm_text_stream_close(stream);
    }
  }
  llm_text_close(text);
  return 0;
}
