#include "manifest.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace llm_native {
namespace {

constexpr int VERSION = 1; // engine/runtime/export.py

} // namespace

void invalid(const std::string &message) { throw Error(LLM_INVALID, message); }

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

Document read_manifest(const std::string &package_dir) {
  char error[1200];
  std::vector<uint8_t> manifest =
      read_file(package_dir + "/manifest.json", 1 << 30);
  Document document(
      tl_json_parse(reinterpret_cast<const char *>(manifest.data()),
                    manifest.size(), error, sizeof(error)),
      tl_json_free);
  if (!document)
    invalid(std::string("manifest.json: ") + error);
  return document;
}

const tl_json *model_config(const tl_json *manifest) {
  const tl_json *user = tl_json_get(manifest, "user");
  if (std::strcmp(tl_json_string(tl_json_get(user, "kind"), ""), "llm"))
    invalid("this package holds no language model");
  if (tl_json_integer(tl_json_get(user, "version"), -1) != VERSION)
    invalid("the package was exported for another version of this program. "
            "Export it again");
  return user;
}

int32_t Fields::integer(const char *key, int32_t low, int32_t high) const {
  int64_t got = tl_json_integer(tl_json_get(object_, key), INT64_MIN);
  if (got < low || got > high)
    bad(key);
  return int32_t(got);
}

bool Fields::boolean(const char *key) const {
  int got = tl_json_boolean(tl_json_get(object_, key), -1);
  if (got < 0)
    bad(key);
  return got;
}

std::string Fields::string(const char *key) const {
  const char *got = tl_json_string(tl_json_get(object_, key), nullptr);
  if (!got)
    bad(key);
  return got;
}

Fields Fields::object(const char *key) const {
  return Fields(tl_json_get(object_, key), where_ + "." + key);
}

const tl_json *Fields::array(const char *key) const {
  const tl_json *array = tl_json_get(object_, key);
  if (tl_json_typeof(array) != TL_JSON_ARRAY)
    bad(key);
  return array;
}

std::vector<std::string> Fields::strings(const char *key) const {
  std::vector<std::string> out;
  for (const tl_json *v = tl_json_first(array(key)); v; v = tl_json_next(v)) {
    const char *name = tl_json_string(v, nullptr);
    if (!name)
      bad(key);
    out.push_back(name);
  }
  return out;
}

std::vector<int32_t> Fields::integers(const char *key, int32_t low,
                                      int32_t high) const {
  std::vector<int32_t> out;
  for (const tl_json *v = tl_json_first(array(key)); v; v = tl_json_next(v)) {
    int64_t got = tl_json_integer(v, INT64_MIN);
    if (got < low || got > high)
      bad(key);
    out.push_back(int32_t(got));
  }
  return out;
}

void Fields::bad(const char *key) const {
  invalid("the package's manifest has no valid " + where_ + "." + key);
}

} // namespace llm_native
