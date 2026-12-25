// Errors, files and the manifest of a package.
#ifndef LLM_MANIFEST_H_
#define LLM_MANIFEST_H_

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"
#include "llm.h"

namespace llm_native {

struct Error : std::runtime_error {
  Error(llm_status status, const std::string &message)
      : std::runtime_error(message), status(status) {}
  llm_status status;
};

[[noreturn]] void invalid(const std::string &message);

// The first bytes of a file, at most `limit`.
std::vector<uint8_t> read_file(const std::string &path, size_t limit);

typedef std::unique_ptr<tl_json_document, void (*)(tl_json_document *)>
    Document;

Document read_manifest(const std::string &package_dir);

// The manifest's `user` object, if this version of the program can use it.
const tl_json *model_config(const tl_json *manifest);

// Members of an object that must be there.
class Fields {
public:
  Fields(const tl_json *object, const std::string &where)
      : object_(object), where_(where) {}

  int32_t integer(const char *key, int32_t low, int32_t high) const;
  bool boolean(const char *key) const;
  std::string string(const char *key) const;
  Fields object(const char *key) const;
  std::vector<std::string> strings(const char *key) const;
  std::vector<int32_t> integers(const char *key, int32_t low,
                                int32_t high) const;

private:
  const tl_json *array(const char *key) const;
  [[noreturn]] void bad(const char *key) const;
  const tl_json *object_;
  std::string where_;
};

} // namespace llm_native

#endif // LLM_MANIFEST_H_
