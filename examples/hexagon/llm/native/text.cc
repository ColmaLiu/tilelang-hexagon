#include "text.h"

#include <algorithm>
#include <climits>
#include <string_view>

#include "manifest.h"
#include "sha256.h"

namespace llm_native {

struct Text::Settings {
  std::vector<uint8_t> tables;
  Format format;
  int32_t bos, start, end;
  std::vector<int32_t> stops;
  int32_t max_pos;

  explicit Settings(const std::string &package_dir) {
    Document document = read_manifest(package_dir);
    const tl_json *user = model_config(tl_json_root(document.get()));
    if (!tl_json_get(user, "text"))
      invalid("this package has no tokenizer and takes token ids only. Export "
              "it with --checkpoint for text");
    max_pos = Fields(user, "user").integer("max_pos", 1, INT_MAX / 2);
    Fields fields = Fields(user, "user").object("text");
    std::string name = fields.string("format");
    if (name != "lfm2" && name != "qwen3")
      invalid("unknown chat format '" + name + "' in the package");
    format = name == "lfm2" ? LFM2 : QWEN3;
    bos = fields.integer("bos", -1, INT_MAX);
    start = fields.integer("start", 0, INT_MAX);
    end = fields.integer("end", 0, INT_MAX);
    stops = fields.integers("stops", 0, INT_MAX);
    std::string path = package_dir + "/" + fields.string("file");
    tables = read_file(path, INT_MAX);
    if (sha256_hex(tables.data(), tables.size()) != fields.string("sha256"))
      invalid(path + " is damaged. Copy the package again");
  }
};

Text::Text(const std::string &package_dir) : Text(Settings(package_dir)) {}

Text::Text(const Settings &s)
    : tokenizer_(s.tables.data(), s.tables.size()), format_(s.format),
      bos_(s.bos), start_(s.start), end_(s.end), stops_(s.stops),
      max_pos_(s.max_pos) {
  for (int32_t id : {bos_, start_, end_})
    if (id >= tokenizer_.size())
      invalid("the chat format's tokens are not in the package's tokenizer");
}

// ---- the chat formats, as engine/runtime/export_text.py checks them ----
namespace {

std::string_view strip_left(std::string_view text) {
  text.remove_prefix(std::min(text.find_first_not_of('\n'), text.size()));
  return text;
}

std::string_view strip_right(std::string_view text) {
  return text.substr(0, text.find_last_not_of('\n') + 1);
}

bool begins(std::string_view text, std::string_view with) {
  return text.substr(0, with.size()) == with;
}

bool ends(std::string_view text, std::string_view with) {
  return text.size() >= with.size() &&
         text.substr(text.size() - with.size()) == with;
}

constexpr std::string_view THINK = "<think>", THOUGHT = "</think>";

// Takes the reasoning off the front of a Qwen3 reply, and returns it.
std::string_view split_reasoning(std::string_view *content) {
  size_t first = content->find(THOUGHT);
  if (first == std::string_view::npos)
    return {};
  std::string_view reasoning = strip_right(content->substr(0, first));
  size_t open = reasoning.rfind(THINK);
  if (open != std::string_view::npos)
    reasoning.remove_prefix(open + THINK.size());
  *content =
      strip_left(content->substr(content->rfind(THOUGHT) + THOUGHT.size()));
  return strip_left(reasoning);
}

} // namespace

std::vector<int32_t> Text::encode_chat(const llm_message *messages,
                                       size_t count, bool think) const {
  std::vector<int32_t> out;
  std::string plain;
  auto special = [&](int32_t id) {
    std::vector<int32_t> ids = tokenizer_.encode(plain, false);
    out.insert(out.end(), ids.begin(), ids.end());
    plain.clear();
    if (id >= 0)
      out.push_back(id);
  };
  auto view = [&](size_t i) {
    return std::string_view(messages[i].content, messages[i].content_size);
  };

  // The question that the last replies answer. A tool's response is none.
  size_t question = count ? count - 1 : 0;
  for (size_t i = count; i-- > 0;)
    if (messages[i].role == LLM_USER && !(begins(view(i), "<tool_response>") &&
                                          ends(view(i), "</tool_response>"))) {
      question = i;
      break;
    }

  special(bos_);
  for (size_t i = 0; i < count; ++i) {
    static const char *const ROLES[] = {"system\n", "user\n", "assistant\n"};
    const int role = messages[i].role;
    if (role != LLM_SYSTEM && role != LLM_USER && role != LLM_ASSISTANT)
      invalid("message " + std::to_string(i) + " has no valid role");
    std::string_view content = view(i);
    if (format_ == LFM2 && i == 0 && role == LLM_SYSTEM && content.empty())
      continue;
    special(start_);
    plain += ROLES[role];
    if (format_ == QWEN3 && role == LLM_ASSISTANT) {
      std::string_view reasoning = split_reasoning(&content);
      if (i > question && (i + 1 == count || !reasoning.empty())) {
        plain += "<think>\n";
        plain += strip_right(reasoning);
        plain += "\n</think>\n\n";
        content = strip_left(content);
      }
    }
    plain += content;
    special(end_);
    plain += '\n';
  }
  special(start_);
  plain += "assistant\n";
  if (format_ == QWEN3 && !think)
    plain += "<think>\n\n</think>\n\n";
  special(-1);
  return out;
}

} // namespace llm_native
