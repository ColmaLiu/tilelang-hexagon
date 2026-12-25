// The text side of a package: its tokenizer and its model's chat format.
#ifndef LLM_TEXT_H_
#define LLM_TEXT_H_

#include <string>
#include <vector>

#include "llm.h"
#include "tokenizer.h"

namespace llm_native {

class Text {
public:
  explicit Text(const std::string &package_dir);

  const Tokenizer &tokenizer() const { return tokenizer_; }
  const std::vector<int32_t> &stops() const { return stops_; }
  int32_t max_pos() const { return max_pos_; }

  // The conversation and the start of the reply. What the messages say is
  // ordinary text, also when it spells a special token.
  std::vector<int32_t> encode_chat(const llm_message *messages, size_t count,
                                   bool think) const;

private:
  struct Settings;
  explicit Text(const Settings &settings);

  Tokenizer tokenizer_;
  enum Format { LFM2, QWEN3 } format_;
  int32_t bos_, start_, end_; // bos_ is -1 without one
  std::vector<int32_t> stops_;
  int32_t max_pos_;
};

} // namespace llm_native

#endif // LLM_TEXT_H_
