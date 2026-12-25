// A checkpoint's tokenizer from the tables of engine/runtime/export_text.py:
// added tokens, NFC, a splitting pattern and byte-level BPE. The ids are those
// of the `tokenizers` library.
#ifndef LLM_TOKENIZER_H_
#define LLM_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace llm_native {

class Tokenizer {
public:
  // Throws Error for tables that are damaged.
  Tokenizer(const uint8_t *tables, size_t size);

  // No special tokens are added. Those that the text spells become their ids
  // with `special`, and ordinary text without. Each invalid UTF-8 sequence
  // counts as U+FFFD.
  std::vector<int32_t> encode(std::string_view text, bool special) const;

  // The bytes of an id, empty for a special token and an unknown id. They need
  // not be whole characters.
  std::string_view bytes(int32_t id) const;

  int32_t size() const { return int32_t(offsets_.size() - 1); }

private:
  struct Added {
    int32_t id;
    uint32_t flags;
  };
  struct Node { // of a trie of the added tokens' bytes
    uint8_t byte;
    int32_t added, child, sibling; // -1 for none
  };
  struct Trie {
    std::vector<Node> nodes;
    int32_t first[256];
    void insert(std::string_view text, int32_t added);
    int32_t longest(std::string_view text, size_t at, size_t *size) const;
  };
  struct Merge {
    uint64_t pair;
    uint32_t rank;
    int32_t id;
  };
  struct Decomposition {
    uint32_t from, start, count;
  };
  struct Composition {
    uint64_t pair;
    uint32_t to;
  };
  struct Work; // reused memory of one encode

  template <typename Plain>
  void split_added(const Trie &trie, std::string_view text, bool special,
                   std::vector<int32_t> &out, const Plain &plain) const;
  void encode_segment(std::string_view text, bool special, Work &work,
                      std::vector<int32_t> &out) const;
  void encode_plain(std::string_view text, Work &work,
                    std::vector<int32_t> &out) const;
  void merge_piece(std::string_view piece, Work &work,
                   std::vector<int32_t> &out) const;
  const Merge *find_merge(int32_t left, int32_t right) const;
  uint8_t combining_class(uint32_t c) const;
  std::string normalize(std::string_view text) const;
  void add_merges(const std::vector<uint32_t> &merges);

  uint32_t max_digits_ = 1;
  bool nfc_ = false;
  std::vector<uint32_t> offsets_;
  std::string data_;
  std::vector<uint32_t> byte_ids_;
  std::vector<Merge> merges_; // a hash table with linear probing
  int merge_shift_ = 0;
  std::vector<Added> added_;
  Trie raw_, normalized_;
  std::vector<uint8_t> classes_; // of every code point
  std::vector<uint32_t> combining_;
  std::vector<Decomposition> decompositions_;
  std::vector<uint32_t> decomposed_;
  std::vector<Composition> compositions_;
};

// Text as its ids arrive. A character whose bytes are split between ids waits
// for the rest.
class Detokenizer {
public:
  explicit Detokenizer(const Tokenizer &tokenizer) : tokenizer_(tokenizer) {}
  // What the ids add to the text.
  std::string add(const int32_t *ids, size_t count);
  // The end of the text: U+FFFD for bytes that still wait.
  std::string finish();

private:
  const Tokenizer &tokenizer_;
  std::string waiting_;
};

} // namespace llm_native

#endif // LLM_TOKENIZER_H_
