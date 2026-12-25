#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstring>

#include "manifest.h"

namespace llm_native {
namespace {

// engine/runtime/export_text.py
constexpr uint32_t MAGIC = 0x4B544C54, VERSION = 1;
constexpr uint8_t LETTER = 1, NUMBER = 2, SPACE = 4, WORD = 8, UNSTABLE = 16;
constexpr uint32_t SPECIAL = 1, LSTRIP = 2, RSTRIP = 4, SINGLE_WORD = 8,
                   NORMALIZED = 16;

constexpr uint32_t CODE_POINTS = 0x110000, REPLACEMENT = 0xFFFD;
constexpr uint64_t NO_PAIR = ~uint64_t(0);

// Hangul syllables compose by arithmetic (The Unicode Standard, section 3.12).
constexpr uint32_t S_BASE = 0xAC00, L_BASE = 0x1100, V_BASE = 0x1161,
                   T_BASE = 0x11A7, L_COUNT = 19, V_COUNT = 21, T_COUNT = 28,
                   S_COUNT = L_COUNT * V_COUNT * T_COUNT;

void require(bool condition) {
  if (!condition)
    invalid("the package's tokenizer is damaged. Export it again");
}

uint64_t pair_of(uint32_t first, uint32_t second) {
  return uint64_t(first) << 32 | second;
}

bool is_scalar(uint32_t c) {
  return c < CODE_POINTS && (c < 0xD800 || c >= 0xE000);
}

// ---- UTF-8 ----
struct Char {
  uint32_t code;
  uint32_t size;
  bool valid; // otherwise `size` bytes that begin no character, as U+FFFD
};

// The character at `at`. An invalid sequence is as long as it could have been
// the start of a character, as in Python's errors="replace".
Char read_char(std::string_view text, size_t at) {
  auto byte = [&](size_t i) -> uint32_t {
    return i < text.size() ? uint8_t(text[i]) : 0;
  };
  uint32_t lead = byte(at);
  if (lead < 0x80)
    return {lead, 1, true};
  uint32_t more = lead >= 0xC2 && lead < 0xE0   ? 1
                  : lead >= 0xE0 && lead < 0xF0 ? 2
                  : lead >= 0xF0 && lead < 0xF5 ? 3
                                                : 0;
  if (!more)
    return {REPLACEMENT, 1, false};
  uint32_t low = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
  uint32_t high = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
  uint32_t code = lead & (0x3F >> more);
  for (uint32_t i = 1; i <= more; ++i, low = 0x80, high = 0xBF) {
    uint32_t next = byte(at + i);
    if (next < low || next > high)
      return {REPLACEMENT, i, false};
    code = code << 6 | (next & 0x3F);
  }
  return {code, 1 + more, true};
}

void append_char(std::string &out, uint32_t c) {
  if (c < 0x80) {
    out += char(c);
    return;
  }
  int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
  out += char((0xF0 << (3 - more) & 0xFF) | c >> 6 * more);
  while (more--)
    out += char(0x80 | (c >> 6 * more & 0x3F));
}

bool is_valid(std::string_view text) {
  for (size_t at = 0; at < text.size();) {
    Char c = read_char(text, at);
    if (!c.valid)
      return false;
    at += c.size;
  }
  return true;
}

std::string replace_invalid(std::string_view text) {
  std::string out;
  for (size_t at = 0; at < text.size();) {
    Char c = read_char(text, at);
    append_char(out, c.code);
    at += c.size;
  }
  return out;
}

// ---- the splitting pattern ----
struct Position {
  uint32_t code;
  uint32_t at; // in the bytes
  uint8_t kind;
};

// The end of the piece that starts at i, by the first alternative that matches:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   [^\r\n\p{L}\p{N}]?\p{L}+
//   \p{N}, or \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The last element of `text` is a sentinel of no kind and code 0.
size_t piece_end(const std::vector<Position> &text, size_t i,
                 uint32_t max_digits) {
  size_t n = text.size() - 1;
  auto kind = [&](size_t j) { return text[j].kind; };
  auto newline = [&](size_t j) {
    return text[j].code == '\n' || text[j].code == '\r';
  };
  auto other = [&](size_t j) {
    return j < n && !(kind(j) & (LETTER | NUMBER | SPACE));
  };
  auto lower = [&](size_t j) {
    uint32_t c = text[j].code;
    // U+017F, the long s, folds to s.
    return c == 0x17F ? 's' : c < 0x80 ? c | 0x20 : 0;
  };

  if (text[i].code == '\'' && i + 1 < n) {
    uint32_t first = lower(i + 1), second = i + 2 < n ? lower(i + 2) : 0;
    if (first == 's' || first == 't' || first == 'm' || first == 'd')
      return i + 2;
    if ((first == 'r' && second == 'e') || (first == 'v' && second == 'e') ||
        (first == 'l' && second == 'l'))
      return i + 3;
  }

  size_t j = i;
  if (!(kind(i) & (LETTER | NUMBER)) && !newline(i))
    ++j;
  if (kind(j) & LETTER) {
    while (kind(j) & LETTER)
      ++j;
    return j;
  }

  if (kind(i) & NUMBER) {
    for (j = i; (kind(j) & NUMBER) && j - i < max_digits;)
      ++j;
    return j;
  }

  j = i + (text[i].code == ' ');
  if (other(j)) {
    while (other(j))
      ++j;
    while (newline(j))
      ++j;
    return j;
  }

  size_t after_newline = 0;
  for (j = i; kind(j) & SPACE; ++j)
    if (newline(j))
      after_newline = j + 1;
  if (after_newline)
    return after_newline;
  return j == n || j == i + 1 ? j : j - 1;
}

} // namespace

// ---- loading ----
Tokenizer::Tokenizer(const uint8_t *tables, size_t size) {
  size_t at = 0;
  auto numbers = [&](uint64_t count) {
    require(count <= (size - at) / 4);
    std::vector<uint32_t> out(count);
    if (count)
      std::memcpy(out.data(), tables + at, count * 4);
    at += count * 4;
    return out;
  };
  const std::vector<uint32_t> head = numbers(13);
  require(head[0] == MAGIC && head[1] == VERSION);
  max_digits_ = head[2];
  nfc_ = head[3];
  const uint64_t ids = head[4];
  require(max_digits_ && ids && ids < INT_MAX && head[12] <= INT_MAX);

  offsets_ = numbers(ids + 1);
  byte_ids_ = numbers(256);
  const std::vector<uint32_t> merges = numbers(uint64_t(head[5]) * 3);
  const std::vector<uint32_t> added = numbers(uint64_t(head[6]) * 4);
  const std::vector<uint32_t> class_runs = numbers(uint64_t(head[7]) * 2);
  combining_ = numbers(uint64_t(head[8]) * 2);
  const std::vector<uint32_t> decompositions = numbers(uint64_t(head[9]) * 3);
  decomposed_ = numbers(head[10]);
  const std::vector<uint32_t> compositions = numbers(uint64_t(head[11]) * 3);
  require(size - at == head[12]);
  data_.assign(reinterpret_cast<const char *>(tables) + at, size - at);

  auto known = [&](uint32_t id) { return id < ids; };
  require(std::is_sorted(offsets_.begin(), offsets_.end()) &&
          offsets_.back() <= data_.size() &&
          std::all_of(byte_ids_.begin(), byte_ids_.end(), known) &&
          std::all_of(merges.begin(), merges.end(), known));
  add_merges(merges);

  for (Trie *trie : {&raw_, &normalized_})
    std::fill(std::begin(trie->first), std::end(trie->first), -1);
  for (size_t i = 0; i < added.size(); i += 4) {
    uint32_t start = added[i + 2], count = added[i + 3];
    require(known(added[i]) && count && start <= data_.size() &&
            count <= data_.size() - start);
    std::string_view text = std::string_view(data_).substr(start, count);
    require(is_valid(text));
    (added[i + 1] & NORMALIZED ? normalized_ : raw_)
        .insert(text, int32_t(added_.size()));
    added_.push_back({int32_t(added[i]), added[i + 1]});
  }

  auto check_runs = [](const std::vector<uint32_t> &runs) {
    require(runs.size() >= 2 && runs[0] == 0);
    for (size_t i = 0; i < runs.size(); i += 2)
      require(runs[i] < CODE_POINTS && runs[i + 1] <= 255 &&
              (!i || runs[i] > runs[i - 2]));
  };
  check_runs(class_runs);
  classes_.resize(CODE_POINTS);
  for (size_t i = 0; i < class_runs.size(); i += 2)
    std::fill(classes_.begin() + class_runs[i],
              i + 2 < class_runs.size() ? classes_.begin() + class_runs[i + 2]
                                        : classes_.end(),
              uint8_t(class_runs[i + 1]));
  if (!nfc_)
    return;

  check_runs(combining_);
  require(std::all_of(decomposed_.begin(), decomposed_.end(), is_scalar));
  for (size_t i = 0; i < decompositions.size(); i += 3) {
    Decomposition d = {decompositions[i], decompositions[i + 1],
                       decompositions[i + 2]};
    // No character has more than four.
    require((decompositions_.empty() || d.from > decompositions_.back().from) &&
            d.count && d.count <= 4 && d.start <= decomposed_.size() &&
            d.count <= decomposed_.size() - d.start);
    decompositions_.push_back(d);
  }
  for (size_t i = 0; i < compositions.size(); i += 3) {
    Composition c = {pair_of(compositions[i], compositions[i + 1]),
                     compositions[i + 2]};
    require((compositions_.empty() || c.pair > compositions_.back().pair) &&
            is_scalar(c.to));
    compositions_.push_back(c);
  }
}

void Tokenizer::add_merges(const std::vector<uint32_t> &merges) {
  int bits = 4;
  while (size_t(1) << bits < merges.size() / 2) // at most two thirds full
    ++bits;
  merge_shift_ = 64 - bits;
  merges_.assign(size_t(1) << bits, {NO_PAIR, 0, 0});
  for (size_t i = 0; i < merges.size(); i += 3) {
    const Merge *slot = find_merge(int32_t(merges[i]), int32_t(merges[i + 1]));
    // A pair that comes twice has its last rank, as in `tokenizers`.
    merges_[size_t(slot - merges_.data())] = {pair_of(merges[i], merges[i + 1]),
                                              uint32_t(i / 3),
                                              int32_t(merges[i + 2])};
  }
}

// The entry of the pair, or the free one where it would be.
const Tokenizer::Merge *Tokenizer::find_merge(int32_t left,
                                              int32_t right) const {
  uint64_t pair = pair_of(uint32_t(left), uint32_t(right));
  size_t mask = merges_.size() - 1;
  size_t at = (pair ^ pair >> 29) * 0x9E3779B97F4A7C15u >> merge_shift_;
  while (merges_[at].pair != pair && merges_[at].pair != NO_PAIR)
    at = (at + 1) & mask;
  return &merges_[at];
}

// ---- added tokens ----
void Tokenizer::Trie::insert(std::string_view text, int32_t added) {
  int32_t node = -1;
  for (char c : text) {
    uint8_t byte = uint8_t(c);
    int32_t head = node < 0 ? first[byte] : nodes[size_t(node)].child;
    int32_t next = head;
    while (next >= 0 && nodes[size_t(next)].byte != byte)
      next = nodes[size_t(next)].sibling;
    if (next < 0) {
      next = int32_t(nodes.size());
      nodes.push_back({byte, -1, -1, node < 0 ? -1 : head});
      (node < 0 ? first[byte] : nodes[size_t(node)].child) = next;
    }
    node = next;
  }
  nodes[size_t(node)].added = added;
}

// The longest added token at `at`, or -1.
int32_t Tokenizer::Trie::longest(std::string_view text, size_t at,
                                 size_t *size) const {
  int32_t found = -1, node = first[uint8_t(text[at])];
  for (size_t i = at + 1; node >= 0; ++i) {
    const Node &here = nodes[size_t(node)];
    if (here.added >= 0) {
      found = here.added;
      *size = i - at;
    }
    if (i == text.size())
      break;
    node = here.child;
    while (node >= 0 && nodes[size_t(node)].byte != uint8_t(text[i]))
      node = nodes[size_t(node)].sibling;
  }
  return found;
}

// Appends the ids of the added tokens in `text`, and calls plain() for the
// text between them. The rules are those of `tokenizers`: a token that is
// found but not used still hides the ones that overlap it.
template <typename Plain>
void Tokenizer::split_added(const Trie &trie, std::string_view text,
                            bool special, std::vector<int32_t> &out,
                            const Plain &plain) const {
  auto kind = [&](size_t at) { return classes_[read_char(text, at).code]; };
  auto before = [&](size_t at) { // the start of the character that ends here
    do
      --at;
    while ((uint8_t(text[at]) & 0xC0) == 0x80);
    return at;
  };
  size_t done = 0;
  for (size_t at = 0; !trie.nodes.empty() && at < text.size();) {
    size_t size = 0;
    int32_t found = trie.longest(text, at, &size);
    if (found < 0) {
      ++at;
      continue;
    }
    size_t start = at, end = at + size;
    at = end;
    const Added &token = added_[size_t(found)];
    if (!special && token.flags & SPECIAL)
      continue;
    if (token.flags & SINGLE_WORD &&
        ((start > 0 && kind(before(start)) & WORD) ||
         (end < text.size() && kind(end) & WORD)))
      continue;
    if (token.flags & LSTRIP)
      while (start > done && kind(before(start)) & SPACE)
        start = before(start);
    if (token.flags & RSTRIP)
      while (end < text.size() && kind(end) & SPACE)
        end += read_char(text, end).size;
    if (start > done)
      plain(text.substr(done, start - done));
    out.push_back(token.id);
    done = end;
  }
  if (done < text.size())
    plain(text.substr(done));
}

// ---- NFC ----
uint8_t Tokenizer::combining_class(uint32_t c) const {
  size_t low = 0, high = combining_.size() / 2;
  while (high - low > 1) {
    size_t middle = (low + high) / 2;
    (combining_[middle * 2] <= c ? low : high) = middle;
  }
  return uint8_t(combining_[low * 2 + 1]);
}

std::string Tokenizer::normalize(std::string_view text) const {
  struct Mark {
    uint32_t code;
    uint8_t order;
  };
  std::vector<Mark> chars;
  chars.reserve(text.size());
  auto add = [&](uint32_t c) {
    chars.push_back(
        {c, classes_[c] & UNSTABLE ? combining_class(c) : uint8_t(0)});
  };
  for (size_t at = 0; at < text.size();) {
    Char c = read_char(text, at);
    at += c.size;
    uint32_t s = c.code - S_BASE;
    if (s < S_COUNT) {
      add(L_BASE + s / (V_COUNT * T_COUNT));
      add(V_BASE + s % (V_COUNT * T_COUNT) / T_COUNT);
      if (s % T_COUNT)
        add(T_BASE + s % T_COUNT);
      continue;
    }
    auto d = std::lower_bound(
        decompositions_.begin(), decompositions_.end(), c.code,
        [](const Decomposition &d, uint32_t code) { return d.from < code; });
    if (d == decompositions_.end() || d->from != c.code)
      add(c.code);
    else
      for (uint32_t i = 0; i < d->count; ++i)
        add(decomposed_[d->start + i]);
  }

  for (auto at = chars.begin(); at != chars.end();) {
    auto end = at + 1;
    if (at->order) {
      end =
          std::find_if(at, chars.end(), [](const Mark &m) { return !m.order; });
      std::stable_sort(at, end, [](const Mark &a, const Mark &b) {
        return a.order < b.order;
      });
    }
    at = end;
  }

  auto compose = [&](uint32_t a, uint32_t b) -> uint32_t { // 0 for none
    if (a - L_BASE < L_COUNT && b - V_BASE < V_COUNT)
      return S_BASE + ((a - L_BASE) * V_COUNT + b - V_BASE) * T_COUNT;
    if (a - S_BASE < S_COUNT && (a - S_BASE) % T_COUNT == 0 && b > T_BASE &&
        b < T_BASE + T_COUNT)
      return a + b - T_BASE;
    uint64_t pair = pair_of(a, b);
    auto c = std::lower_bound(
        compositions_.begin(), compositions_.end(), pair,
        [](const Composition &c, uint64_t pair) { return c.pair < pair; });
    return c != compositions_.end() && c->pair == pair ? c->to : 0;
  };
  // Each character joins the last one of class 0, unless one between them has
  // the same class or a higher one.
  size_t kept = 0, starter = SIZE_MAX;
  for (const Mark mark : chars) {
    if (starter != SIZE_MAX &&
        (kept == starter + 1 || chars[kept - 1].order < mark.order)) {
      if (uint32_t joined = compose(chars[starter].code, mark.code)) {
        chars[starter].code = joined;
        continue;
      }
    }
    if (!mark.order)
      starter = kept;
    chars[kept++] = mark;
  }
  std::string out;
  out.reserve(text.size());
  for (size_t i = 0; i < kept; ++i)
    append_char(out, chars[i].code);
  return out;
}

// ---- BPE ----
struct Tokenizer::Work {
  struct Symbol {
    int32_t id; // -1 once it is part of the one before
    int32_t previous, next;
  };
  struct Candidate {
    uint32_t rank;
    int32_t at, id;
    bool operator<(const Candidate &other) const { // the top is the lowest
      return rank != other.rank ? rank > other.rank : at > other.at;
    }
  };
  std::vector<Position> text;
  std::vector<Symbol> symbols;
  std::vector<Candidate> queue;
};

void Tokenizer::merge_piece(std::string_view piece, Work &work,
                            std::vector<int32_t> &out) const {
  auto &symbols = work.symbols;
  auto &queue = work.queue;
  int32_t n = int32_t(piece.size());
  symbols.clear();
  queue.clear();
  for (int32_t i = 0; i < n; ++i)
    symbols.push_back({int32_t(byte_ids_[uint8_t(piece[size_t(i)])]), i - 1,
                       i + 1 < n ? i + 1 : -1});
  auto candidate = [&](int32_t at) { // the merge with the next symbol
    const Work::Symbol &left = symbols[size_t(at)];
    const Merge *merge = find_merge(left.id, symbols[size_t(left.next)].id);
    if (merge->pair == NO_PAIR)
      return false;
    queue.push_back({merge->rank, at, merge->id});
    return true;
  };
  for (int32_t i = 0; i + 1 < n; ++i)
    candidate(i);
  std::make_heap(queue.begin(), queue.end());

  while (!queue.empty()) {
    std::pop_heap(queue.begin(), queue.end());
    const Work::Candidate best = queue.back();
    queue.pop_back();
    Work::Symbol &left = symbols[size_t(best.at)];
    if (left.id < 0 || left.next < 0)
      continue;
    Work::Symbol &right = symbols[size_t(left.next)];
    // The symbols may have changed since. As in `tokenizers`, the result counts
    // and not the rank.
    const Merge *merge = find_merge(left.id, right.id);
    if (merge->pair == NO_PAIR || merge->id != best.id)
      continue;
    left.id = best.id;
    right.id = -1;
    left.next = right.next;
    if (left.next >= 0) {
      symbols[size_t(left.next)].previous = best.at;
      if (candidate(best.at))
        std::push_heap(queue.begin(), queue.end());
    }
    if (left.previous >= 0 && candidate(left.previous))
      std::push_heap(queue.begin(), queue.end());
  }
  for (int32_t i = 0; i >= 0; i = symbols[size_t(i)].next)
    out.push_back(symbols[size_t(i)].id);
}

// ---- text to ids ----
void Tokenizer::encode_plain(std::string_view text, Work &work,
                             std::vector<int32_t> &out) const {
  auto &positions = work.text;
  positions.clear();
  for (size_t at = 0; at < text.size();) {
    Char c = read_char(text, at);
    positions.push_back({c.code, uint32_t(at), classes_[c.code]});
    at += c.size;
  }
  positions.push_back({0, uint32_t(text.size()), 0});
  for (size_t i = 0; i + 1 < positions.size();) {
    size_t end = piece_end(positions, i, max_digits_);
    uint32_t start = positions[i].at;
    merge_piece(text.substr(start, positions[end].at - start), work, out);
    i = end;
  }
}

void Tokenizer::encode_segment(std::string_view text, bool special, Work &work,
                               std::vector<int32_t> &out) const {
  std::string changed;
  if (nfc_)
    for (size_t at = 0; at < text.size();) {
      Char c = read_char(text, at);
      at += c.size;
      if (classes_[c.code] & UNSTABLE) {
        changed = normalize(text);
        text = changed;
        break;
      }
    }
  split_added(normalized_, text, special, out,
              [&](std::string_view plain) { encode_plain(plain, work, out); });
}

std::vector<int32_t> Tokenizer::encode(std::string_view text,
                                       bool special) const {
  // NFC adds at most two characters to one.
  if (text.size() > INT_MAX / 16)
    invalid("the text is too long");
  std::string replaced;
  if (!is_valid(text)) {
    replaced = replace_invalid(text);
    text = replaced;
  }
  std::vector<int32_t> out;
  Work work;
  split_added(raw_, text, special, out, [&](std::string_view segment) {
    encode_segment(segment, special, work, out);
  });
  return out;
}

// ---- ids to text ----
std::string_view Tokenizer::bytes(int32_t id) const {
  if (id < 0 || id >= size())
    return {};
  size_t start = offsets_[size_t(id)], end = offsets_[size_t(id) + 1];
  return std::string_view(data_).substr(start, end - start);
}

std::string Detokenizer::add(const int32_t *ids, size_t count) {
  for (size_t i = 0; i < count; ++i)
    waiting_ += tokenizer_.bytes(ids[i]);
  std::string out;
  size_t last = 0, shown = 0;
  uint32_t code = 0;
  for (size_t at = 0; at < waiting_.size();) {
    Char c = read_char(waiting_, at);
    last = at;
    shown = out.size();
    code = c.code;
    append_char(out, code);
    at += c.size;
  }
  // The end may be the start of a character. A U+FFFD that is whole waits as
  // well, as in the Python Detokenizer.
  if (code == REPLACEMENT) {
    out.resize(shown);
    waiting_.erase(0, last);
  } else {
    waiting_.clear();
  }
  return out;
}

std::string Detokenizer::finish() {
  std::string out;
  if (!waiting_.empty())
    append_char(out, REPLACEMENT);
  waiting_.clear();
  return out;
}

} // namespace llm_native
