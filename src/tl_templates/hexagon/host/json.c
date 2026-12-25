#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_DEPTH = 64, NODES_PER_BLOCK = 512, FEW_KEYS = 16 };

struct tl_json {
  tl_json_type type;
  const char *key;
  const char *string;
  int64_t integer; // also a boolean, and a container's length
  tl_json *first, *next;
};

struct block {
  struct block *previous;
  size_t used;
  tl_json nodes[NODES_PER_BLOCK];
};

struct tl_json_document {
  char *text; // strings are decoded in place
  struct block *blocks;
  tl_json *root;
};

struct parser {
  tl_json_document *document;
  char *start, *at, *end;
  const char *problem;
};

static int fail(struct parser *p, const char *problem) {
  if (!p->problem)
    p->problem = problem;
  return -1;
}

static void skip_spaces(struct parser *p) {
  while (p->at < p->end &&
         (*p->at == ' ' || *p->at == '\n' || *p->at == '\r' || *p->at == '\t'))
    ++p->at;
}

// Consume `c` after spaces, if it is next.
static int take(struct parser *p, char c) {
  skip_spaces(p);
  if (p->at == p->end || *p->at != c)
    return 0;
  ++p->at;
  return 1;
}

static tl_json *new_node(struct parser *p) {
  struct block *block = p->document->blocks;
  if (!block || block->used == NODES_PER_BLOCK) {
    block = (struct block *)calloc(1, sizeof(*block));
    if (!block) {
      fail(p, "out of memory");
      return NULL;
    }
    block->previous = p->document->blocks;
    p->document->blocks = block;
  }
  return &block->nodes[block->used++];
}

// The text after an opening quote, decoded in place: it never grows, and its
// terminator fits where the closing quote was.
static const char *parse_string(struct parser *p) {
  char *out = p->at;
  const char *string = out;
  while (p->at < p->end) {
    char c = *p->at++;
    if (c == '"') {
      *out = 0;
      return string;
    }
    if ((unsigned char)c < 0x20) {
      fail(p, "a control character in a string");
      return NULL;
    }
    if (c == '\\') {
      if (p->at == p->end)
        break;
      c = *p->at++;
      if (c != '"' && c != '\\' && c != '/') {
        fail(p, "an unsupported escape in a string");
        return NULL;
      }
    }
    *out++ = c;
  }
  fail(p, "a string without its closing quote");
  return NULL;
}

static int parse_integer(struct parser *p, int64_t *value) {
  int negative = *p->at == '-';
  p->at += negative;
  const char *digits = p->at;
  // Accumulate below zero, where int64 has one more value.
  int64_t total = 0;
  for (; p->at < p->end && *p->at >= '0' && *p->at <= '9'; ++p->at) {
    int digit = *p->at - '0';
    if (total < (INT64_MIN + digit) / 10)
      return fail(p, "an integer outside 64 bits");
    total = total * 10 - digit;
  }
  if (p->at == digits)
    return fail(p, "an unexpected character");
  if (*digits == '0' && p->at - digits > 1)
    return fail(p, "an integer with a leading zero");
  if (p->at < p->end && (*p->at == '.' || *p->at == 'e' || *p->at == 'E'))
    return fail(p, "a number that is not an integer");
  if (!negative && total == INT64_MIN)
    return fail(p, "an integer outside 64 bits");
  *value = negative ? total : -total;
  return 0;
}

static int compare_keys(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int check_keys(struct parser *p, const tl_json *object) {
  if (object->integer <= FEW_KEYS) {
    for (const tl_json *a = object->first; a; a = a->next)
      for (const tl_json *b = a->next; b; b = b->next)
        if (!strcmp(a->key, b->key))
          return fail(p, "a duplicate key in an object");
    return 0;
  }
  size_t count = (size_t)object->integer, i = 0;
  const char **keys = (const char **)malloc(count * sizeof(*keys));
  if (!keys)
    return fail(p, "out of memory");
  for (const tl_json *member = object->first; member; member = member->next)
    keys[i++] = member->key;
  qsort(keys, count, sizeof(*keys), compare_keys);
  int duplicate = 0;
  for (i = 1; i < count; ++i)
    duplicate |= !strcmp(keys[i - 1], keys[i]);
  free(keys);
  return duplicate ? fail(p, "a duplicate key in an object") : 0;
}

static tl_json *parse_value(struct parser *p, int depth);

static int parse_members(struct parser *p, tl_json *node, int depth) {
  int object = node->type == TL_JSON_OBJECT;
  char close = object ? '}' : ']';
  tl_json **tail = &node->first;
  if (depth == MAX_DEPTH)
    return fail(p, "values nested too deeply");
  if (take(p, close))
    return 0;
  do {
    const char *key = NULL;
    if (object) {
      if (!take(p, '"'))
        return fail(p, "an object member without a key");
      if (!(key = parse_string(p)))
        return -1;
      if (!take(p, ':'))
        return fail(p, "a key without a colon");
    }
    tl_json *member = parse_value(p, depth + 1);
    if (!member)
      return -1;
    member->key = key;
    *tail = member;
    tail = &member->next;
    ++node->integer;
  } while (take(p, ','));
  if (!take(p, close))
    return fail(p, "an object or array without its end");
  return object ? check_keys(p, node) : 0;
}

static int take_word(struct parser *p, const char *word) {
  size_t size = strlen(word);
  if ((size_t)(p->end - p->at) < size || memcmp(p->at, word, size))
    return 0;
  p->at += size;
  return 1;
}

static tl_json *parse_value(struct parser *p, int depth) {
  tl_json *node = new_node(p);
  if (!node)
    return NULL;
  int failed = 0;
  if (take(p, '{')) {
    node->type = TL_JSON_OBJECT;
    failed = parse_members(p, node, depth);
  } else if (take(p, '[')) {
    node->type = TL_JSON_ARRAY;
    failed = parse_members(p, node, depth);
  } else if (take(p, '"')) {
    node->type = TL_JSON_STRING;
    failed = !(node->string = parse_string(p));
  } else if (p->at == p->end) {
    failed = fail(p, "the text ends early");
  } else if (take_word(p, "true")) {
    node->type = TL_JSON_BOOLEAN;
    node->integer = 1;
  } else if (take_word(p, "false")) {
    node->type = TL_JSON_BOOLEAN;
  } else {
    node->type = TL_JSON_INTEGER;
    failed = parse_integer(p, &node->integer);
  }
  return failed ? NULL : node;
}

tl_json_document *tl_json_parse(const char *text, size_t size, char *error,
                                size_t error_size) {
  struct parser p = {0};
  tl_json_document *document = (tl_json_document *)calloc(1, sizeof(*document));
  if (document && size < SIZE_MAX)
    document->text = (char *)malloc(size + 1);
  if (!document || !document->text) {
    snprintf(error, error_size, "out of memory");
    tl_json_free(document);
    return NULL;
  }
  if (size)
    memcpy(document->text, text, size);
  p.document = document;
  p.start = p.at = document->text;
  p.end = p.start + size;
  document->root = parse_value(&p, 0);
  skip_spaces(&p);
  if (document->root && p.at != p.end)
    fail(&p, "text after the value");
  if (p.problem) {
    snprintf(error, error_size, "%s at byte %zu", p.problem,
             (size_t)(p.at - p.start));
    tl_json_free(document);
    return NULL;
  }
  return document;
}

void tl_json_free(tl_json_document *document) {
  if (!document)
    return;
  for (struct block *block = document->blocks; block;) {
    struct block *previous = block->previous;
    free(block);
    block = previous;
  }
  free(document->text);
  free(document);
}

const tl_json *tl_json_root(const tl_json_document *document) {
  return document ? document->root : NULL;
}

tl_json_type tl_json_typeof(const tl_json *value) {
  return value ? value->type : TL_JSON_NONE;
}

const tl_json *tl_json_get(const tl_json *object, const char *key) {
  if (tl_json_typeof(object) != TL_JSON_OBJECT)
    return NULL;
  for (const tl_json *member = object->first; member; member = member->next)
    if (!strcmp(member->key, key))
      return member;
  return NULL;
}

size_t tl_json_length(const tl_json *value) {
  tl_json_type type = tl_json_typeof(value);
  return type == TL_JSON_OBJECT || type == TL_JSON_ARRAY
             ? (size_t)value->integer
             : 0;
}

const tl_json *tl_json_first(const tl_json *value) {
  return value ? value->first : NULL;
}

const tl_json *tl_json_next(const tl_json *value) {
  return value ? value->next : NULL;
}

const char *tl_json_key(const tl_json *member) {
  return member ? member->key : NULL;
}

const char *tl_json_string(const tl_json *value, const char *otherwise) {
  return tl_json_typeof(value) == TL_JSON_STRING ? value->string : otherwise;
}

int64_t tl_json_integer(const tl_json *value, int64_t otherwise) {
  return tl_json_typeof(value) == TL_JSON_INTEGER ? value->integer : otherwise;
}

int tl_json_boolean(const tl_json *value, int otherwise) {
  return tl_json_typeof(value) == TL_JSON_BOOLEAN ? (int)value->integer
                                                  : otherwise;
}
