// The JSON of a package manifest: objects, arrays, strings, 64-bit integers
// and booleans. Floats, null, \u escapes, control characters and duplicate
// keys are errors, as the package writer emits none. String bytes are not
// checked to be UTF-8.
#ifndef TL_HEXAGON_HOST_JSON_H_
#define TL_HEXAGON_HOST_JSON_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum tl_json_type {
  TL_JSON_NONE, // no value
  TL_JSON_OBJECT,
  TL_JSON_ARRAY,
  TL_JSON_STRING,
  TL_JSON_INTEGER,
  TL_JSON_BOOLEAN,
} tl_json_type;

typedef struct tl_json tl_json;
typedef struct tl_json_document tl_json_document;

// Parses a copy of the text. NULL after an error, whose message goes to
// `error`. Values stay valid until the document is freed.
tl_json_document *tl_json_parse(const char *text, size_t size, char *error,
                                size_t error_size);
void tl_json_free(tl_json_document *document);
const tl_json *tl_json_root(const tl_json_document *document);

// Every function below accepts NULL as a value that is absent, so lookups can
// be nested.
tl_json_type tl_json_typeof(const tl_json *value);

// The member of an object, or NULL.
const tl_json *tl_json_get(const tl_json *object, const char *key);

// Walk an object or array in order:
//   for (v = tl_json_first(array); v; v = tl_json_next(v))
size_t tl_json_length(const tl_json *value);
const tl_json *tl_json_first(const tl_json *value);
const tl_json *tl_json_next(const tl_json *value);
const char *tl_json_key(const tl_json *member); // NULL outside an object

// The value, or `otherwise` when it is absent or of another type.
const char *tl_json_string(const tl_json *value, const char *otherwise);
int64_t tl_json_integer(const tl_json *value, int64_t otherwise);
int tl_json_boolean(const tl_json *value, int otherwise);

#ifdef __cplusplus
}
#endif

#endif // TL_HEXAGON_HOST_JSON_H_
