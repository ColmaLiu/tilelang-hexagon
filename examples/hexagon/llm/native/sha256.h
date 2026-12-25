// SHA-256 (FIPS 180-4) of a buffer.
#ifndef LLM_SHA256_H_
#define LLM_SHA256_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace llm_native {

std::string sha256_hex(const uint8_t *data, size_t size);

} // namespace llm_native

#endif // LLM_SHA256_H_
