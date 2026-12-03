#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace mixbench {

// Lower-case hex SHA-256 of a byte range. The token-block digests in
// native/README.md pin the WikiText-2 corpus with it (Issue #5, T6.2).
std::string sha256_hex_digest(std::span<const std::byte> message_bytes);

// SHA-256 of int32 values as little-endian bytes, the layout numpy's
// `tobytes()` and safetensors use, so the digest matches one taken in Python.
std::string sha256_hex_of_int32_values(std::span<const std::int32_t> values);

}  // namespace mixbench
