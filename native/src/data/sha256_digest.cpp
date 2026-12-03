#include "mixbench/sha256_digest.hpp"

#include <algorithm>
#include <array>
#include <bit>

#include <CommonCrypto/CommonDigest.h>

namespace mixbench {

namespace {

// CC_SHA256_Update takes a 32-bit length, so large inputs go in slices.
constexpr std::size_t kMaximumSliceBytes = 1u << 30;

}  // namespace

// CommonCrypto ships with macOS, the only platform this bench builds on, so a
// digest needs neither OpenSSL nor a hand-written SHA-256.
std::string sha256_hex_digest(std::span<const std::byte> message_bytes) {
  CC_SHA256_CTX digest_state;
  CC_SHA256_Init(&digest_state);
  std::size_t hashed_byte_count = 0;
  while (hashed_byte_count < message_bytes.size()) {
    const std::size_t slice_bytes = std::min(kMaximumSliceBytes, message_bytes.size() - hashed_byte_count);
    CC_SHA256_Update(&digest_state, message_bytes.data() + hashed_byte_count, static_cast<CC_LONG>(slice_bytes));
    hashed_byte_count += slice_bytes;
  }
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest_bytes{};
  CC_SHA256_Final(digest_bytes.data(), &digest_state);
  constexpr char kHexDigits[] = "0123456789abcdef";
  std::string hex_digest;
  hex_digest.reserve(2 * digest_bytes.size());
  for (const unsigned char digest_byte : digest_bytes) {
    hex_digest.push_back(kHexDigits[digest_byte >> 4]);
    hex_digest.push_back(kHexDigits[digest_byte & 0x0F]);
  }
  return hex_digest;
}

std::string sha256_hex_of_int32_values(std::span<const std::int32_t> values) {
  // Apple silicon is little-endian, so the values' memory already is the
  // little-endian byte layout and can be hashed without a copy.
  static_assert(std::endian::native == std::endian::little, "token digests assume a little-endian host");
  return sha256_hex_digest(std::as_bytes(values));
}

}  // namespace mixbench
