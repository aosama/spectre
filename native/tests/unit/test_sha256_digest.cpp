#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "mixbench/sha256_digest.hpp"

namespace {

std::string digest_of_text(std::string_view message_text) {
  return mixbench::sha256_hex_digest(std::as_bytes(std::span<const char>(message_text.data(), message_text.size())));
}

}  // namespace

// FIPS 180-2 test vectors.
TEST(Sha256Digest, should_match_the_published_test_vectors) {
  EXPECT_EQ(digest_of_text("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(digest_of_text("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(Sha256Digest, should_digest_the_empty_message) {
  EXPECT_EQ(digest_of_text(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(mixbench::sha256_hex_of_int32_values({}),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

// Digest recorded in Python: hashlib.sha256(struct.pack('<3i', 1, -2, 1024)).hexdigest().
TEST(Sha256Digest, should_hash_int32_values_as_little_endian_bytes) {
  const std::vector<std::int32_t> token_ids = {1, -2, 1024};
  EXPECT_EQ(mixbench::sha256_hex_of_int32_values(token_ids),
            "77058c9c7aef1eee6655f99a390af8ea61bf8edf18ef1be186afebb60fd78443");
}

TEST(Sha256Digest, should_change_when_one_token_changes) {
  const std::vector<std::int32_t> token_ids = {1, -2, 1024};
  const std::vector<std::int32_t> changed_token_ids = {1, -2, 1025};
  EXPECT_NE(mixbench::sha256_hex_of_int32_values(token_ids), mixbench::sha256_hex_of_int32_values(changed_token_ids));
}
