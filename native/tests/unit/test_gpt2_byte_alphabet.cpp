#include <gtest/gtest.h>

#include <array>
#include <set>
#include <string>

#include "mixbench/gpt2_byte_alphabet.hpp"

TEST(Gpt2ByteAlphabet, should_keep_printable_latin1_bytes_as_their_own_character) {
  const std::array<std::string, 256> symbol_by_byte = mixbench::gpt2_byte_symbols();
  EXPECT_EQ(symbol_by_byte['!'], "!");
  EXPECT_EQ(symbol_by_byte['A'], "A");
  EXPECT_EQ(symbol_by_byte['~'], "~");
  EXPECT_EQ(symbol_by_byte[0xA1], "¡");
  EXPECT_EQ(symbol_by_byte[0xFF], "ÿ");
}

// The 68 non-printable bytes take U+0100 upward in byte order: 0x00..0x20,
// then 0x7F..0xA0, then 0xAD.
TEST(Gpt2ByteAlphabet, should_shift_the_other_bytes_to_u0100_upward) {
  const std::array<std::string, 256> symbol_by_byte = mixbench::gpt2_byte_symbols();
  EXPECT_EQ(symbol_by_byte[0x00], "Ā");
  EXPECT_EQ(symbol_by_byte['\n'], "Ċ");  // "Ċ"
  EXPECT_EQ(symbol_by_byte[' '], "Ġ");   // "Ġ"
  EXPECT_EQ(symbol_by_byte[0x7F], "ġ");
  EXPECT_EQ(symbol_by_byte[0xA0], "ł");
  EXPECT_EQ(symbol_by_byte[0xAD], "Ń");  // the last shifted byte
}

TEST(Gpt2ByteAlphabet, should_give_every_byte_a_distinct_non_empty_symbol) {
  const std::array<std::string, 256> symbol_by_byte = mixbench::gpt2_byte_symbols();
  const std::set<std::string> distinct_symbols(symbol_by_byte.begin(), symbol_by_byte.end());
  EXPECT_EQ(distinct_symbols.size(), 256u);
  EXPECT_EQ(distinct_symbols.count(""), 0u);
}
