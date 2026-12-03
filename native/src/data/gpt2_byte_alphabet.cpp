#include "mixbench/gpt2_byte_alphabet.hpp"

#include <cstdint>

namespace mixbench {

namespace {

// Bytes that GPT-2 keeps as their own Latin-1 code point: '!'..'~', '¡'..'¬', '®'..'ÿ'.
bool is_self_mapped_byte(int byte_value) {
  return (byte_value >= 0x21 && byte_value <= 0x7E) || (byte_value >= 0xA1 && byte_value <= 0xAC) ||
         (byte_value >= 0xAE && byte_value <= 0xFF);
}

// Every code point here is below U+0800, so two UTF-8 bytes at most.
std::string utf8_of_code_point(std::uint32_t code_point) {
  std::string utf8_spelling;
  if (code_point < 0x80) {
    utf8_spelling.push_back(static_cast<char>(code_point));
  } else {
    utf8_spelling.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    utf8_spelling.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
  return utf8_spelling;
}

}  // namespace

std::array<std::string, 256> gpt2_byte_symbols() {
  std::array<std::string, 256> symbol_by_byte;
  std::uint32_t next_shifted_code_point = 256;
  for (int byte_value = 0; byte_value < 256; ++byte_value) {
    const std::uint32_t code_point =
        is_self_mapped_byte(byte_value) ? static_cast<std::uint32_t>(byte_value) : next_shifted_code_point++;
    symbol_by_byte[static_cast<std::size_t>(byte_value)] = utf8_of_code_point(code_point);
  }
  return symbol_by_byte;
}

}  // namespace mixbench
