#pragma once

#include <array>
#include <string>

namespace mixbench {

// GPT-2's byte-to-symbol table (Issue #5, T6.2): every byte value 0..255 maps to
// one printable Unicode code point, returned here as its UTF-8 spelling. The
// vocabulary and merges are written in these symbols, so a byte sequence is
// looked up as the concatenation of its bytes' symbols. Printable Latin-1 bytes
// map to themselves; the other 68 bytes map to U+0100 upward in byte order
// (space becomes "Ġ", newline "Ċ"), as in OpenAI's `bytes_to_unicode`.
std::array<std::string, 256> gpt2_byte_symbols();

}  // namespace mixbench
