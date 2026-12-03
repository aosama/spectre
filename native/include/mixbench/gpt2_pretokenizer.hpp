#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace mixbench {

// GPT-2's pre-tokenizer (Issue #5, T6.2): splits UTF-8 text into the pieces
// that the regular expression
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// matches, left to right, with the same alternative order and backtracking as
// the Oniguruma engine inside Hugging Face's fast tokenizer. std::regex has
// neither \p{L} nor this lookahead, so it is a hand-written scanner.
// Character classes follow Oniguruma's Unicode definitions: \p{L} is categories
// Lu Ll Lt Lm Lo, \p{N} is Nd Nl No (both from utf8proc), and \s is U+0009..U+000D,
// U+0085 and categories Zs Zl Zp. The optional prefix is U+0020 only.
// Contractions are case-sensitive and use the ASCII apostrophe only.
class Gpt2PretokenScanner {
 public:
  // `utf8_text` must outlive the scanner; pieces are views into it.
  explicit Gpt2PretokenScanner(std::string_view utf8_text);

  // Writes the next piece and returns true, or returns false at the end.
  // Throws std::invalid_argument on invalid UTF-8, naming the byte offset.
  bool next(std::string_view& pretoken);

  // Bytes of the text already returned as pieces; drives progress reporting.
  std::size_t consumed_byte_count() const;

 private:
  enum class CharacterClass { Whitespace, Letter, Number, Other };
  struct DecodedCharacter {
    CharacterClass character_class;
    std::size_t byte_length;
  };

  DecodedCharacter decode_at(std::size_t byte_offset) const;
  std::size_t match_contraction(std::size_t start_offset) const;
  std::size_t match_spaced_run(std::size_t start_offset, CharacterClass run_class) const;
  std::size_t match_whitespace(std::size_t start_offset) const;
  std::size_t match_length_at(std::size_t start_offset) const;

  std::string_view utf8_text_;
  std::size_t read_offset_ = 0;
};

// Every piece of `utf8_text`, in order; the convenience form for tests.
std::vector<std::string_view> split_gpt2_pretokens(std::string_view utf8_text);

}  // namespace mixbench
