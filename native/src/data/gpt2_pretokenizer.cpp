#include "mixbench/gpt2_pretokenizer.hpp"

#include <array>
#include <stdexcept>
#include <string>

#include <utf8proc.h>

namespace mixbench {

namespace {

// Oniguruma's \s for Unicode text: the C0 controls \t..\r, NEL, and the three
// separator categories. This equals the Unicode White_Space property.
bool is_whitespace_code_point(std::int32_t code_point, utf8proc_category_t category) {
  return (code_point >= 0x09 && code_point <= 0x0D) || code_point == 0x85 || category == UTF8PROC_CATEGORY_ZS ||
         category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}

bool is_letter_category(utf8proc_category_t category) {
  return category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO;
}

bool is_number_category(utf8proc_category_t category) {
  return category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO;
}

constexpr std::array<std::string_view, 7> kContractionSuffixes = {"s", "t", "re", "ve", "m", "ll", "d"};

}  // namespace

Gpt2PretokenScanner::Gpt2PretokenScanner(std::string_view utf8_text) : utf8_text_(utf8_text) {}

std::size_t Gpt2PretokenScanner::consumed_byte_count() const {
  return read_offset_;
}

Gpt2PretokenScanner::DecodedCharacter Gpt2PretokenScanner::decode_at(std::size_t byte_offset) const {
  const auto lead_byte = static_cast<unsigned char>(utf8_text_[byte_offset]);
  // WikiText is almost all ASCII; classifying it inline skips utf8proc's
  // decode and two-level table lookup on nearly every character.
  if (lead_byte < 0x80) {
    if ((lead_byte >= 'a' && lead_byte <= 'z') || (lead_byte >= 'A' && lead_byte <= 'Z')) {
      return {CharacterClass::Letter, 1};
    }
    if (lead_byte >= '0' && lead_byte <= '9') {
      return {CharacterClass::Number, 1};
    }
    const bool is_ascii_whitespace = lead_byte == ' ' || (lead_byte >= 0x09 && lead_byte <= 0x0D);
    return {is_ascii_whitespace ? CharacterClass::Whitespace : CharacterClass::Other, 1};
  }
  utf8proc_int32_t code_point = 0;
  const utf8proc_ssize_t byte_length =
      utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(utf8_text_.data() + byte_offset),
                       static_cast<utf8proc_ssize_t>(utf8_text_.size() - byte_offset), &code_point);
  if (byte_length <= 0) {
    throw std::invalid_argument("invalid UTF-8 at byte " + std::to_string(byte_offset));
  }
  const utf8proc_category_t category = utf8proc_category(code_point);
  CharacterClass character_class = CharacterClass::Other;
  if (is_whitespace_code_point(code_point, category)) {
    character_class = CharacterClass::Whitespace;
  } else if (is_letter_category(category)) {
    character_class = CharacterClass::Letter;
  } else if (is_number_category(category)) {
    character_class = CharacterClass::Number;
  }
  return {character_class, static_cast<std::size_t>(byte_length)};
}

std::size_t Gpt2PretokenScanner::match_contraction(std::size_t start_offset) const {
  if (utf8_text_[start_offset] != '\'') {
    return 0;
  }
  const std::string_view after_apostrophe = utf8_text_.substr(start_offset + 1);
  for (const std::string_view suffix : kContractionSuffixes) {
    if (after_apostrophe.starts_with(suffix)) {
      return 1 + suffix.size();
    }
  }
  return 0;
}

// ` ?X+` for X in {letter, number, other}. When the optional space is taken but
// no X follows, the engine retries without the space, and that retry always
// fails because a space is never X, so a failed match returns 0 at once.
std::size_t Gpt2PretokenScanner::match_spaced_run(std::size_t start_offset, CharacterClass run_class) const {
  std::size_t run_end = start_offset;
  if (utf8_text_[run_end] == ' ') {
    ++run_end;
  }
  const std::size_t run_start = run_end;
  while (run_end < utf8_text_.size()) {
    const DecodedCharacter next_character = decode_at(run_end);
    if (next_character.character_class != run_class) {
      break;
    }
    run_end += next_character.byte_length;
  }
  return run_end == run_start ? 0 : run_end - start_offset;
}

// `\s+(?!\S)|\s+`: a whitespace run that reaches the end of the text is taken
// whole. A run followed by a non-space gives back its last character, so that
// character can prefix the next word (" word"); a single whitespace character
// before a non-space has nothing to give back and falls through to `\s+`.
std::size_t Gpt2PretokenScanner::match_whitespace(std::size_t start_offset) const {
  std::size_t run_end = start_offset;
  std::size_t last_character_start = start_offset;
  int whitespace_character_count = 0;
  while (run_end < utf8_text_.size()) {
    const DecodedCharacter next_character = decode_at(run_end);
    if (next_character.character_class != CharacterClass::Whitespace) {
      break;
    }
    last_character_start = run_end;
    run_end += next_character.byte_length;
    ++whitespace_character_count;
  }
  if (whitespace_character_count == 0) {
    return 0;
  }
  const bool run_reaches_end = run_end == utf8_text_.size();
  if (!run_reaches_end && whitespace_character_count >= 2) {
    return last_character_start - start_offset;
  }
  return run_end - start_offset;
}

std::size_t Gpt2PretokenScanner::match_length_at(std::size_t start_offset) const {
  std::size_t match_length = match_contraction(start_offset);
  if (match_length == 0) {
    match_length = match_spaced_run(start_offset, CharacterClass::Letter);
  }
  if (match_length == 0) {
    match_length = match_spaced_run(start_offset, CharacterClass::Number);
  }
  if (match_length == 0) {
    match_length = match_spaced_run(start_offset, CharacterClass::Other);
  }
  if (match_length == 0) {
    match_length = match_whitespace(start_offset);
  }
  return match_length;
}

bool Gpt2PretokenScanner::next(std::string_view& pretoken) {
  if (read_offset_ >= utf8_text_.size()) {
    return false;
  }
  const std::size_t match_length = match_length_at(read_offset_);
  // Every character is whitespace, a letter, a number or "other", so one of
  // the alternatives always matches; zero would mean a scanner bug.
  if (match_length == 0) {
    throw std::logic_error("GPT-2 pre-tokenizer matched nothing at byte " + std::to_string(read_offset_));
  }
  pretoken = utf8_text_.substr(read_offset_, match_length);
  read_offset_ += match_length;
  return true;
}

std::vector<std::string_view> split_gpt2_pretokens(std::string_view utf8_text) {
  Gpt2PretokenScanner scanner(utf8_text);
  std::vector<std::string_view> pretokens;
  std::string_view pretoken;
  while (scanner.next(pretoken)) {
    pretokens.push_back(pretoken);
  }
  return pretokens;
}

}  // namespace mixbench
