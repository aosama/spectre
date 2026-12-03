#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mixbench/gpt2_pretokenizer.hpp"

namespace {

std::vector<std::string> pieces_of(std::string_view utf8_text) {
  const std::vector<std::string_view> piece_views = mixbench::split_gpt2_pretokens(utf8_text);
  return {piece_views.begin(), piece_views.end()};
}

using Pieces = std::vector<std::string>;

}  // namespace

TEST(Gpt2Pretokenizer, should_split_ascii_words_with_their_leading_space) {
  EXPECT_EQ(pieces_of("Hello world"), (Pieces{"Hello", " world"}));
}

TEST(Gpt2Pretokenizer, should_split_lower_case_contractions_only) {
  EXPECT_EQ(pieces_of("I'm they'll it's we've isn't she'd've"),
            (Pieces{"I", "'m", " they", "'ll", " it", "'s", " we", "'ve", " isn", "'t", " she", "'d", "'ve"}));
  // The pattern is case-sensitive, so an upper-case contraction is punctuation then letters.
  EXPECT_EQ(pieces_of("DON'T 'S"), (Pieces{"DON", "'", "T", " '", "S"}));
}

TEST(Gpt2Pretokenizer, should_keep_digit_runs_apart_from_punctuation) {
  EXPECT_EQ(pieces_of("In 1984 3.14 and 42,000"),
            (Pieces{"In", " 1984", " 3", ".", "14", " and", " 42", ",", "000"}));
}

TEST(Gpt2Pretokenizer, should_treat_non_ascii_letters_and_digits_by_unicode_category) {
  EXPECT_EQ(pieces_of("café Ωmega naïve"), (Pieces{"café", " Ωmega", " naïve"}));
  EXPECT_EQ(pieces_of("東京 ٣٤"), (Pieces{"東京", " ٣٤"}));  // Arabic-Indic digits are Nd
}

TEST(Gpt2Pretokenizer, should_group_emoji_with_adjacent_punctuation_as_other) {
  EXPECT_EQ(pieces_of("I love 🍕 and 🤖!"), (Pieces{"I", " love", " 🍕", " and", " 🤖!"}));
}

TEST(Gpt2Pretokenizer, should_split_a_combining_mark_from_its_letters) {
  // U+0301 is Mn, neither a letter nor a number, so it is its own "other" run.
  EXPECT_EQ(pieces_of("café"), (Pieces{"cafe", "́"}));
}

TEST(Gpt2Pretokenizer, should_return_no_pieces_for_the_empty_string) {
  EXPECT_TRUE(pieces_of("").empty());
}

TEST(Gpt2Pretokenizer, should_leave_the_last_space_of_a_run_to_prefix_the_next_word) {
  EXPECT_EQ(pieces_of("   leading spaces"), (Pieces{"  ", " leading", " spaces"}));
  EXPECT_EQ(pieces_of("a     b"), (Pieces{"a", "    ", " b"}));
}

// \s+(?!\S) gives back one character before a non-space, and a lone whitespace
// character before a non-space falls through to \s+.
TEST(Gpt2Pretokenizer, should_split_newline_runs_by_the_lookahead_rule) {
  EXPECT_EQ(pieces_of("first\n\n\nsecond"), (Pieces{"first", "\n\n", "\n", "second"}));
  EXPECT_EQ(pieces_of("x\tword"), (Pieces{"x", "\t", "word"}));
  EXPECT_EQ(pieces_of("\n = Title = \n\n Body"), (Pieces{"\n", " =", " Title", " =", " \n\n", " Body"}));
}

TEST(Gpt2Pretokenizer, should_take_whitespace_that_reaches_the_end_whole) {
  EXPECT_EQ(pieces_of("end  \n"), (Pieces{"end", "  \n"}));
  EXPECT_EQ(pieces_of(" \n \t "), (Pieces{" \n \t "}));
  EXPECT_EQ(pieces_of(" "), (Pieces{" "}));
}

TEST(Gpt2Pretokenizer, should_treat_unicode_spaces_as_whitespace_but_not_as_the_optional_prefix) {
  // NBSP (U+00A0) and the ideographic space (U+3000) are \s, but only U+0020 may prefix a word.
  EXPECT_EQ(pieces_of("a b　c"), (Pieces{"a", " ", "b", "　", "c"}));
}

TEST(Gpt2Pretokenizer, should_cover_every_byte_of_the_text) {
  const std::string_view utf8_text = "Wait...!!! (yes) \"quoted\" -- @-@ ''tis\n";
  mixbench::Gpt2PretokenScanner scanner(utf8_text);
  std::string_view pretoken;
  std::string rejoined_text;
  while (scanner.next(pretoken)) {
    rejoined_text += pretoken;
    EXPECT_EQ(scanner.consumed_byte_count(), rejoined_text.size());
  }
  EXPECT_EQ(rejoined_text, utf8_text);
}

TEST(Gpt2Pretokenizer, should_reject_invalid_utf8_naming_the_byte_offset) {
  try {
    (void)mixbench::split_gpt2_pretokens("ok \xC3(");
    FAIL() << "expected invalid UTF-8 to be rejected";
  } catch (const std::invalid_argument& decode_error) {
    EXPECT_NE(std::string(decode_error.what()).find("byte 3"), std::string::npos) << decode_error.what();
  }
}
