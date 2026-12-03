#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2_test_vocabulary.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/gpt2_vocabulary_files.hpp"

namespace support = mixbench::testing;

namespace {

void expect_runtime_error_containing(const std::string& expected_fragment, void (*load_call)(const std::string&),
                                     const std::string& load_argument) {
  try {
    load_call(load_argument);
    FAIL() << "expected an error containing '" << expected_fragment << "'";
  } catch (const std::runtime_error& load_error) {
    EXPECT_NE(std::string(load_error.what()).find(expected_fragment), std::string::npos) << load_error.what();
  }
}

void parse_vocabulary_text(const std::string& json_text) {
  (void)mixbench::parse_gpt2_vocabulary_json(json_text, "vocab-under-test.json");
}

void load_vocabulary_file(const std::string& vocabulary_path) {
  (void)mixbench::load_gpt2_vocabulary(vocabulary_path);
}

void load_merges_file(const std::string& merges_path) {
  (void)mixbench::load_gpt2_merges(merges_path);
}

}  // namespace

TEST(Gpt2VocabularyFiles, should_parse_a_flat_vocabulary_with_json_escapes) {
  const mixbench::Gpt2TokenIdBySymbol token_id_by_symbol = mixbench::parse_gpt2_vocabulary_json(
      R"({"a": 0, "\u0120b":1,"\"" : 2, "\\": 3, "\ud83c\udf55": 4, "\/\n": 50256})", "inline");
  ASSERT_EQ(token_id_by_symbol.size(), 6u);
  EXPECT_EQ(token_id_by_symbol.at("a"), 0);
  EXPECT_EQ(token_id_by_symbol.at("\u0120b"), 1);
  EXPECT_EQ(token_id_by_symbol.at("\""), 2);
  EXPECT_EQ(token_id_by_symbol.at("\\"), 3);
  EXPECT_EQ(token_id_by_symbol.at("\U0001F355"), 4);
  EXPECT_EQ(token_id_by_symbol.at("/\n"), 50256);
}

TEST(Gpt2VocabularyFiles, should_round_trip_a_written_vocabulary_and_merges) {
  const support::ScopedTempPath vocabulary_file("mixbench-gpt2-vocab-ok.json");
  const support::ScopedTempPath merges_file("mixbench-gpt2-merges-ok.txt");
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"\u0120", "t"}, {"#", "#"}});
  support::write_test_vocabulary_files(vocabulary, vocabulary_file.path(), merges_file.path());
  EXPECT_EQ(mixbench::load_gpt2_vocabulary(vocabulary_file.path()), vocabulary.token_id_by_symbol);
  EXPECT_EQ(mixbench::load_gpt2_merges(merges_file.path()), vocabulary.merge_rules);
}

TEST(Gpt2VocabularyFiles, should_skip_the_version_header_blank_lines_and_carriage_returns) {
  const support::ScopedTempPath merges_file("mixbench-gpt2-merges-edge.txt");
  support::write_text_file(merges_file.path(), "#version: 0.2\r\n\na b\r\n# c\n\n");
  const std::vector<mixbench::Gpt2MergeRule> merge_rules = mixbench::load_gpt2_merges(merges_file.path());
  ASSERT_EQ(merge_rules.size(), 2u);
  EXPECT_EQ(merge_rules[0], mixbench::Gpt2MergeRule("a", "b"));
  EXPECT_EQ(merge_rules[1], mixbench::Gpt2MergeRule("#", "c"));
}

TEST(Gpt2VocabularyFiles, should_read_an_empty_merges_file_as_no_rules) {
  const support::ScopedTempPath merges_file("mixbench-gpt2-merges-empty.txt");
  support::write_text_file(merges_file.path(), "");
  EXPECT_TRUE(mixbench::load_gpt2_merges(merges_file.path()).empty());
}

TEST(Gpt2VocabularyFiles, should_reject_missing_files_naming_the_path) {
  const support::ScopedTempPath missing_vocabulary("mixbench-gpt2-vocab-missing.json");
  const support::ScopedTempPath missing_merges("mixbench-gpt2-merges-missing.txt");
  expect_runtime_error_containing(missing_vocabulary.path().string(), load_vocabulary_file,
                                  missing_vocabulary.path().string());
  expect_runtime_error_containing(missing_merges.path().string(), load_merges_file, missing_merges.path().string());
}

TEST(Gpt2VocabularyFiles, should_reject_a_malformed_vocabulary_naming_the_source) {
  const std::vector<std::string> malformed_texts = {
      "",                          // nothing
      "[\"a\", 1]",                // not an object
      "{\"a\": 1",                 // unterminated object
      "{\"a\": -1}",               // negative id
      "{\"a\": \"1\"}",            // string id
      "{\"a\": 1, \"a\": 2}",      // repeated symbol
      "{\"a\": 1} trailing",       // content after the object
      "{\"\\ud83c\": 1}",          // unpaired surrogate
      "{\"\\q\": 1}",              // unknown escape
      "{\"a\": 99999999999}",      // id beyond int32
      "{}",                        // no symbols
  };
  for (const std::string& malformed_text : malformed_texts) {
    SCOPED_TRACE(malformed_text);
    expect_runtime_error_containing("vocab-under-test.json", parse_vocabulary_text, malformed_text);
  }
}

TEST(Gpt2VocabularyFiles, should_reject_a_malformed_vocabulary_file_naming_the_path) {
  const support::ScopedTempPath vocabulary_file("mixbench-gpt2-vocab-bad.json");
  support::write_text_file(vocabulary_file.path(), "{\"a\": 1,}");
  expect_runtime_error_containing(vocabulary_file.path().string(), load_vocabulary_file,
                                  vocabulary_file.path().string());
}

TEST(Gpt2VocabularyFiles, should_reject_a_merge_line_that_is_not_two_symbols_naming_path_and_line) {
  const std::vector<std::string> malformed_lines = {"single", "a b c", " a", "a "};
  for (const std::string& malformed_line : malformed_lines) {
    SCOPED_TRACE(malformed_line);
    const support::ScopedTempPath merges_file("mixbench-gpt2-merges-bad.txt");
    support::write_text_file(merges_file.path(), "#version: 0.2\na b\n" + malformed_line + "\n");
    expect_runtime_error_containing(merges_file.path().string() + ": line 3", load_merges_file,
                                    merges_file.path().string());
  }
}
