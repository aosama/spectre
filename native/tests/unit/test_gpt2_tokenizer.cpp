#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2_test_vocabulary.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/gpt2_tokenizer.hpp"

namespace support = mixbench::testing;

namespace {

using TokenIds = std::vector<std::int32_t>;

class RecordingProgressObserver : public mixbench::EncodeProgressObserver {
 public:
  void on_text_bytes_encoded(std::size_t encoded_byte_count, std::size_t total_byte_count) override {
    encoded_byte_counts.push_back(encoded_byte_count);
    last_total_byte_count = total_byte_count;
  }
  std::vector<std::size_t> encoded_byte_counts;
  std::size_t last_total_byte_count = 0;
};

std::int32_t id_of(const support::TestVocabulary& vocabulary, const std::string& symbol) {
  return vocabulary.token_id_by_symbol.at(symbol);
}

}  // namespace

TEST(Gpt2Tokenizer, should_merge_a_word_down_to_one_token_by_rank) {
  const support::TestVocabulary vocabulary =
      support::make_test_vocabulary({{"l", "l"}, {"h", "e"}, {"he", "ll"}, {"hell", "o"}, {"Ġ", "hello"}});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  EXPECT_EQ(tokenizer.encode("hello hello"),
            (TokenIds{id_of(vocabulary, "hello"), id_of(vocabulary, "Ġhello")}));
  EXPECT_EQ(tokenizer.vocabulary_size(), 256u + 5u);
}

TEST(Gpt2Tokenizer, should_apply_the_lower_ranked_merge_first) {
  // "abc": rank 0 is (b, c), so (a, b) never gets the chance.
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"b", "c"}, {"a", "b"}});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  EXPECT_EQ(tokenizer.encode("abc"), (TokenIds{id_of(vocabulary, "a"), id_of(vocabulary, "bc")}));
}

TEST(Gpt2Tokenizer, should_merge_the_leftmost_pair_on_a_tie) {
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"a", "a"}});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  EXPECT_EQ(tokenizer.encode("aaa"), (TokenIds{id_of(vocabulary, "aa"), id_of(vocabulary, "a")}));
  EXPECT_EQ(tokenizer.encode("aaaa"), (TokenIds{id_of(vocabulary, "aa"), id_of(vocabulary, "aa")}));
}

TEST(Gpt2Tokenizer, should_fall_back_to_byte_tokens_without_merges) {
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  // Byte symbols have ids equal to their byte value in the test vocabulary.
  EXPECT_EQ(tokenizer.encode("é🍕"), (TokenIds{0xC3, 0xA9, 0xF0, 0x9F, 0x8D, 0x95}));
  EXPECT_EQ(tokenizer.encode(" \n"), (TokenIds{0x20, 0x0A}));
}

TEST(Gpt2Tokenizer, should_return_no_tokens_for_the_empty_string) {
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  EXPECT_TRUE(tokenizer.encode("").empty());
}

TEST(Gpt2Tokenizer, should_split_out_the_end_of_text_literal_only_when_the_vocabulary_has_it) {
  const support::TestVocabulary with_marker = support::make_test_vocabulary({}, {"<|endoftext|>"});
  mixbench::Gpt2Tokenizer marker_tokenizer(with_marker.token_id_by_symbol, with_marker.merge_rules);
  const std::int32_t end_of_text_id = id_of(with_marker, "<|endoftext|>");
  EXPECT_EQ(marker_tokenizer.encode("a<|endoftext|>b<|endoftext|>"), (TokenIds{'a', end_of_text_id, 'b', end_of_text_id}));

  const support::TestVocabulary without_marker = support::make_test_vocabulary({});
  mixbench::Gpt2Tokenizer plain_tokenizer(without_marker.token_id_by_symbol, without_marker.merge_rules);
  EXPECT_EQ(plain_tokenizer.encode("<|endoftext|>").size(), std::string("<|endoftext|>").size());
}

TEST(Gpt2Tokenizer, should_give_the_same_ids_from_the_cache_and_report_full_progress) {
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"a", "b"}});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  RecordingProgressObserver progress_observer;
  const std::string text = "ab ab ab";
  const TokenIds first_ids = tokenizer.encode(text, &progress_observer);
  EXPECT_EQ(tokenizer.encode(text), first_ids);
  ASSERT_FALSE(progress_observer.encoded_byte_counts.empty());
  EXPECT_EQ(progress_observer.encoded_byte_counts.back(), text.size());
  EXPECT_EQ(progress_observer.last_total_byte_count, text.size());
}

TEST(Gpt2Tokenizer, should_reject_a_vocabulary_missing_a_byte_or_a_merge_symbol) {
  support::TestVocabulary missing_byte = support::make_test_vocabulary({});
  missing_byte.token_id_by_symbol.erase("Ġ");
  EXPECT_THROW(mixbench::Gpt2Tokenizer(missing_byte.token_id_by_symbol, missing_byte.merge_rules),
               std::invalid_argument);

  support::TestVocabulary missing_merge_result = support::make_test_vocabulary({{"a", "b"}});
  missing_merge_result.token_id_by_symbol.erase("ab");
  EXPECT_THROW(mixbench::Gpt2Tokenizer(missing_merge_result.token_id_by_symbol, missing_merge_result.merge_rules),
               std::invalid_argument);
}

TEST(Gpt2Tokenizer, should_reject_invalid_utf8_input) {
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({});
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  EXPECT_THROW((void)tokenizer.encode("bad \xFF byte"), std::invalid_argument);
}

TEST(Gpt2Tokenizer, should_load_from_files_and_name_a_missing_merges_path) {
  const support::ScopedTempPath vocabulary_file("mixbench-gpt2-tokenizer-vocab.json");
  const support::ScopedTempPath merges_file("mixbench-gpt2-tokenizer-merges.txt");
  const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"a", "b"}});
  support::write_test_vocabulary_files(vocabulary, vocabulary_file.path(), merges_file.path());
  mixbench::Gpt2Tokenizer tokenizer = mixbench::Gpt2Tokenizer::from_files(vocabulary_file.path(), merges_file.path());
  EXPECT_EQ(tokenizer.encode("ab"), (TokenIds{id_of(vocabulary, "ab")}));

  const support::ScopedTempPath missing_merges("mixbench-gpt2-tokenizer-no-merges.txt");
  try {
    (void)mixbench::Gpt2Tokenizer::from_files(vocabulary_file.path(), missing_merges.path());
    FAIL() << "expected a missing merges file to be rejected";
  } catch (const std::runtime_error& load_error) {
    EXPECT_NE(std::string(load_error.what()).find(missing_merges.path().string()), std::string::npos);
  }
}
