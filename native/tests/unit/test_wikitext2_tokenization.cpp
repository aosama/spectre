#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2_test_vocabulary.hpp"
#include "parquet_test_files.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/sha256_digest.hpp"
#include "mixbench/token_blocks.hpp"
#include "mixbench/wikitext2_tokenization.hpp"

namespace support = mixbench::testing;

namespace {

// A whole corpus in a temp folder: byte-level vocabulary with one merge, and
// three tiny Parquet splits. With no merge touching them, each byte is a token.
class TinyCorpus {
 public:
  explicit TinyCorpus(const std::string& folder_name) : folder_(folder_name) {
    const support::TestVocabulary vocabulary = support::make_test_vocabulary({{"a", "b"}});
    support::write_test_vocabulary_files(vocabulary, path("vocab.json"), path("merges.txt"));
    support::write_string_parquet(path("train.parquet"), "text", {"ab", "", "cd"});  // "ab\n\ncd": 6 tokens
    support::write_string_parquet(path("validation.parquet"), "text", {"xyz"});      // 3 tokens
    support::write_string_parquet(path("test.parquet"), "text", {"q"});              // 1 token, no block
    config.vocabulary_path = path("vocab.json").string();
    config.merges_path = path("merges.txt").string();
    config.train_parquet_paths = {path("train.parquet").string()};
    config.validation_parquet_path = path("validation.parquet").string();
    config.test_parquet_path = path("test.parquet").string();
    config.block_length = 2;
  }

  std::filesystem::path path(const std::string& file_name) const { return folder_.path() / file_name; }

  mixbench::WikiText2TokenizeConfig config;

 private:
  support::ScopedTempDirectory folder_;
};

}  // namespace

TEST(WikiText2Tokenization, should_tokenize_and_cut_the_three_splits_in_order) {
  const TinyCorpus corpus("mixbench-tokenization-splits");
  std::ostringstream progress_output;
  const std::vector<mixbench::TokenizedSplit> splits = mixbench::tokenize_wikitext2_splits(corpus.config, progress_output);
  ASSERT_EQ(splits.size(), 3u);
  EXPECT_EQ(splits[0].blocks.split_name, "train");
  EXPECT_EQ(splits[0].row_count, 3u);
  EXPECT_EQ(splits[0].text_byte_count, 6u);
  EXPECT_EQ(splits[0].token_count, 5u);  // "ab" merges: [ab, \n, \n, c, d]
  EXPECT_EQ(splits[0].blocks.block_count, 2);
  EXPECT_EQ(splits[0].sha256_hex, mixbench::sha256_hex_of_int32_values(splits[0].blocks.token_ids));
  EXPECT_EQ(splits[1].blocks.block_count, 1);
  EXPECT_EQ(splits[2].blocks.split_name, "test");
  EXPECT_EQ(splits[2].blocks.block_count, 0);  // edge: a split shorter than one block
  EXPECT_NE(progress_output.str().find("[heartbeat] tokenize-wikitext2 100.0%"), std::string::npos)
      << progress_output.str();
}

// WikiText-103 ships train in two Parquet shards; split anywhere, even at an
// empty row, the shards must tokenize exactly as the one file they came from.
TEST(WikiText2Tokenization, should_tokenize_train_shards_exactly_as_the_single_file_they_split) {
  TinyCorpus corpus("mixbench-tokenization-shards");
  std::ostringstream progress_output;
  const std::vector<mixbench::TokenizedSplit> single_file_splits =
      mixbench::tokenize_wikitext2_splits(corpus.config, progress_output);
  support::write_string_parquet(corpus.path("train-0.parquet"), "text", {"ab", ""});
  support::write_string_parquet(corpus.path("train-1.parquet"), "text", {"cd"});
  corpus.config.train_parquet_paths = {corpus.path("train-0.parquet").string(), corpus.path("train-1.parquet").string()};
  const std::vector<mixbench::TokenizedSplit> sharded_splits =
      mixbench::tokenize_wikitext2_splits(corpus.config, progress_output);
  EXPECT_EQ(sharded_splits[0].row_count, 3u);
  EXPECT_EQ(sharded_splits[0].text_byte_count, single_file_splits[0].text_byte_count);
  EXPECT_EQ(sharded_splits[0].sha256_hex, single_file_splits[0].sha256_hex);
  corpus.config.train_parquet_paths = {corpus.path("train-1.parquet").string(), corpus.path("train-0.parquet").string()};
  EXPECT_NE(mixbench::tokenize_wikitext2_splits(corpus.config, progress_output)[0].sha256_hex,
            single_file_splits[0].sha256_hex)
      << "shard order is part of the corpus";
}

TEST(WikiText2Tokenization, should_write_the_token_file_that_training_reads) {
  const TinyCorpus corpus("mixbench-tokenization-write");
  mixbench::ExperimentConfig experiment;
  experiment.tokenize = corpus.config;
  experiment.token_data = mixbench::TokenDataConfig{corpus.path("out/tokens.safetensors").string()};
  std::ostringstream output;
  mixbench::run_wikitext2_tokenization(experiment, output);
  const mixbench::TokenBlocks blocks = mixbench::load_token_blocks(corpus.path("out/tokens.safetensors"));
  EXPECT_EQ(blocks.train.shape(0), 2);
  EXPECT_EQ(blocks.block_length, 2);
  EXPECT_NE(output.str().find("train: 3 rows, 6 bytes, 5 tokens, 2 blocks of 2, sha256 "), std::string::npos)
      << output.str();
}

TEST(WikiText2Tokenization, should_accept_matching_pins_and_refuse_to_write_on_a_mismatch) {
  TinyCorpus corpus("mixbench-tokenization-pins");
  std::ostringstream progress_output;
  const std::vector<mixbench::TokenizedSplit> splits = mixbench::tokenize_wikitext2_splits(corpus.config, progress_output);
  EXPECT_NO_THROW(mixbench::require_pinned_digests(splits, {{"train", splits[0].sha256_hex}}));
  EXPECT_NO_THROW(mixbench::require_pinned_digests(splits, {}));

  corpus.config.expected_sha256_by_split = {{"validation", std::string(64, '0')}};
  mixbench::ExperimentConfig experiment;
  experiment.tokenize = corpus.config;
  experiment.token_data = mixbench::TokenDataConfig{corpus.path("tokens.safetensors").string()};
  try {
    mixbench::run_wikitext2_tokenization(experiment, progress_output);
    FAIL() << "expected the pinned digest to stop the run";
  } catch (const std::runtime_error& pin_error) {
    EXPECT_NE(std::string(pin_error.what()).find("validation token blocks have SHA-256"), std::string::npos);
  }
  EXPECT_FALSE(std::filesystem::exists(corpus.path("tokens.safetensors")));
}

TEST(WikiText2Tokenization, should_name_a_missing_parquet_file) {
  TinyCorpus corpus("mixbench-tokenization-missing");
  corpus.config.test_parquet_path = corpus.path("absent.parquet").string();
  std::ostringstream progress_output;
  try {
    (void)mixbench::tokenize_wikitext2_splits(corpus.config, progress_output);
    FAIL() << "expected a missing Parquet file to be rejected";
  } catch (const std::runtime_error& read_error) {
    EXPECT_NE(std::string(read_error.what()).find(corpus.config.test_parquet_path), std::string::npos);
  }
}

TEST(WikiText2Tokenization, should_require_the_tokenize_and_data_sections) {
  mixbench::ExperimentConfig experiment;
  std::ostringstream output;
  EXPECT_THROW(mixbench::run_wikitext2_tokenization(experiment, output), std::invalid_argument);
}
