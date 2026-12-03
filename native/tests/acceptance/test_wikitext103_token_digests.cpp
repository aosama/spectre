#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "mixbench/experiment_config.hpp"
#include "mixbench/wikitext2_tokenization.hpp"

namespace {

// WikiText-103 (Issue #26). Validation and test are the WikiText-2 files byte
// for byte, so their pins are the WikiText-2 pins the Python export set; equal
// digests prove the shard reader and the tokenizer did not drift. Train has no
// independent reference: its pin is the first C++ run's. The numbers are
// written out here, not read from the config, so a config edit cannot move them.
struct PinnedSplit {
  int block_count;
  const char* sha256_hex;
};

const std::map<std::string, PinnedSplit> kPinnedSplits = {
    {"train", {115718, "97123f5f1a3579dbd91f53cca28ab8cc35502d8daa7c12c4d8bbdeaf9925413d"}},
    {"validation", {242, "47fa01750b30f75e74fe380caa0976acfac326d64b0c046b09d940b09046e10c"}},
    {"test", {277, "bd923ea6e61d1d2ca19180ffad2ca4297434dc3afd5a8800678980b948acdf78"}},
};

std::string from_repository_root(const std::string& relative_path) {
  return (std::filesystem::path(MIXBENCH_REPOSITORY_ROOT) / relative_path).string();
}

mixbench::WikiText2TokenizeConfig committed_tokenize_config() {
  const mixbench::ExperimentConfig experiment = mixbench::load_experiment_config(
      std::filesystem::path(MIXBENCH_CONFIG_DIR) / "tokenize-wikitext103.yaml");
  mixbench::WikiText2TokenizeConfig tokenize_config = mixbench::require_tokenize(experiment);
  tokenize_config.vocabulary_path = from_repository_root(tokenize_config.vocabulary_path);
  tokenize_config.merges_path = from_repository_root(tokenize_config.merges_path);
  for (std::string& train_shard_path : tokenize_config.train_parquet_paths) {
    train_shard_path = from_repository_root(train_shard_path);
  }
  tokenize_config.validation_parquet_path = from_repository_root(tokenize_config.validation_parquet_path);
  tokenize_config.test_parquet_path = from_repository_root(tokenize_config.test_parquet_path);
  return tokenize_config;
}

std::vector<std::string> missing_inputs(const mixbench::WikiText2TokenizeConfig& tokenize_config) {
  std::vector<std::string> input_paths = tokenize_config.train_parquet_paths;
  input_paths.insert(input_paths.end(), {tokenize_config.vocabulary_path, tokenize_config.merges_path,
                                         tokenize_config.validation_parquet_path, tokenize_config.test_parquet_path});
  std::vector<std::string> absent_paths;
  for (const std::string& input_path : input_paths) {
    if (!std::filesystem::exists(input_path)) {
      absent_paths.push_back(input_path);
    }
  }
  return absent_paths;
}

}  // namespace

// Unlike WikiText-2, WikiText-103 is an optional 300 MB download, so a clone
// without the data/wikitext-103-raw-v1 symlinks (native/README.md) skips this
// test and names what is missing instead of failing. About 40 s and 4 GB on the CPU.
TEST(WikiText103TokenDigests, should_match_the_wikitext2_validation_and_test_digests_and_the_pinned_train) {
  const mixbench::WikiText2TokenizeConfig tokenize_config = committed_tokenize_config();
  const std::vector<std::string> absent_paths = missing_inputs(tokenize_config);
  if (!absent_paths.empty()) {
    GTEST_SKIP() << "WikiText-103 inputs absent, first missing: " << absent_paths.front();
  }
  const std::vector<mixbench::TokenizedSplit> tokenized_splits =
      mixbench::tokenize_wikitext2_splits(tokenize_config, std::cout);
  ASSERT_EQ(tokenized_splits.size(), kPinnedSplits.size());
  for (const mixbench::TokenizedSplit& split : tokenized_splits) {
    const PinnedSplit& pinned = kPinnedSplits.at(split.blocks.split_name);
    EXPECT_EQ(split.blocks.block_count, pinned.block_count) << split.blocks.split_name;
    EXPECT_EQ(split.sha256_hex, pinned.sha256_hex) << split.blocks.split_name;
  }
}
