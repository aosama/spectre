#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "mixbench/experiment_config.hpp"
#include "mixbench/wikitext2_tokenization.hpp"

namespace {

// The WikiText-2 corpus as the Python export produced it (Issue #5, T6.2): block
// counts and the SHA-256 of each split's little-endian int32 blocks. After
// Python is retired (T6.1) these numbers are the permanent record of the corpus.
// They are written out here on purpose, not read from the config, so a config
// edit cannot move the bar.
struct PinnedSplit {
  int block_count;
  const char* sha256_hex;
};

const std::map<std::string, PinnedSplit> kPinnedSplits = {
    {"train", {2347, "4007ca1ded197406e2120a43fe297e558c355e88e46d5889fccd94c819e49a10"}},
    {"validation", {242, "47fa01750b30f75e74fe380caa0976acfac326d64b0c046b09d940b09046e10c"}},
    {"test", {277, "bd923ea6e61d1d2ca19180ffad2ca4297434dc3afd5a8800678980b948acdf78"}},
};

// The committed config names inputs relative to the repo root; ctest runs from the build folder.
std::string from_repository_root(const std::string& relative_path) {
  return (std::filesystem::path(MIXBENCH_REPOSITORY_ROOT) / relative_path).string();
}

mixbench::WikiText2TokenizeConfig committed_tokenize_config() {
  const mixbench::ExperimentConfig experiment = mixbench::load_experiment_config(
      std::filesystem::path(MIXBENCH_CONFIG_DIR) / "tokenize-wikitext2.yaml");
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

}  // namespace

// Needs the weights/gpt2-tokenizer and data/wikitext-2-raw-v1 symlinks
// (native/README.md); a missing input fails with its path, because an
// acceptance run that silently skipped would prove nothing.
TEST(WikiText2TokenDigests, should_reproduce_the_python_token_blocks_bit_for_bit) {
  const mixbench::WikiText2TokenizeConfig tokenize_config = committed_tokenize_config();
  EXPECT_EQ(tokenize_config.block_length, 1024);
  const std::vector<mixbench::TokenizedSplit> tokenized_splits =
      mixbench::tokenize_wikitext2_splits(tokenize_config, std::cout);
  ASSERT_EQ(tokenized_splits.size(), kPinnedSplits.size());
  for (const mixbench::TokenizedSplit& split : tokenized_splits) {
    const PinnedSplit& pinned = kPinnedSplits.at(split.blocks.split_name);
    EXPECT_EQ(split.blocks.block_count, pinned.block_count) << split.blocks.split_name;
    EXPECT_EQ(split.blocks.block_length, 1024) << split.blocks.split_name;
    EXPECT_EQ(split.sha256_hex, pinned.sha256_hex) << split.blocks.split_name;
  }
}
