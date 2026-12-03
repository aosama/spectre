#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "scoped_temp_path.hpp"
#include "mixbench/token_block_writer.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

std::vector<std::int32_t> counting_stream(int token_count) {
  std::vector<std::int32_t> token_stream(static_cast<std::size_t>(token_count));
  std::iota(token_stream.begin(), token_stream.end(), 0);
  return token_stream;
}

std::vector<mixbench::TokenBlockSplit> three_splits(int validation_block_length) {
  return {mixbench::cut_token_blocks("train", counting_stream(9), 4),
          mixbench::cut_token_blocks("validation", counting_stream(4), validation_block_length),
          mixbench::cut_token_blocks("test", counting_stream(3), 4)};
}

std::vector<std::int32_t> host_tokens(const mx::array& token_blocks) {
  const mx::array contiguous_blocks = mx::contiguous(token_blocks);
  mx::eval(contiguous_blocks);
  const std::int32_t* first_token = contiguous_blocks.data<std::int32_t>();
  return {first_token, first_token + contiguous_blocks.size()};
}

}  // namespace

TEST(TokenBlockWriter, should_cut_whole_blocks_and_drop_the_partial_tail) {
  const mixbench::TokenBlockSplit split = mixbench::cut_token_blocks("train", counting_stream(10), 4);
  EXPECT_EQ(split.split_name, "train");
  EXPECT_EQ(split.block_count, 2);
  EXPECT_EQ(split.block_length, 4);
  EXPECT_EQ(split.token_ids, counting_stream(8));
}

TEST(TokenBlockWriter, should_keep_an_exact_multiple_and_give_zero_blocks_for_a_short_stream) {
  EXPECT_EQ(mixbench::cut_token_blocks("train", counting_stream(8), 4).block_count, 2);
  const mixbench::TokenBlockSplit short_split = mixbench::cut_token_blocks("test", counting_stream(3), 4);
  EXPECT_EQ(short_split.block_count, 0);
  EXPECT_TRUE(short_split.token_ids.empty());
  EXPECT_EQ(mixbench::cut_token_blocks("test", {}, 4).block_count, 0);
}

TEST(TokenBlockWriter, should_reject_a_non_positive_block_length) {
  EXPECT_THROW((void)mixbench::cut_token_blocks("train", counting_stream(4), 0), std::invalid_argument);
  EXPECT_THROW((void)mixbench::cut_token_blocks("train", counting_stream(4), -1), std::invalid_argument);
}

TEST(TokenBlockWriter, should_write_a_file_that_the_token_block_loader_reads_back) {
  const support::ScopedTempDirectory output_directory("mixbench-token-block-writer");
  const std::filesystem::path token_file = output_directory.path() / "nested" / "tokens.safetensors";
  mixbench::write_token_block_file(token_file, three_splits(4));
  const mixbench::TokenBlocks blocks = mixbench::load_token_blocks(token_file);
  EXPECT_EQ(blocks.block_length, 4);
  EXPECT_EQ(blocks.train.shape(), (mx::Shape{2, 4}));
  EXPECT_EQ(blocks.validation.shape(), (mx::Shape{1, 4}));
  EXPECT_EQ(blocks.test.shape(), (mx::Shape{0, 4}));
  EXPECT_EQ(host_tokens(blocks.train), counting_stream(8));
}

TEST(TokenBlockWriter, should_reject_a_missing_split_and_mismatched_block_lengths) {
  const support::ScopedTempPath token_file("mixbench-token-block-writer-bad.safetensors");
  std::vector<mixbench::TokenBlockSplit> two_splits = three_splits(4);
  two_splits.pop_back();
  EXPECT_THROW(mixbench::write_token_block_file(token_file.path(), two_splits), std::invalid_argument);
  EXPECT_THROW(mixbench::write_token_block_file(token_file.path(), three_splits(2)), std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(token_file.path()));
}

TEST(TokenBlockWriter, should_name_the_path_when_the_file_cannot_be_written) {
  const support::ScopedTempPath blocking_file("mixbench-token-block-writer-blocker");
  {
    std::ofstream output(blocking_file.path());
    output << "a file where a folder should be";
  }
  const std::filesystem::path token_file = blocking_file.path() / "tokens.safetensors";
  try {
    mixbench::write_token_block_file(token_file, three_splits(4));
    FAIL() << "expected the write to fail";
  } catch (const std::runtime_error& write_error) {
    EXPECT_NE(std::string(write_error.what()).find(blocking_file.path().string()), std::string::npos)
        << write_error.what();
  }
}
