#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

mixbench::NamedParameters three_splits(const mx::Device& device, int validation_width) {
  const std::vector<int32_t> train_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int32_t> validation_tokens = {9, 8, 7, 6};
  const std::vector<int32_t> test_tokens = {4, 3, 2, 1};
  mixbench::NamedParameters tensors;
  tensors.emplace("train", mx::copy(mx::array(train_tokens.begin(), {2, 4}, mx::int32), device));
  tensors.emplace("validation",
                  mx::copy(mx::array(validation_tokens.begin(), {1, validation_width}, mx::int32), device));
  tensors.emplace("test", mx::copy(mx::array(test_tokens.begin(), {1, 4}, mx::int32), device));
  return tensors;
}

class TokenBlocksTest : public support::DeviceTest {};

}  // namespace

TEST_P(TokenBlocksTest, should_load_the_three_int32_splits) {
  const support::ScopedTempPath token_file("mixbench-token-blocks-ok.safetensors");
  mixbench::save_named_parameters(token_file.path(), three_splits(GetParam(), 4));
  const mixbench::TokenBlocks blocks = mixbench::load_token_blocks(token_file.path());
  EXPECT_EQ(blocks.block_length, 4);
  EXPECT_EQ(blocks.train.shape(0), 2);
  EXPECT_EQ(support::to_host_floats(mx::astype(blocks.train, mx::float32))[0], 1.0f);
  EXPECT_EQ(support::to_host_floats(mx::astype(blocks.test, mx::float32)).back(), 1.0f);
}

TEST_P(TokenBlocksTest, should_reject_an_unknown_tensor_and_a_width_mismatch) {
  const support::ScopedTempPath unknown_file("mixbench-token-blocks-unknown.safetensors");
  mixbench::NamedParameters with_extra = three_splits(GetParam(), 4);
  with_extra.emplace("note", mx::zeros({1}, mx::float32));
  mixbench::save_named_parameters(unknown_file.path(), with_extra);
  EXPECT_THROW(mixbench::load_token_blocks(unknown_file.path()), std::invalid_argument);

  const support::ScopedTempPath mismatch_file("mixbench-token-blocks-width.safetensors");
  mixbench::save_named_parameters(mismatch_file.path(), three_splits(GetParam(), 2));
  try {
    mixbench::load_token_blocks(mismatch_file.path());
    FAIL() << "mismatched block length should throw";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("does not match"), std::string::npos);
  }
}

TEST(TokenBlockOrder, should_be_a_pure_function_of_the_seed) {
  const std::vector<int> first = mixbench::seeded_block_order(6, 42);
  EXPECT_EQ(first, mixbench::seeded_block_order(6, 42));
  std::vector<int> sorted = first;
  std::sort(sorted.begin(), sorted.end());
  EXPECT_EQ(sorted, (std::vector<int>{0, 1, 2, 3, 4, 5}));
  EXPECT_NE(first, mixbench::seeded_block_order(6, 43));
}

TEST(TokenBlockOrder, should_reject_a_negative_count_and_allow_an_empty_split) {
  EXPECT_THROW(mixbench::seeded_block_order(-1, 1), std::invalid_argument);
  EXPECT_TRUE(mixbench::seeded_block_order(0, 1).empty());
  EXPECT_EQ(mixbench::seeded_block_order(1, 7), (std::vector<int>{0}));
}

TEST_P(TokenBlocksTest, should_gather_rows_in_the_requested_order) {
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6};
  const mx::array blocks = mx::copy(mx::array(tokens.begin(), {3, 2}, mx::int32), GetParam());
  const std::vector<float> gathered =
      support::to_host_floats(mx::astype(mixbench::gather_token_blocks(blocks, {2, 0}, GetParam()), mx::float32));
  EXPECT_EQ(gathered, (std::vector<float>{5, 6, 1, 2}));
}

TEST_P(TokenBlocksTest, should_reject_an_empty_selection_and_an_index_past_the_end) {
  const mx::array blocks = mx::zeros({2, 3}, mx::int32);
  EXPECT_THROW(mixbench::gather_token_blocks(blocks, {}, GetParam()), std::invalid_argument);
  try {
    mixbench::gather_token_blocks(blocks, {2}, GetParam());
    FAIL() << "index 2 is outside 2 blocks";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("outside"), std::string::npos);
  }
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(TokenBlocksTest);
