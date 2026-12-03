#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/token_blocks.hpp"
#include "mixbench/training_batches.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kCorpusBlockCount = 64;

std::vector<int> epoch_order(int seed, int epoch) {
  return mixbench::seeded_block_order(kCorpusBlockCount, mixbench::epoch_block_order_seed(seed, epoch));
}

// Block i holds the token value i in every position, so a gathered batch names its blocks.
mx::array numbered_blocks(int block_count, int block_length) {
  std::vector<int32_t> token_ids;
  for (int block_index = 0; block_index < block_count; ++block_index) {
    token_ids.insert(token_ids.end(), static_cast<std::size_t>(block_length), block_index);
  }
  return mx::array(token_ids.begin(), {block_count, block_length}, mx::int32);
}

std::vector<int> first_tokens_of(const mx::array& micro_batch) {
  const mx::array first_column = mx::contiguous(mx::slice(micro_batch, {0, 0}, {micro_batch.shape(0), 1}));
  mx::eval(first_column);
  return std::vector<int>(first_column.data<int32_t>(), first_column.data<int32_t>() + first_column.size());
}

}  // namespace

TEST(TrainingBatches, should_not_give_seed_43_epoch_0_the_order_of_seed_42_epoch_1) {
  EXPECT_NE(epoch_order(43, 0), epoch_order(42, 1));
  EXPECT_NE(mixbench::epoch_block_order_seed(43, 0), mixbench::epoch_block_order_seed(42, 1));
  EXPECT_NE(mixbench::epoch_block_order_seed(0, 1), mixbench::epoch_block_order_seed(1, 0));
}

TEST(TrainingBatches, should_repeat_an_epoch_order_for_the_same_seed_and_epoch_and_change_it_between_epochs) {
  EXPECT_EQ(epoch_order(42, 3), epoch_order(42, 3));
  EXPECT_NE(epoch_order(42, 0), epoch_order(42, 1));
  std::set<std::uint32_t> distinct_seeds;
  for (int seed = 0; seed < 8; ++seed) {
    for (int epoch = 0; epoch < 8; ++epoch) {
      distinct_seeds.insert(mixbench::epoch_block_order_seed(seed, epoch));
    }
  }
  EXPECT_EQ(distinct_seeds.size(), 64u) << "64 (seed, epoch) pairs must give 64 shuffle seeds";
}

TEST(TrainingBatches, should_reject_a_negative_seed_or_epoch) {
  EXPECT_THROW(mixbench::epoch_block_order_seed(-1, 0), std::invalid_argument);
  EXPECT_THROW(mixbench::epoch_block_order_seed(0, -1), std::invalid_argument);
}

// The distillation runner reseeds dropout per global step with this, so a
// neighbouring (seed, step) pair must not collide the way seed + step did.
TEST(TrainingBatches, should_give_distinct_repeatable_seeds_per_counter_including_the_largest_counter) {
  EXPECT_EQ(mixbench::seed_for_counter(5, 3), mixbench::seed_for_counter(5, 3));
  EXPECT_NE(mixbench::seed_for_counter(5, 3), mixbench::seed_for_counter(6, 2));
  EXPECT_NE(mixbench::seed_for_counter(5, 3), mixbench::seed_for_counter(3, 5));
  EXPECT_NE(mixbench::seed_for_counter(0, 0), mixbench::seed_for_counter(0, 2147483647));
  EXPECT_EQ(mixbench::epoch_block_order_seed(9, 4), mixbench::seed_for_counter(9, 4));
  EXPECT_THROW(mixbench::seed_for_counter(1, -1), std::invalid_argument);
}

TEST(TrainingBatches, should_count_whole_steps_and_reject_a_split_smaller_than_one_effective_batch) {
  EXPECT_EQ(mixbench::steps_in_one_epoch(17, 2, 4), 2);
  EXPECT_EQ(mixbench::steps_in_one_epoch(8, 2, 4), 1);
  EXPECT_THROW(mixbench::steps_in_one_epoch(7, 2, 4), std::invalid_argument);
  EXPECT_THROW(mixbench::steps_in_one_epoch(8, 0, 4), std::invalid_argument);
}

TEST(TrainingBatches, should_cover_every_block_of_an_epoch_exactly_once_across_its_steps) {
  const mx::array train_blocks = numbered_blocks(12, 3);
  const mixbench::BatchSelection selection{2, 3, 42};
  const int epoch_step_count = mixbench::steps_in_one_epoch(12, 2, 3);
  std::vector<int> epoch_blocks;
  for (int step_index = 0; step_index < epoch_step_count; ++step_index) {
    const std::vector<mx::array> micro_batches =
        mixbench::micro_batches_for_step(train_blocks, step_index, epoch_step_count, selection, mx::Device::cpu);
    ASSERT_EQ(micro_batches.size(), 3u);
    for (const mx::array& micro_batch : micro_batches) {
      ASSERT_EQ(micro_batch.shape(), (mx::Shape{2, 3}));
      const std::vector<int> block_numbers = first_tokens_of(micro_batch);
      epoch_blocks.insert(epoch_blocks.end(), block_numbers.begin(), block_numbers.end());
    }
  }
  EXPECT_EQ(epoch_blocks, mixbench::seeded_block_order(12, mixbench::epoch_block_order_seed(42, 0)));
}
