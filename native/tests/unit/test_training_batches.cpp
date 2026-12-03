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

// Recorded once from the purpose-tagged hash (SeedPurpose::EpochBlockOrder).
constexpr std::uint32_t kPinnedSeed42Epoch0 = 394001626u;
constexpr std::uint32_t kPinnedSeed42Epoch1 = 2193248573u;
constexpr std::uint32_t kPinnedSeed0LargestEpoch = 1253779783u;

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
  EXPECT_EQ(mixbench::step_dropout_seed(5, 3), mixbench::step_dropout_seed(5, 3));
  EXPECT_NE(mixbench::step_dropout_seed(5, 3), mixbench::step_dropout_seed(6, 2));
  EXPECT_NE(mixbench::step_dropout_seed(5, 3), mixbench::step_dropout_seed(3, 5));
  EXPECT_NE(mixbench::step_dropout_seed(0, 0), mixbench::step_dropout_seed(0, 2147483647));
  EXPECT_THROW(mixbench::step_dropout_seed(1, -1), std::invalid_argument);
  EXPECT_THROW(mixbench::seed_for_counter(mixbench::SeedPurpose::StepDropout, -1, 0), std::invalid_argument);
}

// Before the purpose tag, the shuffle of epoch e and the dropout key of global
// step e were the same number, so the two random streams were coupled.
TEST(TrainingBatches, should_derive_different_seeds_for_the_shuffle_and_dropout_of_the_same_counter) {
  for (int counter = 0; counter < 64; ++counter) {
    EXPECT_NE(mixbench::epoch_block_order_seed(9, counter), mixbench::step_dropout_seed(9, counter)) << counter;
  }
  EXPECT_NE(mixbench::epoch_block_order_seed(0, 0), mixbench::step_dropout_seed(0, 0));
  EXPECT_EQ(mixbench::epoch_block_order_seed(9, 4),
            mixbench::seed_for_counter(mixbench::SeedPurpose::EpochBlockOrder, 9, 4));
}

// A golden pin: every run's data order hangs on these numbers, so a change to
// the hash or its purpose tag must be a deliberate, documented decision
// (docs/deviations.md), not a refactor side effect.
TEST(TrainingBatches, should_keep_the_pinned_epoch_shuffle_seeds_for_fixed_inputs) {
  EXPECT_EQ(mixbench::epoch_block_order_seed(42, 0), kPinnedSeed42Epoch0);
  EXPECT_EQ(mixbench::epoch_block_order_seed(42, 1), kPinnedSeed42Epoch1);
  EXPECT_EQ(mixbench::epoch_block_order_seed(0, 2147483647), kPinnedSeed0LargestEpoch);
}

TEST(TrainingBatches, should_reject_step_counts_that_do_not_describe_the_split) {
  const mx::array train_blocks = numbered_blocks(12, 3);
  const mixbench::BatchSelection selection{2, 3, 42};
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, 0, selection, mx::Device::cpu), std::invalid_argument)
      << "a zero epoch_step_count would divide by zero";
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, -1, selection, mx::Device::cpu),
               std::invalid_argument);
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, 3, selection, mx::Device::cpu), std::invalid_argument)
      << "12 blocks at 2 x 3 make 2 steps; a third would read past the split";
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, 1, selection, mx::Device::cpu), std::invalid_argument)
      << "one step per epoch would silently skip half the split";
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, -1, 2, selection, mx::Device::cpu),
               std::invalid_argument);
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, 2, mixbench::BatchSelection{0, 3, 42}, mx::Device::cpu),
               std::invalid_argument);
  EXPECT_THROW(mixbench::micro_batches_for_step(train_blocks, 0, 2, mixbench::BatchSelection{2, 0, 42}, mx::Device::cpu),
               std::invalid_argument);
}

TEST(TrainingBatches, should_accept_the_last_step_of_a_later_epoch_at_the_boundary) {
  const mx::array train_blocks = numbered_blocks(12, 3);
  const mixbench::BatchSelection selection{2, 3, 42};
  const std::vector<mx::array> micro_batches =
      mixbench::micro_batches_for_step(train_blocks, 5, 2, selection, mx::Device::cpu);
  ASSERT_EQ(micro_batches.size(), 3u);
  const std::vector<int> epoch_two_order = mixbench::seeded_block_order(12, mixbench::epoch_block_order_seed(42, 2));
  EXPECT_EQ(first_tokens_of(micro_batches[0]), (std::vector<int>{epoch_two_order[6], epoch_two_order[7]}));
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
