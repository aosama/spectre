#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "log_linear_gated_delta_reference.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_cascade.hpp"
#include "mixbench/log_linear_gated_deltanet/level_masks.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

// t = 0, 1 and 2^k - 1, 2^k, 2^k + 1 for k = 1..10.
std::vector<int> boundary_positions() {
  std::vector<int> positions{0, 1};
  for (int exponent = 1; exponent <= 10; ++exponent) {
    for (const int offset : {-1, 0, 1}) positions.push_back((1 << exponent) + offset);
  }
  return positions;
}

}  // namespace

TEST(FenwickLevels, should_partition_the_past_into_buckets_of_the_documented_sizes_at_power_of_two_boundaries) {
  for (const int query : boundary_positions()) {
    const std::vector<int> greedy_levels = log_linear_gated_delta_oracle::greedy_bucket_levels(query);
    ASSERT_EQ(greedy_levels.size(), static_cast<std::size_t>(query) + 1);
    std::vector<int> bucket_sizes(static_cast<std::size_t>(log_linear::level_count_for_length(query + 1)), 0);
    for (int source = 0; source <= query; ++source) {
      const int level = log_linear::fenwick_level(query, source);
      EXPECT_EQ(level, greedy_levels[static_cast<std::size_t>(source)]) << "t=" << query << " s=" << source;
      ASSERT_LT(level, static_cast<int>(bucket_sizes.size())) << "t=" << query;
      ++bucket_sizes[static_cast<std::size_t>(level)];
    }
    EXPECT_EQ(bucket_sizes[0], 1) << "level 0 is the query alone";
    for (int level = 1; level < static_cast<int>(bucket_sizes.size()); ++level) {
      const bool bit_set = ((query >> (level - 1)) & 1) == 1;
      EXPECT_EQ(bucket_sizes[static_cast<std::size_t>(level)], bit_set ? 1 << (level - 1) : 0) << "t=" << query << " level " << level;
    }
  }
}

TEST(FenwickLevels, should_count_levels_and_bits_at_the_edges) {
  EXPECT_EQ(log_linear::level_count_for_length(1), 1);
  EXPECT_EQ(log_linear::level_count_for_length(2), 2);
  EXPECT_EQ(log_linear::level_count_for_length(1024), 11);
  EXPECT_EQ(log_linear::level_count_for_length(1025), 12);
  EXPECT_EQ(log_linear::level_count_for_length(65536), 17);
  EXPECT_EQ(log_linear::bit_length(0), 0);
  EXPECT_EQ(log_linear::lowest_set_bit(1), 0);
  EXPECT_EQ(log_linear::lowest_set_bit(96), 5);
  EXPECT_TRUE(log_linear::is_power_of_two(64));
  EXPECT_FALSE(log_linear::is_power_of_two(48));
  EXPECT_FALSE(log_linear::is_power_of_two(0));
  EXPECT_EQ(log_linear::log2_of_power_of_two(64), 6);
}

TEST(FenwickLevels, should_reject_positions_and_values_outside_their_domain) {
  EXPECT_THROW(log_linear::fenwick_level(3, 4), std::invalid_argument);
  EXPECT_THROW(log_linear::fenwick_level(3, -1), std::invalid_argument);
  EXPECT_THROW(log_linear::lowest_set_bit(0), std::invalid_argument);
  EXPECT_THROW(log_linear::bit_length(-2), std::invalid_argument);
  EXPECT_THROW(log_linear::level_count_for_length(0), std::invalid_argument);
  EXPECT_THROW(log_linear::log2_of_power_of_two(12), std::invalid_argument);
  EXPECT_THROW(log_linear_gated_delta_oracle::greedy_bucket_levels(-1), std::invalid_argument);
}

TEST(FenwickLevels, should_give_one_constant_level_index_per_chunk_with_seven_levels_at_sixty_four) {
  const std::vector<int> expected_row_five{3, 3, 3, 3, 1, 0, 0, 0};  // s = 0..3 level 3, s = 4 level 1, self 0
  mx::array level_index = mx::contiguous(log_linear::intra_chunk_level_index(8, mx::Device::cpu));
  mx::eval(level_index);
  const std::int32_t* levels = level_index.data<std::int32_t>();
  for (int column = 0; column < 8; ++column) EXPECT_EQ(levels[5 * 8 + column], expected_row_five[static_cast<std::size_t>(column)]);
  mx::array chunk_levels = mx::max(log_linear::intra_chunk_level_index(64, mx::Device::cpu));
  mx::eval(chunk_levels);
  EXPECT_EQ(chunk_levels.item<std::int32_t>(), 6);  // levels 0..6: the design's seven masks
  EXPECT_THROW(log_linear::intra_chunk_level_index(0), std::invalid_argument);
}

TEST(FenwickCascade, should_move_levels_up_to_the_lowest_set_bit_into_the_next_and_keep_the_sum) {
  // Levels hold 1, 2, 4, 8 (B = H = 1, a scalar per level); a cascade with z = 1 empties 0 and 1 into 2.
  const mx::array levels = mx::reshape(mx::array({1.0f, 2.0f, 4.0f, 8.0f}), {1, 1, 4, 1}, mx::Device::cpu);
  EXPECT_EQ(mixbench::testing::to_host_floats(log_linear::cascade_levels(levels, 1, mx::Device::cpu)),
            (std::vector<float>{0.0f, 0.0f, 7.0f, 8.0f}));
  EXPECT_EQ(mixbench::testing::to_host_floats(log_linear::cascade_levels(levels, 2, mx::Device::cpu)),
            (std::vector<float>{0.0f, 0.0f, 0.0f, 15.0f}));
  EXPECT_THROW(log_linear::cascade_levels(levels, 3, mx::Device::cpu), std::invalid_argument);  // no level 4
  EXPECT_THROW(log_linear::cascade_levels(levels, -1, mx::Device::cpu), std::invalid_argument);
  EXPECT_THROW(log_linear::cascade_levels(mx::zeros({4, 1}), 0, mx::Device::cpu), std::invalid_argument);
}
