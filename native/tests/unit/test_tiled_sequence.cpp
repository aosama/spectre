// The tiling shared by the sliding window and Hedgehog. Both methods' oracle tests prove the attention
// built on it; these pin the data movement itself at the boundaries where an off-by-one hides.
#include "mixbench/tiled_sequence.hpp"

#include <gtest/gtest.h>

#include <numeric>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class TiledSequence : public support::DeviceTest {};

constexpr int kBatchSize = 2;
constexpr int kHeadCount = 2;
constexpr int kWidth = 3;

// Entry values 1, 2, 3, ... so a zero can only be padding.
mx::array counting_head_states(int token_count, const mx::Device& device) {
  std::vector<float> counting_entries(static_cast<std::size_t>(kBatchSize) * kHeadCount * token_count * kWidth);
  std::iota(counting_entries.begin(), counting_entries.end(), 1.0f);
  return support::to_device_array(counting_entries, {kBatchSize, kHeadCount, token_count, kWidth}, device);
}

// Row `token_row` of the (batch, head) slot `slot` of a (batch, heads, rows, width) tensor.
std::vector<float> row_of(const std::vector<float>& host_entries, int slot, int row_count, int token_row) {
  const std::size_t row_start = (static_cast<std::size_t>(slot) * row_count + token_row) * kWidth;
  return std::vector<float>(host_entries.begin() + row_start, host_entries.begin() + row_start + kWidth);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(TiledSequence);

TEST(TiledSequenceCount, should_round_up_to_whole_tiles) {
  EXPECT_EQ(mixbench::tile_count_for(8, 4), 2);
  EXPECT_EQ(mixbench::tile_count_for(9, 4), 3);
  EXPECT_EQ(mixbench::tile_count_for(1, 4), 1);
  EXPECT_EQ(mixbench::tile_count_for(5, 1), 5);
}

TEST(TiledSequenceCount, should_reject_a_tile_shorter_than_one_token) {
  EXPECT_THROW(mixbench::tile_count_for(8, 0), std::invalid_argument);
  EXPECT_THROW(mixbench::tile_count_for(8, -3), std::invalid_argument);
}

TEST_P(TiledSequence, should_cut_a_whole_number_of_tiles_without_padding) {
  const mx::array tiles = mixbench::cut_into_tiles(counting_head_states(6, GetParam()), 3, GetParam());
  ASSERT_EQ(tiles.shape(), (mx::Shape{kBatchSize, kHeadCount, 2, 3, kWidth}));
  for (const float entry : support::to_host_floats(tiles)) EXPECT_NE(entry, 0.0f);
}

TEST_P(TiledSequence, should_zero_pad_the_end_of_a_ragged_last_tile_only) {
  const mx::array head_states = counting_head_states(5, GetParam());
  const std::vector<float> original = support::to_host_floats(head_states);
  const std::vector<float> tiled = support::to_host_floats(mixbench::cut_into_tiles(head_states, 3, GetParam()));
  // Per (batch, head) slot: 2 tiles of 3 rows hold the 5 real rows, then one all-zero padding row.
  for (int slot = 0; slot < kBatchSize * kHeadCount; ++slot) {
    for (int token_row = 0; token_row < 5; ++token_row) {
      EXPECT_EQ(row_of(tiled, slot, 6, token_row), row_of(original, slot, 5, token_row)) << slot << "/" << token_row;
    }
    EXPECT_EQ(row_of(tiled, slot, 6, 5), (std::vector<float>(kWidth, 0.0f))) << "slot " << slot;
  }
}

TEST_P(TiledSequence, should_pad_a_sequence_shorter_than_one_tile_into_a_single_tile) {
  const mx::array tiles = mixbench::cut_into_tiles(counting_head_states(2, GetParam()), 5, GetParam());
  EXPECT_EQ(tiles.shape(), (mx::Shape{kBatchSize, kHeadCount, 1, 5, kWidth}));
}

TEST_P(TiledSequence, should_reject_cutting_a_tensor_that_is_not_rank_4_or_a_tile_below_one) {
  EXPECT_THROW(mixbench::cut_into_tiles(mx::zeros({4, 3}, mx::float32, GetParam()), 2, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(mixbench::cut_into_tiles(counting_head_states(4, GetParam()), 0, GetParam()), std::invalid_argument);
}

TEST_P(TiledSequence, should_precede_each_tile_with_the_previous_one_and_zeros_before_the_first) {
  const mx::array tiles = mixbench::cut_into_tiles(counting_head_states(6, GetParam()), 2, GetParam());
  const mx::array paired = mixbench::with_previous_tile(tiles, GetParam());
  ASSERT_EQ(paired.shape(), (mx::Shape{kBatchSize, kHeadCount, 3, 4, kWidth}));
  const std::vector<float> tile_entries = support::to_host_floats(tiles);
  const std::vector<float> paired_entries = support::to_host_floats(paired);
  // Rows of one (batch, head) slot are laid out tile after tile: tile t, row r is row t * 2 + r of 6.
  for (int slot = 0; slot < kBatchSize * kHeadCount; ++slot) {
    for (int tile_index = 0; tile_index < 3; ++tile_index) {
      for (int row_in_pair = 0; row_in_pair < 4; ++row_in_pair) {
        const std::size_t pair_row_start = ((static_cast<std::size_t>(slot) * 3 + tile_index) * 4 + row_in_pair) * kWidth;
        const std::vector<float> actual(paired_entries.begin() + pair_row_start,
                                        paired_entries.begin() + pair_row_start + kWidth);
        const bool is_previous_tile_row = row_in_pair < 2;
        std::vector<float> expected(kWidth, 0.0f);
        if (!is_previous_tile_row) {
          expected = row_of(tile_entries, slot, 6, tile_index * 2 + row_in_pair - 2);
        } else if (tile_index > 0) {
          expected = row_of(tile_entries, slot, 6, (tile_index - 1) * 2 + row_in_pair);
        }
        EXPECT_EQ(actual, expected) << "slot " << slot << " tile " << tile_index << " row " << row_in_pair;
      }
    }
  }
}

TEST_P(TiledSequence, should_pair_a_single_tile_with_an_all_zero_previous_tile) {
  const mx::array tiles = mixbench::cut_into_tiles(counting_head_states(3, GetParam()), 3, GetParam());
  const mx::array paired = mixbench::with_previous_tile(tiles, GetParam());
  ASSERT_EQ(paired.shape(), (mx::Shape{kBatchSize, kHeadCount, 1, 6, kWidth}));
  const std::vector<float> paired_entries = support::to_host_floats(paired);
  for (int slot = 0; slot < kBatchSize * kHeadCount; ++slot) {
    for (int row_in_pair = 0; row_in_pair < 3; ++row_in_pair) {
      EXPECT_EQ(row_of(paired_entries, slot, 6, row_in_pair), (std::vector<float>(kWidth, 0.0f)));
    }
    EXPECT_NE(row_of(paired_entries, slot, 6, 3), (std::vector<float>(kWidth, 0.0f)));
  }
}

TEST_P(TiledSequence, should_reject_pairing_a_tensor_that_is_not_rank_5) {
  EXPECT_THROW(mixbench::with_previous_tile(counting_head_states(4, GetParam()), GetParam()), std::invalid_argument);
}
