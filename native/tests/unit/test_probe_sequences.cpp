#include "mixbench/probe_sequences.hpp"

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class ProbeSequencesTest : public support::DeviceTest {};

mixbench::TokenSequences counting_sequences() {
  mixbench::TokenSequences sequences;
  sequences.sequence_count = 3;
  sequences.sequence_length = 4;
  for (int token_id = 0; token_id < 12; ++token_id) {
    sequences.token_ids.push_back(token_id);
  }
  return sequences;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ProbeSequencesTest);

TEST(ProbeRandom, should_repeat_the_same_draws_for_the_same_seed) {
  mixbench::ProbeRandom first(42);
  mixbench::ProbeRandom second(42);
  for (int draw_index = 0; draw_index < 20; ++draw_index) {
    EXPECT_EQ(first.next_below(50257), second.next_below(50257));
  }
}

TEST(ProbeRandom, should_draw_different_values_for_different_seeds) {
  mixbench::ProbeRandom first(1);
  mixbench::ProbeRandom second(2);
  std::vector<int> first_draws;
  std::vector<int> second_draws;
  for (int draw_index = 0; draw_index < 10; ++draw_index) {
    first_draws.push_back(first.next_below(50257));
    second_draws.push_back(second.next_below(50257));
  }
  EXPECT_NE(first_draws, second_draws);
}

TEST(ProbeRandom, should_stay_below_the_bound_and_reach_every_value_of_a_small_range) {
  mixbench::ProbeRandom random(7);
  std::set<int> seen_values;
  for (int draw_index = 0; draw_index < 500; ++draw_index) {
    const int drawn = random.next_below(4);
    ASSERT_GE(drawn, 0);
    ASSERT_LT(drawn, 4);
    seen_values.insert(drawn);
  }
  EXPECT_EQ(seen_values.size(), 4U);
  EXPECT_EQ(mixbench::ProbeRandom(9).next_below(1), 0);
}

TEST(ProbeRandom, should_reject_a_non_positive_bound) {
  mixbench::ProbeRandom random(1);
  EXPECT_THROW(random.next_below(0), std::invalid_argument);
  EXPECT_THROW(random.next_below(-3), std::invalid_argument);
}

TEST(ProbeSeed, should_separate_probes_and_settings_but_repeat_for_the_same_pair) {
  EXPECT_EQ(mixbench::probe_seed(5, 1, 64), mixbench::probe_seed(5, 1, 64));
  EXPECT_NE(mixbench::probe_seed(5, 1, 64), mixbench::probe_seed(5, 1, 256));
  EXPECT_NE(mixbench::probe_seed(5, 1, 64), mixbench::probe_seed(5, 2, 64));
  EXPECT_NE(mixbench::probe_seed(5, 1, 64), mixbench::probe_seed(6, 1, 64));
}

TEST_P(ProbeSequencesTest, should_cut_rows_in_order) {
  const mx::array rows = mixbench::token_rows(counting_sequences(), 1, 2, GetParam());
  EXPECT_EQ(rows.shape(), (mx::Shape{2, 4}));
  EXPECT_EQ(rows.dtype(), mx::int32);
  const std::vector<float> host_rows = support::to_host_floats(rows);
  EXPECT_EQ(host_rows, (std::vector<float>{4, 5, 6, 7, 8, 9, 10, 11}));
}

TEST_P(ProbeSequencesTest, should_reject_rows_outside_the_sequences) {
  EXPECT_THROW(mixbench::token_rows(counting_sequences(), 2, 2, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::token_rows(counting_sequences(), -1, 1, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::token_rows(counting_sequences(), 0, 0, GetParam()), std::invalid_argument);
}
