#include <gtest/gtest.h>

#include <vector>

#include "mixbench/host_reduction.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class HostReductionTest : public support::DeviceTest {};

}  // namespace

TEST_P(HostReductionTest, should_sum_float_losses_and_boolean_hits) {
  const mx::array per_token_losses = mx::array({0.5f, 1.25f, 2.0f, 4.0f}, {2, 2});
  EXPECT_DOUBLE_EQ(mixbench::host_sum(per_token_losses, GetParam()), 7.75);
  const mx::array query_hits = mx::array({true, false, true, true, false}, {5});
  EXPECT_DOUBLE_EQ(mixbench::host_sum(query_hits, GetParam()), 3.0) << "MQAR counts hits from a boolean mask";
}

// data<T>() ignores strides, so a transposed or sliced view must be made
// contiguous before the host loop reads it.
TEST_P(HostReductionTest, should_sum_a_strided_view_by_its_logical_elements) {
  const mx::array full_losses = mx::reshape(mx::arange(12, mx::float32, GetParam()), {3, 4}, GetParam());
  const mx::array second_column = mx::slice(full_losses, {0, 1}, {3, 2}, GetParam());
  EXPECT_DOUBLE_EQ(mixbench::host_sum(second_column, GetParam()), 1.0 + 5.0 + 9.0);
  EXPECT_DOUBLE_EQ(mixbench::host_sum(mx::transpose(full_losses, GetParam()), GetParam()), 66.0);
}

TEST_P(HostReductionTest, should_return_zero_for_an_empty_array) {
  EXPECT_DOUBLE_EQ(mixbench::host_sum(mx::zeros({0, 3}, mx::float32, GetParam()), GetParam()), 0.0);
}

// A float32 running total stops changing once it is 2^24 larger than each term;
// the double accumulator keeps every one of these hits.
TEST_P(HostReductionTest, should_keep_precision_a_float32_total_would_lose) {
  std::vector<float> many_losses(static_cast<std::size_t>(1 << 20), 1.0f);
  many_losses.front() = 16777216.0f;
  const mx::array loss_terms(many_losses.begin(), {static_cast<int>(many_losses.size())}, mx::float32);
  EXPECT_DOUBLE_EQ(mixbench::host_sum(loss_terms, GetParam()), 16777216.0 + static_cast<double>((1 << 20) - 1));
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(HostReductionTest);
