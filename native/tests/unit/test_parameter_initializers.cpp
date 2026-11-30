#include "mixbench/parameter_initializers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class ParameterInitializers : public support::DeviceTest {};

float largest_magnitude(const std::vector<float>& values) {
  float largest = 0.0f;
  for (float entry : values) largest = std::max(largest, std::abs(entry));
  return largest;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ParameterInitializers);

TEST_P(ParameterInitializers, should_stay_inside_the_fan_in_bound_and_use_most_of_it) {
  const std::vector<float> weights =
      support::to_host_floats(mixbench::fan_in_uniform({64, 64}, 16, 5, GetParam()));
  const float bound = 1.0f / std::sqrt(16.0f);
  EXPECT_LE(largest_magnitude(weights), bound);
  EXPECT_GT(largest_magnitude(weights), 0.9f * bound);
}

TEST_P(ParameterInitializers, should_stay_inside_the_xavier_bound_and_use_most_of_it) {
  const std::vector<float> weights =
      support::to_host_floats(mixbench::xavier_uniform({64, 64}, 32, 16, 5, GetParam()));
  const float bound = std::sqrt(6.0f / 48.0f);
  EXPECT_LE(largest_magnitude(weights), bound);
  EXPECT_GT(largest_magnitude(weights), 0.9f * bound);
}

TEST_P(ParameterInitializers, should_repeat_for_a_seed_and_differ_across_seeds) {
  const std::vector<float> first = support::to_host_floats(mixbench::fan_in_uniform({8}, 4, 7, GetParam()));
  const std::vector<float> repeated = support::to_host_floats(mixbench::fan_in_uniform({8}, 4, 7, GetParam()));
  const std::vector<float> other_seed = support::to_host_floats(mixbench::fan_in_uniform({8}, 4, 8, GetParam()));
  EXPECT_EQ(first, repeated);
  EXPECT_NE(first, other_seed);
}

TEST_P(ParameterInitializers, should_allow_a_fan_of_one) {
  const std::vector<float> weights = support::to_host_floats(mixbench::fan_in_uniform({4}, 1, 3, GetParam()));
  EXPECT_LE(largest_magnitude(weights), 1.0f);
}

TEST_P(ParameterInitializers, should_reject_a_fan_below_one) {
  EXPECT_THROW(mixbench::fan_in_uniform({4}, 0, 3, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::xavier_uniform({4}, 0, 4, 3, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::xavier_uniform({4}, 4, -1, 3, GetParam()), std::invalid_argument);
}
