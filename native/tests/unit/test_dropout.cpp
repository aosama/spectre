#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "mlx_test_support.hpp"
#include "mixbench/dropout.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class DropoutTest : public support::DeviceTest {};

}  // namespace

TEST_P(DropoutTest, should_keep_every_value_when_the_rate_is_zero_or_the_model_is_evaluating) {
  const mx::array activations = support::to_device_array({1.5f, -2.0f, 0.25f}, {3}, GetParam());
  const std::vector<float> original = support::to_host_floats(activations);
  EXPECT_EQ(support::to_host_floats(mixbench::apply_dropout(activations, 0.0f, true, GetParam())), original);
  EXPECT_EQ(support::to_host_floats(mixbench::apply_dropout(activations, 0.5f, false, GetParam())), original);
}

TEST_P(DropoutTest, should_scale_the_kept_values_by_the_inverse_keep_probability) {
  mx::random::seed(11);
  const mx::array activations = mx::ones({64}, mx::float32);
  const std::vector<float> dropped = support::to_host_floats(mixbench::apply_dropout(activations, 0.5f, true, GetParam()));
  bool saw_dropped = false;
  bool saw_kept = false;
  for (const float entry : dropped) {
    if (entry == 0.0f) {
      saw_dropped = true;
    } else {
      saw_kept = true;
      EXPECT_NEAR(entry, 2.0f, 1e-5f);
    }
  }
  EXPECT_TRUE(saw_dropped);
  EXPECT_TRUE(saw_kept);
}

TEST_P(DropoutTest, should_reject_a_rate_outside_the_half_open_unit_interval) {
  const mx::array activations = mx::ones({2}, mx::float32);
  try {
    mixbench::apply_dropout(activations, 1.0f, true, GetParam());
    FAIL() << "p = 1 would divide by zero";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("dropout"), std::string::npos);
  }
  EXPECT_THROW(mixbench::apply_dropout(activations, -0.1f, true, GetParam()), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DropoutTest);
