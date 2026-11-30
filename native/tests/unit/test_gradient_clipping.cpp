#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/gradient_clipping.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class GradientClipTest : public support::DeviceTest {};

}  // namespace

TEST_P(GradientClipTest, should_scale_only_when_the_global_norm_is_strictly_above_the_threshold) {
  std::vector<mx::array> gradients = {mx::array(3.0f), mx::array(4.0f)};
  mixbench::clip_gradients_by_global_norm(gradients, 5.0f, GetParam());
  EXPECT_EQ(support::to_host_floats(gradients[0]).front(), 3.0f);
  EXPECT_EQ(support::to_host_floats(gradients[1]).front(), 4.0f);

  std::vector<mx::array> below = {mx::array(3.0f), mx::array(4.0f)};
  mixbench::clip_gradients_by_global_norm(below, 10.0f, GetParam());
  EXPECT_EQ(support::to_host_floats(below[0]).front(), 3.0f);

  std::vector<mx::array> above = {mx::array(3.0f), mx::array(4.0f)};
  mixbench::clip_gradients_by_global_norm(above, 2.5f, GetParam());
  EXPECT_NEAR(support::to_host_floats(above[0]).front(), 1.5f, 1e-5f);
  EXPECT_NEAR(support::to_host_floats(above[1]).front(), 2.0f, 1e-5f);
}

TEST_P(GradientClipTest, should_leave_a_zero_gradient_unchanged) {
  std::vector<mx::array> gradients = {mx::zeros({2}, mx::float32)};
  mixbench::clip_gradients_by_global_norm(gradients, 1.0f, GetParam());
  EXPECT_EQ(support::to_host_floats(gradients[0]), (std::vector<float>{0.0f, 0.0f}));
}

TEST_P(GradientClipTest, should_reject_a_non_positive_threshold_and_an_empty_list) {
  std::vector<mx::array> gradients = {mx::array(1.0f)};
  try {
    mixbench::clip_gradients_by_global_norm(gradients, 0.0f, GetParam());
    FAIL() << "a zero threshold would divide by zero or clip everything";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("positive"), std::string::npos);
  }
  std::vector<mx::array> empty;
  EXPECT_THROW(mixbench::clip_gradients_by_global_norm(empty, 1.0f, GetParam()), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GradientClipTest);
