#include "mixbench/activations.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class Activations : public support::DeviceTest {};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Activations);

TEST_P(Activations, should_evaluate_gelu_with_the_tanh_approximation) {
  const mx::array activations = support::to_device_array({0.0f, 1.0f, -1.0f, 6.0f, -6.0f}, {5}, GetParam());
  const std::vector<float> activated = support::to_host_floats(mixbench::gelu_tanh(activations, GetParam()));
  EXPECT_NEAR(activated[0], 0.0f, 1e-7);
  EXPECT_NEAR(activated[1], 0.841192f, 1e-5);
  EXPECT_NEAR(activated[2], -0.158808f, 1e-5);
  EXPECT_NEAR(activated[3], 6.0f, 1e-4);  // large positive: identity
  EXPECT_NEAR(activated[4], 0.0f, 1e-4);  // large negative: zero
}

TEST_P(Activations, should_keep_the_shape_of_an_empty_input) {
  const mx::array empty_activations = mx::zeros({0, 3}, mx::float32, GetParam());
  EXPECT_EQ(mixbench::gelu_tanh(empty_activations, GetParam()).shape(), (mx::Shape{0, 3}));
}

TEST_P(Activations, should_propagate_a_nan_input_instead_of_hiding_it) {
  const mx::array activations = support::to_device_array({std::nanf("")}, {1}, GetParam());
  EXPECT_TRUE(std::isnan(support::to_host_floats(mixbench::gelu_tanh(activations, GetParam()))[0]));
}
