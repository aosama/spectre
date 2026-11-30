#include "mixbench/affine.hpp"

#include <gtest/gtest.h>

#include <exception>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class Affine : public support::DeviceTest {};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Affine);

TEST_P(Affine, should_multiply_by_an_in_out_weight_and_add_the_bias) {
  // input (1, 2) @ weight (2, 3) + bias (3): weights are stored (in, out).
  const mx::array input = support::to_device_array({1.0f, 2.0f}, {1, 2}, GetParam());
  const mx::array weight = support::to_device_array({1.0f, 0.0f, 2.0f, 0.0f, 1.0f, 3.0f}, {2, 3}, GetParam());
  const mx::array bias = support::to_device_array({0.5f, -0.5f, 1.0f}, {3}, GetParam());
  const std::vector<float> projected = support::to_host_floats(mixbench::affine(input, weight, bias, GetParam()));
  EXPECT_EQ(projected, (std::vector<float>{1.5f, 1.5f, 9.0f}));
}

TEST_P(Affine, should_project_every_row_of_a_batched_input) {
  const mx::array input = mx::ones({2, 4, 3}, mx::float32, GetParam());
  const mx::array weight = mx::ones({3, 5}, mx::float32, GetParam());
  const mx::array bias = mx::zeros({5}, mx::float32, GetParam());
  const mx::array projected = mixbench::affine(input, weight, bias, GetParam());
  EXPECT_EQ(projected.shape(), (mx::Shape{2, 4, 5}));
  EXPECT_EQ(support::to_host_floats(projected)[0], 3.0f);
}

TEST_P(Affine, should_reject_a_weight_whose_input_width_does_not_match) {
  const mx::array input = mx::ones({1, 2}, mx::float32, GetParam());
  const mx::array weight = mx::ones({3, 4}, mx::float32, GetParam());
  const mx::array bias = mx::zeros({4}, mx::float32, GetParam());
  EXPECT_THROW(support::to_host_floats(mixbench::affine(input, weight, bias, GetParam())), std::exception);
}
