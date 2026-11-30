#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <mlx/mlx.h>

#include "mlx_test_support.hpp"
#include "mixbench/matmul_precision.hpp"

namespace {

namespace mx = mlx::core;
using mixbench::testing::DeviceTest;

// Largest |MLX - double reference| over the largest |reference|, for a
// (rows x inner) @ (inner x columns) product of deterministic normal values.
double matmul_error_relative_to_peak(int rows, int inner, int columns, const mx::Device& device) {
  const std::vector<float> left_values = mixbench::testing::random_float_values(rows * inner, 11);
  const std::vector<float> right_values = mixbench::testing::random_float_values(inner * columns, 12);
  const mx::array product = mx::matmul(mixbench::testing::to_device_array(left_values, {rows, inner}, device),
                                       mixbench::testing::to_device_array(right_values, {inner, columns}, device), device);
  const std::vector<float> product_values = mixbench::testing::to_host_floats(product);
  double peak_magnitude = 0.0;
  double worst_error = 0.0;
  for (int row_index = 0; row_index < rows; ++row_index) {
    for (int column_index = 0; column_index < columns; ++column_index) {
      double reference_entry = 0.0;
      for (int inner_index = 0; inner_index < inner; ++inner_index) {
        reference_entry += double(left_values[row_index * inner + inner_index]) *
                           double(right_values[inner_index * columns + column_index]);
      }
      peak_magnitude = std::max(peak_magnitude, std::abs(reference_entry));
      worst_error = std::max(worst_error, std::abs(product_values[row_index * columns + column_index] - reference_entry));
    }
  }
  return worst_error / peak_magnitude;
}

class MatmulPrecisionTest : public DeviceTest {};

TEST_P(MatmulPrecisionTest, should_match_a_double_reference_to_float32_accuracy_by_default_in_tests) {
  EXPECT_EQ(mixbench::current_matmul_precision(), mixbench::MatmulPrecision::Float32);
  EXPECT_LT(matmul_error_relative_to_peak(64, 96, 48, GetParam()), 1e-5);
}

TEST_P(MatmulPrecisionTest, should_stay_float32_accurate_for_a_one_by_one_product) {
  EXPECT_LT(matmul_error_relative_to_peak(1, 1, 1, GetParam()), 1e-6);
}

TEST_P(MatmulPrecisionTest, should_report_the_precision_that_was_applied) {
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::TensorFloat32);
  EXPECT_EQ(mixbench::current_matmul_precision(), mixbench::MatmulPrecision::TensorFloat32);
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  EXPECT_EQ(mixbench::current_matmul_precision(), mixbench::MatmulPrecision::Float32);
}

TEST_P(MatmulPrecisionTest, should_reject_a_precision_outside_the_enum) {
  EXPECT_THROW(mixbench::apply_matmul_precision(static_cast<mixbench::MatmulPrecision>(7)), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(MatmulPrecisionTest);

}  // namespace
