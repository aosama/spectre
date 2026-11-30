#include "mixbench/spectre/modrelu.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class ModRelu : public support::DeviceTest {};

mx::array vector_array(const std::vector<float>& values, const mx::Device& device) {
  return support::to_device_array(values, mx::Shape{static_cast<int>(values.size())}, device);
}

// sum(real + imaginary) of modReLU over three inputs, so every part receives a gradient.
std::vector<mx::array> modrelu_sum_loss(const std::vector<mx::array>& inputs) {
  const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(inputs[0], inputs[1], inputs[2]);
  return {mx::sum(mx::add(activated.real, activated.imaginary))};
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ModRelu);

TEST_P(ModRelu, should_scale_the_magnitude_by_the_shifted_magnitude) {
  // z = 3+4i has |z| = 5; with b = -4 the shifted magnitude is 1, so z becomes z / 5 = 0.6+0.8i.
  const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(
      vector_array({3.0f}, GetParam()), vector_array({4.0f}, GetParam()), vector_array({-4.0f}, GetParam()), GetParam());
  EXPECT_NEAR(support::to_host_floats(activated.real)[0], 0.6f, 1e-6);
  EXPECT_NEAR(support::to_host_floats(activated.imaginary)[0], 0.8f, 1e-6);
}

TEST_P(ModRelu, should_keep_the_input_when_the_bias_is_zero) {
  const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(
      vector_array({3.0f, -1.5f}, GetParam()), vector_array({4.0f, 2.0f}, GetParam()), vector_array({0.0f, 0.0f}, GetParam()), GetParam());
  EXPECT_NEAR(support::to_host_floats(activated.real)[0], 3.0f, 1e-5);
  EXPECT_NEAR(support::to_host_floats(activated.imaginary)[1], 2.0f, 1e-5);
}

TEST_P(ModRelu, should_zero_entries_whose_shifted_magnitude_is_not_positive) {
  // |z| = 5; biases -5 (exactly zero), -6 (negative) and -100 must all give 0.
  for (const float bias : {-5.0f, -6.0f, -100.0f}) {
    const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(
        vector_array({3.0f}, GetParam()), vector_array({4.0f}, GetParam()), vector_array({bias}, GetParam()), GetParam());
    EXPECT_EQ(support::to_host_floats(activated.real)[0], 0.0f) << "bias=" << bias;
    EXPECT_EQ(support::to_host_floats(activated.imaginary)[0], 0.0f) << "bias=" << bias;
  }
}

TEST_P(ModRelu, should_return_zero_at_the_origin_even_with_a_positive_bias) {
  const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(
      vector_array({0.0f}, GetParam()), vector_array({0.0f}, GetParam()), vector_array({0.7f}, GetParam()), GetParam());
  EXPECT_EQ(support::to_host_floats(activated.real)[0], 0.0f);
  EXPECT_EQ(support::to_host_floats(activated.imaginary)[0], 0.0f);
}

TEST_P(ModRelu, should_have_finite_gradients_at_the_origin) {
  // Trap 5: s / |z| is NaN at z = 0 and the NaN survives a `where`, unless the divisor is made safe first.
  const std::vector<mx::array> inputs = {vector_array({0.0f, 0.0f, 3.0f}, GetParam()),
                                         vector_array({0.0f, 0.0f, 4.0f}, GetParam()),
                                         vector_array({0.5f, -0.5f, -4.0f}, GetParam())};
  const auto value_and_gradients = mx::value_and_grad(modrelu_sum_loss, std::vector<int>{0, 1, 2});
  const std::vector<mx::array> gradients = value_and_gradients(inputs).second;
  for (const mx::array& gradient : gradients) {
    for (const float gradient_entry : support::to_host_floats(gradient)) {
      EXPECT_TRUE(std::isfinite(gradient_entry));
    }
  }
}

TEST_P(ModRelu, should_have_the_analytic_gradient_away_from_the_origin) {
  // For z = 3+4i, b = -4: scale = (|z| + b) / |z| = 0.2, so d(real out)/d(real in) at the real
  // component is scale + re * d(scale)/d(re). The loss sums real and imaginary outputs.
  const std::vector<mx::array> inputs = {vector_array({3.0f}, GetParam()), vector_array({4.0f}, GetParam()),
                                         vector_array({-4.0f}, GetParam())};
  const auto value_and_gradients = mx::value_and_grad(modrelu_sum_loss, std::vector<int>{0, 1, 2});
  const std::vector<mx::array> gradients = value_and_gradients(inputs).second;
  // d scale / d bias = 1 / |z| = 0.2; output sum = (re + im) * scale so d loss / d bias = 7 * 0.2.
  EXPECT_NEAR(support::to_host_floats(gradients[2])[0], 7.0f * 0.2f, 1e-5);
}

TEST_P(ModRelu, should_broadcast_a_per_bin_bias_over_leading_axes) {
  const mx::array real_part = mx::ones({2, 3, 4}, mx::float32, GetParam());
  const mx::array imaginary_part = mx::zeros({2, 3, 4}, mx::float32, GetParam());
  const mx::array per_bin_bias = vector_array({0.0f, -1.0f, -2.0f, 1.0f}, GetParam());
  const mixbench::spectre::ComplexParts activated = mixbench::spectre::modrelu_parts(real_part, imaginary_part, per_bin_bias, GetParam());
  ASSERT_EQ(activated.real.shape(), (mx::Shape{2, 3, 4}));
  const std::vector<float> host_real = support::to_host_floats(activated.real);
  EXPECT_NEAR(host_real[0], 1.0f, 1e-6);  // bin 0: |z| + 0 = 1
  EXPECT_EQ(host_real[1], 0.0f);          // bin 1: |z| - 1 = 0 -> zeroed
  EXPECT_EQ(host_real[2], 0.0f);          // bin 2: |z| - 2 < 0 -> zeroed
  EXPECT_NEAR(host_real[3], 2.0f, 1e-6);  // bin 3: |z| + 1 = 2, scale 2
}

TEST_P(ModRelu, should_match_the_complex_form_of_modrelu) {
  const mx::array complex_values =
      mixbench::spectre::make_complex(vector_array({3.0f, 0.0f, -1.0f}, GetParam()), vector_array({4.0f, 0.0f, 1.0f}, GetParam()), GetParam());
  ASSERT_EQ(complex_values.dtype(), mx::complex64);
  const mx::array activated = mixbench::spectre::modrelu(complex_values, vector_array({-4.0f, 0.5f, 0.0f}, GetParam()), GetParam());
  const std::vector<float> host_real = support::to_host_floats(mx::real(activated, GetParam()));
  const std::vector<float> host_imaginary = support::to_host_floats(mx::imag(activated, GetParam()));
  EXPECT_NEAR(host_real[0], 0.6f, 1e-6);
  EXPECT_NEAR(host_imaginary[0], 0.8f, 1e-6);
  EXPECT_EQ(host_real[1], 0.0f);
  EXPECT_NEAR(host_real[2], -1.0f, 1e-6);
  EXPECT_NEAR(host_imaginary[2], 1.0f, 1e-6);
}

TEST_P(ModRelu, should_reject_mismatched_part_shapes) {
  EXPECT_THROW(mixbench::spectre::modrelu_parts(vector_array({1.0f, 2.0f}, GetParam()), vector_array({1.0f}, GetParam()),
                                      vector_array({0.0f}, GetParam()), GetParam()),
               std::invalid_argument);
}

TEST_P(ModRelu, should_reject_a_real_array_in_the_complex_overload) {
  EXPECT_THROW(mixbench::spectre::modrelu(vector_array({1.0f}, GetParam()), vector_array({0.0f}, GetParam()), GetParam()),
               std::invalid_argument);
}
