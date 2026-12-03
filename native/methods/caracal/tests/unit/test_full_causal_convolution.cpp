#include "mixbench/caracal/full_causal_convolution.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "caracal_reference.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class FullCausalConvolution : public support::DeviceTest {};

struct Operands {
  std::vector<float> value_floats;
  std::vector<float> kernel_floats;
  int batch_size;
  int sequence_length;
  int channel_count;

  mx::array values(const mx::Device& device) const {
    return support::to_device_array(value_floats, {batch_size, sequence_length, channel_count}, device);
  }
  mx::array kernels(const mx::Device& device) const {
    return support::to_device_array(kernel_floats, {batch_size, sequence_length, channel_count}, device);
  }
  std::vector<double> expected_convolution() const {
    return caracal::oracle::naive_full_causal_convolution(support::widen_to_double(value_floats),
                                                          support::widen_to_double(kernel_floats), batch_size,
                                                          sequence_length, channel_count);
  }
};

Operands random_operands(int batch_size, int sequence_length, int channel_count, unsigned seed) {
  const std::size_t element_count = static_cast<std::size_t>(batch_size) * sequence_length * channel_count;
  return {support::random_float_values(element_count, seed), support::random_float_values(element_count, seed + 1),
          batch_size, sequence_length, channel_count};
}

// Largest |actual - expected| over the first position of every (batch, channel) row.
double worst_error_at_position_zero(const std::vector<float>& actual, const std::vector<double>& expected,
                                    const Operands& operands) {
  double worst_error = 0.0;
  for (int batch_index = 0; batch_index < operands.batch_size; ++batch_index) {
    for (int channel = 0; channel < operands.channel_count; ++channel) {
      const std::size_t entry =
          static_cast<std::size_t>(batch_index) * operands.sequence_length * operands.channel_count + channel;
      worst_error = std::max(worst_error, std::abs(actual[entry] - expected[entry]));
    }
  }
  return worst_error;
}

// float32 FFT error grows with the output magnitude (about sqrt(L) for unit-normal inputs).
::testing::AssertionResult agrees_with_oracle(const mx::array& convolved, const Operands& operands) {
  return support::is_close(support::to_host_floats(convolved), operands.expected_convolution(), 5e-3, 1e-3);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(FullCausalConvolution);

TEST_P(FullCausalConvolution, should_match_the_direct_sum_at_short_lengths_including_one_and_two) {
  for (const int sequence_length : {1, 2, 7, 8}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const Operands operands = random_operands(2, sequence_length, 3, 11U + static_cast<unsigned>(sequence_length));
    const mx::array convolved = caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), GetParam());
    EXPECT_TRUE(agrees_with_oracle(convolved, operands));
  }
}

TEST_P(FullCausalConvolution, should_match_the_direct_sum_one_step_below_and_at_a_power_of_two_length) {
  for (const int sequence_length : {1023, 1024}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const Operands operands = random_operands(1, sequence_length, 2, 21U + static_cast<unsigned>(sequence_length));
    const mx::array convolved = caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), GetParam());
    EXPECT_TRUE(agrees_with_oracle(convolved, operands));
  }
}

TEST_P(FullCausalConvolution, should_mismatch_the_oracle_when_the_fft_is_as_short_as_the_sequence) {
  const Operands operands = random_operands(2, 8, 3, 31);
  const mx::array wrapped =
      caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), 8, GetParam());
  // Position 0 receives the folded-back tap 8: a different number, not a rounding difference.
  EXPECT_GT(worst_error_at_position_zero(support::to_host_floats(wrapped), operands.expected_convolution(), operands), 1e-2);
}

TEST_P(FullCausalConvolution, should_mismatch_the_oracle_when_the_fft_is_two_short_of_exact) {
  const Operands operands = random_operands(2, 8, 3, 32);
  const mx::array wrapped =
      caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), 2 * 8 - 2, GetParam());
  // Only tap 2L-2 folds back, onto position 0; it is v_{L-1} * g_{L-1}.
  EXPECT_GT(worst_error_at_position_zero(support::to_host_floats(wrapped), operands.expected_convolution(), operands), 1e-2);
}

TEST_P(FullCausalConvolution, should_match_the_oracle_at_exactly_two_l_minus_one_even_when_it_is_not_a_power_of_two) {
  const Operands operands = random_operands(2, 8, 3, 33);
  const mx::array convolved =
      caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), 2 * 8 - 1, GetParam());
  EXPECT_TRUE(agrees_with_oracle(convolved, operands));
}

TEST_P(FullCausalConvolution, should_give_the_same_answer_for_any_fft_length_at_or_above_two_l_minus_one) {
  const Operands operands = random_operands(1, 7, 2, 34);
  const std::vector<float> exact = support::to_host_floats(
      caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), GetParam()));
  const std::vector<float> longer = support::to_host_floats(
      caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), 64, GetParam()));
  EXPECT_TRUE(support::is_close(longer, support::widen_to_double(exact), 1e-4, 1e-4));
}

TEST_P(FullCausalConvolution, should_return_the_values_when_the_kernel_is_a_unit_impulse_at_lag_zero) {
  Operands operands = random_operands(1, 8, 2, 35);
  std::fill(operands.kernel_floats.begin(), operands.kernel_floats.end(), 0.0f);
  for (int channel = 0; channel < operands.channel_count; ++channel) {
    operands.kernel_floats[channel] = 1.0f;  // position 0 of the kernel row
  }
  const mx::array convolved = caracal::full_causal_convolution(operands.values(GetParam()), operands.kernels(GetParam()), GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(convolved), support::widen_to_double(operands.value_floats), 1e-5, 1e-5));
}

TEST_P(FullCausalConvolution, should_report_the_exact_fft_length_as_the_power_of_two_at_or_above_two_l_minus_one) {
  EXPECT_EQ(caracal::exact_fft_length(1), 1);
  EXPECT_EQ(caracal::exact_fft_length(2), 4);
  EXPECT_EQ(caracal::exact_fft_length(7), 16);
  EXPECT_EQ(caracal::exact_fft_length(8), 16);
  EXPECT_EQ(caracal::exact_fft_length(1023), 2048);
  EXPECT_EQ(caracal::exact_fft_length(1024), 2048);
  EXPECT_THROW(caracal::exact_fft_length(0), std::invalid_argument);
}

TEST_P(FullCausalConvolution, should_reject_bad_shapes_dtypes_and_fft_lengths) {
  const Operands operands = random_operands(1, 8, 2, 36);
  const mx::array values = operands.values(GetParam());
  const mx::array kernels = operands.kernels(GetParam());
  EXPECT_THROW(caracal::full_causal_convolution(mx::reshape(values, {8, 2}), kernels, GetParam()), std::invalid_argument);
  EXPECT_THROW(caracal::full_causal_convolution(values, mx::zeros({1, 7, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::full_causal_convolution(mx::astype(values, mx::float16), kernels, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::full_causal_convolution(mx::zeros({1, 0, 2}, mx::float32, GetParam()),
                                                mx::zeros({1, 0, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::full_causal_convolution(values, kernels, 7, GetParam()), std::invalid_argument);
}
