#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <mlx/mlx.h>

#include "caracal_reference.hpp"
#include "mlx_test_support.hpp"

// Operands shared by the tests of the three Caracal causal convolutions (fft,
// direct, blocked), so each is checked against the same oracle the same way.
namespace mixbench::caracal::testing {

struct ConvolutionOperands {
  std::vector<float> value_floats;
  std::vector<float> kernel_floats;
  int batch_size;
  int sequence_length;
  int channel_count;

  mlx::core::Shape shape() const { return {batch_size, sequence_length, channel_count}; }
  mlx::core::array values(const mlx::core::Device& device) const {
    return mixbench::testing::to_device_array(value_floats, shape(), device);
  }
  mlx::core::array kernels(const mlx::core::Device& device) const {
    return mixbench::testing::to_device_array(kernel_floats, shape(), device);
  }
  std::vector<double> expected_convolution() const {
    return oracle::naive_full_causal_convolution(mixbench::testing::widen_to_double(value_floats),
                                                 mixbench::testing::widen_to_double(kernel_floats), batch_size,
                                                 sequence_length, channel_count);
  }
};

inline ConvolutionOperands random_convolution_operands(int batch_size, int sequence_length, int channel_count,
                                                       unsigned seed) {
  const std::size_t element_count = static_cast<std::size_t>(batch_size) * sequence_length * channel_count;
  return {mixbench::testing::random_float_values(element_count, seed),
          mixbench::testing::random_float_values(element_count, seed + 1), batch_size, sequence_length,
          channel_count};
}

// Multiplies values and kernels at positions >= first_position by `factor` and
// shifts them, so the tail is both different and much larger than the past:
// the case in which a global FFT's rounding reaches back into earlier outputs.
inline ConvolutionOperands with_large_different_tail(ConvolutionOperands operands, int first_position, float factor) {
  for (std::size_t entry = 0; entry < operands.value_floats.size(); ++entry) {
    const int position = static_cast<int>((entry / operands.channel_count) % operands.sequence_length);
    if (position >= first_position) {
      operands.value_floats[entry] = operands.value_floats[entry] * factor + factor;
      operands.kernel_floats[entry] = operands.kernel_floats[entry] * factor - factor;
    }
  }
  return operands;
}

// Largest |left - right| over positions [0, position_count) of two (B, L, D) host tensors.
inline double worst_difference_before(const std::vector<float>& left, const std::vector<float>& right,
                                      const ConvolutionOperands& operands, int position_count) {
  double worst = 0.0;
  for (std::size_t entry = 0; entry < left.size(); ++entry) {
    const int position = static_cast<int>((entry / operands.channel_count) % operands.sequence_length);
    if (position < position_count) {
      worst = std::max(worst, static_cast<double>(std::abs(left[entry] - right[entry])));
    }
  }
  return worst;
}

}  // namespace mixbench::caracal::testing
