#include "mixbench/caracal/direct_causal_convolution.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "convolution_test_operands.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;
using caracal::testing::ConvolutionOperands;

namespace {

class DirectCausalConvolution : public support::DeviceTest {};

std::vector<float> direct_on_host(const ConvolutionOperands& operands, const mx::Device& device) {
  return support::to_host_floats(
      caracal::direct_causal_convolution(operands.values(device), operands.kernels(device), device));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DirectCausalConvolution);

TEST_P(DirectCausalConvolution, should_match_the_direct_double_sum_at_short_and_power_of_two_lengths) {
  for (const int sequence_length : {1, 2, 7, 8, 1023, 1024}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const ConvolutionOperands operands = caracal::testing::random_convolution_operands(
        sequence_length > 8 ? 1 : 2, sequence_length, 2, 91U + static_cast<unsigned>(sequence_length));
    EXPECT_TRUE(support::is_close(direct_on_host(operands, GetParam()), operands.expected_convolution(), 1e-4, 1e-4));
  }
}

TEST_P(DirectCausalConvolution, should_leave_earlier_outputs_bit_identical_when_a_large_later_tail_changes) {
  const ConvolutionOperands operands = caracal::testing::random_convolution_operands(2, 64, 3, 101);
  for (const int split : {1, 17, 63}) {
    SCOPED_TRACE("split " + std::to_string(split));
    const ConvolutionOperands changed = caracal::testing::with_large_different_tail(operands, split, 1000.0f);
    EXPECT_EQ(caracal::testing::worst_difference_before(direct_on_host(operands, GetParam()),
                                                        direct_on_host(changed, GetParam()), operands, split),
              0.0);
  }
}

TEST_P(DirectCausalConvolution, should_reject_bad_shapes_and_dtypes) {
  const ConvolutionOperands operands = caracal::testing::random_convolution_operands(1, 8, 2, 111);
  const mx::array values = operands.values(GetParam());
  const mx::array kernels = operands.kernels(GetParam());
  EXPECT_THROW(caracal::direct_causal_convolution(mx::reshape(values, {8, 2}), kernels, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::direct_causal_convolution(values, mx::zeros({1, 7, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::direct_causal_convolution(mx::astype(values, mx::float16), kernels, GetParam()),
               std::invalid_argument);
}
