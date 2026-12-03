#include "mixbench/caracal/blocked_causal_convolution.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "convolution_test_operands.hpp"
#include "mixbench/caracal/full_causal_convolution.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;
using caracal::testing::ConvolutionOperands;

namespace {

class BlockedCausalConvolution : public support::DeviceTest {};

std::vector<float> blocked_on_host(const ConvolutionOperands& operands, const mx::Device& device) {
  return support::to_host_floats(
      caracal::blocked_causal_convolution(operands.values(device), operands.kernels(device), device));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(BlockedCausalConvolution);

TEST_P(BlockedCausalConvolution, should_match_the_direct_sum_at_every_length_around_the_band_edges) {
  // Band s starts at output 2s - 2 and its second part at 3s - 2: 1..10 crosses the first three bands' edges.
  for (const int sequence_length : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 31, 33}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const ConvolutionOperands operands = caracal::testing::random_convolution_operands(
        2, sequence_length, 3, 41U + static_cast<unsigned>(sequence_length));
    EXPECT_TRUE(support::is_close(blocked_on_host(operands, GetParam()), operands.expected_convolution(), 1e-4, 1e-4));
  }
}

TEST_P(BlockedCausalConvolution, should_match_the_direct_sum_one_step_below_and_at_a_power_of_two_length) {
  for (const int sequence_length : {1023, 1024}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const ConvolutionOperands operands = caracal::testing::random_convolution_operands(
        1, sequence_length, 2, 51U + static_cast<unsigned>(sequence_length));
    // Each output now sums FFT products over at most 2 log2(L) local blocks, so the
    // error stays well under the single FFT's 5e-3 at this length.
    EXPECT_TRUE(support::is_close(blocked_on_host(operands, GetParam()), operands.expected_convolution(), 1e-3, 1e-4));
  }
}

TEST_P(BlockedCausalConvolution, should_leave_earlier_outputs_bit_identical_when_a_large_later_tail_changes) {
  const ConvolutionOperands operands = caracal::testing::random_convolution_operands(1, 1024, 4, 61);
  for (const int split : {1, 255, 256, 257, 700, 1023}) {
    SCOPED_TRACE("split " + std::to_string(split));
    const ConvolutionOperands changed = caracal::testing::with_large_different_tail(operands, split, 1000.0f);
    EXPECT_EQ(caracal::testing::worst_difference_before(blocked_on_host(operands, GetParam()),
                                                        blocked_on_host(changed, GetParam()), operands, split),
              0.0);
  }
}

TEST_P(BlockedCausalConvolution, should_give_a_prefix_the_same_outputs_as_the_full_sequence) {
  const ConvolutionOperands full = caracal::testing::random_convolution_operands(1, 300, 3, 71);
  const std::vector<float> full_outputs = blocked_on_host(full, GetParam());
  for (const int prefix_length : {1, 2, 129, 256, 299}) {
    SCOPED_TRACE("prefix " + std::to_string(prefix_length));
    const ConvolutionOperands prefix{
        std::vector<float>(full.value_floats.begin(), full.value_floats.begin() + prefix_length * 3),
        std::vector<float>(full.kernel_floats.begin(), full.kernel_floats.begin() + prefix_length * 3), 1,
        prefix_length, 3};
    const std::vector<float> prefix_outputs = blocked_on_host(prefix, GetParam());
    const std::vector<float> full_head(full_outputs.begin(), full_outputs.begin() + prefix_length * 3);
    EXPECT_TRUE(support::is_close(prefix_outputs, support::widen_to_double(full_head), 1e-6, 1e-6));
  }
}

TEST_P(BlockedCausalConvolution, should_reject_bad_shapes_and_dtypes) {
  const ConvolutionOperands operands = caracal::testing::random_convolution_operands(1, 8, 2, 81);
  const mx::array values = operands.values(GetParam());
  const mx::array kernels = operands.kernels(GetParam());
  EXPECT_THROW(caracal::blocked_causal_convolution(mx::reshape(values, {8, 2}), kernels, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::blocked_causal_convolution(values, mx::zeros({1, 7, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::blocked_causal_convolution(mx::astype(values, mx::float16), kernels, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::blocked_causal_convolution(mx::zeros({1, 0, 2}, mx::float32, GetParam()),
                                                   mx::zeros({1, 0, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
}
