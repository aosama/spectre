#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "mixbench/caracal/blocked_causal_convolution.hpp"
#include "mixbench/caracal/direct_causal_convolution.hpp"
#include "mixbench/caracal/full_causal_convolution.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class CausalConvolutionGradients : public support::DeviceTest {};

using Convolution = mx::array (*)(const mx::array&, const mx::array&, mx::StreamOrDevice);

struct GradientCase {
  int batch_size;
  int sequence_length;
  int channel_count;
  std::vector<float> values;
  std::vector<float> kernels;
  std::vector<float> cotangent;

  std::size_t entry(int batch_index, int position, int channel) const {
    return (static_cast<std::size_t>(batch_index) * sequence_length + position) * channel_count + channel;
  }
};

GradientCase make_case(int sequence_length) {
  const std::size_t element_count = static_cast<std::size_t>(2) * sequence_length * 3;
  return {2, sequence_length, 3, support::random_float_values(element_count, 501),
          support::random_float_values(element_count, 502), support::random_float_values(element_count, 503)};
}

// For r_t = sum_j v_j g_{t-j} and loss sum_t c_t r_t: dv_j = sum_{t>=j} c_t g_{t-j}
// and dg_k = sum_{t>=k} c_t v_{t-k}. Plain double loops, no MLX, no FFT.
std::vector<double> expected_gradient(const GradientCase& gradient_case, const std::vector<float>& other_operand) {
  std::vector<double> gradient(gradient_case.values.size(), 0.0);
  for (int batch_index = 0; batch_index < gradient_case.batch_size; ++batch_index) {
    for (int channel = 0; channel < gradient_case.channel_count; ++channel) {
      for (int position = 0; position < gradient_case.sequence_length; ++position) {
        for (int output = position; output < gradient_case.sequence_length; ++output) {
          gradient[gradient_case.entry(batch_index, position, channel)] +=
              static_cast<double>(gradient_case.cotangent[gradient_case.entry(batch_index, output, channel)]) *
              other_operand[gradient_case.entry(batch_index, output - position, channel)];
        }
      }
    }
  }
  return gradient;
}

void expect_gradients_match(Convolution convolution, const GradientCase& gradient_case, const mx::Device& device) {
  const mx::Shape shape{gradient_case.batch_size, gradient_case.sequence_length, gradient_case.channel_count};
  const mx::array cotangent = support::to_device_array(gradient_case.cotangent, shape, device);
  const auto loss = [&](const std::vector<mx::array>& operands) {
    return std::vector<mx::array>{mx::sum(mx::multiply(convolution(operands[0], operands[1], device), cotangent))};
  };
  const std::vector<mx::array> gradients =
      mx::vjp(loss,
              {support::to_device_array(gradient_case.values, shape, device),
               support::to_device_array(gradient_case.kernels, shape, device)},
              {mx::array(1.0f)})
          .second;
  EXPECT_TRUE(support::is_close(support::to_host_floats(gradients[0]),
                                expected_gradient(gradient_case, gradient_case.kernels), 1e-4, 1e-4));
  EXPECT_TRUE(support::is_close(support::to_host_floats(gradients[1]),
                                expected_gradient(gradient_case, gradient_case.values), 1e-4, 1e-4));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CausalConvolutionGradients);

TEST_P(CausalConvolutionGradients, should_give_the_analytic_gradients_for_every_convolution_algorithm) {
  const std::vector<std::pair<std::string, Convolution>> algorithms = {
      {"blocked", &caracal::blocked_causal_convolution},
      {"direct", &caracal::direct_causal_convolution},
      {"fft", static_cast<Convolution>(&caracal::full_causal_convolution)}};
  // 1 is the edge case, 37 crosses several band edges of the blocked tiling.
  for (const int sequence_length : {1, 37}) {
    for (const auto& [algorithm_name, convolution] : algorithms) {
      SCOPED_TRACE(algorithm_name + ", L = " + std::to_string(sequence_length));
      expect_gradients_match(convolution, make_case(sequence_length), GetParam());
    }
  }
}

TEST_P(CausalConvolutionGradients, should_send_no_gradient_from_an_earlier_output_to_a_later_input) {
  // Negative case: a cotangent only on output 0 must leave every input after 0 with zero gradient.
  GradientCase gradient_case = make_case(16);
  for (std::size_t entry = 0; entry < gradient_case.cotangent.size(); ++entry) {
    const int position = static_cast<int>((entry / gradient_case.channel_count) % gradient_case.sequence_length);
    if (position > 0) gradient_case.cotangent[entry] = 0.0f;
  }
  expect_gradients_match(&caracal::blocked_causal_convolution, gradient_case, GetParam());
}
