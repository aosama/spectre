// Gradient correctness gate (#25, E0.3): central finite differences against autodiff for every tensor of
// the sliding-window mixer and for its input. The tiled kernel is built from pad, slice, concatenate and
// where, and a wrong gradient through any of them (a mask applied to the wrong tile, a padded row leaking)
// would train silently and badly, so autodiff is proven here, not trusted. Run on every device.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace sliding_window = mixbench::sliding_window_attention;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
// 8 tokens with a window of 3: three tiles, the last one ragged, so tile seams and padding are both exercised.
constexpr int kTokenCount = 8;
constexpr int kWindowSize = 3;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// Same rule as the SPECTRE gate: an entry passes within 1% of max(|finite difference|, tensor RMS), because a
// per-entry relative error is meaningless where the true gradient is near zero and float32 noise dominates.
constexpr double kRelativeTolerance = 1e-2;

class SlidingWindowGradients : public support::DeviceTest {};

struct TensorSet {
  std::vector<std::string> names;  // the four mixer tensors, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

TensorSet make_random_tensors() {
  TensorSet set;
  const std::vector<std::pair<std::string, mx::Shape>> tensors = {
      {"blocks.0.mixer.output_bias", {kDModel}},
      {"blocks.0.mixer.output_weight", {kDModel, kDModel}},
      {"blocks.0.mixer.qkv_bias", {3 * kDModel}},
      {"blocks.0.mixer.qkv_weight", {kDModel, 3 * kDModel}},
      {"input", {1, kTokenCount, kDModel}}};
  unsigned seed = 200;
  for (const auto& [name, shape] : tensors) {
    const std::size_t element_count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    std::vector<float> values = support::random_float_values(element_count, seed++);
    for (float& value : values) {
      value *= 0.5f;
    }
    set.names.push_back(name);
    set.host_values.push_back(std::move(values));
    set.shapes.push_back(shape);
  }
  set.cotangent_values = support::random_float_values(kTokenCount * kDModel, 9);
  return set;
}

std::vector<mx::array> to_device(const TensorSet& set, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    arrays.push_back(support::to_device_array(set.host_values[tensor_index], set.shapes[tensor_index], device));
  }
  return arrays;
}

mx::array mixer_loss(const TensorSet& set, const std::vector<mx::array>& arguments, const mx::array& cotangent) {
  mixbench::NamedParameters parameters;
  for (std::size_t tensor_index = 0; tensor_index + 1 < set.names.size(); ++tensor_index) {
    parameters.emplace(set.names[tensor_index], arguments[tensor_index]);
  }
  const sliding_window::SlidingWindowAttentionMixer mixer({kWindowSize});
  const mixbench::Gpt2Architecture architecture{0, kTokenCount, kDModel, 1, kHeadCount, 4 * kDModel};
  const mx::array mixed = mixer.mix(parameters, 0, architecture, arguments.back(), {}, mx::default_device());
  return mx::sum(mx::multiply(mixed, cotangent));
}

std::vector<mx::array> autodiff_gradients(const TensorSet& set, const mx::Device& device) {
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, kTokenCount, kDModel}, device);
  std::vector<int> argument_numbers(set.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  // value_and_grad takes a std::function, so a closure over the fixed tensor set is the one place it is needed.
  const auto scalar_loss = [&](const std::vector<mx::array>& arguments) -> std::vector<mx::array> {
    return {mixer_loss(set, arguments, cotangent)};
  };
  return mx::value_and_grad(scalar_loss, argument_numbers)(to_device(set, device)).second;
}

float loss_with_values(const TensorSet& set, const std::vector<std::vector<float>>& values, const mx::Device& device) {
  TensorSet shifted = set;
  shifted.host_values = values;
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, kTokenCount, kDModel}, device);
  mx::array loss = mixer_loss(shifted, to_device(shifted, device), cotangent);
  mx::eval(loss);
  return loss.item<float>();
}

double root_mean_square(const std::vector<float>& values) {
  double sum_of_squares = 0.0;
  for (const float value : values) {
    sum_of_squares += static_cast<double>(value) * value;
  }
  return std::sqrt(sum_of_squares / static_cast<double>(values.size()));
}

void expect_tensor_matches_finite_differences(const TensorSet& set, std::size_t tensor_index,
                                              const std::vector<float>& autodiff, const mx::Device& device) {
  const double tensor_rms = root_mean_square(autodiff);
  const std::size_t element_count = set.host_values[tensor_index].size();
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * static_cast<std::size_t>(sample)) / static_cast<std::size_t>(sample_count);
    std::vector<std::vector<float>> shifted = set.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss_with_values(set, shifted, device);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss_with_values(set, shifted, device);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    EXPECT_NEAR(autodiff[entry], finite_difference, kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms))
        << set.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SlidingWindowGradients);

TEST_P(SlidingWindowGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet set = make_random_tensors();
  const std::vector<mx::array> gradients = autodiff_gradients(set, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    expect_tensor_matches_finite_differences(set, tensor_index, support::to_host_floats(gradients[tensor_index]),
                                             GetParam());
  }
}

TEST_P(SlidingWindowGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  // Guards against a vacuous gate: a tensor whose gradient is identically zero cannot be checked by differences.
  const TensorSet set = make_random_tensors();
  const std::vector<mx::array> gradients = autodiff_gradients(set, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    const std::vector<float> values = support::to_host_floats(gradients[tensor_index]);
    const float largest = std::abs(*std::max_element(values.begin(), values.end(), [](float left, float right) {
      return std::abs(left) < std::abs(right);
    }));
    EXPECT_GT(largest, 1e-6f) << set.names[tensor_index] << " has an identically zero gradient";
  }
}
