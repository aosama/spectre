// Gradient correctness gate (Issue #5, T1.7): central finite differences against autodiff for
// EVERY parameter tensor of the layer and for its input, on a tiny layer with a randomized gate.
// Gradients of real parameters flow through complex intermediates (FFT, gate), and frameworks
// differ in their complex-gradient conventions (trap 14), so autodiff is proven here, not trusted.
// No Phase 3 (training) work starts before this passes on every device.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/spectre/spectre_layer.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kNFft = 16;
constexpr int kGateHiddenWidth = 8;
constexpr int kSequenceLength = 16;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// An entry passes when |autodiff - finite difference| <= kRelativeTolerance * max(|finite difference|, tensor RMS):
// a per-entry relative error is meaningless where the true gradient is ~0 and float32 noise dominates
// (recorded in docs/deviations.md).
constexpr double kRelativeTolerance = 1e-2;

class SpectreLayerGradients : public support::DeviceTest {};

mixbench::spectre::SpectreLayerConfig causal_config() {
  return {kDModel, kHeadCount, kNFft, kGateHiddenWidth, 4, mixbench::spectre::GatePooling::CausalPrefixMean};
}
mixbench::spectre::SpectreLayerConfig legacy_config() {
  return {kDModel, kHeadCount, kNFft, kGateHiddenWidth, 0, mixbench::spectre::GatePooling::WholeWindowLegacy};
}

std::size_t element_count_of(const mx::Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
}

struct TensorSet {
  std::vector<std::string> names;  // parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

// Randomized everything, including the gate (a constant all-pass gate would make a gate-path gradient bug invisible).
TensorSet make_random_tensors(const mixbench::spectre::SpectreLayerConfig& config, const mx::Device& device) {
  mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(config, 1, device);
  TensorSet set;
  unsigned seed = 100;
  for (const auto& [name, tensor] : mixbench::spectre::to_named_parameters(parameters)) {
    std::vector<float> values = support::random_float_values(tensor.size(), seed++);
    const bool is_modrelu_bias = name == "gate.modrelu_bias";
    const bool is_layer_norm_weight = name == "gate.layer_norm_weight";
    for (float& value : values) {
      value *= is_modrelu_bias ? 0.05f : 0.4f;
      if (is_layer_norm_weight) value += 1.0f;
    }
    set.names.push_back(name);
    set.host_values.push_back(std::move(values));
    set.shapes.push_back(tensor.shape());
  }
  set.names.push_back("input");
  set.host_values.push_back(support::random_float_values(kSequenceLength * kDModel, 7));
  set.shapes.push_back({1, kSequenceLength, kDModel});
  set.cotangent_values = support::random_float_values(kSequenceLength * kDModel, 8);
  return set;
}

std::vector<mx::array> to_device(const TensorSet& set, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t index = 0; index < set.names.size(); ++index) {
    arrays.push_back(support::to_device_array(set.host_values[index], set.shapes[index], device));
  }
  return arrays;
}

mx::array layer_loss(const mixbench::spectre::SpectreLayerConfig& config, const std::vector<std::string>& names,
                     const std::vector<mx::array>& arguments, const mx::array& cotangent) {
  mixbench::NamedParameters named;
  for (std::size_t index = 0; index + 1 < names.size(); ++index) named.emplace(names[index], arguments[index]);
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::spectre_layer_parameters_from_named(named, "", config);
  return mx::sum(mx::multiply(mixbench::spectre::spectre_layer_forward(config, parameters, arguments.back()), cotangent));
}

void expect_autodiff_matches_finite_differences(const mixbench::spectre::SpectreLayerConfig& config, const mx::Device& device) {
  const TensorSet set = make_random_tensors(config, device);
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, kSequenceLength, kDModel}, device);

  const auto scalar_loss = [&](const std::vector<mx::array>& arguments) -> std::vector<mx::array> {
    return {layer_loss(config, set.names, arguments, cotangent)};
  };
  std::vector<int> argument_numbers(set.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  const std::vector<mx::array> gradients = mx::value_and_grad(scalar_loss, argument_numbers)(to_device(set, device)).second;

  const auto loss_at = [&](const std::vector<std::vector<float>>& values) {
    TensorSet shifted = set;
    shifted.host_values = values;
    mx::array loss = scalar_loss(to_device(shifted, device))[0];
    mx::eval(loss);
    return loss.item<float>();
  };

  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    const std::vector<float> autodiff = support::to_host_floats(gradients[tensor_index]);
    double sum_of_squares = 0.0;
    for (const float entry : autodiff) sum_of_squares += static_cast<double>(entry) * entry;
    const double tensor_rms = std::sqrt(sum_of_squares / autodiff.size());

    const std::size_t element_count = element_count_of(set.shapes[tensor_index]);
    const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
    for (int sample = 0; sample < sample_count; ++sample) {
      const std::size_t entry = (element_count * sample) / sample_count;
      std::vector<std::vector<float>> shifted = set.host_values;
      shifted[tensor_index][entry] += kStep;
      const float loss_up = loss_at(shifted);
      shifted[tensor_index][entry] -= 2 * kStep;
      const float loss_down = loss_at(shifted);
      const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
      const double tolerance = kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms);
      EXPECT_NEAR(autodiff[entry], finite_difference, tolerance)
          << set.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
    }
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SpectreLayerGradients);

TEST_P(SpectreLayerGradients, should_match_finite_differences_for_every_tensor_of_the_causal_layer) {
  expect_autodiff_matches_finite_differences(causal_config(), GetParam());
}

TEST_P(SpectreLayerGradients, should_match_finite_differences_for_every_tensor_of_the_legacy_layer) {
  expect_autodiff_matches_finite_differences(legacy_config(), GetParam());
}

TEST_P(SpectreLayerGradients, should_have_a_non_trivial_gradient_for_every_parameter_tensor) {
  // Guards against a vacuous gate: a tensor whose gradient is identically zero cannot be checked by differences.
  const TensorSet set = make_random_tensors(causal_config(), GetParam());
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, kSequenceLength, kDModel}, GetParam());
  const auto scalar_loss = [&](const std::vector<mx::array>& arguments) -> std::vector<mx::array> {
    return {layer_loss(causal_config(), set.names, arguments, cotangent)};
  };
  std::vector<int> argument_numbers(set.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  const std::vector<mx::array> gradients = mx::value_and_grad(scalar_loss, argument_numbers)(to_device(set, GetParam())).second;
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    const std::vector<float> values = support::to_host_floats(gradients[tensor_index]);
    const float largest = std::abs(*std::max_element(values.begin(), values.end(), [](float a, float b) { return std::abs(a) < std::abs(b); }));
    EXPECT_GT(largest, 1e-6f) << set.names[tensor_index] << " has an identically zero gradient";
  }
}
