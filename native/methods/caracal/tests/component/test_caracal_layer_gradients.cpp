// Gradient correctness gate for Caracal (Issue #4): central finite differences against autodiff for
// EVERY parameter tensor of the layer and for its input, on a tiny layer with randomized weights.
// Gradients flow through complex intermediates (rfft, irfft), and frameworks differ in their
// complex-gradient conventions (Issue #5, trap 14), so autodiff is proven here, not trusted.
// No training run starts before this passes on every device.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/caracal/caracal_layer.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kSequenceLength = 16;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// An entry passes when |autodiff - finite difference| <= kRelativeTolerance * max(|finite difference|, tensor RMS):
// a per-entry relative error is meaningless where the true gradient is ~0 and float32 noise dominates
// (the same rule as the SPECTRE gate, recorded in docs/deviations.md).
constexpr double kRelativeTolerance = 1e-2;

class CaracalLayerGradients : public support::DeviceTest {};

caracal::CaracalLayerConfig layer_config() { return {kDModel, kHeadCount, 0.02f}; }

std::size_t element_count_of(const mx::Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
}

struct TensorSet {
  std::vector<std::string> names;  // parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

// Randomized everything: an identity pre-convolution or a zero gate bias would make a bug in that path invisible.
TensorSet make_random_tensors(const mx::Device& device) {
  const caracal::CaracalLayerParameters fresh = caracal::make_caracal_layer_parameters(layer_config(), 1, device);
  TensorSet set;
  unsigned seed = 100;
  for (const auto& [name, tensor] : caracal::to_named_parameters(fresh)) {
    std::vector<float> values = support::random_float_values(tensor.size(), seed++);
    for (float& value : values) {
      value *= 0.4f;
      if (name == "inner_norm_weight") value += 1.0f;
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

// sum(layer(input) * cotangent) as a function of every tensor; a functor rather than a lambda so it can be
// handed to value_and_grad and called again for each finite-difference probe.
struct LayerLoss {
  const TensorSet& set;
  mx::array cotangent;

  std::vector<mx::array> operator()(const std::vector<mx::array>& arguments) const {
    mixbench::NamedParameters named;
    for (std::size_t index = 0; index + 1 < set.names.size(); ++index) named.emplace(set.names[index], arguments[index]);
    const caracal::CaracalLayerParameters parameters = caracal::caracal_layer_parameters_from_named(named, "", layer_config());
    const mx::array output = caracal::caracal_layer_forward(layer_config(), parameters, arguments.back());
    return {mx::sum(mx::multiply(output, cotangent))};
  }

  float value_at(const std::vector<std::vector<float>>& host_values, const mx::Device& device) const {
    TensorSet shifted = set;
    shifted.host_values = host_values;
    mx::array loss = (*this)(to_device(shifted, device))[0];
    mx::eval(loss);
    return loss.item<float>();
  }
};

double root_mean_square(const std::vector<float>& entries) {
  double sum_of_squares = 0.0;
  for (const float entry : entries) sum_of_squares += static_cast<double>(entry) * entry;
  return std::sqrt(sum_of_squares / entries.size());
}

void expect_tensor_gradient_matches(const TensorSet& set, const LayerLoss& loss, std::size_t tensor_index,
                                    const std::vector<float>& autodiff, const mx::Device& device) {
  const double tensor_rms = root_mean_square(autodiff);
  const std::size_t element_count = element_count_of(set.shapes[tensor_index]);
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * sample) / sample_count;
    std::vector<std::vector<float>> shifted = set.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss.value_at(shifted, device);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss.value_at(shifted, device);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    const double tolerance = kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms);
    EXPECT_NEAR(autodiff[entry], finite_difference, tolerance)
        << set.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

std::vector<mx::array> autodiff_gradients(const TensorSet& set, const LayerLoss& loss, const mx::Device& device) {
  std::vector<int> argument_numbers(set.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(loss, argument_numbers)(to_device(set, device)).second;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CaracalLayerGradients);

TEST_P(CaracalLayerGradients, should_match_finite_differences_for_every_parameter_tensor_and_the_input) {
  const TensorSet set = make_random_tensors(GetParam());
  const LayerLoss loss{set, support::to_device_array(set.cotangent_values, {1, kSequenceLength, kDModel}, GetParam())};
  const std::vector<mx::array> gradients = autodiff_gradients(set, loss, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    expect_tensor_gradient_matches(set, loss, tensor_index, support::to_host_floats(gradients[tensor_index]), GetParam());
  }
}

TEST_P(CaracalLayerGradients, should_have_a_non_trivial_gradient_for_every_parameter_tensor) {
  // Guards against a vacuous gate: a tensor whose gradient is identically zero cannot be checked by differences.
  const TensorSet set = make_random_tensors(GetParam());
  const LayerLoss loss{set, support::to_device_array(set.cotangent_values, {1, kSequenceLength, kDModel}, GetParam())};
  const std::vector<mx::array> gradients = autodiff_gradients(set, loss, GetParam());
  ASSERT_EQ(set.names.size(), 11U);  // ten parameter tensors and the input
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    const std::vector<float> values = support::to_host_floats(gradients[tensor_index]);
    float largest = 0.0f;
    for (const float entry : values) largest = std::max(largest, std::abs(entry));
    EXPECT_GT(largest, 1e-6f) << set.names[tensor_index] << " has an identically zero gradient";
  }
}
