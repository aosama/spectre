// Gradient correctness gate for the Hedgehog mixer: central finite differences against autodiff
// for the query feature map, the key feature map, the window-gate logit, the fused QKV projection,
// the output projection, and the input, on a tiny layer whose sequence is longer than two windows
// (so the window band, the chunk-pair linear part and the prefix state all carry gradient).
// The window maximum c_n is part of the model, so autodiff through the max is proven here, not trusted.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kWindow = 3;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// Same pass rule as the SPECTRE gate (docs/deviations.md, T1.7): near-zero gradients are judged
// against the tensor's own RMS because float32 loss noise dominates a per-entry relative error there.
constexpr double kRelativeTolerance = 1e-2;

class HedgehogGradients : public support::DeviceTest {};

mixbench::Gpt2Architecture tiny_architecture() { return {0, 64, kDModel, 1, kHeadCount, 4 * kDModel}; }

struct TensorSet {
  std::vector<std::string> names;  // mixer parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
  int token_count = 0;
};

// Randomized everything, the gate logits included: a constant gamma would hide a gate-path bug.
TensorSet make_tensors(int token_count, const mx::Device& device) {
  mixbench::NamedParameters parameters;
  const std::string prefix = "blocks.0.mixer.";
  parameters.emplace(prefix + "qkv_weight", mx::zeros({kDModel, 3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "qkv_bias", mx::zeros({3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_weight", mx::zeros({kDModel, kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_bias", mx::zeros({kDModel}, mx::float32, device));
  hedgehog::HedgehogSettings settings;
  settings.window_size = kWindow;
  hedgehog::HedgehogMixer(settings).transplant_block(parameters, 0, tiny_architecture(), device);
  TensorSet set;
  set.token_count = token_count;
  unsigned seed = 200;
  for (const auto& [name, tensor] : parameters) {
    std::vector<float> values = support::random_float_values(tensor.size(), seed++);
    const bool is_gate_logit = name.find("window_gate_logit") != std::string::npos;
    for (float& value : values) value *= is_gate_logit ? 0.5f : 0.4f;
    set.names.push_back(name);
    set.host_values.push_back(std::move(values));
    set.shapes.push_back(tensor.shape());
  }
  set.names.push_back("input");
  set.host_values.push_back(support::random_float_values(token_count * kDModel, 7));
  set.shapes.push_back({1, token_count, kDModel});
  set.cotangent_values = support::random_float_values(token_count * kDModel, 8);
  return set;
}

std::vector<mx::array> to_device(const TensorSet& set, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t index = 0; index < set.names.size(); ++index) {
    arrays.push_back(support::to_device_array(set.host_values[index], set.shapes[index], device));
  }
  return arrays;
}

mx::array mixer_loss(const TensorSet& set, const std::vector<mx::array>& arguments, const mx::array& cotangent,
                     const mx::Device& device) {
  mixbench::NamedParameters named;
  for (std::size_t index = 0; index + 1 < set.names.size(); ++index) named.emplace(set.names[index], arguments[index]);
  hedgehog::HedgehogSettings settings;
  settings.window_size = kWindow;
  const mx::array mixed =
      hedgehog::HedgehogMixer(settings).mix(named, 0, tiny_architecture(), arguments.back(), {}, device);
  return mx::sum(mx::multiply(mixed, cotangent, device), false, device);
}

std::vector<mx::array> gradients_of(const TensorSet& set, const mx::Device& device) {
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, set.token_count, kDModel}, device);
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)> scalar_loss =
      [&](const std::vector<mx::array>& arguments) { return std::vector<mx::array>{mixer_loss(set, arguments, cotangent, device)}; };
  std::vector<int> argument_numbers(set.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(scalar_loss, argument_numbers)(to_device(set, device)).second;
}

float loss_at(const TensorSet& set, const std::vector<std::vector<float>>& values, const mx::Device& device) {
  TensorSet shifted = set;
  shifted.host_values = values;
  const mx::array cotangent = support::to_device_array(set.cotangent_values, {1, set.token_count, kDModel}, device);
  mx::array loss = mixer_loss(shifted, to_device(shifted, device), cotangent, device);
  mx::eval(loss);
  return loss.item<float>();
}

void expect_tensor_matches_finite_differences(const TensorSet& set, std::size_t tensor_index,
                                              const std::vector<float>& autodiff, const mx::Device& device) {
  double sum_of_squares = 0.0;
  for (const float entry : autodiff) sum_of_squares += static_cast<double>(entry) * entry;
  const double tensor_rms = std::sqrt(sum_of_squares / autodiff.size());
  const std::size_t element_count = set.host_values[tensor_index].size();
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * sample) / sample_count;
    std::vector<std::vector<float>> shifted = set.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss_at(set, shifted, device);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss_at(set, shifted, device);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    EXPECT_NEAR(autodiff[entry], finite_difference, kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms))
        << set.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(HedgehogGradients);

TEST_P(HedgehogGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet set = make_tensors(/*token_count=*/11, GetParam());  // 4 chunks of 3 tokens: prefix state is active
  const std::vector<mx::array> gradients = gradients_of(set, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    expect_tensor_matches_finite_differences(set, tensor_index, support::to_host_floats(gradients[tensor_index]), GetParam());
  }
}

TEST_P(HedgehogGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  const TensorSet set = make_tensors(11, GetParam());
  const std::vector<mx::array> gradients = gradients_of(set, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < set.names.size(); ++tensor_index) {
    const std::vector<float> values = support::to_host_floats(gradients[tensor_index]);
    const float largest = std::abs(*std::max_element(values.begin(), values.end(), [](float a, float b) { return std::abs(a) < std::abs(b); }));
    EXPECT_GT(largest, 1e-6f) << set.names[tensor_index] << " has an identically zero gradient";
  }
}

TEST_P(HedgehogGradients, should_give_the_window_gate_a_gradient_of_exactly_zero_when_the_sequence_fits_the_window) {
  // gamma cancels when the linear set is empty, and the model uses a constant 1 there, so the
  // gradient is exactly 0 and not rounding noise.
  const TensorSet short_set = make_tensors(kWindow, GetParam());
  const std::size_t gate_index = std::find(short_set.names.begin(), short_set.names.end(), "blocks.0.mixer.window_gate_logit") -
                                 short_set.names.begin();
  const std::vector<float> short_gradient = support::to_host_floats(gradients_of(short_set, GetParam())[gate_index]);
  for (const float entry : short_gradient) EXPECT_EQ(entry, 0.0f);
  const TensorSet long_set = make_tensors(kWindow + 1, GetParam());
  const std::vector<float> long_gradient = support::to_host_floats(gradients_of(long_set, GetParam())[gate_index]);
  float largest = 0.0f;
  for (const float entry : long_gradient) largest = std::max(largest, std::abs(entry));
  EXPECT_GT(largest, 1e-6f);
}
