// Gradient correctness gate for the log-linear Gated DeltaNet mixer: central finite differences
// against autodiff for every tensor of the layer (GPT-2's QKV, which carries q, k and v, and output
// projections; W_a, dt_bias, A_log, which drive alpha; W_b, b_beta, which drive beta; the readout
// scale; the output gate; the lambda weights and bias) and for its input. The tiny layer runs 11
// tokens in chunks of 4 (three chunks and a ragged tail), so the intra-chunk level gather, the
// Fenwick cascade over two carried levels, the per-level transitions and the padding all carry
// gradient. The backward is MLX autodiff through all of it, so it is proven here, not trusted.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kChunk = 4;
constexpr int kTokens = 11;
constexpr int kMaxSequenceLength = 16;  // five levels; the 11 tokens reach level 4
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// E2's pass rule (docs/deviations.md, T1.7): near-zero gradients are judged against the tensor's own
// RMS, because float32 loss noise dominates a per-entry relative error there.
constexpr double kRelativeTolerance = 1e-2;

class LogLinearGatedDeltaGradients : public support::DeviceTest {};

mixbench::Gpt2Architecture tiny_architecture() { return {0, 64, kDModel, 1, kHeadCount, 4 * kDModel}; }

log_linear::LogLinearGatedDeltaSettings chunked_settings() {
  log_linear::LogLinearGatedDeltaSettings settings;
  settings.gated_delta.chunk_size = kChunk;
  settings.max_sequence_length = kMaxSequenceLength;
  return settings;
}

struct TensorSet {
  std::vector<std::string> names;  // mixer parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

// Every tensor is drawn at random, the lambda projection included: lambda = 1 everywhere would make
// a wrong level index invisible.
float draw_scale(const std::string& name) {
  if (name.find("readout_scale") != std::string::npos) return 0.3f;
  if (name.find("decay_rate_log") != std::string::npos || name.find("_bias") != std::string::npos) return 0.5f;
  return 0.4f;
}

TensorSet make_tensors(const mx::Device& device) {
  mixbench::NamedParameters parameters;
  const std::string prefix = "blocks.0.mixer.";
  parameters.emplace(prefix + "qkv_weight", mx::zeros({kDModel, 3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "qkv_bias", mx::zeros({3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_weight", mx::zeros({kDModel, kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_bias", mx::zeros({kDModel}, mx::float32, device));
  log_linear::LogLinearGatedDeltaMixer(chunked_settings()).transplant_block(parameters, 0, tiny_architecture(), device);
  TensorSet probe_tensors;
  unsigned seed = 900;
  for (const auto& [name, tensor] : parameters) {
    std::vector<float> random_entries = support::random_float_values(tensor.size(), seed++);
    const bool is_readout_scale = name.find("readout_scale") != std::string::npos;
    for (float& entry : random_entries) entry = (is_readout_scale ? 1.0f : 0.0f) + draw_scale(name) * entry;
    probe_tensors.names.push_back(name);
    probe_tensors.host_values.push_back(std::move(random_entries));
    probe_tensors.shapes.push_back(tensor.shape());
  }
  probe_tensors.names.push_back("input");
  probe_tensors.host_values.push_back(support::random_float_values(kTokens * kDModel, 17));
  probe_tensors.shapes.push_back({1, kTokens, kDModel});
  probe_tensors.cotangent_values = support::random_float_values(kTokens * kDModel, 18);
  return probe_tensors;
}

std::vector<mx::array> to_device(const TensorSet& probe_tensors, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    arrays.push_back(support::to_device_array(probe_tensors.host_values[tensor_index], probe_tensors.shapes[tensor_index],
                                              device));
  }
  return arrays;
}

// sum(mixer(input) * cotangent) as a function of every tensor. A functor rather than a lambda so one
// definition serves both value_and_grad and each finite-difference probe.
struct MixerLoss {
  const TensorSet& probe_tensors;
  mx::array cotangent;
  const mx::Device& device;

  std::vector<mx::array> operator()(const std::vector<mx::array>& arguments) const {
    mixbench::NamedParameters named_parameters;
    for (std::size_t tensor_index = 0; tensor_index + 1 < probe_tensors.names.size(); ++tensor_index) {
      named_parameters.emplace(probe_tensors.names[tensor_index], arguments[tensor_index]);
    }
    const mx::array mixed = log_linear::LogLinearGatedDeltaMixer(chunked_settings())
                                .mix(named_parameters, 0, tiny_architecture(), arguments.back(), {}, device);
    return {mx::sum(mx::multiply(mixed, cotangent, device), false, device)};
  }

  float value_at(const std::vector<std::vector<float>>& entries_by_tensor) const {
    TensorSet shifted = probe_tensors;
    shifted.host_values = entries_by_tensor;
    mx::array loss = (*this)(to_device(shifted, device))[0];
    mx::eval(loss);
    return loss.item<float>();
  }
};

MixerLoss make_mixer_loss(const TensorSet& probe_tensors, const mx::Device& device) {
  return MixerLoss{probe_tensors, support::to_device_array(probe_tensors.cotangent_values, {1, kTokens, kDModel}, device),
                   device};
}

std::vector<mx::array> gradients_of(const TensorSet& probe_tensors, const mx::Device& device) {
  std::vector<int> argument_numbers(probe_tensors.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(make_mixer_loss(probe_tensors, device), argument_numbers)(to_device(probe_tensors, device))
      .second;
}

void expect_tensor_matches_finite_differences(const TensorSet& probe_tensors, const MixerLoss& loss,
                                              std::size_t tensor_index, const std::vector<float>& autodiff) {
  double sum_of_squares = 0.0;
  for (const float entry : autodiff) sum_of_squares += static_cast<double>(entry) * entry;
  const double tensor_rms = std::sqrt(sum_of_squares / autodiff.size());
  const std::size_t element_count = probe_tensors.host_values[tensor_index].size();
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * sample) / sample_count;
    std::vector<std::vector<float>> shifted = probe_tensors.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss.value_at(shifted);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss.value_at(shifted);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    EXPECT_NEAR(autodiff[entry], finite_difference, kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms))
        << probe_tensors.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LogLinearGatedDeltaGradients);

TEST_P(LogLinearGatedDeltaGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet probe_tensors = make_tensors(GetParam());
  ASSERT_EQ(probe_tensors.names.size(), 14U);  // four GPT-2 projections, seven E2 tensors, two lambda tensors, input
  const MixerLoss loss = make_mixer_loss(probe_tensors, GetParam());
  const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    expect_tensor_matches_finite_differences(probe_tensors, loss, tensor_index,
                                             support::to_host_floats(gradients[tensor_index]));
  }
}

TEST_P(LogLinearGatedDeltaGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  const TensorSet probe_tensors = make_tensors(GetParam());
  const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    float largest = 0.0f;
    for (const float entry : support::to_host_floats(gradients[tensor_index])) largest = std::max(largest, std::abs(entry));
    EXPECT_GT(largest, 1e-6f) << probe_tensors.names[tensor_index] << " has an identically zero gradient";
  }
}
