#include "mixbench/spectre/spectre_layer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <string>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/spectre/causal_convolution.hpp"
#include "mixbench/spectre/causal_query_pool.hpp"
#include "mixbench/spectre/chunk_layout.hpp"
#include "mixbench/parameter_io.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kBatchSize = 2;
constexpr int kDModel = 32;
constexpr int kHeadCount = 4;
constexpr int kNFft = 64;
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;

class SpectreLayer : public support::DeviceTest {};

mixbench::spectre::SpectreLayerConfig causal_config() {
  return mixbench::spectre::SpectreLayerConfig{kDModel, kHeadCount, kNFft, 16, 4, mixbench::spectre::GatePooling::CausalPrefixMean};
}

mixbench::spectre::SpectreLayerConfig legacy_config() {
  return mixbench::spectre::SpectreLayerConfig{kDModel, kHeadCount, kNFft, 16, 0, mixbench::spectre::GatePooling::WholeWindowLegacy};
}

mx::array random_array(const mx::Shape& shape, unsigned seed, float scale, const mx::Device& device) {
  const std::size_t element_count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
  std::vector<float> values = support::random_float_values(element_count, seed);
  for (float& value : values) value *= scale;
  return support::to_device_array(values, shape, device);
}

// A non-constant gate, the state any trained model is in; the all-pass gate would make
// causality and equivalence tests vacuous (Issue #5, trap 2).
mixbench::spectre::SpectreLayerParameters randomized_layer(const mixbench::spectre::SpectreLayerConfig& config, unsigned seed,
                                                 const mx::Device& device) {
  mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(config, seed, device);
  const int hidden = config.gate_hidden_width;
  const int bins = config.n_fft / 2 + 1;
  parameters.gate.output_weight = random_array({config.head_count, hidden, 2 * bins}, seed + 10, 0.5f, device);
  parameters.gate.output_bias = random_array({config.head_count, 2 * bins}, seed + 11, 0.5f, device);
  parameters.gate.modrelu_bias = random_array({config.head_count, bins}, seed + 12, 0.05f, device);
  return parameters;
}

mx::array random_input(int sequence_length, unsigned seed, const mx::Device& device) {
  return random_array({kBatchSize, sequence_length, kDModel}, seed, 1.0f, device);
}

std::vector<float> forward_host(const mixbench::spectre::SpectreLayerConfig& config, const mixbench::spectre::SpectreLayerParameters& parameters,
                                const mx::array& input, const mx::Device& device) {
  return support::to_host_floats(mixbench::spectre::spectre_layer_forward(config, parameters, input, device));
}

// One head sliced out of the batched parameters, keeping a leading axis of size 1.
mx::array slice_head(const mx::array& per_head_tensor, int head_index, const mx::Device& device) {
  mx::Shape start(per_head_tensor.ndim(), 0), stop = per_head_tensor.shape();
  start[0] = head_index;
  stop[0] = head_index + 1;
  return mx::slice(per_head_tensor, start, stop, device);
}

// Reference: loop over heads with independent single-head slices of every tensor, then concatenate.
// The batched layer reshapes heads into the batch; this checks that layout by a different route.
mx::array per_head_loop_forward(const mixbench::spectre::SpectreLayerConfig& config, const mixbench::spectre::SpectreLayerParameters& parameters,
                                const mx::array& input, const mx::Device& device) {
  const int d_head = config.d_model / config.head_count;
  const int sequence_length = input.shape(1);
  const int layout_count = config.gate_pooling == mixbench::spectre::GatePooling::WholeWindowLegacy ? 0 : config.causal_chunk_count;
  const mixbench::spectre::ChunkLayout layout = mixbench::spectre::make_chunk_layout(sequence_length, config.n_fft, layout_count);
  std::vector<mx::array> head_outputs;
  for (int head_index = 0; head_index < config.head_count; ++head_index) {
    const mx::Shape column_start{0, head_index * d_head}, column_stop{config.d_model, (head_index + 1) * d_head};
    const mx::array query_weight = mx::slice(parameters.query_weight, column_start, column_stop, device);
    const mx::array value_weight = mx::slice(parameters.value_weight, column_start, column_stop, device);
    const mx::array query_bias = mx::slice(parameters.query_bias, {head_index * d_head}, {(head_index + 1) * d_head}, device);
    const mx::array value_bias = mx::slice(parameters.value_bias, {head_index * d_head}, {(head_index + 1) * d_head}, device);
    const mx::array queries = mx::add(mx::matmul(input, query_weight, device), query_bias, device);
    const mx::array values = mx::add(mx::matmul(input, value_weight, device), value_bias, device);

    const mixbench::spectre::SpectralGateParameters head_gate{
        slice_head(parameters.gate.layer_norm_weight, head_index, device), slice_head(parameters.gate.layer_norm_bias, head_index, device),
        slice_head(parameters.gate.hidden_weight, head_index, device),     slice_head(parameters.gate.hidden_bias, head_index, device),
        slice_head(parameters.gate.output_weight, head_index, device),     slice_head(parameters.gate.output_bias, head_index, device),
        slice_head(parameters.gate.modrelu_bias, head_index, device)};
    const mx::array pools = mixbench::spectre::causal_query_pools(queries, layout, device);  // (B, K, d)
    const mx::array pooled = mx::reshape(pools, {1, kBatchSize * layout.chunk_count(), d_head}, device);
    const mx::array gate = mixbench::spectre::compute_spectral_gate(head_gate, pooled, device);  // (1, B*K, F)
    const mx::array kernels = mx::reshape(
        mx::fft::irfft(gate, config.n_fft, -1, mx::fft::FFTNorm::Backward, device), {kBatchSize, layout.chunk_count(), config.n_fft}, device);
    head_outputs.push_back(mixbench::spectre::chunked_causal_convolution(values, kernels, layout, device));
  }
  const mx::array merged = mx::concatenate(head_outputs, 2, device);
  return mx::add(mx::matmul(merged, parameters.output_weight, device), parameters.output_bias, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SpectreLayer);

TEST_P(SpectreLayer, should_preserve_the_input_shape) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(causal_config(), 1, GetParam());
  for (const int sequence_length : {1, 15, 16, 17, 64, 100}) {
    const mx::array output = mixbench::spectre::spectre_layer_forward(causal_config(), parameters, random_input(sequence_length, 2, GetParam()), GetParam());
    EXPECT_EQ(output.shape(), (mx::Shape{kBatchSize, sequence_length, kDModel})) << "n=" << sequence_length;
  }
}

TEST_P(SpectreLayer, should_equal_the_per_head_loop_for_every_layout) {
  for (const auto& config : {causal_config(), legacy_config()}) {
    const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(config, 3, GetParam());
    for (const int sequence_length : {1, 37, 64, 100}) {
      const mx::array input = random_input(sequence_length, 4, GetParam());
      const std::vector<float> batched = forward_host(config, parameters, input, GetParam());
      const std::vector<float> looped = support::to_host_floats(per_head_loop_forward(config, parameters, input, GetParam()));
      EXPECT_TRUE(support::is_close(batched, support::widen_to_double(looped), kAtol, kRtol))
          << "legacy=" << (config.gate_pooling == mixbench::spectre::GatePooling::WholeWindowLegacy) << " n=" << sequence_length;
    }
  }
}

TEST_P(SpectreLayer, should_reduce_to_the_projected_values_for_an_all_pass_gate) {
  // g = 1 + 0j gives the kernel delta[0], so mixing is the identity and the layer is (x Wv + bv) Wo + bo.
  for (const auto& config : {causal_config(), legacy_config()}) {
    mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(config, 5, GetParam());
    parameters.value_bias = random_array({kDModel}, 6, 0.3f, GetParam());  // non-zero so the bias path is exercised
    const mx::array input = random_input(40, 7, GetParam());
    const mx::array projected_values = mx::add(mx::matmul(input, parameters.value_weight, GetParam()), parameters.value_bias, GetParam());
    const mx::array expected = mx::add(mx::matmul(projected_values, parameters.output_weight, GetParam()), parameters.output_bias, GetParam());
    EXPECT_TRUE(support::is_close(forward_host(config, parameters, input, GetParam()),
                                  support::widen_to_double(support::to_host_floats(expected)), 1e-4, 1e-4));
  }
}

TEST_P(SpectreLayer, should_be_deterministic_for_the_same_seed_and_differ_across_seeds) {
  const mx::array input = random_input(30, 8, GetParam());
  const std::vector<float> first = forward_host(causal_config(), randomized_layer(causal_config(), 9, GetParam()), input, GetParam());
  const std::vector<float> repeated = forward_host(causal_config(), randomized_layer(causal_config(), 9, GetParam()), input, GetParam());
  const std::vector<float> other_seed = forward_host(causal_config(), randomized_layer(causal_config(), 10, GetParam()), input, GetParam());
  EXPECT_EQ(first, repeated);
  EXPECT_NE(first, other_seed);
}

TEST_P(SpectreLayer, should_be_prefix_consistent_for_every_prefix_length) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(causal_config(), 11, GetParam());
  const mx::array full_input = random_input(100, 12, GetParam());  // 100 > n_fft: more chunks than causal_chunk_count
  const std::vector<float> full_output = forward_host(causal_config(), parameters, full_input, GetParam());
  for (const int prefix_length : {1, 2, 15, 16, 17, 40, 64, 65}) {
    const mx::array prefix_input = mx::slice(full_input, {0, 0, 0}, {kBatchSize, prefix_length, kDModel}, GetParam());
    std::vector<double> expected_prefix;
    for (int batch_index = 0; batch_index < kBatchSize; ++batch_index) {
      for (int position = 0; position < prefix_length; ++position) {
        for (int feature_index = 0; feature_index < kDModel; ++feature_index) {
          expected_prefix.push_back(full_output[(static_cast<std::size_t>(batch_index) * 100 + position) * kDModel + feature_index]);
        }
      }
    }
    EXPECT_TRUE(support::is_close(forward_host(causal_config(), parameters, prefix_input, GetParam()), expected_prefix, kAtol, kRtol))
        << "prefix_length=" << prefix_length;
  }
}

TEST_P(SpectreLayer, should_not_leak_the_future_with_a_randomized_gate) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(causal_config(), 13, GetParam());
  const std::vector<float> base_values = support::random_float_values(kBatchSize * 100 * kDModel, 14);
  std::vector<float> perturbed_values = base_values;
  const std::vector<float> replacement = support::random_float_values(base_values.size(), 15);
  for (int batch_index = 0; batch_index < kBatchSize; ++batch_index) {
    for (int position = 70; position < 100; ++position) {
      for (int feature_index = 0; feature_index < kDModel; ++feature_index) {
        const std::size_t flat_index = (static_cast<std::size_t>(batch_index) * 100 + position) * kDModel + feature_index;
        perturbed_values[flat_index] = replacement[flat_index];
      }
    }
  }
  const mx::Shape shape{kBatchSize, 100, kDModel};
  const std::vector<float> base_output = forward_host(causal_config(), parameters, support::to_device_array(base_values, shape, GetParam()), GetParam());
  const std::vector<float> perturbed_output = forward_host(causal_config(), parameters, support::to_device_array(perturbed_values, shape, GetParam()), GetParam());
  float largest_change_before_the_perturbation = 0.0f;
  for (int batch_index = 0; batch_index < kBatchSize; ++batch_index) {
    for (int position = 0; position < 70; ++position) {
      for (int feature_index = 0; feature_index < kDModel; ++feature_index) {
        const std::size_t flat_index = (static_cast<std::size_t>(batch_index) * 100 + position) * kDModel + feature_index;
        largest_change_before_the_perturbation = std::max(largest_change_before_the_perturbation, std::abs(base_output[flat_index] - perturbed_output[flat_index]));
      }
    }
  }
  EXPECT_LE(largest_change_before_the_perturbation, 1e-5f);
}

TEST_P(SpectreLayer, should_show_that_the_legacy_gate_does_read_the_future) {
  // Guards against a vacuous leakage test: the same perturbation MUST move earlier outputs under the legacy pool.
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(legacy_config(), 16, GetParam());
  const std::vector<float> base_values = support::random_float_values(kBatchSize * 64 * kDModel, 17);
  std::vector<float> perturbed_values = base_values;
  const std::vector<float> replacement = support::random_float_values(base_values.size(), 18);
  for (int batch_index = 0; batch_index < kBatchSize; ++batch_index) {
    for (int position = 40; position < 64; ++position) {
      for (int feature_index = 0; feature_index < kDModel; ++feature_index) {
        const std::size_t flat_index = (static_cast<std::size_t>(batch_index) * 64 + position) * kDModel + feature_index;
        perturbed_values[flat_index] = replacement[flat_index];
      }
    }
  }
  const mx::Shape shape{kBatchSize, 64, kDModel};
  const std::vector<float> base_output = forward_host(legacy_config(), parameters, support::to_device_array(base_values, shape, GetParam()), GetParam());
  const std::vector<float> perturbed_output = forward_host(legacy_config(), parameters, support::to_device_array(perturbed_values, shape, GetParam()), GetParam());
  float largest_change = 0.0f;
  for (int position = 0; position < 40; ++position) {
    for (int feature_index = 0; feature_index < kDModel; ++feature_index) {
      const std::size_t flat_index = static_cast<std::size_t>(position) * kDModel + feature_index;
      largest_change = std::max(largest_change, std::abs(base_output[flat_index] - perturbed_output[flat_index]));
    }
  }
  EXPECT_GT(largest_change, 1e-3f);
}

TEST_P(SpectreLayer, should_support_one_head_and_a_single_token) {
  const mixbench::spectre::SpectreLayerConfig single_head{8, 1, 16, 4, 2, mixbench::spectre::GatePooling::CausalPrefixMean};
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(single_head, 19, GetParam());
  const mx::array input = random_array({1, 1, 8}, 20, 1.0f, GetParam());
  const mx::array output = mixbench::spectre::spectre_layer_forward(single_head, parameters, input, GetParam());
  EXPECT_EQ(output.shape(), (mx::Shape{1, 1, 8}));
  for (const float entry : support::to_host_floats(output)) EXPECT_TRUE(std::isfinite(entry));
}

TEST_P(SpectreLayer, should_expose_exactly_the_documented_parameter_names) {
  const mixbench::NamedParameters named = mixbench::spectre::to_named_parameters(mixbench::spectre::make_spectre_layer_parameters(causal_config(), 21, GetParam()));
  std::set<std::string> names;
  for (const auto& entry : named) names.insert(entry.first);
  const std::set<std::string> expected = {
      "query_weight", "query_bias", "value_weight", "value_bias", "output_weight", "output_bias",
      "gate.layer_norm_weight", "gate.layer_norm_bias", "gate.hidden_weight", "gate.hidden_bias",
      "gate.output_weight", "gate.output_bias", "gate.modrelu_bias"};
  EXPECT_EQ(names, expected);
}

TEST_P(SpectreLayer, should_rebuild_the_same_layer_from_prefixed_named_parameters) {
  const mixbench::spectre::SpectreLayerParameters original = randomized_layer(causal_config(), 22, GetParam());
  mixbench::NamedParameters model_parameters;
  mixbench::add_with_prefix(model_parameters, "layers.3.mixer.", mixbench::spectre::to_named_parameters(original));
  const mixbench::spectre::SpectreLayerParameters rebuilt = mixbench::spectre::spectre_layer_parameters_from_named(model_parameters, "layers.3.mixer.", causal_config());
  const mx::array input = random_input(30, 23, GetParam());
  EXPECT_EQ(forward_host(causal_config(), original, input, GetParam()), forward_host(causal_config(), rebuilt, input, GetParam()));
}

TEST_P(SpectreLayer, should_reproduce_the_forward_bit_exactly_after_a_save_and_load) {
  const support::ScopedTempPath file("spectre_layer_round_trip.safetensors");
  const mixbench::spectre::SpectreLayerParameters original = randomized_layer(causal_config(), 24, GetParam());
  mixbench::NamedParameters model_parameters;
  mixbench::add_with_prefix(model_parameters, "layers.0.mixer.", mixbench::spectre::to_named_parameters(original));
  mixbench::save_named_parameters(file.path(), model_parameters);
  const mixbench::spectre::SpectreLayerParameters loaded = mixbench::spectre::spectre_layer_parameters_from_named(
      mixbench::load_named_parameters(file.path()), "layers.0.mixer.", causal_config());
  const mx::array input = random_input(50, 25, GetParam());
  EXPECT_EQ(forward_host(causal_config(), original, input, GetParam()), forward_host(causal_config(), loaded, input, GetParam()));
}

TEST_P(SpectreLayer, should_reject_a_missing_parameter_when_building_from_named) {
  mixbench::NamedParameters named = mixbench::spectre::to_named_parameters(mixbench::spectre::make_spectre_layer_parameters(causal_config(), 26, GetParam()));
  named.erase("gate.modrelu_bias");
  EXPECT_THROW(mixbench::spectre::spectre_layer_parameters_from_named(named, "", causal_config()), std::invalid_argument);
}

TEST_P(SpectreLayer, should_reject_parameters_that_do_not_match_the_config) {
  const mixbench::NamedParameters named = mixbench::spectre::to_named_parameters(mixbench::spectre::make_spectre_layer_parameters(causal_config(), 27, GetParam()));
  mixbench::spectre::SpectreLayerConfig other_config = causal_config();
  other_config.head_count = 2;  // same d_model, different head layout
  EXPECT_THROW(mixbench::spectre::spectre_layer_parameters_from_named(named, "", other_config), std::invalid_argument);
}

TEST_P(SpectreLayer, should_reject_inputs_of_the_wrong_rank_width_or_dtype) {
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(causal_config(), 28, GetParam());
  EXPECT_THROW(mixbench::spectre::spectre_layer_forward(causal_config(), parameters, mx::zeros({10, kDModel}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::spectre::spectre_layer_forward(causal_config(), parameters, mx::zeros({1, 10, kDModel + 1}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::spectre::spectre_layer_forward(causal_config(), parameters, mx::zeros({1, 10, kDModel}, mx::float16, GetParam()), GetParam()), std::invalid_argument);
}

TEST_P(SpectreLayer, should_reject_a_config_that_does_not_match_the_parameters) {
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(causal_config(), 29, GetParam());
  mixbench::spectre::SpectreLayerConfig mismatched = causal_config();
  mismatched.head_count = 2;
  EXPECT_THROW(mixbench::spectre::spectre_layer_forward(mismatched, parameters, mx::zeros({1, 10, kDModel}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}
