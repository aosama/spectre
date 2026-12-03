#include "mixbench/caracal/caracal_layer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "caracal_reference.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class CaracalLayer : public support::DeviceTest {};

// One randomized layer, held as host floats so MLX and the double oracle see identical numbers.
struct RandomLayer {
  caracal::CaracalLayerConfig config;
  mixbench::NamedParameters named;
  caracal::oracle::NaiveCaracalParameters oracle_parameters;

  caracal::CaracalLayerParameters parameters() const {
    return caracal::caracal_layer_parameters_from_named(named, "", config);
  }
};

// Draws one tensor with the given spread and offset, stores it for MLX and its
// double copy for the oracle, so both see identical numbers.
void add_random_tensor(RandomLayer& layer, const std::string& name, const mx::Shape& shape, float spread, float offset,
                       std::vector<double>& oracle_vector, unsigned seed, const mx::Device& device) {
  std::size_t element_count = 1;
  for (const int extent : shape) element_count *= static_cast<std::size_t>(extent);
  std::vector<float> values = support::random_float_values(element_count, seed);
  for (float& value : values) value = value * spread + offset;
  layer.named.emplace(name, support::to_device_array(values, shape, device));
  oracle_vector = support::widen_to_double(values);
}

// Everything random, including the pre-convolution and the LayerNorm scale:
// an identity start would hide a bug in any of the steps the oracle checks.
RandomLayer make_random_layer(int d_model, int head_count, unsigned seed, const mx::Device& device) {
  RandomLayer layer;
  layer.config.d_model = d_model;
  layer.config.head_count = head_count;
  const int head_width = d_model / head_count;
  caracal::oracle::NaiveCaracalParameters& oracle = layer.oracle_parameters;
  add_random_tensor(layer, "pre_convolution_weight", {d_model, 3}, 0.6f, 0.0f, oracle.pre_convolution_weight, seed, device);
  add_random_tensor(layer, "inner_norm_weight", {d_model}, 0.2f, 1.0f, oracle.inner_norm_weight, seed + 1, device);
  add_random_tensor(layer, "inner_norm_bias", {d_model}, 0.2f, 0.0f, oracle.inner_norm_bias, seed + 2, device);
  add_random_tensor(layer, "value_weight", {d_model, d_model}, 0.4f, 0.0f, oracle.value_weight, seed + 3, device);
  add_random_tensor(layer, "value_bias", {d_model}, 0.2f, 0.0f, oracle.value_bias, seed + 4, device);
  add_random_tensor(layer, "gate_input_weight", {d_model, d_model}, 0.4f, 0.0f, oracle.gate_input_weight, seed + 5, device);
  add_random_tensor(layer, "gate_output_weight", {head_count, head_width, head_width}, 0.4f, 0.0f,
                    oracle.gate_output_weight, seed + 6, device);
  add_random_tensor(layer, "gate_output_bias", {d_model}, 0.2f, 0.0f, oracle.gate_output_bias, seed + 7, device);
  add_random_tensor(layer, "output_weight", {d_model, d_model}, 0.4f, 0.0f, oracle.output_weight, seed + 8, device);
  add_random_tensor(layer, "output_bias", {d_model}, 0.2f, 0.0f, oracle.output_bias, seed + 9, device);
  return layer;
}

mx::array random_hidden_states(int batch_size, int sequence_length, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(static_cast<std::size_t>(batch_size) * sequence_length * d_model, seed),
                                  {batch_size, sequence_length, d_model}, device);
}

::testing::AssertionResult agrees_with_oracle(const RandomLayer& layer, const mx::array& hidden_states, double atol,
                                              double rtol, const mx::Device& device) {
  const mx::array output = caracal::caracal_layer_forward(layer.config, layer.parameters(), hidden_states, device);
  const std::vector<double> expected = caracal::oracle::naive_caracal_layer(
      layer.oracle_parameters, support::widen_to_double(support::to_host_floats(hidden_states)), hidden_states.shape(0),
      hidden_states.shape(1), layer.config.d_model, layer.config.head_count);
  return support::is_close(support::to_host_floats(output), expected, atol, rtol);
}

// Largest absolute difference between two (B, L, D) outputs at positions [first, last).
double worst_difference(const mx::array& left, const mx::array& right, int first_position, int last_position) {
  const std::vector<float> left_values = support::to_host_floats(left);
  const std::vector<float> right_values = support::to_host_floats(right);
  const int sequence_length = left.shape(1);
  const int d_model = left.shape(2);
  double worst = 0.0;
  for (int batch_index = 0; batch_index < left.shape(0); ++batch_index) {
    for (int position = first_position; position < last_position; ++position) {
      for (int channel = 0; channel < d_model; ++channel) {
        const std::size_t entry = (static_cast<std::size_t>(batch_index) * sequence_length + position) * d_model + channel;
        worst = std::max(worst, static_cast<double>(std::abs(left_values[entry] - right_values[entry])));
      }
    }
  }
  return worst;
}

// Copy of hidden_states with every channel of one token replaced by new random values.
mx::array with_token_replaced(const mx::array& hidden_states, int batch_index, int position, unsigned seed) {
  std::vector<float> values = support::to_host_floats(hidden_states);
  const int d_model = hidden_states.shape(2);
  const std::vector<float> replacement = support::random_float_values(d_model, seed);
  const std::size_t token_start = (static_cast<std::size_t>(batch_index) * hidden_states.shape(1) + position) * d_model;
  for (int channel = 0; channel < d_model; ++channel) {
    values[token_start + channel] = replacement[channel] * 3.0f;
  }
  return support::to_device_array(values, hidden_states.shape(), mx::default_device());
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CaracalLayer);

TEST_P(CaracalLayer, should_match_the_oracle_at_lengths_one_two_seven_and_eight) {
  for (const int sequence_length : {1, 2, 7, 8}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const RandomLayer layer = make_random_layer(8, 2, 100U + static_cast<unsigned>(sequence_length), GetParam());
    EXPECT_TRUE(agrees_with_oracle(layer, random_hidden_states(2, sequence_length, 8, 7, GetParam()), 2e-4, 1e-4, GetParam()));
  }
}

TEST_P(CaracalLayer, should_match_the_oracle_at_lengths_1023_and_1024_with_a_small_model) {
  for (const int sequence_length : {1023, 1024}) {
    SCOPED_TRACE("L = " + std::to_string(sequence_length));
    const RandomLayer layer = make_random_layer(4, 2, 200U + static_cast<unsigned>(sequence_length), GetParam());
    EXPECT_TRUE(agrees_with_oracle(layer, random_hidden_states(1, sequence_length, 4, 9, GetParam()), 5e-3, 1e-3, GetParam()));
  }
}

TEST_P(CaracalLayer, should_match_the_oracle_with_a_single_head) {
  const RandomLayer layer = make_random_layer(6, 1, 300, GetParam());
  EXPECT_TRUE(agrees_with_oracle(layer, random_hidden_states(2, 9, 6, 8, GetParam()), 2e-4, 1e-4, GetParam()));
}

TEST_P(CaracalLayer, should_not_let_a_change_at_token_t_reach_any_earlier_output) {
  const RandomLayer layer = make_random_layer(8, 2, 400, GetParam());
  const mx::array hidden_states = random_hidden_states(1, 16, 8, 3, GetParam());
  const mx::array baseline = caracal::caracal_layer_forward(layer.config, layer.parameters(), hidden_states, GetParam());
  for (const int perturbed_position : {1, 5, 15}) {
    SCOPED_TRACE("perturbed token " + std::to_string(perturbed_position));
    const mx::array perturbed_states = with_token_replaced(hidden_states, 0, perturbed_position, 50U);
    const mx::array perturbed = caracal::caracal_layer_forward(layer.config, layer.parameters(), perturbed_states, GetParam());
    EXPECT_LT(worst_difference(baseline, perturbed, 0, perturbed_position), 1e-4);
    // The perturbation is not a no-op: it does reach the token itself.
    EXPECT_GT(worst_difference(baseline, perturbed, perturbed_position, perturbed_position + 1), 1e-3);
  }
}

TEST_P(CaracalLayer, should_keep_early_outputs_within_the_probe_bar_when_a_large_late_token_changes) {
  // GPT-2 scale (L = 1024, d = 768), where |r| reaches the thousands: the single
  // FFT's rounding then moves outputs before the split by more than the probe's
  // 1e-4 bar, while the default blocked convolution leaves them bit-identical.
  constexpr int kSplit = 256;
  RandomLayer layer = make_random_layer(768, 12, 430, GetParam());
  const mx::array hidden_states = random_hidden_states(1, 1024, 768, 6, GetParam());
  std::vector<float> changed_values = support::to_host_floats(hidden_states);
  const std::vector<float> tail = support::random_float_values(changed_values.size(), 7);
  for (std::size_t entry = static_cast<std::size_t>(kSplit) * 768; entry < changed_values.size(); ++entry) {
    changed_values[entry] = 100.0f * tail[entry];
  }
  const mx::array changed_states = support::to_device_array(changed_values, hidden_states.shape(), GetParam());
  for (const auto convolution : {caracal::CaracalConvolution::blocked, caracal::CaracalConvolution::fft}) {
    layer.config.convolution = convolution;
    const double past_change = worst_difference(
        caracal::caracal_layer_forward(layer.config, layer.parameters(), hidden_states, GetParam()),
        caracal::caracal_layer_forward(layer.config, layer.parameters(), changed_states, GetParam()), 0, kSplit);
    if (convolution == caracal::CaracalConvolution::blocked) {
      EXPECT_EQ(past_change, 0.0) << "the default convolution must be causal in float32, not only in exact arithmetic";
    } else {
      EXPECT_GT(past_change, 1e-4) << "the paper's single FFT is expected to fail the bar at this scale";
    }
  }
}

TEST_P(CaracalLayer, should_change_every_output_when_token_zero_changes_because_it_sets_the_first_kernel_tap) {
  // Expected, and causal: token 0 supplies g_0, which multiplies every v_t.
  const RandomLayer layer = make_random_layer(8, 2, 410, GetParam());
  const mx::array hidden_states = random_hidden_states(1, 12, 8, 4, GetParam());
  const mx::array baseline = caracal::caracal_layer_forward(layer.config, layer.parameters(), hidden_states, GetParam());
  const mx::array perturbed = caracal::caracal_layer_forward(
      layer.config, layer.parameters(), with_token_replaced(hidden_states, 0, 0, 60U), GetParam());
  for (int position = 0; position < 12; ++position) {
    EXPECT_GT(worst_difference(baseline, perturbed, position, position + 1), 1e-4) << "position " << position;
  }
}

TEST_P(CaracalLayer, should_keep_the_batch_rows_independent) {
  const RandomLayer layer = make_random_layer(8, 2, 420, GetParam());
  const mx::array batch = random_hidden_states(3, 10, 8, 5, GetParam());
  const mx::array batched = caracal::caracal_layer_forward(layer.config, layer.parameters(), batch, GetParam());
  for (int row = 0; row < 3; ++row) {
    const mx::array single_row = mx::slice(batch, {row, 0, 0}, {row + 1, 10, 8}, GetParam());
    const mx::array alone = caracal::caracal_layer_forward(layer.config, layer.parameters(), single_row, GetParam());
    const mx::array batched_row = mx::slice(batched, {row, 0, 0}, {row + 1, 10, 8}, GetParam());
    EXPECT_LT(worst_difference(alone, batched_row, 0, 10), 1e-5) << "row " << row;
  }
  // Changing row 1 must leave rows 0 and 2 untouched.
  const mx::array changed_batch = with_token_replaced(batch, 1, 3, 70U);
  const mx::array changed = caracal::caracal_layer_forward(layer.config, layer.parameters(), changed_batch, GetParam());
  for (const int untouched_row : {0, 2}) {
    EXPECT_LT(worst_difference(mx::slice(batched, {untouched_row, 0, 0}, {untouched_row + 1, 10, 8}, GetParam()),
                               mx::slice(changed, {untouched_row, 0, 0}, {untouched_row + 1, 10, 8}, GetParam()), 0, 10),
              1e-6)
        << "row " << untouched_row;
  }
}

TEST_P(CaracalLayer, should_left_pad_the_pre_convolution_with_zeros_at_positions_zero_and_one) {
  // Channel 0 taps (a, b, c) = (2, 3, 5); input 1, 10, 100, 1000 along time.
  const mx::array hidden_states = support::to_device_array({1, 10, 100, 1000}, {1, 4, 1}, GetParam());
  const mx::array tap_weights = support::to_device_array({2, 3, 5}, {1, 3}, GetParam());
  const std::vector<float> convolved =
      support::to_host_floats(caracal::causal_depthwise_convolution(hidden_states, tap_weights, GetParam()));
  EXPECT_FLOAT_EQ(convolved[0], 5.0f * 1);                        // only the current token exists
  EXPECT_FLOAT_EQ(convolved[1], 3.0f * 1 + 5.0f * 10);             // one zero of padding
  EXPECT_FLOAT_EQ(convolved[2], 2.0f * 1 + 3.0f * 10 + 5.0f * 100);  // full window
  EXPECT_FLOAT_EQ(convolved[3], 2.0f * 10 + 3.0f * 100 + 5.0f * 1000);
}

TEST_P(CaracalLayer, should_pass_the_input_through_the_identity_tap_start_exactly) {
  const caracal::CaracalLayerConfig config{8, 2, 0.02f};
  const caracal::CaracalLayerParameters fresh = caracal::make_caracal_layer_parameters(config, 1, GetParam());
  const mx::array hidden_states = random_hidden_states(2, 6, 8, 12, GetParam());
  EXPECT_EQ(support::to_host_floats(caracal::causal_depthwise_convolution(hidden_states, fresh.pre_convolution_weight, GetParam())),
            support::to_host_floats(hidden_states));
}

TEST_P(CaracalLayer, should_start_a_fresh_layer_with_unit_norm_zero_biases_and_a_small_gate) {
  const caracal::CaracalLayerConfig config{8, 2, 0.02f};
  const mixbench::NamedParameters named = caracal::to_named_parameters(caracal::make_caracal_layer_parameters(config, 3, GetParam()));
  EXPECT_EQ(named.size(), 10U);
  for (const float weight : support::to_host_floats(named.at("inner_norm_weight"))) EXPECT_EQ(weight, 1.0f);
  for (const float bias : support::to_host_floats(named.at("inner_norm_bias"))) EXPECT_EQ(bias, 0.0f);
  for (const float bias : support::to_host_floats(named.at("gate_output_bias"))) EXPECT_EQ(bias, 0.0f);
  for (const char* gate_weight_name : {"gate_input_weight", "gate_output_weight"}) {
    SCOPED_TRACE(gate_weight_name);
    const std::vector<float> gate_weights = support::to_host_floats(named.at(gate_weight_name));
    // Not all zero, so the gate is trainable from step one, and small (stddev 0.02).
    EXPECT_GT(*std::max_element(gate_weights.begin(), gate_weights.end()), 0.0f);
    EXPECT_LT(*std::max_element(gate_weights.begin(), gate_weights.end()), 0.2f);
    EXPECT_GT(*std::min_element(gate_weights.begin(), gate_weights.end()), -0.2f);
  }
}

TEST_P(CaracalLayer, should_reject_inputs_and_parameters_that_do_not_fit_the_config) {
  const RandomLayer layer = make_random_layer(8, 2, 500, GetParam());
  EXPECT_THROW(caracal::caracal_layer_forward(layer.config, layer.parameters(), mx::zeros({4, 8}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::caracal_layer_forward(layer.config, layer.parameters(), mx::zeros({1, 4, 6}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::caracal_layer_forward(layer.config, layer.parameters(), mx::zeros({1, 4, 8}, mx::float16, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::causal_depthwise_convolution(mx::zeros({1, 4, 8}, mx::float32, GetParam()),
                                                     mx::zeros({8, 2}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  // A config for 4 heads against tensors made for 2 must be caught by the shape check, naming the tensor.
  caracal::CaracalLayerConfig wrong_heads = layer.config;
  wrong_heads.head_count = 4;
  try {
    caracal::caracal_layer_parameters_from_named(layer.named, "", wrong_heads);
    FAIL() << "a head-count mismatch must be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("gate_output_weight"), std::string::npos);
  }
}

TEST_P(CaracalLayer, should_name_the_missing_parameter_when_the_named_set_is_incomplete) {
  RandomLayer layer = make_random_layer(8, 2, 510, GetParam());
  layer.named.erase("value_weight");
  try {
    layer.parameters();
    FAIL() << "a missing tensor must be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("value_weight"), std::string::npos);
  }
}
