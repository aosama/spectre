#include "mixbench/gated_deltanet/head_transitions.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

constexpr int kDModel = 6;
constexpr int kHeads = 3;
constexpr int kTokens = 5;

class GatedDeltaTransitions : public support::DeviceTest {};

mx::array random_hidden(unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(2 * kTokens * kDModel, seed), {2, kTokens, kDModel},
                                  device);
}

double softplus(double drive) { return drive > 0.0 ? drive + std::log1p(std::exp(-drive)) : std::log1p(std::exp(drive)); }

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaTransitions);

TEST_P(GatedDeltaTransitions, should_start_every_head_at_its_half_life_and_every_write_strength_at_one_half) {
  const gated_deltanet::GatedDeltaSettings settings;
  const gated_deltanet::GatedDeltaParameters fresh =
      gated_deltanet::make_gated_delta_parameters(settings, kDModel, kHeads, GetParam());
  const gated_deltanet::TokenGates gates = gated_deltanet::token_gates(fresh, random_hidden(3, GetParam()), GetParam());
  ASSERT_EQ(gates.log_decays.shape(), (mx::Shape{2, kHeads, kTokens}));
  const std::vector<float> log_decays = support::to_host_floats(gates.log_decays);
  const double half_lives[kHeads] = {16.0, 128.0, 1024.0};  // log-spaced, geometric mean in the middle
  for (std::size_t entry = 0; entry < log_decays.size(); ++entry) {
    const int head_index = static_cast<int>((entry / kTokens) % kHeads);
    EXPECT_NEAR(gated_deltanet::initial_half_life_tokens(settings, head_index, kHeads), half_lives[head_index], 1e-9);
    EXPECT_NEAR(std::exp(log_decays[entry] * half_lives[head_index]), 0.5, 1e-5) << "head " << head_index;
  }
  for (const float write_strength : support::to_host_floats(gates.write_strengths)) EXPECT_EQ(write_strength, 0.5f);
}

TEST_P(GatedDeltaTransitions, should_match_the_paper_gate_formulas_for_random_weights) {
  gated_deltanet::GatedDeltaParameters weights = gated_deltanet::make_gated_delta_parameters({}, kDModel, kHeads, GetParam());
  const std::vector<float> decay_weight = support::random_float_values(kDModel * kHeads, 11);
  const std::vector<float> write_weight = support::random_float_values(kDModel * kHeads, 12);
  const std::vector<float> rates = support::random_float_values(kHeads, 13);
  weights.decay_gate_weight = support::to_device_array(decay_weight, {kDModel, kHeads}, GetParam());
  weights.write_gate_weight = support::to_device_array(write_weight, {kDModel, kHeads}, GetParam());
  weights.decay_rate_log = support::to_device_array(rates, {kHeads}, GetParam());
  const std::vector<float> hidden = support::random_float_values(2 * kTokens * kDModel, 14);
  const gated_deltanet::TokenGates gates =
      gated_deltanet::token_gates(weights, support::to_device_array(hidden, {2, kTokens, kDModel}, GetParam()), GetParam());
  const std::vector<float> decay_bias = support::to_host_floats(weights.decay_gate_bias);
  const std::vector<float> write_bias = support::to_host_floats(weights.write_gate_bias);
  std::vector<double> expected_log_decays;
  std::vector<double> expected_write_strengths;
  for (int batch_index = 0; batch_index < 2; ++batch_index) {
    for (int head_index = 0; head_index < kHeads; ++head_index) {
      for (int token = 0; token < kTokens; ++token) {
        double decay_drive = decay_bias[head_index];
        double write_drive = write_bias[head_index];
        for (int input = 0; input < kDModel; ++input) {
          const double hidden_entry = hidden[(batch_index * kTokens + token) * kDModel + input];
          decay_drive += hidden_entry * decay_weight[input * kHeads + head_index];
          write_drive += hidden_entry * write_weight[input * kHeads + head_index];
        }
        expected_log_decays.push_back(-std::exp(static_cast<double>(rates[head_index])) * softplus(decay_drive));
        expected_write_strengths.push_back(1.0 / (1.0 + std::exp(-write_drive)));
      }
    }
  }
  EXPECT_TRUE(support::is_close(support::to_host_floats(gates.log_decays), expected_log_decays, 1e-6, 1e-5));
  EXPECT_TRUE(support::is_close(support::to_host_floats(gates.write_strengths), expected_write_strengths, 1e-6, 1e-5));
}

TEST_P(GatedDeltaTransitions, should_keep_log_decays_finite_and_non_positive_for_extreme_drives) {
  gated_deltanet::GatedDeltaParameters weights = gated_deltanet::make_gated_delta_parameters({}, 1, 1, GetParam());
  weights.decay_gate_weight = mx::ones({1, 1}, mx::float32, GetParam());
  const mx::array hidden = support::to_device_array({-200.0f, -30.0f, 0.0f, 30.0f, 200.0f}, {1, 5, 1}, GetParam());
  const std::vector<float> log_decays = support::to_host_floats(gated_deltanet::token_gates(weights, hidden, GetParam()).log_decays);
  for (const float log_decay : log_decays) {
    EXPECT_TRUE(std::isfinite(log_decay));
    EXPECT_LE(log_decay, 0.0f);
  }
  EXPECT_LT(log_decays[4], -150.0f);  // a large drive empties the memory instead of overflowing
}

TEST_P(GatedDeltaTransitions, should_scale_queries_to_the_readout_scale_and_keys_to_unit_length) {
  const mx::array head_vectors = support::to_device_array(support::random_float_values(2 * kHeads * kTokens * 4, 21),
                                                          {2, kHeads, kTokens, 4}, GetParam());
  const mx::array gate_values = mx::zeros({2, kHeads, kTokens}, mx::float32, GetParam());
  const mx::array readout_scale = support::to_device_array({0.5f, 1.0f, 3.0f}, {kHeads}, GetParam());
  const gated_deltanet::DeltaRuleSequence sequence = gated_deltanet::delta_rule_sequence(
      {head_vectors, head_vectors, head_vectors}, {gate_values, gate_values}, readout_scale, GetParam());
  const std::vector<float> query_lengths = support::to_host_floats(mx::sqrt(mx::sum(mx::square(sequence.queries), -1)));
  const std::vector<float> key_lengths = support::to_host_floats(mx::sqrt(mx::sum(mx::square(sequence.keys), -1)));
  for (std::size_t row = 0; row < key_lengths.size(); ++row) {
    const float expected_scale = std::vector<float>{0.5f, 1.0f, 3.0f}[(row / kTokens) % kHeads];
    EXPECT_NEAR(key_lengths[row], 1.0f, 1e-5f);
    EXPECT_NEAR(query_lengths[row], expected_scale, 1e-5f * expected_scale);
  }
}

TEST_P(GatedDeltaTransitions, should_map_a_zero_vector_to_zero_and_not_to_nan) {
  const std::vector<float> normalized =
      support::to_host_floats(gated_deltanet::unit_length_rows(mx::zeros({1, 1, 2, 4}, mx::float32, GetParam()), GetParam()));
  for (const float component : normalized) EXPECT_EQ(component, 0.0f);
}

TEST_P(GatedDeltaTransitions, should_give_an_output_gate_of_exactly_one_for_a_zero_weight) {
  const mx::array factors = gated_deltanet::output_gate_factors(mx::zeros({kDModel, kDModel}, mx::float32, GetParam()),
                                                                random_hidden(5, GetParam()), GetParam());
  for (const float factor : support::to_host_floats(factors)) EXPECT_EQ(factor, 1.0f);
}

TEST_P(GatedDeltaTransitions, should_reject_inputs_of_the_wrong_rank_or_width) {
  const gated_deltanet::GatedDeltaParameters fresh = gated_deltanet::make_gated_delta_parameters({}, kDModel, kHeads, GetParam());
  EXPECT_THROW(gated_deltanet::token_gates(fresh, mx::zeros({kTokens, kDModel}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::token_gates(fresh, mx::zeros({1, kTokens, kDModel + 1}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  const mx::array heads = mx::zeros({1, kHeads, kTokens, 4}, mx::float32, GetParam());
  const mx::array gates = mx::zeros({1, kHeads, kTokens}, mx::float32, GetParam());
  const mx::array wrong_gates = mx::zeros({1, kHeads, kTokens + 1}, mx::float32, GetParam());
  const mx::array scale = mx::ones({kHeads}, mx::float32, GetParam());
  EXPECT_THROW(gated_deltanet::delta_rule_sequence({heads, heads, heads}, {wrong_gates, gates}, scale, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::delta_rule_sequence({heads, heads, heads}, {gates, gates}, mx::ones({kHeads + 1}), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::initial_half_life_tokens({}, kHeads, kHeads), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::make_gated_delta_parameters({}, 0, kHeads, GetParam()), std::invalid_argument);
}
