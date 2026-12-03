#include "mixbench/log_linear_gated_deltanet/log_linear_decode_state.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "log_linear_test_sequences.hpp"
#include "mixbench/log_linear_gated_deltanet/chunkwise_log_linear_gated_delta_rule.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
namespace log_linear = mixbench::log_linear_gated_deltanet;
using gated_delta_testing::RuleFixture;
using log_linear_testing::LevelWeights;

namespace {

constexpr int kBatch = 2;
constexpr int kHeads = 2;
constexpr int kKeyWidth = 5;
constexpr int kValueWidth = 3;
constexpr int kLevels = 6;  // up to 32 tokens

class LogLinearDecode : public support::DeviceTest {};

// (B, H, N, ...) -> the token at position, (B, H, ...).
mx::array token_at(const mx::array& sequence_tensor, int position, const mx::Device& device) {
  return mx::take(sequence_tensor, mx::array(position), 2, device);
}

gated_deltanet::DecodeTokenInputs token_inputs(const gated_deltanet::DeltaRuleSequence& sequence,
                                               const mx::array& level_weights, int position, const mx::Device& device) {
  return {token_at(sequence.queries, position, device),         token_at(sequence.keys, position, device),
          token_at(sequence.values, position, device),          token_at(sequence.log_decays, position, device),
          token_at(sequence.write_strengths, position, device), token_at(level_weights, position, device)};
}

mx::array decode_sequence(const RuleFixture& fixture, const LevelWeights& weights, const mx::Device& device) {
  log_linear::LogLinearDecodeState state(kBatch, kHeads, kKeyWidth, kValueWidth, weights.level_count, device);
  const gated_deltanet::DeltaRuleSequence sequence = gated_delta_testing::to_sequence(fixture, device);
  const mx::array level_weights = log_linear_testing::to_level_array(weights, fixture, device);
  std::vector<mx::array> output_rows;
  for (int position = 0; position < fixture.token_count; ++position) {
    output_rows.push_back(mx::expand_dims(state.step(token_inputs(sequence, level_weights, position, device)), 2, device));
  }
  EXPECT_EQ(state.tokens_seen(), fixture.token_count);
  return mx::concatenate(output_rows, 2, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LogLinearDecode);

TEST_P(LogLinearDecode, should_equal_the_chunkwise_forward_across_power_of_two_and_chunk_boundaries) {
  constexpr int kChunk = 4;
  for (const int token_count : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32}) {
    const RuleFixture fixture =
        gated_delta_testing::make_rule_fixture(kBatch, kHeads, token_count, kKeyWidth, kValueWidth, 700 + token_count);
    const LevelWeights weights = log_linear_testing::random_level_weights(fixture, kLevels, 701);
    const mx::array decoded = decode_sequence(fixture, weights, GetParam());
    const mx::array forward = log_linear::chunkwise_log_linear_gated_delta_rule(
        gated_delta_testing::to_sequence(fixture, GetParam()), log_linear_testing::to_level_array(weights, fixture, GetParam()),
        kChunk, gated_deltanet::GateValueCheck::Checked, GetParam()).outputs;
    ASSERT_EQ(decoded.shape(), forward.shape());
    EXPECT_TRUE(support::is_close(support::to_host_floats(decoded), support::widen_to_double(support::to_host_floats(forward)),
                                  1e-5, 1e-4))
        << "N=" << token_count;
  }
}

TEST_P(LogLinearDecode, should_match_the_cascade_oracle_and_keep_the_e2_state_as_the_level_sum) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(kBatch, kHeads, 21, kKeyWidth, kValueWidth, 720);
  const LevelWeights weights = log_linear_testing::random_level_weights(fixture, kLevels, 721);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decode_sequence(fixture, weights, GetParam())),
                                log_linear_testing::oracle_outputs(fixture, weights, log_linear_testing::Oracle::Cascade), 1e-5,
                                1e-4));
  log_linear::LogLinearDecodeState state(kBatch, kHeads, kKeyWidth, kValueWidth, kLevels, GetParam());
  gated_deltanet::GatedDeltaDecodeState e2_state(kBatch, kHeads, kKeyWidth, kValueWidth, GetParam());
  const gated_deltanet::DeltaRuleSequence sequence = gated_delta_testing::to_sequence(fixture, GetParam());
  const mx::array level_weights = log_linear_testing::to_level_array(weights, fixture, GetParam());
  for (int position = 0; position < fixture.token_count; ++position) {
    state.step(token_inputs(sequence, level_weights, position, GetParam()));
    gated_deltanet::DecodeTokenInputs e2_token = token_inputs(sequence, level_weights, position, GetParam());
    e2_token.level_weights.reset();
    e2_state.step(e2_token);
  }
  EXPECT_TRUE(support::is_close(support::to_host_floats(mx::sum(state.level_states(), 2, false, GetParam())),
                                support::widen_to_double(support::to_host_floats(e2_state.state())), 1e-5, 1e-5));
}

TEST_P(LogLinearDecode, should_reject_bad_arguments_and_a_full_level_set_without_advancing) {
  EXPECT_THROW(log_linear::LogLinearDecodeState(0, kHeads, kKeyWidth, kValueWidth, kLevels, GetParam()), std::invalid_argument);
  EXPECT_THROW(log_linear::LogLinearDecodeState(kBatch, kHeads, kKeyWidth, kValueWidth, 0, GetParam()), std::invalid_argument);
  EXPECT_THROW(log_linear::LogLinearDecodeState(kBatch, kHeads, kKeyWidth, kValueWidth, 31, GetParam()), std::invalid_argument);
  log_linear::LogLinearDecodeState state(kBatch, kHeads, kKeyWidth, kValueWidth, 2, GetParam());  // holds 2 tokens
  const mx::array key_row = mx::zeros({kBatch, kHeads, kKeyWidth}, mx::float32, GetParam());
  const mx::array value_row = mx::ones({kBatch, kHeads, kValueWidth}, mx::float32, GetParam());
  const mx::array gate = mx::full({kBatch, kHeads}, 0.5f, mx::float32, GetParam());
  const mx::array log_decay = mx::full({kBatch, kHeads}, -0.1f, mx::float32, GetParam());
  const mx::array two_levels = mx::ones({kBatch, kHeads, 2}, mx::float32, GetParam());
  EXPECT_THROW(state.step({key_row, key_row, value_row, log_decay, gate}), std::invalid_argument);  // no lambda
  EXPECT_THROW(state.step({key_row, key_row, value_row, log_decay, gate, mx::ones({kBatch, kHeads, 3}, mx::float32, GetParam())}),
               std::invalid_argument);
  EXPECT_THROW(state.step({key_row, key_row, key_row, log_decay, gate, two_levels}), std::invalid_argument);
  const mx::array not_a_number = mx::full({kBatch, kHeads}, std::numeric_limits<float>::quiet_NaN(), mx::float32, GetParam());
  EXPECT_THROW(state.step({key_row, key_row, value_row, not_a_number, gate, two_levels}), std::invalid_argument);
  EXPECT_EQ(state.tokens_seen(), 0);
  EXPECT_NO_THROW(state.step({key_row, key_row, value_row, log_decay, gate, two_levels}));
  EXPECT_NO_THROW(state.step({key_row, key_row, value_row, log_decay, gate, two_levels}));
  EXPECT_THROW(state.step({key_row, key_row, value_row, log_decay, gate, two_levels}), std::invalid_argument);
  EXPECT_EQ(state.tokens_seen(), 2);
}

TEST_P(LogLinearDecode, should_be_rejected_by_the_single_state_e2_decoder_when_given_level_weights) {
  gated_deltanet::GatedDeltaDecodeState e2_state(kBatch, kHeads, kKeyWidth, kValueWidth, GetParam());
  const mx::array key_row = mx::zeros({kBatch, kHeads, kKeyWidth}, mx::float32, GetParam());
  const mx::array gate = mx::full({kBatch, kHeads}, 0.5f, mx::float32, GetParam());
  EXPECT_THROW(e2_state.step({key_row, key_row, mx::ones({kBatch, kHeads, kValueWidth}, mx::float32, GetParam()), gate * -0.1f,
                              gate, mx::ones({kBatch, kHeads, 2}, mx::float32, GetParam())}),
               std::invalid_argument);
  EXPECT_EQ(e2_state.tokens_seen(), 0);
}
