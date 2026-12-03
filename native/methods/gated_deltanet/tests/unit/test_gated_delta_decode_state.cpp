#include "mixbench/gated_deltanet/gated_delta_decode_state.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "gated_delta_test_sequences.hpp"
#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
using gated_delta_testing::RuleFixture;

namespace {

constexpr int kBatch = 2;
constexpr int kHeads = 2;
constexpr int kKeyWidth = 5;
constexpr int kValueWidth = 3;

class GatedDeltaDecode : public support::DeviceTest {};

// (B, H, N, ...) -> the token at position, (B, H, ...).
mx::array token_at(const mx::array& sequence_tensor, int position, const mx::Device& device) {
  mx::Shape starts(sequence_tensor.ndim(), 0);
  mx::Shape stops = sequence_tensor.shape();
  starts[2] = position;
  stops[2] = position + 1;
  return mx::squeeze(mx::slice(sequence_tensor, starts, stops, device), 2, device);
}

gated_deltanet::DecodeTokenInputs token_inputs(const gated_deltanet::DeltaRuleSequence& sequence, int position,
                                               const mx::Device& device) {
  // The gates are (B, H, N): add a trailing axis so token_at's axis 2 is the token axis, then drop it.
  return {token_at(sequence.queries, position, device), token_at(sequence.keys, position, device),
          token_at(sequence.values, position, device),
          mx::squeeze(token_at(mx::expand_dims(sequence.log_decays, -1, device), position, device), -1, device),
          mx::squeeze(token_at(mx::expand_dims(sequence.write_strengths, -1, device), position, device), -1, device)};
}

struct DecodedSequence {
  mx::array outputs;  // (B, H, N, d_v)
  mx::array final_state;
};

DecodedSequence decode_sequence(const RuleFixture& fixture, const mx::Device& device) {
  gated_deltanet::GatedDeltaDecodeState state(kBatch, kHeads, kKeyWidth, kValueWidth, device);
  const gated_deltanet::DeltaRuleSequence sequence = gated_delta_testing::to_sequence(fixture, device);
  std::vector<mx::array> output_rows;
  for (int position = 0; position < fixture.token_count; ++position) {
    output_rows.push_back(mx::expand_dims(state.step(token_inputs(sequence, position, device)), 2, device));
  }
  EXPECT_EQ(state.tokens_seen(), fixture.token_count);
  return {mx::concatenate(output_rows, 2, device), state.state()};
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaDecode);

TEST_P(GatedDeltaDecode, should_equal_the_chunkwise_forward_at_every_position_across_chunk_boundaries) {
  constexpr int kChunk = 4;
  for (const int token_count : {1, kChunk - 1, kChunk, kChunk + 1, 2 * kChunk, 2 * kChunk + 1, 13}) {
    const RuleFixture fixture =
        gated_delta_testing::make_rule_fixture(kBatch, kHeads, token_count, kKeyWidth, kValueWidth, 200 + token_count);
    const DecodedSequence decoded = decode_sequence(fixture, GetParam());
    const gated_deltanet::DeltaRuleOutputs forward = gated_deltanet::chunkwise_gated_delta_rule(
        gated_delta_testing::to_sequence(fixture, GetParam()), kChunk, gated_deltanet::GateValueCheck::Checked, GetParam());
    ASSERT_EQ(decoded.outputs.shape(), forward.outputs.shape());
    EXPECT_TRUE(support::is_close(support::to_host_floats(decoded.outputs),
                                  support::widen_to_double(support::to_host_floats(forward.outputs)), 1e-5, 1e-4))
        << "N=" << token_count;
    EXPECT_TRUE(support::is_close(support::to_host_floats(decoded.final_state),
                                  support::widen_to_double(support::to_host_floats(forward.final_state)), 1e-5, 1e-4))
        << "N=" << token_count;
  }
}

TEST_P(GatedDeltaDecode, should_match_the_sequential_double_oracle) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(kBatch, kHeads, 17, kKeyWidth, kValueWidth, 230);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decode_sequence(fixture, GetParam()).outputs),
                                gated_delta_testing::oracle_outputs(fixture), 1e-5, 1e-4));
}

TEST_P(GatedDeltaDecode, should_reject_bad_construction_arguments_shapes_and_gates_without_advancing) {
  EXPECT_THROW(gated_deltanet::GatedDeltaDecodeState(0, kHeads, kKeyWidth, kValueWidth, GetParam()), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::GatedDeltaDecodeState(kBatch, kHeads, 0, kValueWidth, GetParam()), std::invalid_argument);
  gated_deltanet::GatedDeltaDecodeState state(kBatch, kHeads, kKeyWidth, kValueWidth, GetParam());
  const mx::array key_row = mx::zeros({kBatch, kHeads, kKeyWidth}, mx::float32, GetParam());
  const mx::array value_row = mx::ones({kBatch, kHeads, kValueWidth}, mx::float32, GetParam());
  const mx::array gate = mx::full({kBatch, kHeads}, 0.5f, mx::float32, GetParam());
  const mx::array log_decay = mx::full({kBatch, kHeads}, -0.1f, mx::float32, GetParam());
  EXPECT_THROW(state.step({key_row, key_row, key_row, log_decay, gate}), std::invalid_argument);
  EXPECT_THROW(state.step({key_row, key_row, value_row, mx::zeros({kBatch}, mx::float32, GetParam()), gate}),
               std::invalid_argument);
  const mx::array not_a_number = mx::full({kBatch, kHeads}, std::numeric_limits<float>::quiet_NaN(), mx::float32, GetParam());
  EXPECT_THROW(state.step({key_row, key_row, value_row, not_a_number, gate}), std::invalid_argument);
  EXPECT_THROW(state.step({key_row, key_row, value_row, log_decay, not_a_number}), std::invalid_argument);
  EXPECT_EQ(state.tokens_seen(), 0);  // a rejected step must not advance the state
  EXPECT_NO_THROW(state.step({key_row, key_row, value_row, log_decay, gate}));
  EXPECT_EQ(state.tokens_seen(), 1);
}
