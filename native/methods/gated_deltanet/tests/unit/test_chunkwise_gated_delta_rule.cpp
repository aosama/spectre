#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gated_delta_reference.hpp"
#include "gated_delta_test_sequences.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
using gated_delta_testing::RuleFixture;

namespace {

class GatedDeltaRule : public support::DeviceTest {};

std::vector<float> run_outputs(const RuleFixture& fixture, int chunk_size, const mx::Device& device) {
  return support::to_host_floats(
      gated_deltanet::chunkwise_gated_delta_rule(gated_delta_testing::to_sequence(fixture, device), chunk_size,
                                                 gated_deltanet::GateValueCheck::Checked, device)
          .outputs);
}

// key_count orthonormal rows of width key_width (Gram-Schmidt in double on random rows), so the
// state can hold every key without interference.
std::vector<float> orthonormal_keys(int key_count, int key_width, unsigned seed) {
  const std::vector<float> random_rows = support::random_float_values(static_cast<std::size_t>(key_count) * key_width, seed);
  std::vector<double> basis;
  for (int row = 0; row < key_count; ++row) {
    std::vector<double> candidate(random_rows.begin() + row * key_width, random_rows.begin() + (row + 1) * key_width);
    for (int earlier = 0; earlier < row; ++earlier) {
      double overlap = 0.0;
      for (int component = 0; component < key_width; ++component) overlap += candidate[component] * basis[earlier * key_width + component];
      for (int component = 0; component < key_width; ++component) candidate[component] -= overlap * basis[earlier * key_width + component];
    }
    double squared_length = 0.0;
    for (const double component : candidate) squared_length += component * component;
    for (double& component : candidate) basis.push_back(component / std::sqrt(squared_length));
  }
  return std::vector<float>(basis.begin(), basis.end());
}

// One head with orthonormal keys, queries equal to the keys, and alpha = beta = 1: a plain
// associative memory.
RuleFixture associative_memory_fixture(int token_count, int width, unsigned seed) {
  RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 1, token_count, width, width, seed);
  fixture.keys = orthonormal_keys(token_count, width, seed + 10);
  fixture.queries = fixture.keys;
  fixture.log_decays.assign(token_count, 0.0f);
  fixture.write_strengths.assign(token_count, 1.0f);
  return fixture;
}

// S^T k for every row k of keys, from the kernel's (1, 1, d_k, d_v) final state: (rows x d_v).
std::vector<double> recalled_values(const std::vector<float>& kernel_state, const std::vector<float>& keys, int row_count,
                                    int width) {
  std::vector<double> recalled;
  for (int row = 0; row < row_count; ++row) {
    for (int value_column = 0; value_column < width; ++value_column) {
      double read = 0.0;
      for (int key_row = 0; key_row < width; ++key_row) read += keys[row * width + key_row] * kernel_state[key_row * width + value_column];
      recalled.push_back(read);
    }
  }
  return recalled;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaRule);

TEST_P(GatedDeltaRule, should_match_the_sequential_double_oracle_outputs_and_final_state) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(2, 2, 37, 8, 6, 31);
  const gated_deltanet::DeltaRuleOutputs rule = gated_deltanet::chunkwise_gated_delta_rule(
      gated_delta_testing::to_sequence(fixture, GetParam()), 8, gated_deltanet::GateValueCheck::Checked, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(rule.outputs), gated_delta_testing::oracle_outputs(fixture), 1e-5, 1e-4));
  ASSERT_EQ(rule.final_state.shape(), (mx::Shape{2, 2, 8, 6}));
  std::vector<double> expected_states;
  for (int batch_index = 0; batch_index < 2; ++batch_index) {
    for (int head_index = 0; head_index < 2; ++head_index) {
      const std::vector<double> paper_state = gated_delta_oracle::sequential_delta_rule(
          gated_delta_testing::oracle_head(fixture, batch_index, head_index)).final_state;
      const std::vector<double> kernel_state = gated_delta_testing::transposed_state(paper_state, 8, 6);
      expected_states.insert(expected_states.end(), kernel_state.begin(), kernel_state.end());
    }
  }
  EXPECT_TRUE(support::is_close(support::to_host_floats(rule.final_state), expected_states, 1e-5, 1e-4));
}

TEST_P(GatedDeltaRule, should_not_depend_on_the_chunk_size) {
  constexpr int kTokens = 100;
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, kTokens, 16, 16, 41);
  const std::vector<float> single_token_outputs = run_outputs(fixture, 1, GetParam());
  EXPECT_TRUE(support::is_close(single_token_outputs, gated_delta_testing::oracle_outputs(fixture), 1e-5, 1e-4));
  const std::vector<double> single_token_chunks = support::widen_to_double(single_token_outputs);
  for (const int chunk_size : {8, 64, kTokens}) {
    EXPECT_TRUE(support::is_close(run_outputs(fixture, chunk_size, GetParam()), single_token_chunks, 1e-5, 0.0))
        << "chunk " << chunk_size;
  }
}

TEST_P(GatedDeltaRule, should_match_the_oracle_at_one_token_and_around_a_chunk_boundary) {
  constexpr int kChunk = 8;
  for (const int token_count : {1, kChunk - 1, kChunk, kChunk + 1}) {
    const RuleFixture fixture = gated_delta_testing::make_rule_fixture(2, 1, token_count, 4, 5, 50 + token_count);
    EXPECT_TRUE(support::is_close(run_outputs(fixture, kChunk, GetParam()), gated_delta_testing::oracle_outputs(fixture), 1e-5, 1e-4))
        << "N=" << token_count;
  }
}

TEST_P(GatedDeltaRule, should_recall_every_value_from_orthonormal_keys_and_equal_the_plain_sum) {
  constexpr int kWidth = 8;
  const RuleFixture fixture = associative_memory_fixture(kWidth, kWidth, 61);
  const gated_deltanet::DeltaRuleOutputs rule = gated_deltanet::chunkwise_gated_delta_rule(
      gated_delta_testing::to_sequence(fixture, GetParam()), 3, gated_deltanet::GateValueCheck::Checked, GetParam());
  const std::vector<float> kernel_state = support::to_host_floats(rule.final_state);
  const std::vector<double> stored_values = support::widen_to_double(fixture.values);
  EXPECT_TRUE(support::is_close(support::to_host_floats(rule.outputs), stored_values, 1e-5, 1e-5));  // q_t = k_t reads v_t
  const std::vector<double> recalled = recalled_values(kernel_state, fixture.keys, kWidth, kWidth);
  // S k_j = v_j for every stored key: compared against the values themselves, in double.
  for (std::size_t entry = 0; entry < recalled.size(); ++entry) EXPECT_NEAR(recalled[entry], stored_values[entry], 1e-5);
  const std::vector<double> plain_sum =
      gated_delta_oracle::plain_outer_product_sum(gated_delta_testing::oracle_head(fixture, 0, 0));
  EXPECT_TRUE(support::is_close(kernel_state, gated_delta_testing::transposed_state(plain_sum, kWidth, kWidth), 1e-5, 1e-5));
}

TEST_P(GatedDeltaRule, should_replace_the_value_of_a_rewritten_key) {
  constexpr int kWidth = 4;
  RuleFixture fixture = associative_memory_fixture(3, kWidth, 71);
  for (int component = 0; component < kWidth; ++component) fixture.keys[2 * kWidth + component] = fixture.keys[component];
  const gated_deltanet::DeltaRuleOutputs rule = gated_deltanet::chunkwise_gated_delta_rule(
      gated_delta_testing::to_sequence(fixture, GetParam()), 2, gated_deltanet::GateValueCheck::Checked, GetParam());
  const std::vector<double> recalled = recalled_values(support::to_host_floats(rule.final_state), fixture.keys, 2, kWidth);
  for (int component = 0; component < kWidth; ++component) {
    EXPECT_NEAR(recalled[component], fixture.values[2 * kWidth + component], 1e-5) << "key 0 must read the newest value";
    EXPECT_NEAR(recalled[kWidth + component], fixture.values[kWidth + component], 1e-5) << "key 1 is untouched";
  }
}

TEST_P(GatedDeltaRule, should_keep_no_memory_when_the_decay_goes_to_zero) {
  RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 19, 4, 4, 81);
  fixture.log_decays.assign(fixture.log_decays.size(), -1.0e4f);
  const std::vector<float> outputs = run_outputs(fixture, 8, GetParam());
  // Only the current token is left: o_t = beta_t (q_t . k_t) v_t.
  std::vector<double> current_token_only;
  for (std::size_t row = 0; row < fixture.write_strengths.size(); ++row) {
    double query_key = 0.0;
    for (int component = 0; component < 4; ++component) query_key += fixture.queries[row * 4 + component] * fixture.keys[row * 4 + component];
    for (int component = 0; component < 4; ++component) {
      current_token_only.push_back(fixture.write_strengths[row] * query_key * fixture.values[row * 4 + component]);
    }
  }
  EXPECT_TRUE(support::is_close(outputs, current_token_only, 1e-6, 1e-5));
  EXPECT_TRUE(support::is_close(outputs, gated_delta_testing::oracle_outputs(fixture), 1e-6, 1e-5));
}

TEST_P(GatedDeltaRule, should_output_exactly_zero_when_nothing_is_written) {
  RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 21, 4, 4, 91);
  fixture.write_strengths.assign(fixture.write_strengths.size(), 0.0f);
  const gated_deltanet::DeltaRuleOutputs rule = gated_deltanet::chunkwise_gated_delta_rule(
      gated_delta_testing::to_sequence(fixture, GetParam()), 8, gated_deltanet::GateValueCheck::Checked, GetParam());
  for (const float output : support::to_host_floats(rule.outputs)) EXPECT_EQ(output, 0.0f);
  for (const float state_entry : support::to_host_floats(rule.final_state)) EXPECT_EQ(state_entry, 0.0f);
}

TEST_P(GatedDeltaRule, should_match_the_oracle_when_every_key_is_the_same) {
  RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 30, 6, 6, 101);
  for (std::size_t row = 1; row < fixture.keys.size() / 6; ++row) {
    for (int component = 0; component < 6; ++component) fixture.keys[row * 6 + component] = fixture.keys[component];
  }
  for (const int chunk_size : {1, 8, 30}) {
    EXPECT_TRUE(support::is_close(run_outputs(fixture, chunk_size, GetParam()), gated_delta_testing::oracle_outputs(fixture), 1e-5, 1e-4))
        << "chunk " << chunk_size;
  }
}

TEST_P(GatedDeltaRule, should_reject_bad_shapes_and_a_chunk_below_one) {
  const gated_deltanet::DeltaRuleSequence good =
      gated_delta_testing::to_sequence(gated_delta_testing::make_rule_fixture(1, 2, 5, 4, 3, 111), GetParam());
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(good, 0), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(good, -8), std::invalid_argument);
  gated_deltanet::DeltaRuleSequence wrong_keys = good;
  wrong_keys.keys = mx::zeros({1, 2, 5, 3}, mx::float32, GetParam());
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(wrong_keys, 4), std::invalid_argument);
  gated_deltanet::DeltaRuleSequence wrong_values = good;
  wrong_values.values = mx::zeros({1, 2, 6, 3}, mx::float32, GetParam());
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(wrong_values, 4), std::invalid_argument);
  gated_deltanet::DeltaRuleSequence wrong_gates = good;
  wrong_gates.write_strengths = mx::zeros({1, 2, 4}, mx::float32, GetParam());
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(wrong_gates, 4), std::invalid_argument);
  gated_deltanet::DeltaRuleSequence rank_three = good;
  rank_three.queries = mx::zeros({2, 5, 4}, mx::float32, GetParam());
  EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(rank_three, 4), std::invalid_argument);
}

TEST_P(GatedDeltaRule, should_reject_gate_values_outside_their_domain_when_checked) {
  const float not_a_number = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (const float bad_log_decay : {not_a_number, -infinity, 0.5f}) {
    RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 1, 4, 4, 4, 121);
    fixture.log_decays[2] = bad_log_decay;
    EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(gated_delta_testing::to_sequence(fixture, GetParam()), 2),
                 std::invalid_argument)
        << bad_log_decay;
  }
  for (const float bad_write_strength : {not_a_number, infinity, -0.1f, 1.5f}) {
    RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 1, 4, 4, 4, 122);
    fixture.write_strengths[1] = bad_write_strength;
    EXPECT_THROW(gated_deltanet::chunkwise_gated_delta_rule(gated_delta_testing::to_sequence(fixture, GetParam()), 2),
                 std::invalid_argument)
        << bad_write_strength;
  }
}

TEST_P(GatedDeltaRule, should_leave_earlier_outputs_bit_identical_when_a_large_future_changes) {
  constexpr int kTokens = 1100;
  const RuleFixture original = gated_delta_testing::make_rule_fixture(1, 2, kTokens, 16, 16, 131);
  const std::vector<float> original_outputs = run_outputs(original, 64, GetParam());
  for (const int split_position : {640, 700}) {  // a chunk boundary and the middle of a chunk
    RuleFixture perturbed = original;
    const RuleFixture replacement = gated_delta_testing::make_rule_fixture(1, 2, kTokens, 16, 16, 140 + split_position);
    for (int head_index = 0; head_index < 2; ++head_index) {
      for (int token = split_position; token < kTokens; ++token) {
        const std::size_t row = static_cast<std::size_t>(head_index) * kTokens + token;
        for (int component = 0; component < 16; ++component) {
          perturbed.keys[row * 16 + component] = replacement.keys[row * 16 + component];
          perturbed.queries[row * 16 + component] = replacement.queries[row * 16 + component];
          perturbed.values[row * 16 + component] = 1000.0f * replacement.values[row * 16 + component];
        }
        perturbed.log_decays[row] = replacement.log_decays[row];
        perturbed.write_strengths[row] = replacement.write_strengths[row];
      }
    }
    const std::vector<float> perturbed_outputs = run_outputs(perturbed, 64, GetParam());
    for (int head_index = 0; head_index < 2; ++head_index) {
      const auto head_start = static_cast<long>(head_index) * kTokens * 16;
      EXPECT_EQ(std::vector<float>(original_outputs.begin() + head_start, original_outputs.begin() + head_start + split_position * 16),
                std::vector<float>(perturbed_outputs.begin() + head_start, perturbed_outputs.begin() + head_start + split_position * 16))
          << "split " << split_position << " head " << head_index;
    }
    EXPECT_NE(original_outputs, perturbed_outputs);
  }
}
