#include "mixbench/log_linear_gated_deltanet/chunkwise_log_linear_gated_delta_rule.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "log_linear_test_sequences.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
namespace log_linear = mixbench::log_linear_gated_deltanet;
using gated_delta_testing::RuleFixture;
using log_linear_testing::LevelWeights;
using log_linear_testing::Oracle;

namespace {

class LogLinearGatedDeltaRule : public support::DeviceTest {};

gated_deltanet::DeltaRuleOutputs run_rule(const RuleFixture& fixture, const LevelWeights& weights, int chunk_size,
                                          const mx::Device& device) {
  return log_linear::chunkwise_log_linear_gated_delta_rule(gated_delta_testing::to_sequence(fixture, device),
                                                           log_linear_testing::to_level_array(weights, fixture, device),
                                                           chunk_size, gated_deltanet::GateValueCheck::Checked, device);
}

std::vector<float> run_outputs(const RuleFixture& fixture, const LevelWeights& weights, int chunk_size,
                               const mx::Device& device) {
  return support::to_host_floats(run_rule(fixture, weights, chunk_size, device).outputs);
}

std::vector<float> e2_outputs(const RuleFixture& fixture, int chunk_size, const mx::Device& device) {
  return support::to_host_floats(gated_deltanet::chunkwise_gated_delta_rule(gated_delta_testing::to_sequence(fixture, device),
                                                                            chunk_size, gated_deltanet::GateValueCheck::Checked,
                                                                            device)
                                     .outputs);
}

std::vector<double> scaled(const std::vector<float>& outputs, double factor) {
  std::vector<double> scaled_outputs;
  for (const float output : outputs) scaled_outputs.push_back(factor * output);
  return scaled_outputs;
}

// The tail from split_position on replaced by other tokens, values 1000 times larger, other lambdas.
void replace_tail(RuleFixture& fixture, LevelWeights& weights, int split_position, unsigned seed) {
  const RuleFixture replacement = gated_delta_testing::make_rule_fixture(1, fixture.head_count, fixture.token_count,
                                                                         fixture.key_width, fixture.value_width, seed);
  const LevelWeights replacement_weights = log_linear_testing::random_level_weights(replacement, weights.level_count, seed + 1);
  const int key_width = fixture.key_width;
  const int value_width = fixture.value_width;
  for (int head_index = 0; head_index < fixture.head_count; ++head_index) {
    for (int token = split_position; token < fixture.token_count; ++token) {
      const std::size_t row = static_cast<std::size_t>(head_index) * fixture.token_count + token;
      for (int component = 0; component < key_width; ++component) {
        fixture.keys[row * key_width + component] = replacement.keys[row * key_width + component];
        fixture.queries[row * key_width + component] = replacement.queries[row * key_width + component];
      }
      for (int component = 0; component < value_width; ++component) {
        fixture.values[row * value_width + component] = 1000.0f * replacement.values[row * value_width + component];
      }
      fixture.log_decays[row] = replacement.log_decays[row];
      fixture.write_strengths[row] = replacement.write_strengths[row];
      for (int level = 0; level < weights.level_count; ++level) {
        weights.values[row * weights.level_count + level] = 50.0f * replacement_weights.values[row * weights.level_count + level];
      }
    }
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LogLinearGatedDeltaRule);

TEST(LogLinearGatedDeltaOracles, should_agree_between_explicit_transition_products_and_the_cascade_recurrence) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 37, 5, 4, 501);
  const LevelWeights weights = log_linear_testing::random_level_weights(fixture, 7, 502);
  const std::vector<double> per_token = log_linear_testing::oracle_outputs(fixture, weights, Oracle::PerToken);
  const std::vector<double> cascade = log_linear_testing::oracle_outputs(fixture, weights, Oracle::Cascade);
  ASSERT_EQ(per_token.size(), cascade.size());
  for (std::size_t entry = 0; entry < per_token.size(); ++entry) EXPECT_NEAR(per_token[entry], cascade[entry], 1e-12);
  // With lambda = 1 both are E2's sequential rule.
  const std::vector<double> ones = log_linear_testing::oracle_outputs(
      fixture, log_linear_testing::constant_level_weights(fixture, 7, 1.0f), Oracle::Cascade);
  const std::vector<double> e2 = gated_delta_testing::oracle_outputs(fixture);
  for (std::size_t entry = 0; entry < e2.size(); ++entry) EXPECT_NEAR(ones[entry], e2[entry], 1e-12);
}

TEST_P(LogLinearGatedDeltaRule, should_match_both_double_oracles_with_random_level_weights) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(2, 2, 37, 8, 6, 511);
  const LevelWeights weights = log_linear_testing::random_level_weights(fixture, 7, 512);
  const std::vector<float> outputs = run_outputs(fixture, weights, 8, GetParam());
  EXPECT_TRUE(support::is_close(outputs, log_linear_testing::oracle_outputs(fixture, weights, Oracle::PerToken), 1e-5, 1e-4));
  EXPECT_TRUE(support::is_close(outputs, log_linear_testing::oracle_outputs(fixture, weights, Oracle::Cascade), 1e-5, 1e-4));
}

TEST_P(LogLinearGatedDeltaRule, should_not_depend_on_the_chunk_size_including_a_ragged_tail) {
  for (const int token_count : {128, 100}) {
    const RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, token_count, 16, 16, 520 + token_count);
    const LevelWeights weights =
        log_linear_testing::random_level_weights(fixture, log_linear::level_count_for_length(token_count), 521);
    const std::vector<float> single_token_chunks = run_outputs(fixture, weights, 1, GetParam());
    EXPECT_TRUE(support::is_close(single_token_chunks, log_linear_testing::oracle_outputs(fixture, weights, Oracle::Cascade),
                                  1e-5, 1e-4))
        << "N=" << token_count;
    for (const int chunk_size : {2, 16, 64, 128}) {
      EXPECT_TRUE(support::is_close(run_outputs(fixture, weights, chunk_size, GetParam()),
                                    support::widen_to_double(single_token_chunks), 1e-5, 1e-5))
          << "N=" << token_count << " chunk " << chunk_size;
    }
  }
}

TEST_P(LogLinearGatedDeltaRule, should_equal_the_e2_rule_at_lambda_one_and_scale_it_at_a_constant_lambda) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(2, 2, 77, 8, 8, 531);
  const int level_count = log_linear::level_count_for_length(77);
  const gated_deltanet::DeltaRuleOutputs at_one =
      run_rule(fixture, log_linear_testing::constant_level_weights(fixture, level_count, 1.0f), 16, GetParam());
  const gated_deltanet::DeltaRuleOutputs e2 = gated_deltanet::chunkwise_gated_delta_rule(
      gated_delta_testing::to_sequence(fixture, GetParam()), 16, gated_deltanet::GateValueCheck::Checked, GetParam());
  const std::vector<float> e2_rule_outputs = support::to_host_floats(e2.outputs);
  EXPECT_TRUE(support::is_close(support::to_host_floats(at_one.outputs), scaled(e2_rule_outputs, 1.0), 1e-6, 1e-5));
  EXPECT_TRUE(support::is_close(support::to_host_floats(at_one.final_state),
                                support::widen_to_double(support::to_host_floats(e2.final_state)), 1e-6, 1e-5));
  const std::vector<float> at_constant =
      run_outputs(fixture, log_linear_testing::constant_level_weights(fixture, level_count, 0.37f), 16, GetParam());
  EXPECT_TRUE(support::is_close(at_constant, scaled(e2_rule_outputs, 0.37), 1e-6, 1e-5));
}

TEST_P(LogLinearGatedDeltaRule, should_read_one_bucket_alone_under_a_one_hot_lambda_and_sum_back_to_e2) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 45, 6, 5, 541);
  const int level_count = log_linear::level_count_for_length(45);
  std::vector<double> bucket_sum(static_cast<std::size_t>(2 * 45 * 5), 0.0);
  for (int level = 0; level < level_count; ++level) {
    const LevelWeights one_hot = log_linear_testing::one_hot_level_weights(fixture, level_count, level);
    const std::vector<float> outputs = run_outputs(fixture, one_hot, 8, GetParam());
    EXPECT_TRUE(support::is_close(outputs, log_linear_testing::oracle_outputs(fixture, one_hot, Oracle::PerToken), 1e-5, 1e-4))
        << "level " << level;
    for (std::size_t entry = 0; entry < outputs.size(); ++entry) bucket_sum[entry] += outputs[entry];
  }
  const std::vector<float> e2 = e2_outputs(fixture, 8, GetParam());
  for (std::size_t entry = 0; entry < e2.size(); ++entry) EXPECT_NEAR(bucket_sum[entry], e2[entry], 1e-5);
}

TEST_P(LogLinearGatedDeltaRule, should_reject_a_chunk_that_is_not_a_power_of_two_and_mismatched_level_weights) {
  const RuleFixture fixture = gated_delta_testing::make_rule_fixture(1, 2, 9, 4, 3, 551);
  const gated_deltanet::DeltaRuleSequence sequence = gated_delta_testing::to_sequence(fixture, GetParam());
  const mx::array good_weights = log_linear_testing::to_level_array(log_linear_testing::random_level_weights(fixture, 5, 552), fixture, GetParam());
  EXPECT_NO_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, good_weights, 4));
  for (const int bad_chunk : {0, -4, 3, 6}) {
    EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, good_weights, bad_chunk), std::invalid_argument)
        << bad_chunk;
  }
  // 9 tokens reach level 4, so 4 levels are one too few; extra levels are allowed and never read.
  EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, mx::ones({1, 2, 9, 4}, mx::float32, GetParam()), 4),
               std::invalid_argument);
  EXPECT_NO_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, mx::ones({1, 2, 9, 9}, mx::float32, GetParam()), 4));
  EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, mx::ones({1, 2, 8, 5}, mx::float32, GetParam()), 4),
               std::invalid_argument);
  EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(sequence, mx::ones({2, 9, 5}, mx::float32, GetParam()), 4),
               std::invalid_argument);
  gated_deltanet::DeltaRuleSequence wrong_keys = sequence;
  wrong_keys.keys = mx::zeros({1, 2, 9, 3}, mx::float32, GetParam());
  EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(wrong_keys, good_weights, 4), std::invalid_argument);
  RuleFixture bad_gate = fixture;
  bad_gate.log_decays[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(log_linear::chunkwise_log_linear_gated_delta_rule(gated_delta_testing::to_sequence(bad_gate, GetParam()),
                                                                 good_weights, 4),
               std::invalid_argument);
}

TEST_P(LogLinearGatedDeltaRule, should_leave_earlier_outputs_bit_identical_when_a_large_future_changes) {
  constexpr int kTokens = 1100;
  const RuleFixture original = gated_delta_testing::make_rule_fixture(1, 2, kTokens, 16, 16, 561);
  const LevelWeights original_weights =
      log_linear_testing::random_level_weights(original, log_linear::level_count_for_length(kTokens), 562);
  const std::vector<float> original_outputs = run_outputs(original, original_weights, 64, GetParam());
  for (const int split_position : {512, 640, 700, 1024}) {  // Fenwick and chunk boundaries, and mid-chunk
    RuleFixture perturbed = original;
    LevelWeights perturbed_weights = original_weights;
    replace_tail(perturbed, perturbed_weights, split_position, 570 + static_cast<unsigned>(split_position));
    const std::vector<float> perturbed_outputs = run_outputs(perturbed, perturbed_weights, 64, GetParam());
    for (int head_index = 0; head_index < 2; ++head_index) {
      const auto head_start = static_cast<long>(head_index) * kTokens * 16;
      EXPECT_EQ(std::vector<float>(original_outputs.begin() + head_start, original_outputs.begin() + head_start + split_position * 16),
                std::vector<float>(perturbed_outputs.begin() + head_start, perturbed_outputs.begin() + head_start + split_position * 16))
          << "split " << split_position << " head " << head_index;
    }
    EXPECT_NE(original_outputs, perturbed_outputs);
  }
}
