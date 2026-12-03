#include "mixbench/induction_probe.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "tiny_probe_model.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kVocabularySize = 6;
constexpr int kRepeatLength = 3;
constexpr int kSequenceLength = 2 * kRepeatLength + 1;
// <|endoftext|> R R with R = 1 2 3: the second copy's first token (1) sits at index 4.
const std::vector<int> kTokens = {5, 1, 2, 3, 1, 2, 3};
constexpr float kConfidentLogit = 10.0f;

class InductionProbeTest : public support::DeviceTest {};

// Logits that put kConfidentLogit on predicted_token_by_position[p] at every position p.
mx::array confident_logits(const std::vector<int>& predicted_token_by_position, const mx::Device& device) {
  std::vector<float> host_logits(predicted_token_by_position.size() * kVocabularySize, 0.0f);
  for (std::size_t position = 0; position < predicted_token_by_position.size(); ++position) {
    host_logits[position * kVocabularySize + static_cast<std::size_t>(predicted_token_by_position[position])] =
        kConfidentLogit;
  }
  return support::to_device_array(host_logits, {1, kSequenceLength, kVocabularySize}, device);
}

mx::array token_ids_row(const mx::Device& device) {
  return mx::copy(mx::array(kTokens.begin(), {1, kSequenceLength}, mx::int32), device);
}

// Position p predicts kTokens[p + 1]; the last position has no target and predicts anything.
std::vector<int> perfect_predictions() { return {1, 2, 3, 1, 2, 3, 0}; }

mixbench::InductionTotals score(const std::vector<int>& predictions, const mx::Device& device) {
  mixbench::InductionTotals totals;
  mixbench::accumulate_induction_batch(totals, confident_logits(predictions, device), token_ids_row(device),
                                       kRepeatLength, device);
  return totals;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(InductionProbeTest);

TEST(InductionSequences, should_lay_out_start_token_then_the_string_twice) {
  const mixbench::TokenSequences sequences = mixbench::make_induction_sequences(4, 5, 50256, 99);
  ASSERT_EQ(sequences.sequence_length, 11);
  ASSERT_EQ(sequences.token_ids.size(), 44U);
  for (int sequence_index = 0; sequence_index < 4; ++sequence_index) {
    const auto row = sequences.token_ids.begin() + sequence_index * 11;
    EXPECT_EQ(*row, 50256);
    for (int token_index = 0; token_index < 5; ++token_index) {
      EXPECT_EQ(*(row + 1 + token_index), *(row + 6 + token_index)) << "second copy differs from the first";
      EXPECT_GE(*(row + 1 + token_index), 0);
      EXPECT_LT(*(row + 1 + token_index), 50256) << "the string must not contain the start token";
    }
  }
}

TEST(InductionSequences, should_be_deterministic_for_a_seed_and_differ_for_another) {
  EXPECT_EQ(mixbench::make_induction_sequences(8, 16, 50256, 7).token_ids,
            mixbench::make_induction_sequences(8, 16, 50256, 7).token_ids);
  EXPECT_NE(mixbench::make_induction_sequences(8, 16, 50256, 7).token_ids,
            mixbench::make_induction_sequences(8, 16, 50256, 8).token_ids);
}

TEST(InductionSequences, should_give_the_longest_configured_sequence_the_full_context) {
  EXPECT_EQ(mixbench::make_induction_sequences(1, 511, 50256, 1).sequence_length, 1023);
  EXPECT_EQ(mixbench::make_induction_sequences(1, 2, 50256, 1).sequence_length, 5);
}

TEST(InductionSequences, should_reject_degenerate_arguments) {
  EXPECT_THROW(mixbench::make_induction_sequences(0, 16, 50256, 1), std::invalid_argument);
  EXPECT_THROW(mixbench::make_induction_sequences(4, 1, 50256, 1), std::invalid_argument);
  EXPECT_THROW(mixbench::make_induction_sequences(4, 16, 1, 1), std::invalid_argument);
}

TEST_P(InductionProbeTest, should_score_a_perfect_induction_model_as_fully_correct) {
  const mixbench::InductionTotals totals = score(perfect_predictions(), GetParam());
  EXPECT_EQ(totals.second_copy_correct_count, 2);
  EXPECT_EQ(totals.second_copy_token_count, 2);
  EXPECT_EQ(totals.first_copy_token_count, 3);
  const mixbench::InductionResult result = mixbench::summarize_induction(totals, kRepeatLength, 1);
  EXPECT_DOUBLE_EQ(result.second_copy_top1_accuracy, 1.0);
  EXPECT_LT(result.second_copy_nll, 1e-3);
  EXPECT_LT(result.first_copy_nll, 1e-3);
}

TEST_P(InductionProbeTest, should_ignore_the_first_token_of_the_second_copy) {
  std::vector<int> wrong_at_the_repeat_start = perfect_predictions();
  wrong_at_the_repeat_start[kRepeatLength] = 0;  // position L predicts token L + 1 = the second copy's first token
  const mixbench::InductionTotals totals = score(wrong_at_the_repeat_start, GetParam());
  EXPECT_EQ(totals.second_copy_correct_count, 2) << "a miss on the excluded token must not count";
  EXPECT_EQ(totals.second_copy_token_count, 2);
  EXPECT_NEAR(totals.second_copy_nll_sum, score(perfect_predictions(), GetParam()).second_copy_nll_sum, 1e-6);
}

TEST_P(InductionProbeTest, should_count_a_miss_on_a_later_second_copy_token) {
  std::vector<int> wrong_later = perfect_predictions();
  wrong_later[kRepeatLength + 1] = 0;  // predicts the second copy's second token
  const mixbench::InductionTotals totals = score(wrong_later, GetParam());
  EXPECT_EQ(totals.second_copy_correct_count, 1);
  const mixbench::InductionResult result = mixbench::summarize_induction(totals, kRepeatLength, 1);
  EXPECT_DOUBLE_EQ(result.second_copy_top1_accuracy, 0.5);
  EXPECT_GT(result.second_copy_nll, 4.0) << "a confident miss costs about the logit gap";
}

TEST_P(InductionProbeTest, should_score_uniform_logits_at_the_log_of_the_vocabulary) {
  mixbench::InductionTotals totals;
  const mx::array uniform_logits = mx::zeros({1, kSequenceLength, kVocabularySize}, mx::float32, GetParam());
  mixbench::accumulate_induction_batch(totals, uniform_logits, token_ids_row(GetParam()), kRepeatLength, GetParam());
  const mixbench::InductionResult result = mixbench::summarize_induction(totals, kRepeatLength, 1);
  EXPECT_NEAR(result.first_copy_nll, std::log(static_cast<double>(kVocabularySize)), 1e-5);
  EXPECT_NEAR(result.second_copy_nll, std::log(static_cast<double>(kVocabularySize)), 1e-5);
  EXPECT_DOUBLE_EQ(result.second_copy_top1_accuracy, 0.0);  // ties go to token 0, which is never a target here
}

TEST_P(InductionProbeTest, should_add_batches_into_running_totals) {
  mixbench::InductionTotals totals = score(perfect_predictions(), GetParam());
  mixbench::accumulate_induction_batch(totals, confident_logits(perfect_predictions(), GetParam()),
                                       token_ids_row(GetParam()), kRepeatLength, GetParam());
  EXPECT_EQ(totals.first_copy_token_count, 6);
  EXPECT_EQ(totals.second_copy_token_count, 4);
}

TEST_P(InductionProbeTest, should_reject_batches_whose_shape_does_not_match_the_repeat_length) {
  mixbench::InductionTotals totals;
  EXPECT_THROW(mixbench::accumulate_induction_batch(totals, confident_logits(perfect_predictions(), GetParam()),
                                                    token_ids_row(GetParam()), 2, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(mixbench::accumulate_induction_batch(totals, confident_logits(perfect_predictions(), GetParam()),
                                                    token_ids_row(GetParam()), 1, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(mixbench::summarize_induction(mixbench::InductionTotals{}, kRepeatLength, 1), std::invalid_argument);
}

TEST_P(InductionProbeTest, should_run_every_configured_length_through_a_model_including_a_partial_batch) {
  const support::TinyProbeModel model = support::make_tiny_probe_model(3, GetParam());
  mixbench::InductionProbeConfig config;
  config.sequence_count = 3;
  config.repeat_lengths = {2, 3};
  config.micro_batch = 2;  // 3 sequences: one full batch and one of a single row
  config.bos_token_id = support::kTinyBosTokenId;
  std::ostringstream progress;
  const std::vector<mixbench::InductionResult> results =
      mixbench::run_induction_probe(model.spec, model.parameters, config, 11, progress, GetParam());
  ASSERT_EQ(results.size(), 2U);
  EXPECT_EQ(results[0].repeat_length, 2);
  EXPECT_EQ(results[1].repeat_length, 3);
  for (const mixbench::InductionResult& result : results) {
    EXPECT_TRUE(std::isfinite(result.first_copy_nll));
    EXPECT_TRUE(std::isfinite(result.second_copy_nll));
    EXPECT_GE(result.second_copy_top1_accuracy, 0.0);
    EXPECT_LE(result.second_copy_top1_accuracy, 1.0);
  }
}

namespace {

mixbench::InductionResult result_with_accuracy(int repeat_length, double accuracy) {
  mixbench::InductionResult result;
  result.repeat_length = repeat_length;
  result.second_copy_top1_accuracy = accuracy;
  return result;
}

}  // namespace

TEST(InductionControl, should_hold_when_the_short_length_passes_and_the_long_one_fails) {
  const mixbench::InductionControlConfig control{16, 256, 0.5};
  const auto verdict = mixbench::check_induction_control(
      {result_with_accuracy(16, 0.9), result_with_accuracy(256, 0.01)}, control);
  EXPECT_TRUE(verdict.control_held);
  EXPECT_FALSE(verdict.explanation.empty());
}

TEST(InductionControl, should_break_when_the_failing_length_still_passes_or_the_passing_one_fails) {
  const mixbench::InductionControlConfig control{16, 256, 0.5};
  EXPECT_FALSE(mixbench::check_induction_control({result_with_accuracy(16, 0.9), result_with_accuracy(256, 0.8)}, control)
                   .control_held);
  EXPECT_FALSE(mixbench::check_induction_control({result_with_accuracy(16, 0.1), result_with_accuracy(256, 0.0)}, control)
                   .control_held);
}

TEST(InductionControl, should_treat_the_threshold_as_pass_at_or_above_and_fail_below) {
  const mixbench::InductionControlConfig control{16, 256, 0.5};
  EXPECT_TRUE(mixbench::check_induction_control({result_with_accuracy(16, 0.5), result_with_accuracy(256, 0.4999)}, control)
                  .control_held);
  EXPECT_FALSE(mixbench::check_induction_control({result_with_accuracy(16, 0.9), result_with_accuracy(256, 0.5)}, control)
                   .control_held);
}

TEST(InductionControl, should_reject_a_control_length_that_was_not_measured) {
  const mixbench::InductionControlConfig control{16, 256, 0.5};
  EXPECT_THROW(mixbench::check_induction_control({result_with_accuracy(16, 0.9)}, control), std::invalid_argument);
}
