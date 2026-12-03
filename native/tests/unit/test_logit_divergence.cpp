#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/logit_divergence.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class LogitDivergenceTest : public support::DeviceTest {};

// Double-precision oracle for one row: sum_v p_t (log p_t - log p_s).
double row_kl_oracle(const std::vector<float>& teacher_row, const std::vector<float>& student_row) {
  double teacher_max = teacher_row[0];
  double student_max = student_row[0];
  for (std::size_t token_index = 0; token_index < teacher_row.size(); ++token_index) {
    teacher_max = std::max(teacher_max, static_cast<double>(teacher_row[token_index]));
    student_max = std::max(student_max, static_cast<double>(student_row[token_index]));
  }
  double teacher_normalizer = 0.0;
  double student_normalizer = 0.0;
  for (std::size_t token_index = 0; token_index < teacher_row.size(); ++token_index) {
    teacher_normalizer += std::exp(teacher_row[token_index] - teacher_max);
    student_normalizer += std::exp(student_row[token_index] - student_max);
  }
  double divergence = 0.0;
  for (std::size_t token_index = 0; token_index < teacher_row.size(); ++token_index) {
    const double teacher_log_probability = teacher_row[token_index] - teacher_max - std::log(teacher_normalizer);
    const double student_log_probability = student_row[token_index] - student_max - std::log(student_normalizer);
    divergence += std::exp(teacher_log_probability) * (teacher_log_probability - student_log_probability);
  }
  return divergence;
}

std::vector<float> row_of(const std::vector<float>& logits, int row_index, int vocabulary_size) {
  const auto row_start = logits.begin() + static_cast<std::ptrdiff_t>(row_index) * vocabulary_size;
  return std::vector<float>(row_start, row_start + vocabulary_size);
}

mx::array mean_kl_of_student(const std::vector<mx::array>& arguments) {
  return mixbench::mean_teacher_student_kl(arguments[0], arguments[1]);
}

// The plain float32 formula the position-loss probe computed before it moved
// onto this module (#25's private helper, removed in the #26 review).
mx::array plain_log_softmax_kl(const mx::array& teacher_logits, const mx::array& student_logits,
                               mx::StreamOrDevice stream) {
  const mx::array teacher_log_probabilities =
      mx::subtract(teacher_logits, mx::logsumexp(teacher_logits, -1, true, stream), stream);
  const mx::array student_log_probabilities =
      mx::subtract(student_logits, mx::logsumexp(student_logits, -1, true, stream), stream);
  const mx::array log_ratio = mx::subtract(teacher_log_probabilities, student_log_probabilities, stream);
  return mx::sum(mx::multiply(mx::exp(teacher_log_probabilities, stream), log_ratio, stream), -1, false, stream);
}

mx::array scaled_random_logits(const mx::Shape& logit_shape, std::size_t logit_count, unsigned seed,
                               const mx::Device& device) {
  return mx::multiply(support::to_device_array(support::random_float_values(logit_count, seed), logit_shape, device),
                      mx::array(4.0f));
}

}  // namespace

// Bit-for-bit, not within a tolerance: on float32 logits the shared function
// runs the same MLX ops in the same order as the plain formula (logits -
// logsumexp, subtract, exp, multiply, sum) and adds its gradient carrier as
// c - stop_gradient(c), which is exactly 0 for every finite c. So probe numbers
// recorded with the old private helper stay comparable to the ones after it.
TEST_P(LogitDivergenceTest, should_equal_the_plain_log_softmax_formula_bit_for_bit_on_random_vocabulary_logits) {
  const mx::Shape logit_shape{2, 7, 50257};
  const std::size_t logit_count = 2 * 7 * 50257;
  for (const unsigned seed : {11u, 12u, 13u}) {
    const mx::array teacher = scaled_random_logits(logit_shape, logit_count, seed, GetParam());
    const mx::array student = scaled_random_logits(logit_shape, logit_count, seed + 100, GetParam());
    EXPECT_EQ(support::to_host_floats(plain_log_softmax_kl(teacher, student, GetParam())),
              support::to_host_floats(mixbench::teacher_student_kl_per_position(teacher, student, GetParam())))
        << "seed " << seed;
  }
}

TEST_P(LogitDivergenceTest, should_be_asymmetric_in_teacher_and_student) {
  const mx::array first = support::to_device_array(support::random_float_values(5, 1), {1, 1, 5}, GetParam());
  const mx::array second = support::to_device_array(support::random_float_values(5, 2), {1, 1, 5}, GetParam());
  const float forward = support::to_host_floats(mixbench::teacher_student_kl_per_position(first, second, GetParam()))[0];
  const float backward = support::to_host_floats(mixbench::teacher_student_kl_per_position(second, first, GetParam()))[0];
  EXPECT_GT(forward, 0.0f);
  EXPECT_GT(backward, 0.0f);
  EXPECT_NE(forward, backward);
}

TEST_P(LogitDivergenceTest, should_be_exactly_zero_for_identical_logits) {
  const mx::array logits = support::to_device_array(support::random_float_values(2 * 3 * 7, 5), {2, 3, 7}, GetParam());
  EXPECT_EQ(support::to_host_floats(mixbench::mean_teacher_student_kl(logits, logits, GetParam()))[0], 0.0f);
}

TEST_P(LogitDivergenceTest, should_be_positive_and_match_the_double_oracle_for_different_logits) {
  constexpr int kRowCount = 6;
  constexpr int kVocabularySize = 11;
  const std::vector<float> teacher_values = support::random_float_values(kRowCount * kVocabularySize, 7);
  const std::vector<float> student_values = support::random_float_values(kRowCount * kVocabularySize, 8);
  const mx::array per_position = mixbench::teacher_student_kl_per_position(
      support::to_device_array(teacher_values, {2, 3, kVocabularySize}, GetParam()),
      support::to_device_array(student_values, {2, 3, kVocabularySize}, GetParam()), GetParam());
  ASSERT_EQ(per_position.shape(), (mx::Shape{2, 3}));
  std::vector<double> expected_divergences;
  for (int row_index = 0; row_index < kRowCount; ++row_index) {
    expected_divergences.push_back(row_kl_oracle(row_of(teacher_values, row_index, kVocabularySize),
                                                 row_of(student_values, row_index, kVocabularySize)));
    EXPECT_GT(expected_divergences.back(), 0.0);
  }
  EXPECT_TRUE(support::is_close(support::to_host_floats(per_position), expected_divergences, 1e-6, 1e-5));
}

TEST_P(LogitDivergenceTest, should_not_change_when_a_constant_is_added_to_a_row) {
  const mx::array teacher_logits = support::to_device_array(support::random_float_values(9, 1), {1, 9}, GetParam());
  const mx::array student_logits = support::to_device_array(support::random_float_values(9, 2), {1, 9}, GetParam());
  const float divergence = support::to_host_floats(mixbench::mean_teacher_student_kl(teacher_logits, student_logits))[0];
  const float shifted_divergence = support::to_host_floats(mixbench::mean_teacher_student_kl(
      mx::add(teacher_logits, mx::array(40.0f)), mx::subtract(student_logits, mx::array(25.0f))))[0];
  EXPECT_NEAR(shifted_divergence, divergence, 1e-5);
}

TEST_P(LogitDivergenceTest, should_stay_finite_for_logits_of_plus_or_minus_eighty) {
  const mx::array teacher_logits = support::to_device_array({80.0f, -80.0f, 0.0f, 80.0f}, {1, 4}, GetParam());
  const mx::array student_logits = support::to_device_array({-80.0f, 80.0f, 80.0f, 0.0f}, {1, 4}, GetParam());
  const float divergence = support::to_host_floats(mixbench::mean_teacher_student_kl(teacher_logits, student_logits))[0];
  EXPECT_TRUE(std::isfinite(divergence));
  EXPECT_GT(divergence, 100.0f);
}

TEST_P(LogitDivergenceTest, should_be_zero_for_a_one_token_vocabulary) {
  const mx::array teacher_logits = support::to_device_array({3.0f, -1.0f}, {2, 1}, GetParam());
  const mx::array student_logits = support::to_device_array({-7.0f, 4.0f}, {2, 1}, GetParam());
  EXPECT_EQ(support::to_host_floats(mixbench::mean_teacher_student_kl(teacher_logits, student_logits))[0], 0.0f);
}

TEST_P(LogitDivergenceTest, should_give_the_student_gradient_softmax_minus_teacher_softmax_and_none_to_the_teacher) {
  const std::vector<float> teacher_values = {0.5f, -1.0f, 2.0f};
  const std::vector<float> student_values = {1.5f, 0.0f, -0.5f};
  const std::vector<mx::array> arguments = {support::to_device_array(teacher_values, {1, 3}, GetParam()),
                                            support::to_device_array(student_values, {1, 3}, GetParam())};
  const std::function<mx::array(const std::vector<mx::array>&)> divergence_function(mean_kl_of_student);
  const auto value_and_gradients = mx::value_and_grad(divergence_function, std::vector<int>{0, 1})(arguments);
  std::vector<double> expected_student_gradient;
  double teacher_normalizer = 0.0;
  double student_normalizer = 0.0;
  for (std::size_t token_index = 0; token_index < 3; ++token_index) {
    teacher_normalizer += std::exp(teacher_values[token_index]);
    student_normalizer += std::exp(student_values[token_index]);
  }
  for (std::size_t token_index = 0; token_index < 3; ++token_index) {
    expected_student_gradient.push_back(std::exp(student_values[token_index]) / student_normalizer -
                                        std::exp(teacher_values[token_index]) / teacher_normalizer);
  }
  EXPECT_TRUE(support::is_close(support::to_host_floats(value_and_gradients.second[1]), expected_student_gradient,
                                1e-6, 1e-5));
  EXPECT_EQ(support::to_host_floats(value_and_gradients.second[0]), (std::vector<float>{0.0f, 0.0f, 0.0f}));
}

// AdamW normalizes the gradient, so a rounding-level gradient at identical
// logits would move an exact student off its teacher (the #26 wiring check).
TEST_P(LogitDivergenceTest, should_give_an_exactly_zero_gradient_for_identical_logits) {
  const mx::array logits =
      support::to_device_array(support::random_float_values(3 * 257, 9), {3, 257}, GetParam());
  const std::function<mx::array(const std::vector<mx::array>&)> divergence_function(mean_kl_of_student);
  const auto value_and_gradients = mx::value_and_grad(divergence_function, std::vector<int>{1})({logits, logits});
  EXPECT_EQ(support::to_host_floats(value_and_gradients.first)[0], 0.0f);
  const std::vector<float> student_gradient = support::to_host_floats(value_and_gradients.second[0]);
  EXPECT_EQ(student_gradient, std::vector<float>(student_gradient.size(), 0.0f));
}

TEST_P(LogitDivergenceTest, should_reject_mismatched_shapes_and_scalars) {
  const mx::array three_tokens = support::to_device_array({1.0f, 2.0f, 3.0f}, {1, 3}, GetParam());
  const mx::array four_tokens = support::to_device_array({1.0f, 2.0f, 3.0f, 4.0f}, {1, 4}, GetParam());
  EXPECT_THROW(mixbench::mean_teacher_student_kl(three_tokens, four_tokens), std::invalid_argument);
  EXPECT_THROW(mixbench::mean_teacher_student_kl(mx::array(1.0f), mx::array(1.0f)), std::invalid_argument);
  EXPECT_THROW(mixbench::mean_teacher_student_kl(mx::zeros({2, 0}), mx::zeros({2, 0})), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LogitDivergenceTest);
