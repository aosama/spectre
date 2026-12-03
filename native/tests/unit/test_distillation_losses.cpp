#include <gtest/gtest.h>

#include <functional>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/distillation_losses.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class DistillationLossTest : public support::DeviceTest {};

constexpr int kBatch = 2;
constexpr int kSequence = 4;
constexpr int kWidth = 3;

mx::array sample_output(unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(kBatch * kSequence * kWidth, seed),
                                  {kBatch, kSequence, kWidth}, device);
}

float relative_mse(const mx::array& student_output, const mx::array& teacher_output) {
  return support::to_host_floats(mixbench::relative_mse_after_first_position(student_output, teacher_output))[0];
}

// Double oracle over positions 1.. of row-major (batch, sequence, width) values.
double relative_mse_oracle(const std::vector<float>& student_values, const std::vector<float>& teacher_values) {
  double squared_error = 0.0;
  double teacher_energy = 0.0;
  for (int batch_index = 0; batch_index < kBatch; ++batch_index) {
    for (int position = 1; position < kSequence; ++position) {
      for (int width_index = 0; width_index < kWidth; ++width_index) {
        const std::size_t flat_index =
            static_cast<std::size_t>((batch_index * kSequence + position) * kWidth + width_index);
        const double difference = static_cast<double>(student_values[flat_index]) - teacher_values[flat_index];
        squared_error += difference * difference;
        teacher_energy += static_cast<double>(teacher_values[flat_index]) * teacher_values[flat_index];
      }
    }
  }
  return squared_error / teacher_energy;
}

mx::array relative_mse_of_arguments(const std::vector<mx::array>& arguments) {
  return mixbench::relative_mse_after_first_position(arguments[0], arguments[1]);
}

}  // namespace

TEST_P(DistillationLossTest, should_be_zero_for_equal_outputs_and_match_the_oracle_otherwise) {
  const mx::array teacher_output = sample_output(1, GetParam());
  const mx::array student_output = sample_output(2, GetParam());
  EXPECT_EQ(relative_mse(teacher_output, teacher_output), 0.0f);
  const double expected = relative_mse_oracle(support::to_host_floats(student_output),
                                              support::to_host_floats(teacher_output));
  EXPECT_GT(expected, 0.0);
  EXPECT_NEAR(relative_mse(student_output, teacher_output), expected, 1e-5 * expected);
}

TEST_P(DistillationLossTest, should_ignore_position_zero) {
  const mx::array teacher_output = sample_output(3, GetParam());
  const mx::array first_position_only = mx::concatenate(
      {mx::full({kBatch, 1, kWidth}, 1000.0f), mx::zeros({kBatch, kSequence - 1, kWidth}, mx::float32)}, 1);
  const mx::array student_off_at_zero = mx::add(teacher_output, first_position_only);
  EXPECT_EQ(relative_mse(student_off_at_zero, teacher_output), 0.0f);
}

TEST_P(DistillationLossTest, should_be_unchanged_when_both_outputs_are_scaled_together) {
  const mx::array teacher_output = sample_output(4, GetParam());
  const mx::array student_output = sample_output(5, GetParam());
  const float unscaled = relative_mse(student_output, teacher_output);
  const float scaled = relative_mse(mx::multiply(student_output, mx::array(64.0f)),
                                    mx::multiply(teacher_output, mx::array(64.0f)));
  EXPECT_NEAR(scaled, unscaled, 1e-5f * unscaled);
}

TEST_P(DistillationLossTest, should_send_no_gradient_to_the_teacher) {
  const std::vector<mx::array> arguments = {sample_output(6, GetParam()), sample_output(7, GetParam())};
  const std::function<mx::array(const std::vector<mx::array>&)> loss_function(relative_mse_of_arguments);
  const auto value_and_gradients = mx::value_and_grad(loss_function, std::vector<int>{0, 1})(arguments);
  const std::vector<float> teacher_gradient = support::to_host_floats(value_and_gradients.second[1]);
  EXPECT_EQ(teacher_gradient, std::vector<float>(teacher_gradient.size(), 0.0f));
  const std::vector<float> student_gradient = support::to_host_floats(value_and_gradients.second[0]);
  EXPECT_EQ(std::vector<float>(student_gradient.begin(), student_gradient.begin() + kWidth),
            std::vector<float>(kWidth, 0.0f))
      << "position 0 of the first sequence gets no gradient";
}

TEST_P(DistillationLossTest, should_reject_mismatched_shapes_a_single_position_and_a_wrong_rank) {
  const mx::array teacher_output = sample_output(8, GetParam());
  EXPECT_THROW(mixbench::relative_mse_after_first_position(mx::zeros({kBatch, kSequence, kWidth + 1}), teacher_output),
               std::invalid_argument);
  EXPECT_THROW(mixbench::relative_mse_after_first_position(mx::ones({1, 1, kWidth}), mx::ones({1, 1, kWidth})),
               std::invalid_argument);
  EXPECT_THROW(mixbench::relative_mse_after_first_position(mx::ones({kSequence, kWidth}), mx::ones({kSequence, kWidth})),
               std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DistillationLossTest);
