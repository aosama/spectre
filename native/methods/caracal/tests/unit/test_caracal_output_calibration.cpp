#include "mixbench/caracal/caracal_output_calibration.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mixbench/caracal/caracal_layer.hpp"
#include "mixbench/distillation_losses.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class CaracalOutputCalibration : public support::DeviceTest {};

constexpr int kBatchSize = 2;
constexpr int kSequenceLength = 6;
constexpr int kWidth = 8;

mx::array random_outputs(unsigned seed, float spread, const mx::Device& device) {
  const std::vector<float> standard_normal = support::random_float_values(kBatchSize * kSequenceLength * kWidth, seed);
  return mx::multiply(support::to_device_array(standard_normal, {kBatchSize, kSequenceLength, kWidth}, device),
                      mx::array(spread));
}

mx::array per_channel_offsets(const mx::Device& device) {
  std::vector<float> offsets(kWidth);
  for (int channel = 0; channel < kWidth; ++channel) {
    offsets[channel] = 0.5f * static_cast<float>(channel) - 1.0f;
  }
  return support::to_device_array(offsets, {kWidth}, device);
}

::testing::AssertionResult arrays_close(const mx::array& actual, const mx::array& expected, double tolerance) {
  return support::is_close(support::to_host_floats(actual), support::widen_to_double(support::to_host_floats(expected)),
                           tolerance, tolerance);
}

float relative_error(const mx::array& student_output, const mx::array& teacher_output) {
  mx::array relative_mse = mixbench::relative_mse_after_first_position(student_output, teacher_output);
  mx::eval(relative_mse);
  return relative_mse.item<float>();
}

// The teacher-mean start: what the layer gives when its output is a constant per channel.
mx::array teacher_mean_everywhere(const mx::array& teacher_output) {
  const mx::array after_first = mx::slice(teacher_output, {0, 1, 0}, teacher_output.shape());
  return mx::broadcast_to(mx::mean(after_first, std::vector<int>{0, 1}), teacher_output.shape());
}

caracal::CaracalLayerConfig tiny_layer_config() {
  caracal::CaracalLayerConfig layer_config;
  layer_config.d_model = kWidth;
  layer_config.head_count = 2;
  return layer_config;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CaracalOutputCalibration);

TEST_P(CaracalOutputCalibration, should_recover_the_scale_and_bias_of_an_affine_teacher_even_with_a_negative_scale) {
  const mx::array projected_output = random_outputs(3, 4.0f, GetParam());
  const mx::array teacher_output =
      mx::add(mx::multiply(projected_output, mx::array(-2.5f)), per_channel_offsets(GetParam()));
  const caracal::OutputProjectionFit fit = caracal::fit_output_projection(projected_output, teacher_output, GetParam());
  EXPECT_NEAR(fit.output_scale, -2.5f, 1e-5f);
  EXPECT_TRUE(arrays_close(fit.output_bias, per_channel_offsets(GetParam()), 1e-4));
}

TEST_P(CaracalOutputCalibration, should_ignore_position_zero_as_the_relative_error_does) {
  const mx::array projected_output = random_outputs(4, 1.0f, GetParam());
  const mx::array teacher_output = random_outputs(5, 1.0f, GetParam());
  const mx::array huge_first_position = mx::full({kBatchSize, 1, kWidth}, 1.0e6f);
  const mx::array teacher_with_huge_start = mx::concatenate(
      {huge_first_position, mx::slice(teacher_output, {0, 1, 0}, teacher_output.shape())}, 1);
  const caracal::OutputProjectionFit plain = caracal::fit_output_projection(projected_output, teacher_output, GetParam());
  const caracal::OutputProjectionFit huge = caracal::fit_output_projection(projected_output, teacher_with_huge_start, GetParam());
  EXPECT_EQ(plain.output_scale, huge.output_scale);
  EXPECT_EQ(support::to_host_floats(plain.output_bias), support::to_host_floats(huge.output_bias));
}

TEST_P(CaracalOutputCalibration, should_fall_back_to_the_teacher_mean_when_the_student_output_is_constant) {
  const mx::array constant_student = mx::full({kBatchSize, kSequenceLength, kWidth}, 3.0f);
  const mx::array teacher_output = random_outputs(6, 1.0f, GetParam());
  const caracal::OutputProjectionFit fit = caracal::fit_output_projection(constant_student, teacher_output, GetParam());
  EXPECT_EQ(fit.output_scale, 0.0f);
  const mx::array expected_bias =
      mx::mean(mx::slice(teacher_output, {0, 1, 0}, teacher_output.shape()), std::vector<int>{0, 1});
  EXPECT_TRUE(arrays_close(fit.output_bias, expected_bias, 1e-6));
}

TEST_P(CaracalOutputCalibration, should_start_an_oversized_uncorrelated_output_no_worse_than_the_teacher_mean) {
  // The transplanted-GPT-2 situation in miniature: 50x too large and unrelated to the teacher.
  const mx::array projected_output = random_outputs(7, 50.0f, GetParam());
  const mx::array teacher_output = mx::add(random_outputs(8, 1.0f, GetParam()), per_channel_offsets(GetParam()));
  ASSERT_GT(relative_error(projected_output, teacher_output), 100.0f);
  const caracal::OutputProjectionFit fit = caracal::fit_output_projection(projected_output, teacher_output, GetParam());
  const mx::array calibrated_output =
      mx::add(mx::multiply(projected_output, mx::array(fit.output_scale)), fit.output_bias);
  const float teacher_mean_error = relative_error(teacher_mean_everywhere(teacher_output), teacher_output);
  EXPECT_LE(relative_error(calibrated_output, teacher_output), teacher_mean_error + 1e-6f);
  EXPECT_LE(teacher_mean_error, 1.0f);
}

TEST_P(CaracalOutputCalibration, should_reject_mismatched_shapes_a_single_position_and_non_float32_outputs) {
  const mx::array projected_output = random_outputs(9, 1.0f, GetParam());
  EXPECT_THROW(caracal::fit_output_projection(projected_output, mx::zeros({kBatchSize, kSequenceLength, kWidth + 1})),
               std::invalid_argument);
  EXPECT_THROW(caracal::fit_output_projection(mx::zeros({kBatchSize, 1, kWidth}), mx::zeros({kBatchSize, 1, kWidth})),
               std::invalid_argument);
  EXPECT_THROW(caracal::fit_output_projection(mx::zeros({kSequenceLength, kWidth}), mx::zeros({kSequenceLength, kWidth})),
               std::invalid_argument);
  EXPECT_THROW(caracal::fit_output_projection(mx::astype(projected_output, mx::float16), projected_output),
               std::invalid_argument);
}

TEST_P(CaracalOutputCalibration, should_scale_only_the_output_weight_replace_the_bias_and_land_at_most_at_one) {
  const caracal::CaracalLayerConfig layer_config = tiny_layer_config();
  caracal::CaracalLayerParameters layer = caracal::make_caracal_layer_parameters(layer_config, 11, GetParam());
  // A large gate makes the uncalibrated output far larger than the teacher's, as on GPT-2.
  layer.gate_output_bias = mx::full({kWidth}, 5.0f);
  const mx::array mixer_input = random_outputs(12, 1.0f, GetParam());
  const mx::array teacher_output = mx::add(random_outputs(13, 0.3f, GetParam()), per_channel_offsets(GetParam()));
  ASSERT_GT(relative_error(caracal::caracal_layer_forward(layer_config, layer, mixer_input), teacher_output), 1.0f);

  const caracal::CaracalLayerParameters calibrated =
      caracal::calibrate_output_projection(layer_config, layer, mixer_input, teacher_output, GetParam());
  EXPECT_LE(relative_error(caracal::caracal_layer_forward(layer_config, calibrated, mixer_input), teacher_output), 1.0f);
  const caracal::OutputProjectionFit fit = caracal::fit_output_projection(
      mx::matmul(caracal::caracal_mixed_channels(layer_config, layer, mixer_input), layer.output_weight), teacher_output,
      GetParam());
  EXPECT_TRUE(arrays_close(calibrated.output_weight, mx::multiply(layer.output_weight, mx::array(fit.output_scale)), 1e-6));
  EXPECT_EQ(support::to_host_floats(calibrated.value_weight), support::to_host_floats(layer.value_weight));
  EXPECT_EQ(support::to_host_floats(calibrated.gate_output_bias), support::to_host_floats(layer.gate_output_bias));
}

TEST_P(CaracalOutputCalibration, should_split_the_layer_into_mixed_channels_and_the_output_affine_exactly) {
  const caracal::CaracalLayerConfig layer_config = tiny_layer_config();
  const caracal::CaracalLayerParameters layer = caracal::make_caracal_layer_parameters(layer_config, 14, GetParam());
  const mx::array mixer_input = random_outputs(15, 1.0f, GetParam());
  const mx::array recomposed = mx::add(
      mx::matmul(caracal::caracal_mixed_channels(layer_config, layer, mixer_input), layer.output_weight), layer.output_bias);
  EXPECT_EQ(support::to_host_floats(recomposed),
            support::to_host_floats(caracal::caracal_layer_forward(layer_config, layer, mixer_input)));
}
