#include "mixbench/distillation_calibration.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "mixbench/caracal/caracal_mixer.hpp"
#include "mixbench/distillation_losses.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/mixer_comparison.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class DistillationCalibration : public support::DeviceTest {};

support::TinyGpt2Shape two_layer_shape() {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  return shape;
}

mixbench::DistillationModel transplanted_model(const std::shared_ptr<const mixbench::TokenMixer>& mixer,
                                               const mx::Device& device) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  mixbench::ImportedGpt2 imported = mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 21, device),
                                                                shape.head_count, *mixer, device);
  return mixbench::DistillationModel{mixbench::Gpt2ModelSpec{imported.architecture, mixer}, std::move(imported.parameters)};
}

mixbench::DistillationModels teacher_and_caracal_student(const std::string& caracal_section, const mx::Device& device) {
  return mixbench::DistillationModels{
      transplanted_model(std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>(), device),
      transplanted_model(mixbench::caracal::make_caracal_mixer({{"caracal", caracal_section}}), device)};
}

// Stage A's measure: the student's mixer on the teacher's mixer input, against the teacher's output.
float teacher_forced_error(const mixbench::DistillationModels& models, const mx::array& token_ids, int layer_index) {
  const mixbench::Gpt2TappedForward teacher_pass =
      mixbench::gpt2_logits_with_mixer_taps(models.teacher.spec, models.teacher.parameters, token_ids, {});
  const mx::array student_output =
      mixbench::mixer_output_at(models.student.spec, models.student.parameters, layer_index,
                                teacher_pass.taps.mixer_inputs[layer_index],
                                mixbench::MixerComparisonPoint::AfterOutputProjection);
  mx::array relative_mse =
      mixbench::relative_mse_after_first_position(student_output, teacher_pass.taps.mixer_outputs[layer_index]);
  mx::eval(relative_mse);
  return relative_mse.item<float>();
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DistillationCalibration);

TEST_P(DistillationCalibration, should_bring_every_calibrated_caracal_block_to_at_most_relative_error_one) {
  mixbench::DistillationModels models = teacher_and_caracal_student("output_calibration: least_squares\n", GetParam());
  const support::TinyGpt2Shape shape = two_layer_shape();
  const mx::array token_ids = support::tiny_token_batch(2, shape.context_length, shape.vocabulary_size, 22, GetParam());
  ASSERT_TRUE(mixbench::calibrate_student_against_teacher(models, token_ids, GetParam()));
  for (int layer_index = 0; layer_index < shape.layer_count; ++layer_index) {
    EXPECT_LE(teacher_forced_error(models, token_ids, layer_index), 1.0f) << "layer " << layer_index;
  }
}

TEST_P(DistillationCalibration, should_leave_the_student_untouched_when_its_mixer_wants_no_calibration) {
  mixbench::DistillationModels models = teacher_and_caracal_student("{}", GetParam());
  const mixbench::NamedParameters before = models.student.parameters;
  const support::TinyGpt2Shape shape = two_layer_shape();
  // Longer than the position table: running the teacher on it would throw, so a false return proves it was skipped.
  const mx::array too_long_tokens =
      support::tiny_token_batch(1, shape.context_length + 1, shape.vocabulary_size, 23, GetParam());
  EXPECT_FALSE(mixbench::calibrate_student_against_teacher(models, too_long_tokens, GetParam()));
  for (const auto& [parameter_name, parameter] : before) {
    EXPECT_EQ(support::to_host_floats(models.student.parameters.at(parameter_name)), support::to_host_floats(parameter))
        << parameter_name;
  }
}

TEST_P(DistillationCalibration, should_refuse_calibration_tokens_longer_than_the_models_context) {
  mixbench::DistillationModels models = teacher_and_caracal_student("output_calibration: least_squares\n", GetParam());
  const support::TinyGpt2Shape shape = two_layer_shape();
  const mx::array too_long_tokens =
      support::tiny_token_batch(1, shape.context_length + 1, shape.vocabulary_size, 24, GetParam());
  EXPECT_THROW(mixbench::calibrate_student_against_teacher(models, too_long_tokens, GetParam()), std::invalid_argument);
}
