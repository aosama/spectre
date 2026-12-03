#include "mixbench/distillation_calibration.hpp"

#include <vector>

#include "mixbench/gpt2_model.hpp"

namespace mx = mlx::core;

namespace mixbench {

bool calibrate_student_against_teacher(DistillationModels& models, const mx::array& calibration_tokens,
                                       mx::StreamOrDevice stream) {
  const TokenMixer& student_mixer = *models.student.spec.mixer;
  if (!student_mixer.wants_teacher_calibration()) {
    return false;
  }
  // The tapped forward's logits are never evaluated, so the vocabulary head is never computed.
  const Gpt2TappedForward teacher_pass =
      gpt2_logits_with_mixer_taps(models.teacher.spec, models.teacher.parameters, calibration_tokens, {}, stream);
  const Gpt2Architecture& architecture = models.student.spec.architecture;
  for (int layer_index = 0; layer_index < architecture.layer_count; ++layer_index) {
    student_mixer.calibrate_block(models.student.parameters, layer_index, architecture,
                                  teacher_pass.taps.mixer_inputs[layer_index],
                                  teacher_pass.taps.mixer_outputs[layer_index], stream);
  }
  std::vector<mx::array> student_tensors;
  student_tensors.reserve(models.student.parameters.size());
  for (const auto& [parameter_name, parameter] : models.student.parameters) {
    student_tensors.push_back(parameter);
  }
  mx::eval(student_tensors);
  return true;
}

}  // namespace mixbench
