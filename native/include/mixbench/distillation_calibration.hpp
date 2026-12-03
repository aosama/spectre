#pragma once

#include <mlx/mlx.h>

#include "mixbench/distillation_models.hpp"

namespace mixbench {

// Runs the student mixer's one-shot teacher calibration (TokenMixer::calibrate_block)
// on every block, from one teacher forward over calibration_tokens (batch, sequence)
// int32: each block is given the teacher's mixer input and output there, as stage
// A's teacher forcing does. Returns false, without running the teacher, when the
// student's mixer does not want a calibration (every mixer but Caracal with
// methods.caracal.output_calibration set). The student's tensors are evaluated on
// `stream` before returning.
bool calibrate_student_against_teacher(DistillationModels& models, const mlx::core::array& calibration_tokens,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
