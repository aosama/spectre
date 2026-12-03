#pragma once

#include <cstdint>
#include <ostream>

#include <mlx/mlx.h>

#include "mixbench/distillation_models.hpp"

namespace mixbench {

// Free-running validation of the student (Issue #26 design: teacher forcing
// hides compounding error, so stage A's teacher-forced loss alone can look good
// while the full model drifts). Both models run in eval mode on the same blocks.
struct DistillationValidation {
  double mean_negative_log_likelihood = 0;   // student, next-token
  double perplexity = 0;
  double mean_teacher_student_kl = 0;        // per position, all positions
  std::int64_t predicted_token_count = 0;
};

// validation_blocks is (block_count, block_length) int32. Sums accumulate in
// double on the host. Prints percent, elapsed and ETA at least every 5 s.
// Throws std::invalid_argument for bad blocks or micro_batch < 1, and
// std::runtime_error for a non-finite sum.
DistillationValidation validate_student(const DistillationModel& teacher, const DistillationModel& student,
                                        const mlx::core::array& validation_blocks, int micro_batch,
                                        std::ostream& output, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
