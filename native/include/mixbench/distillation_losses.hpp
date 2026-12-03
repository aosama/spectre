#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Stage A's per-layer loss (Issue #26 design):
//   relMSE = sum (student - teacher)^2 / sum teacher^2
// summed over batch, positions t >= 1 and width.
// - Position 0 is left out: GPT-2's attention output there is a norm outlier
//   (the token attends only to itself), and it would dominate the sum.
// - The ratio makes the loss scale-free, so high-norm layers do not drown the
//   others when the per-layer losses are added.
// The teacher side is wrapped in stop_gradient. A teacher output that is zero
// at every position t >= 1 has no relative error and gives inf or nan.
// Both inputs are (batch, sequence, width) with sequence >= 2 and equal shapes;
// anything else throws std::invalid_argument.
mlx::core::array relative_mse_after_first_position(const mlx::core::array& student_output,
                                                   const mlx::core::array& teacher_output,
                                                   mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
