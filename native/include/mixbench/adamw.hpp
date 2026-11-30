#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// One parameter's Adam moments. Stored beside the parameter, not inside it:
// MLX arrays have no optimizer slot.
struct AdamMoment {
  mlx::core::array first_moment;
  mlx::core::array second_moment;
};

struct AdamWHyperparameters {
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float epsilon = 1e-8f;
};

AdamMoment zero_adam_moment(const mlx::core::array& parameter, mlx::core::StreamOrDevice stream = {});

// One decoupled AdamW update. `step_index` is 1 for the first step, matching
// PyTorch. Bias correction is applied: MLX's own AdamW leaves it off by default,
// and the MLX test that matches PyTorch turns it on. Weight decay scales the
// parameter before the Adam step, which is the decoupled form, not L2 on the
// gradient. The moment is replaced with the new averages.
// Throws std::invalid_argument when step_index < 1 or a rate is out of range.
mlx::core::array adamw_update(const mlx::core::array& parameter, const mlx::core::array& gradient, AdamMoment& moment,
                              int step_index, float learning_rate, float weight_decay,
                              const AdamWHyperparameters& hyperparameters = {},
                              mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
