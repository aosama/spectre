#pragma once

#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Global-norm clip, matching torch.nn.utils.clip_grad_norm_. At or under the
// threshold the gradients are left alone, including the exact-threshold case.
// A zero norm is left alone so we never divide by it. Throws
// std::invalid_argument when max_norm is not positive, and std::runtime_error
// when the norm is not finite.
void clip_gradients_by_global_norm(std::vector<mlx::core::array>& gradients, float max_norm,
                                   mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
