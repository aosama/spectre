#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Inverted dropout, the same keep-mask MLX's nn.Dropout uses: kept values are
// scaled by 1/(1-p) so the expectation matches eval. p == 0 or eval is a no-op,
// which is what the parity fixtures rely on. Throws std::invalid_argument when
// p is outside [0, 1).
mlx::core::array apply_dropout(const mlx::core::array& activations, float drop_probability, bool is_training,
                               mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
