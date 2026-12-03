#pragma once

#include <mlx/mlx.h>

namespace mixbench::log_linear_gated_deltanet {

// The one structural move of a Fenwick state set, shared by the chunk carrier (on the chunk index)
// and the decode state (on the token index). Before step t with z = lowest_set_bit(t), level z + 1
// is empty (bit z of t - 1 is clear), so the cascade
//   S^(z+1) <- sum_{l <= z+1} S^(l),   S^(0..z) <- 0
// moves levels 0..z into it without losing anything, and the sum over all levels is unchanged.
// stacked_levels is (B, H, M, ...) with the level on axis 2. Throws std::invalid_argument when
// level z + 1 does not exist (the set is full) or the rank is below 3.
mlx::core::array cascade_levels(const mlx::core::array& stacked_levels, int lowest_set_bit_of_step,
                                mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::log_linear_gated_deltanet
