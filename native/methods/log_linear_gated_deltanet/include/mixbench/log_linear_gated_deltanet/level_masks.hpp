#pragma once

#include <mlx/mlx.h>

namespace mixbench::log_linear_gated_deltanet {

// The intra-chunk half of the hierarchical mask. Chunks start at multiples of a power of two, so
// within every chunk the level of (row i, column j <= i) is bit_length(i XOR j), the same for every
// chunk: one constant C x C level index (C = 64 uses levels 0..6, the design's seven masks) serves
// the whole sequence, and the per-token weights are gathered through it.

// (C, C) int32: bit_length(i XOR j) on and below the diagonal, 0 above it (where the result is
// masked anyway). Throws std::invalid_argument for chunk_length < 1.
mlx::core::array intra_chunk_level_index(int chunk_length, mlx::core::StreamOrDevice stream = {});

// lambda_i^(level(i, j)) for every chunk: level_weight_tiles (B, H, n, C, L) -> (B, H, n, C, C),
// exactly zero above the diagonal, which is what keeps a query from reading a later key of its own
// chunk. Throws std::invalid_argument for a rank other than 5 or too few levels for the chunk.
mlx::core::array intra_chunk_level_weights(const mlx::core::array& level_weight_tiles,
                                           mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::log_linear_gated_deltanet
