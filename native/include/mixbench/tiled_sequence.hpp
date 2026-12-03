#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Tiling shared by every method that attends over a bounded look-back (the sliding window and
// Hedgehog's softmax window): cut the token axis into equal tiles, then pair each tile with the
// one before it, so a query reads its own tile plus the previous one under one fixed mask. Both
// operations only move data, so they are exact; neither method owns them.

// Number of tiles that cover token_count tokens: ceil(token_count / tile_length).
// Throws std::invalid_argument for a tile length below 1.
int tile_count_for(int token_count, int tile_length);

// (batch, heads, tokens, width) -> (batch, heads, tiles, tile_length, width), zero-padding the end
// of the token axis up to a whole number of tiles. Padding sits after every real token, so under a
// causal mask it can reach only padded queries, whose rows callers slice away.
// Throws std::invalid_argument for a tensor that is not rank 4 or a tile length below 1.
mlx::core::array cut_into_tiles(const mlx::core::array& head_states, int tile_length,
                                mlx::core::StreamOrDevice stream = {});

// (batch, heads, tiles, tile_length, width) -> (batch, heads, tiles, 2 * tile_length, width): each
// tile's own tokens preceded by the previous tile's. The first tile's "previous tile" is zeros,
// which the caller's mask must treat as absent.
// Throws std::invalid_argument for a tensor that is not rank 5.
mlx::core::array with_previous_tile(const mlx::core::array& tiles, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
