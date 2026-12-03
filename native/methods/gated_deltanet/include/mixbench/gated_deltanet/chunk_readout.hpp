#pragma once

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// The intra-chunk readout, written against an explicit C x C coefficient matrix so the weights are a
// seam: Gated DeltaNet passes Gamma o tril_inclusive (ChunkDecays::within_chunk_decays) and reads U~;
// the log-linear variant (E3, #29) passes its level-weighted delta-rule matrix
// ((Q K^T o Gamma) A diag(beta)) o sum_l lambda^(l) mask_l to intra_chunk_readout and reads V.

// (Q K^T) o coefficient_weights for every chunk: query_tiles, key_tiles (B, H, n, C, d_k) and
// coefficient_weights (B, H, n, C, C) -> (B, H, n, C, C). The weights must already be zero above the
// diagonal; that zero is what keeps a query from reading a later key of its own chunk.
// Throws std::invalid_argument for mismatched shapes.
mlx::core::array weighted_chunk_scores(const mlx::core::array& query_tiles, const mlx::core::array& key_tiles,
                                       const mlx::core::array& coefficient_weights,
                                       mlx::core::StreamOrDevice stream = {});

// The contribution of the chunk's own writes to its outputs: weighted_scores (B, H, n, C, C) times
// pseudo_values (B, H, n, C, d_v) -> (B, H, n, C, d_v).
mlx::core::array intra_chunk_readout(const mlx::core::array& weighted_scores, const mlx::core::array& pseudo_values,
                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
