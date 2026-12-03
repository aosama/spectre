#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mixbench::log_linear_gated_deltanet {

// The inter-chunk half of log-linear Gated DeltaNet, behind E2's carrier interface. A source token s
// in chunk j < J and a query t in chunk J (chunks of C = 2^c tokens) sit at level
// bit_length(t XOR s) = c + m with m = bit_length(J XOR j) >= 1: the token-level Fenwick partition
// restricted to whole chunks is the same partition on the chunk index. So the carrier keeps a stack
// of states G^(0..M), M = bit_length(n - 1), the paper's (B, H, L_inter, d, d) state, and per chunk J:
//   1. cascade on the chunk index (fenwick_cascade.hpp) with z = lowest_set_bit(J), J > 0;
//   2. read  sum_{m=1..M} lambda_t^(c+m) (Q~_J G^(m))  for every query t of the chunk;
//   3. one batched matmul G^(m) <- P_J G^(m) for every level, then the write G^(0) <- B_J.
// P_J is E2's exact transition over the chunk, so every level is erased and decayed by the chunk's
// tokens exactly as the token-level recurrence would; Q~_J reads a state through the same
// transitions up to each query. Cost: M + 1 batched (d x d) matmuls per chunk, O(T log(T / C) d^2) in
// all, and autodiff keeps the (B, H, M + 1, d, d) stack of every chunk.
class FenwickStateCarrier final : public gated_deltanet::InterChunkStateCarrier {
 public:
  // carried_level_weight_tiles (B, H, n, C, >= M): column m - 1 is lambda^(c+m) of every query.
  explicit FenwickStateCarrier(mlx::core::array carried_level_weight_tiles);

  // inter_chunk_outputs as E2's; final_state is the sum of the levels after the last chunk, which is
  // the single Gated DeltaNet state (the cascade only ever moves state between levels). Throws
  // std::invalid_argument for term or weight shapes that do not fit, or too few carried levels.
  gated_deltanet::CarriedReadout carry(const gated_deltanet::ChunkStateTerms& terms,
                                       mlx::core::StreamOrDevice stream) const override;

 private:
  mlx::core::array carried_level_weight_tiles_;
};

}  // namespace mixbench::log_linear_gated_deltanet
