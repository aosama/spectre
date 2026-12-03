#include "mixbench/gated_deltanet/chunk_readout.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

mx::array weighted_chunk_scores(const mx::array& query_tiles, const mx::array& key_tiles,
                                const mx::array& coefficient_weights, mx::StreamOrDevice stream) {
  if (query_tiles.ndim() != 5 || key_tiles.shape() != query_tiles.shape() || coefficient_weights.ndim() != 5 ||
      coefficient_weights.shape(3) != query_tiles.shape(3) || coefficient_weights.shape(4) != query_tiles.shape(3)) {
    throw std::invalid_argument("weighted_chunk_scores expects (B, H, n, C, d) queries and keys and (B, H, n, C, C) weights");
  }
  // A product with an exact 0 weight is an exact 0, whatever the (finite) score, so masked entries
  // contribute nothing, not even rounding.
  return mx::multiply(mx::matmul(query_tiles, mx::swapaxes(key_tiles, -1, -2, stream), stream), coefficient_weights,
                      stream);
}

mx::array intra_chunk_readout(const mx::array& weighted_scores, const mx::array& pseudo_values,
                              mx::StreamOrDevice stream) {
  if (weighted_scores.ndim() != 5 || pseudo_values.ndim() != 5 || weighted_scores.shape(4) != pseudo_values.shape(3)) {
    throw std::invalid_argument("intra_chunk_readout expects (B, H, n, C, C) scores and (B, H, n, C, d_v) values");
  }
  return mx::matmul(weighted_scores, pseudo_values, stream);
}

}  // namespace mixbench::gated_deltanet
