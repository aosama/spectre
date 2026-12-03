#include <stdexcept>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

ChunkStateTerms chunk_state_terms(const mx::array& query_tiles, const mx::array& key_tiles, const ChunkDecays& decays,
                                  const ChunkLocalSolution& solution, const mx::array& decay_weighted_scores,
                                  mx::StreamOrDevice stream) {
  if (query_tiles.shape() != key_tiles.shape() || solution.state_corrections.shape() != key_tiles.shape() ||
      decay_weighted_scores.ndim() != 5) {
    throw std::invalid_argument("chunk_state_terms expects matching (B, H, n, C, d_k) queries, keys and corrections");
  }
  const int key_width = key_tiles.shape(4);
  const mx::array effective_queries =
      mx::subtract(mx::multiply(mx::expand_dims(decays.decay_from_chunk_start, -1, stream), query_tiles, stream),
                   mx::matmul(decay_weighted_scores, solution.state_corrections, stream), stream);
  const mx::array keys_to_chunk_end =
      mx::multiply(mx::expand_dims(decays.decay_to_chunk_end, -1, stream), key_tiles, stream);
  const mx::array keys_to_chunk_end_transposed = mx::swapaxes(keys_to_chunk_end, -1, -2, stream);
  const mx::array chunk_decay = mx::reshape(decays.whole_chunk_decay,
                                            {decays.whole_chunk_decay.shape(0), decays.whole_chunk_decay.shape(1),
                                             decays.whole_chunk_decay.shape(2), 1, 1},
                                            stream);
  const mx::array state_transitions =
      mx::subtract(mx::multiply(chunk_decay, mx::eye(key_width, mx::float32, stream), stream),
                   mx::matmul(keys_to_chunk_end_transposed, solution.state_corrections, stream), stream);
  const mx::array state_writes = mx::matmul(keys_to_chunk_end_transposed, solution.pseudo_values, stream);
  return ChunkStateTerms{effective_queries, state_transitions, state_writes};
}

}  // namespace mixbench::gated_deltanet
