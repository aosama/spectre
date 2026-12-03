#include "mixbench/log_linear_gated_deltanet/fenwick_state_carrier.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/log_linear_gated_deltanet/fenwick_cascade.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/unstacked_axis.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

using gated_deltanet::CarriedReadout;
using gated_deltanet::ChunkStateTerms;

// Number of carried levels M, after checking every shape against the effective queries.
int require_matching_shapes(const ChunkStateTerms& terms, const mx::array& level_weight_tiles) {
  const mx::array& effective_queries = terms.effective_queries;
  if (effective_queries.ndim() != 5 || terms.state_transitions.ndim() != 5 || terms.state_writes.ndim() != 5 ||
      level_weight_tiles.ndim() != 5) {
    throw std::invalid_argument("the Fenwick carrier expects rank-5 chunk terms and (B, H, n, C, L) level weights");
  }
  const mx::Shape& query_shape = effective_queries.shape();
  const mx::Shape transition_shape{query_shape[0], query_shape[1], query_shape[2], query_shape[4], query_shape[4]};
  if (terms.state_transitions.shape() != transition_shape || terms.state_writes.shape(3) != query_shape[4] ||
      mx::Shape(terms.state_writes.shape().begin(), terms.state_writes.shape().begin() + 3) !=
          mx::Shape(query_shape.begin(), query_shape.begin() + 3) ||
      mx::Shape(level_weight_tiles.shape().begin(), level_weight_tiles.shape().end() - 1) !=
          mx::Shape(query_shape.begin(), query_shape.end() - 1)) {
    throw std::invalid_argument("Fenwick carrier terms and level weights must share (B, H, n, C) and d_k");
  }
  const int carried_level_count = bit_length(query_shape[2] - 1);
  if (level_weight_tiles.shape(4) < carried_level_count) {
    throw std::invalid_argument("the Fenwick carrier needs " + std::to_string(carried_level_count) +
                                " carried level weights for " + std::to_string(query_shape[2]) + " chunks");
  }
  return carried_level_count;
}

// (B, H, n, ...) -> n tensors (B, H, ...). Not mx::split(chunked, n, 2): its n Slice nodes make the
// backward pass O(n^2) in the chunk count (unstacked_axis.hpp has the MLX detail). The per-chunk
// slices of the level stack below are fine: they cut an O(log n) stack, not an n-long tensor.
std::vector<mx::array> per_chunk(const mx::array& chunked, mx::StreamOrDevice stream) {
  return mixbench::unstack_along_axis(chunked, 2, stream);
}

// Levels 1..M of the stack, (B, H, M, d_k, d_v).
mx::array carried_levels(const mx::array& level_stack, mx::StreamOrDevice stream) {
  mx::Shape starts(5, 0);
  starts[2] = 1;
  return mx::slice(level_stack, starts, level_stack.shape(), stream);
}

// sum_m lambda^(c+m) (Q~ G^(m)): effective_queries (B, H, C, d_k), chunk_level_weights (B, H, C, M).
mx::array weighted_carried_read(const mx::array& effective_queries, const mx::array& level_stack,
                                const mx::array& chunk_level_weights, mx::StreamOrDevice stream) {
  const mx::array reads_per_level =
      mx::matmul(mx::expand_dims(effective_queries, 2, stream), carried_levels(level_stack, stream), stream);
  const mx::array weights_per_level =
      mx::expand_dims(mx::transpose(chunk_level_weights, {0, 1, 3, 2}, stream), -1, stream);  // (B, H, M, C, 1)
  return mx::sum(mx::multiply(reads_per_level, weights_per_level, stream), 2, /*keepdims=*/false, stream);
}

// G^(m) <- P G^(m) for m >= 1 in one batched matmul, then G^(0) <- B. Level 0 is empty here (the
// cascade just moved it), so it is replaced, not transitioned.
mx::array transition_and_write(const mx::array& level_stack, const mx::array& chunk_transition,
                               const mx::array& chunk_write, mx::StreamOrDevice stream) {
  const mx::array written_level = mx::expand_dims(chunk_write, 2, stream);
  if (level_stack.shape(2) == 1) {
    return written_level;
  }
  const mx::array transitioned =
      mx::matmul(mx::expand_dims(chunk_transition, 2, stream), carried_levels(level_stack, stream), stream);
  return mx::concatenate({written_level, transitioned}, 2, stream);
}

}  // namespace

FenwickStateCarrier::FenwickStateCarrier(mx::array carried_level_weight_tiles)
    : carried_level_weight_tiles_(std::move(carried_level_weight_tiles)) {}

CarriedReadout FenwickStateCarrier::carry(const ChunkStateTerms& terms, mx::StreamOrDevice stream) const {
  const int carried_level_count = require_matching_shapes(terms, carried_level_weight_tiles_);
  const mx::Shape& query_shape = terms.effective_queries.shape();
  const std::vector<mx::array> effective_queries = per_chunk(terms.effective_queries, stream);
  const std::vector<mx::array> state_transitions = per_chunk(terms.state_transitions, stream);
  const std::vector<mx::array> state_writes = per_chunk(terms.state_writes, stream);
  const std::vector<mx::array> level_weights = per_chunk(
      mx::slice(carried_level_weight_tiles_, {0, 0, 0, 0, 0},
                {query_shape[0], query_shape[1], query_shape[2], query_shape[3], carried_level_count}, stream),
      stream);
  const int value_width = terms.state_writes.shape(4);
  mx::array level_stack = mx::zeros({query_shape[0], query_shape[1], carried_level_count + 1, query_shape[4], value_width},
                                    mx::float32, stream);
  std::vector<mx::array> chunk_outputs;
  chunk_outputs.reserve(effective_queries.size());
  for (int chunk_index = 0; chunk_index < static_cast<int>(effective_queries.size()); ++chunk_index) {
    if (chunk_index == 0) {
      // Nothing is carried into the first chunk.
      chunk_outputs.push_back(mx::zeros({query_shape[0], query_shape[1], query_shape[3], value_width}, mx::float32, stream));
    } else {
      level_stack = cascade_levels(level_stack, lowest_set_bit(chunk_index), stream);
      chunk_outputs.push_back(
          weighted_carried_read(effective_queries[chunk_index], level_stack, level_weights[chunk_index], stream));
    }
    level_stack = transition_and_write(level_stack, state_transitions[chunk_index], state_writes[chunk_index], stream);
  }
  return CarriedReadout{mx::stack(chunk_outputs, 2, stream), mx::sum(level_stack, 2, /*keepdims=*/false, stream)};
}

}  // namespace mixbench::log_linear_gated_deltanet
