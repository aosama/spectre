#include <stdexcept>
#include <vector>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

void require_matching_terms(const ChunkStateTerms& terms) {
  const mx::Shape& query_shape = terms.effective_queries.shape();
  if (terms.effective_queries.ndim() != 5 || terms.state_transitions.ndim() != 5 || terms.state_writes.ndim() != 5) {
    throw std::invalid_argument("chunk state terms must be rank 5");
  }
  const mx::Shape transition_shape{query_shape[0], query_shape[1], query_shape[2], query_shape[4], query_shape[4]};
  if (terms.state_transitions.shape() != transition_shape ||
      mx::Shape(terms.state_writes.shape().begin(), terms.state_writes.shape().end() - 1) !=
          mx::Shape(transition_shape.begin(), transition_shape.end() - 1)) {
    throw std::invalid_argument("chunk state transitions must be (B, H, n, d_k, d_k) and writes (B, H, n, d_k, d_v)");
  }
}

// (B, H, n, ...) -> n tensors (B, H, ...), split once so the loop below adds one slice node per
// chunk instead of re-slicing the whole tensor every step.
std::vector<mx::array> per_chunk(const mx::array& chunked, mx::StreamOrDevice stream) {
  std::vector<mx::array> chunk_slices = mx::split(chunked, chunked.shape(2), 2, stream);
  for (mx::array& chunk_slice : chunk_slices) {
    chunk_slice = mx::squeeze(chunk_slice, 2, stream);
  }
  return chunk_slices;
}

}  // namespace

CarriedReadout SingleStateCarrier::carry(const ChunkStateTerms& terms, mx::StreamOrDevice stream) const {
  require_matching_terms(terms);
  const mx::Shape& query_shape = terms.effective_queries.shape();
  const std::vector<mx::array> effective_queries = per_chunk(terms.effective_queries, stream);
  const std::vector<mx::array> state_transitions = per_chunk(terms.state_transitions, stream);
  const std::vector<mx::array> state_writes = per_chunk(terms.state_writes, stream);
  mx::array carried_state = mx::zeros({query_shape[0], query_shape[1], query_shape[4], terms.state_writes.shape(4)},
                                      mx::float32, stream);
  std::vector<mx::array> chunk_outputs;
  chunk_outputs.reserve(effective_queries.size());
  for (std::size_t chunk_index = 0; chunk_index < effective_queries.size(); ++chunk_index) {
    chunk_outputs.push_back(mx::matmul(effective_queries[chunk_index], carried_state, stream));
    carried_state =
        mx::add(mx::matmul(state_transitions[chunk_index], carried_state, stream), state_writes[chunk_index], stream);
  }
  return CarriedReadout{mx::stack(chunk_outputs, 2, stream), carried_state};
}

}  // namespace mixbench::gated_deltanet
