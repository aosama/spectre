#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

// Chunk length is the window, except for a sequence shorter than the window:
// then one chunk of N tokens already holds every key any query may see, and
// padding up to w would only add w^2 - N^2 wasted scores.
struct ChunkLayout {
  int batch_size;
  int head_count;
  int token_count;
  int window_size;
  int chunk_length;
  int chunk_count;
  // min(sink_tokens, N): sinks past the end of the sequence do not exist.
  int visible_sink_count;
};

// Numerator and denominator contributions of one branch, before the shared division.
struct BranchSums {
  mx::array numerator;
  mx::array denominator;
};

ChunkLayout make_chunk_layout(const mx::array& queries, int window_size, int sink_token_count) {
  const int token_count = queries.shape(2);
  const int chunk_length = std::min(window_size, token_count);
  return ChunkLayout{queries.shape(0), queries.shape(1), token_count, window_size, chunk_length,
                     tile_count_for(token_count, chunk_length), std::min(sink_token_count, token_count)};
}

void validate_inputs(const mx::array& queries, const mx::array& keys, const mx::array& values,
                     const mx::array& query_features, const mx::array& key_features, const mx::array& window_gate,
                     int window_size, int sink_token_count) {
  if (window_size < 1) {
    throw std::invalid_argument("the attention window must hold at least one token, got " +
                                std::to_string(window_size));
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("the sink count must be >= 0, got " + std::to_string(sink_token_count));
  }
  for (const mx::array* tensor : {&queries, &keys, &values, &query_features, &key_features}) {
    if (tensor->ndim() != 4 || tensor->shape(0) != queries.shape(0) || tensor->shape(1) != queries.shape(1) ||
        tensor->shape(2) != queries.shape(2) || tensor->shape(2) < 1) {
      throw std::invalid_argument("q, k, v and both feature tensors must be (B, H, N, width) with equal B, H, N >= 1");
    }
  }
  if (queries.shape(3) != keys.shape(3) || query_features.shape(3) != key_features.shape(3)) {
    throw std::invalid_argument("queries and keys, and the two feature maps, must have equal widths");
  }
  if (window_gate.ndim() != 1 || window_gate.shape(0) != queries.shape(1)) {
    throw std::invalid_argument("window_gate must hold one gamma per head");
  }
}

// Boolean masks over (chunk, query offset, key offset in the chunk pair), built from
// absolute positions so a mistake in chunk bookkeeping cannot hide in index arithmetic.
struct ChunkMasks {
  mx::array window_band;       // (T, w, 2w): 0 <= n - i < window and the key exists
  mx::array linear_pair_part;  // (T, w, 2w): n - i >= window and the key exists
  mx::array has_linear_keys;   // (T, w, 1):  n >= window + sinks, so the linear set is not empty
  mx::array query_position;    // (T, w, 1):  n
};

ChunkMasks make_chunk_masks(const ChunkLayout& layout, mx::StreamOrDevice stream) {
  const int chunk_length = layout.chunk_length;
  const mx::array chunk_start = mx::reshape(mx::arange(layout.chunk_count, mx::int32, stream) * chunk_length,
                                            {layout.chunk_count, 1, 1}, stream);
  const mx::array query_position =
      mx::add(chunk_start, mx::reshape(mx::arange(chunk_length, mx::int32, stream), {1, chunk_length, 1}), stream);
  const mx::array key_position = mx::add(
      mx::subtract(chunk_start, mx::array(chunk_length), stream),
      mx::reshape(mx::arange(2 * chunk_length, mx::int32, stream), {1, 1, 2 * chunk_length}), stream);
  const mx::array distance = mx::subtract(query_position, key_position, stream);
  const mx::array key_exists = mx::greater_equal(key_position, mx::array(0), stream);
  const mx::array inside_window = mx::logical_and(mx::greater_equal(distance, mx::array(0), stream),
                                                  mx::less(distance, mx::array(layout.window_size), stream), stream);
  const mx::array beyond_window = mx::greater_equal(distance, mx::array(layout.window_size), stream);
  // The linear set is {sinks..n - w}: sinks never enter it (their key features are zeroed).
  const int first_linear_query = layout.window_size + layout.visible_sink_count;
  return ChunkMasks{mx::logical_and(inside_window, key_exists, stream),
                    mx::logical_and(beyond_window, key_exists, stream),
                    mx::greater_equal(query_position, mx::array(first_linear_query), stream), query_position};
}

// (T, w, s): sink p is read through its own column only once the band has let go of it, n - p >= w.
// Inside the band the band column already holds p, so this keeps every key counted once; and with
// w >= 1 it implies p < n, so no query sees a later sink.
mx::array sink_columns(const ChunkLayout& layout, const mx::array& query_position, mx::StreamOrDevice stream) {
  const mx::array sink_position =
      mx::reshape(mx::arange(layout.visible_sink_count, mx::int32, stream), {1, 1, layout.visible_sink_count}, stream);
  return mx::greater_equal(mx::subtract(query_position, sink_position, stream), mx::array(layout.window_size), stream);
}

mx::array scaled_logits(const mx::array& query_chunks, const mx::array& key_columns, float window_logit_scale,
                        mx::StreamOrDevice stream) {
  return mx::multiply(mx::matmul(query_chunks, mx::swapaxes(key_columns, -1, -2, stream), stream),
                      mx::array(window_logit_scale), stream);
}

// exp(a - c) over the softmax set, with c its maximum.
// Float32 safety: masked slots are replaced by the lowest float before the row maximum
// is taken, so they can never be the maximum; every unmasked a - c is <= 0, so
// exp(a - c) lies in (0, 1] and the largest term is exactly 1. The masked slots give
// exp(-inf) = 0 and a zero gradient, instead of exp(a) overflowing for logits of +-80.
mx::array shifted_exponentials(const mx::array& logits, const mx::array& may_read, mx::StreamOrDevice stream) {
  const float masked_logit_floor = static_cast<float>(mx::finfo(logits.dtype()).min);
  const mx::array kept_logits = mx::where(may_read, logits, mx::array(masked_logit_floor), stream);
  const mx::array window_maximum = mx::max(kept_logits, -1, /*keepdims=*/true, stream);
  return mx::exp(mx::subtract(kept_logits, window_maximum, stream), stream);
}

// Softmax branch without its gamma: sum exp(a - c) v and sum exp(a - c) over the band.
BranchSums window_branch(const mx::array& query_chunks, const mx::array& key_pairs, const mx::array& value_pairs,
                         const mx::array& window_band, float window_logit_scale, mx::StreamOrDevice stream) {
  const mx::array weights =
      shifted_exponentials(scaled_logits(query_chunks, key_pairs, window_logit_scale, stream), window_band, stream);
  return BranchSums{mx::matmul(weights, value_pairs, stream), mx::sum(weights, -1, /*keepdims=*/true, stream)};
}

// (B, H, N, d) -> its first s rows as (B, H, 1, s, d), which matmul broadcasts over every chunk.
mx::array sink_rows(const mx::array& head_states, int visible_sink_count, mx::StreamOrDevice stream) {
  const mx::Shape sink_stop{head_states.shape(0), head_states.shape(1), visible_sink_count, head_states.shape(3)};
  return mx::expand_dims(mx::slice(head_states, {0, 0, 0, 0}, sink_stop, stream), 2, stream);
}

// The same over [sink columns | band columns]. c_n is the maximum over the whole softmax set, sinks
// included: c_n is part of Eq. 6 (it sets the softmax branch's scale against the linear branch), and
// the set it ranges over is the set the branch sums over, as in the sink-free model.
BranchSums window_branch_with_sinks(const mx::array& keys, const mx::array& values, const mx::array& query_chunks,
                                    const mx::array& key_pairs, const mx::array& value_pairs, const ChunkLayout& layout,
                                    const ChunkMasks& masks, float window_logit_scale, mx::StreamOrDevice stream) {
  const int sink_count = layout.visible_sink_count;
  const mx::array logits = mx::concatenate(
      {scaled_logits(query_chunks, sink_rows(keys, sink_count, stream), window_logit_scale, stream),
       scaled_logits(query_chunks, key_pairs, window_logit_scale, stream)},
      -1, stream);
  const mx::array may_read =
      mx::concatenate({sink_columns(layout, masks.query_position, stream), masks.window_band}, -1, stream);
  const mx::array weights = shifted_exponentials(logits, may_read, stream);
  const std::vector<mx::array> sink_and_band_weights = mx::split(weights, mx::Shape{sink_count}, -1, stream);
  const mx::array numerator =
      mx::add(mx::matmul(sink_and_band_weights[0], sink_rows(values, sink_count, stream), stream),
              mx::matmul(sink_and_band_weights[1], value_pairs, stream), stream);
  return BranchSums{numerator, mx::sum(weights, -1, /*keepdims=*/true, stream)};
}

// The keys of chunk t-1 that the window of a query in chunk t has already left
// (n - i >= w), through phi(q).phi(k) directly: at most w * w pairs per chunk.
BranchSums linear_pair_branch(const mx::array& query_feature_chunks, const mx::array& key_feature_pairs,
                              const mx::array& value_pairs, const mx::array& linear_pair_part,
                              mx::StreamOrDevice stream) {
  const mx::array affinity =
      mx::matmul(query_feature_chunks, mx::swapaxes(key_feature_pairs, -1, -2, stream), stream);
  const mx::array kept_affinity = mx::where(linear_pair_part, affinity, mx::array(0.0f), stream);
  return BranchSums{mx::matmul(kept_affinity, value_pairs, stream), mx::sum(kept_affinity, -1, true, stream)};
}

// Running sum over chunks, then shifted two chunks later: the state that chunk t
// reads covers chunks <= t-2, the part of the linear set that chunk-pair
// arithmetic does not already cover. Memory is (N / w) * the state size.
mx::array exclusive_prefix_two_chunks_back(const mx::array& per_chunk_sums, mx::StreamOrDevice stream) {
  constexpr int kChunksBack = 2;
  const int chunk_count = per_chunk_sums.shape(2);
  if (chunk_count <= kChunksBack) {
    return mx::zeros_like(per_chunk_sums, stream);
  }
  mx::Shape lead_shape = per_chunk_sums.shape();
  lead_shape[2] = kChunksBack;
  mx::Shape earlier_chunks_stop = per_chunk_sums.shape();
  earlier_chunks_stop[2] = chunk_count - kChunksBack;
  const mx::array running_chunk_sums = mx::cumsum(per_chunk_sums, 2, false, true, std::nullopt, stream);
  const mx::array earlier_chunk_sums =
      mx::slice(running_chunk_sums, mx::Shape(per_chunk_sums.ndim(), 0), earlier_chunks_stop, stream);
  return mx::concatenate({mx::zeros(lead_shape, per_chunk_sums.dtype(), stream), earlier_chunk_sums}, 2, stream);
}

BranchSums prefix_branch(const mx::array& query_feature_chunks, const mx::array& key_feature_chunks,
                         const mx::array& value_chunks, mx::StreamOrDevice stream) {
  const mx::array chunk_states =
      mx::matmul(mx::swapaxes(key_feature_chunks, -1, -2, stream), value_chunks, stream);  // (B, H, T, d_phi, d)
  const mx::array chunk_norms = mx::sum(key_feature_chunks, 3, /*keepdims=*/true, stream);  // (B, H, T, 1, d_phi)
  const mx::array earlier_states = exclusive_prefix_two_chunks_back(chunk_states, stream);
  const mx::array earlier_norms =
      exclusive_prefix_two_chunks_back(mx::swapaxes(chunk_norms, -1, -2, stream), stream);  // (B, H, T, d_phi, 1)
  return BranchSums{mx::matmul(query_feature_chunks, earlier_states, stream),
                    mx::matmul(query_feature_chunks, earlier_norms, stream)};
}

// The sinks belong to the softmax branch, so their phi(k) is zeroed before either linear part sees
// it: one mask on the input instead of a correction in the chunk-pair part and the prefix state.
// Zero sinks returns the features untouched, so that path runs exactly the sink-free ops.
mx::array linear_key_features(const mx::array& key_features, const ChunkLayout& layout, mx::StreamOrDevice stream) {
  if (layout.visible_sink_count == 0) {
    return key_features;
  }
  const mx::array token_position =
      mx::reshape(mx::arange(layout.token_count, mx::int32, stream), {1, 1, layout.token_count, 1}, stream);
  const mx::array is_sink = mx::less(token_position, mx::array(layout.visible_sink_count), stream);
  return mx::where(is_sink, mx::array(0.0f), key_features, stream);
}

// gamma only matters where the linear branch has keys. Where it has none, the
// shared normaliser cancels gamma mathematically, so using 1 there is exact in
// exact arithmetic, makes a window that covers the sequence reproduce softmax to
// rounding, and gives gamma a gradient of exactly 0 instead of rounding noise.
mx::array effective_window_gate(const mx::array& window_gate, const mx::array& has_linear_keys,
                                const ChunkLayout& layout, mx::StreamOrDevice stream) {
  const mx::array gate_by_head = mx::reshape(window_gate, {1, layout.head_count, 1, 1, 1}, stream);
  return mx::where(has_linear_keys, gate_by_head, mx::array(1.0f), stream);
}

mx::array merge_chunks_and_trim(const mx::array& chunk_outputs, const ChunkLayout& layout, mx::StreamOrDevice stream) {
  const int value_width = chunk_outputs.shape(4);
  const mx::array token_major_outputs = mx::reshape(
      chunk_outputs, {layout.batch_size, layout.head_count, layout.chunk_count * layout.chunk_length, value_width},
      stream);
  return mx::slice(token_major_outputs, {0, 0, 0, 0},
                   {layout.batch_size, layout.head_count, layout.token_count, value_width}, stream);
}

}  // namespace

mx::array chunkwise_hybrid_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                     const mx::array& query_features, const mx::array& key_features,
                                     const mx::array& window_gate, int window_size, int sink_token_count,
                                     float window_logit_scale, mx::StreamOrDevice stream) {
  validate_inputs(queries, keys, values, query_features, key_features, window_gate, window_size, sink_token_count);
  const ChunkLayout layout = make_chunk_layout(queries, window_size, sink_token_count);
  const ChunkMasks masks = make_chunk_masks(layout, stream);
  const mx::array query_chunks = cut_into_tiles(queries, layout.chunk_length, stream);
  const mx::array value_chunks = cut_into_tiles(values, layout.chunk_length, stream);
  const mx::array query_feature_chunks = cut_into_tiles(query_features, layout.chunk_length, stream);
  const mx::array key_feature_chunks =
      cut_into_tiles(linear_key_features(key_features, layout, stream), layout.chunk_length, stream);
  const mx::array key_pairs = with_previous_tile(cut_into_tiles(keys, layout.chunk_length, stream), stream);
  const mx::array value_pairs = with_previous_tile(value_chunks, stream);
  const BranchSums window =
      layout.visible_sink_count == 0
          ? window_branch(query_chunks, key_pairs, value_pairs, masks.window_band, window_logit_scale, stream)
          : window_branch_with_sinks(keys, values, query_chunks, key_pairs, value_pairs, layout, masks,
                                     window_logit_scale, stream);
  const BranchSums pair_part = linear_pair_branch(query_feature_chunks,
                                                  with_previous_tile(key_feature_chunks, stream), value_pairs,
                                                  masks.linear_pair_part, stream);
  const BranchSums prefix_part = prefix_branch(query_feature_chunks, key_feature_chunks, value_chunks, stream);
  const mx::array gate = effective_window_gate(window_gate, masks.has_linear_keys, layout, stream);
  const mx::array numerator = mx::add(mx::add(mx::multiply(gate, window.numerator, stream), pair_part.numerator, stream),
                                      prefix_part.numerator, stream);
  const mx::array denominator =
      mx::add(mx::add(mx::multiply(gate, window.denominator, stream), pair_part.denominator, stream),
              prefix_part.denominator, stream);
  return merge_chunks_and_trim(mx::divide(numerator, denominator, stream), layout, stream);
}

mx::array hedgehog_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                             const HedgehogHeadParameters& head_parameters, int window_size, int sink_token_count,
                             mx::StreamOrDevice stream) {
  if (queries.ndim() != 4) {
    throw std::invalid_argument("hedgehog attention expects per-head tensors (B, H, N, d)");
  }
  // Only the window branch is scaled: phi takes raw q and k, as in the LoLCATs code.
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(queries.shape(3)));
  const mx::array query_features = hedgehog_feature_map(queries, head_parameters.query_feature_map_weight, stream);
  const mx::array key_features = hedgehog_feature_map(keys, head_parameters.key_feature_map_weight, stream);
  const mx::array window_gate = mx::sigmoid(head_parameters.window_gate_logit, stream);
  return chunkwise_hybrid_attention(queries, keys, values, query_features, key_features, window_gate, window_size,
                                    sink_token_count, window_logit_scale, stream);
}

}  // namespace mixbench::hedgehog_linear_attention
