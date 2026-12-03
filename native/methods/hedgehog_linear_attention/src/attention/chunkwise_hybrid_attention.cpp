#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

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
};

// Numerator and denominator contributions of one branch, before the shared division.
struct BranchSums {
  mx::array numerator;
  mx::array denominator;
};

ChunkLayout make_chunk_layout(const mx::array& queries, int window_size) {
  const int token_count = queries.shape(2);
  const int chunk_length = std::min(window_size, token_count);
  return ChunkLayout{queries.shape(0), queries.shape(1), token_count, window_size, chunk_length,
                     (token_count + chunk_length - 1) / chunk_length};
}

void validate_inputs(const mx::array& queries, const mx::array& keys, const mx::array& values,
                     const mx::array& query_features, const mx::array& key_features, const mx::array& window_gate,
                     int window_size) {
  if (window_size < 1) {
    throw std::invalid_argument("the attention window must hold at least one token, got " +
                                std::to_string(window_size));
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

// (B, H, N, f) -> (B, H, T, w, f), zero-padded at the end. Padding sits after every
// real token and the model is causal, so it influences only padded queries.
mx::array split_into_chunks(const mx::array& tokens, const ChunkLayout& layout, mx::StreamOrDevice stream) {
  const int padding = layout.chunk_count * layout.chunk_length - layout.token_count;
  const mx::array padded =
      padding > 0 ? mx::pad(tokens, {2}, {0}, {padding}, mx::array(0.0f), "constant", stream) : tokens;
  return mx::reshape(padded,
                     {layout.batch_size, layout.head_count, layout.chunk_count, layout.chunk_length, tokens.shape(3)},
                     stream);
}

// (B, H, T, w, f) -> (B, H, T, 2w, f): chunk t's own tokens preceded by chunk t-1's
// (an all-zero chunk in front of chunk 0, which the masks hide).
mx::array pair_with_previous_chunk(const mx::array& chunks, mx::StreamOrDevice stream) {
  const mx::Shape shape = chunks.shape();
  mx::Shape single_chunk_shape = shape;
  single_chunk_shape[2] = 1;
  const mx::array empty_chunk = mx::zeros(single_chunk_shape, chunks.dtype(), stream);
  mx::array previous_chunks = empty_chunk;
  if (shape[2] > 1) {
    mx::Shape kept_stop = shape;
    kept_stop[2] = shape[2] - 1;
    previous_chunks = mx::concatenate({empty_chunk, mx::slice(chunks, mx::Shape(5, 0), kept_stop, stream)}, 2, stream);
  }
  return mx::concatenate({previous_chunks, chunks}, 3, stream);
}

// Boolean masks over (chunk, query offset, key offset in the chunk pair), built from
// absolute positions so a mistake in chunk bookkeeping cannot hide in index arithmetic.
struct ChunkMasks {
  mx::array window_band;       // (T, w, 2w): 0 <= n - i < window and the key exists
  mx::array linear_pair_part;  // (T, w, 2w): n - i >= window and the key exists
  mx::array has_linear_keys;   // (T, w, 1):  n >= window, so the linear set is not empty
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
  return ChunkMasks{mx::logical_and(inside_window, key_exists, stream),
                    mx::logical_and(beyond_window, key_exists, stream),
                    mx::greater_equal(query_position, mx::array(layout.window_size), stream)};
}

// Softmax branch without its gamma: sum exp(a - c) v and sum exp(a - c) over the band.
// Float32 safety: masked slots are replaced by the lowest float before the row maximum
// is taken, so they can never be the maximum; every unmasked a - c is <= 0, so
// exp(a - c) lies in (0, 1] and the largest term is exactly 1. The masked slots give
// exp(-inf) = 0 and a zero gradient, instead of exp(a) overflowing for logits of +-80.
BranchSums window_branch(const mx::array& query_chunks, const mx::array& key_pairs, const mx::array& value_pairs,
                         const mx::array& window_band, float window_logit_scale, mx::StreamOrDevice stream) {
  const mx::array logits = mx::multiply(mx::matmul(query_chunks, mx::swapaxes(key_pairs, -1, -2, stream), stream),
                                        mx::array(window_logit_scale), stream);
  const float lowest = static_cast<float>(mx::finfo(logits.dtype()).min);
  const mx::array band_logits = mx::where(window_band, logits, mx::array(lowest), stream);
  const mx::array window_maximum = mx::max(band_logits, -1, /*keepdims=*/true, stream);
  const mx::array weights = mx::exp(mx::subtract(band_logits, window_maximum, stream), stream);
  return BranchSums{mx::matmul(weights, value_pairs, stream), mx::sum(weights, -1, /*keepdims=*/true, stream)};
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
  mx::Shape kept_stop = per_chunk_sums.shape();
  kept_stop[2] = chunk_count - kChunksBack;
  const mx::array inclusive = mx::cumsum(per_chunk_sums, 2, false, true, std::nullopt, stream);
  const mx::array kept = mx::slice(inclusive, mx::Shape(per_chunk_sums.ndim(), 0), kept_stop, stream);
  return mx::concatenate({mx::zeros(lead_shape, per_chunk_sums.dtype(), stream), kept}, 2, stream);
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
  const mx::array merged = mx::reshape(
      chunk_outputs, {layout.batch_size, layout.head_count, layout.chunk_count * layout.chunk_length, value_width},
      stream);
  return mx::slice(merged, {0, 0, 0, 0}, {layout.batch_size, layout.head_count, layout.token_count, value_width},
                   stream);
}

}  // namespace

mx::array chunkwise_hybrid_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                     const mx::array& query_features, const mx::array& key_features,
                                     const mx::array& window_gate, int window_size, float window_logit_scale,
                                     mx::StreamOrDevice stream) {
  validate_inputs(queries, keys, values, query_features, key_features, window_gate, window_size);
  const ChunkLayout layout = make_chunk_layout(queries, window_size);
  const ChunkMasks masks = make_chunk_masks(layout, stream);
  const mx::array query_chunks = split_into_chunks(queries, layout, stream);
  const mx::array value_chunks = split_into_chunks(values, layout, stream);
  const mx::array query_feature_chunks = split_into_chunks(query_features, layout, stream);
  const mx::array key_feature_chunks = split_into_chunks(key_features, layout, stream);
  const mx::array key_pairs = pair_with_previous_chunk(split_into_chunks(keys, layout, stream), stream);
  const mx::array value_pairs = pair_with_previous_chunk(value_chunks, stream);
  const BranchSums window = window_branch(query_chunks, key_pairs, value_pairs, masks.window_band,
                                          window_logit_scale, stream);
  const BranchSums pair_part = linear_pair_branch(query_feature_chunks,
                                                  pair_with_previous_chunk(key_feature_chunks, stream), value_pairs,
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
                             const HedgehogHeadParameters& head_parameters, int window_size, mx::StreamOrDevice stream) {
  if (queries.ndim() != 4) {
    throw std::invalid_argument("hedgehog attention expects per-head tensors (B, H, N, d)");
  }
  // Only the window branch is scaled: phi takes raw q and k, as in the LoLCATs code.
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(queries.shape(3)));
  const mx::array query_features = hedgehog_feature_map(queries, head_parameters.query_feature_map_weight, stream);
  const mx::array key_features = hedgehog_feature_map(keys, head_parameters.key_feature_map_weight, stream);
  const mx::array window_gate = mx::sigmoid(head_parameters.window_gate_logit, stream);
  return chunkwise_hybrid_attention(queries, keys, values, query_features, key_features, window_gate, window_size,
                                    window_logit_scale, stream);
}

}  // namespace mixbench::hedgehog_linear_attention
