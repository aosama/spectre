#include "mixbench/sliding_window_attention/banded_attention.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "mixbench/dropout.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

// True where key column c of the 2w-wide band may be read by query row i of its tile. Column c sits
// at distance w + i - c behind the query, so the rule 0 <= distance < w is c in (i, i + w]: one
// fixed (w, 2w) pattern, identical for every tile.
mx::array band_pattern(int window_size, mx::StreamOrDevice stream) {
  const mx::array query_row = mx::reshape(mx::arange(window_size, stream), {window_size, 1}, stream);
  const mx::array key_column = mx::reshape(mx::arange(2 * window_size, stream), {1, 2 * window_size}, stream);
  const mx::array is_not_future = mx::greater(key_column, query_row, stream);
  const mx::array is_inside_window = mx::less_equal(key_column, mx::add(query_row, mx::array(window_size), stream), stream);
  return mx::logical_and(is_not_future, is_inside_window, stream);
}

// The first tile has no previous tile, so its first w columns are padding and must stay masked even
// where the band pattern would allow them: zero keys would score 0 and steal softmax weight.
// Returns (tiles, 1, 2w).
mx::array present_key_columns(int tile_count, int window_size, mx::StreamOrDevice stream) {
  const mx::array tile_index = mx::reshape(mx::arange(tile_count, stream), {tile_count, 1, 1}, stream);
  const mx::array key_column = mx::reshape(mx::arange(2 * window_size, stream), {1, 1, 2 * window_size}, stream);
  const mx::array has_previous_tile = mx::greater(tile_index, mx::array(0), stream);
  const mx::array is_current_tile_column = mx::greater_equal(key_column, mx::array(window_size), stream);
  return mx::logical_or(has_previous_tile, is_current_tile_column, stream);
}

}  // namespace

mx::array banded_tile_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  const int batch_size = attention_heads.queries.shape(0);
  const int head_count = attention_heads.queries.shape(1);
  const int token_count = attention_heads.queries.shape(2);
  const int head_width = attention_heads.queries.shape(3);
  const int tile_count = tile_count_for(token_count, window_size);
  const mx::array query_tiles = cut_into_tiles(attention_heads.queries, window_size, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(attention_heads.keys, window_size, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(attention_heads.values, window_size, stream), stream);

  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(head_width));
  mx::array scores = mx::matmul(query_tiles, mx::swapaxes(key_band, -1, -2, stream), stream);
  scores = mx::multiply(scores, mx::array(score_scaling_factor), stream);
  const mx::array may_read =
      mx::logical_and(mx::expand_dims(band_pattern(window_size, stream), 0, stream),
                      present_key_columns(tile_count, window_size, stream), stream);
  // finfo.min, like the dense path, rather than -inf: it keeps w >= n bit-identical to softmax, whose
  // fallback masks the same way. No row is ever fully masked: column w + i of query row i is its own
  // key (or, in the ragged last tile, its zero padding slot) and is always present.
  const float masked_score_floor = static_cast<float>(mx::finfo(scores.dtype()).min);
  scores = mx::where(may_read, scores, mx::array(masked_score_floor), stream);
  mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream);
  weights = apply_dropout(weights, attention_dropout_probability, is_training, stream);

  const mx::array mixed_tiles = mx::matmul(weights, value_band, stream);
  const mx::array tile_aligned_tokens =
      mx::reshape(mixed_tiles, {batch_size, head_count, tile_count * window_size, head_width}, stream);
  return mx::slice(tile_aligned_tokens, {0, 0, 0, 0}, {batch_size, head_count, token_count, head_width}, stream);
}

mx::array banded_causal_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                  float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  // Every query already sees at most n keys, so a window of n or more changes nothing. Taking the
  // softmax mixer's own code here also makes w = 1024 on 1024-token blocks bit-identical to it.
  if (window_size >= attention_heads.queries.shape(2)) {
    return softmax_attention::causal_attention_over_heads(attention_heads, attention_dropout_probability, is_training,
                                                          stream);
  }
  return banded_tile_attention(attention_heads, window_size, attention_dropout_probability, is_training, stream);
}

}  // namespace mixbench::sliding_window_attention
