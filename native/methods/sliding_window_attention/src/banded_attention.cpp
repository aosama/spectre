#include "mixbench/sliding_window_attention/banded_attention.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/dropout.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

struct TileGeometry {
  int batch_size;
  int head_count;
  int token_count;
  int head_width;
  int window_size;
  int tile_count;
};

void validate_span(int window_size, int sink_token_count) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("sink_token_count must be >= 0, got " + std::to_string(sink_token_count));
  }
}

TileGeometry make_tile_geometry(const softmax_attention::AttentionHeads& attention_heads, int window_size) {
  const int token_count = attention_heads.queries.shape(2);
  return TileGeometry{attention_heads.queries.shape(0), attention_heads.queries.shape(1), token_count,
                      attention_heads.queries.shape(3), window_size, tile_count_for(token_count, window_size)};
}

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

// (tiles, w, 2w): the band pattern with the first tile's padding columns removed.
mx::array band_may_read(const TileGeometry& geometry, mx::StreamOrDevice stream) {
  return mx::logical_and(mx::expand_dims(band_pattern(geometry.window_size, stream), 0, stream),
                         present_key_columns(geometry.tile_count, geometry.window_size, stream), stream);
}

// (tiles, w, s): sink key p is read through its sink column only once the band has let go of it,
// query - p >= w. Inside the band the band column already holds p, so this is what stops a key counting
// twice; and since w >= 1 it also implies p < query, so a query before the sinks run out sees no later sink.
// Built from absolute positions, so the ragged last tile needs no special case.
mx::array sink_may_read(const TileGeometry& geometry, int visible_sink_count, mx::StreamOrDevice stream) {
  const int window_size = geometry.window_size;
  const mx::array tile_start =
      mx::reshape(mx::multiply(mx::arange(geometry.tile_count, stream), mx::array(window_size), stream),
                  {geometry.tile_count, 1, 1}, stream);
  const mx::array query_position =
      mx::add(tile_start, mx::reshape(mx::arange(window_size, stream), {1, window_size, 1}, stream), stream);
  const mx::array sink_position = mx::reshape(mx::arange(visible_sink_count, stream), {1, 1, visible_sink_count}, stream);
  return mx::greater_equal(mx::subtract(query_position, sink_position, stream), mx::array(window_size), stream);
}

mx::array scaled_scores(const mx::array& query_tiles, const mx::array& key_columns, int head_width,
                        mx::StreamOrDevice stream) {
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(head_width));
  const mx::array scores = mx::matmul(query_tiles, mx::swapaxes(key_columns, -1, -2, stream), stream);
  return mx::multiply(scores, mx::array(score_scaling_factor), stream);
}

// finfo.min, like the dense path, rather than -inf: it keeps w >= n bit-identical to softmax, whose
// fallback masks the same way. No row is ever fully masked: column w + i of query row i is its own
// key (or, in the ragged last tile, its zero padding slot) and is always present.
mx::array masked_softmax_weights(const mx::array& scores, const mx::array& may_read,
                                 float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  const float masked_score_floor = static_cast<float>(mx::finfo(scores.dtype()).min);
  const mx::array kept_scores = mx::where(may_read, scores, mx::array(masked_score_floor), stream);
  const mx::array weights = mx::softmax(kept_scores, -1, /*precise=*/true, stream);
  return apply_dropout(weights, attention_dropout_probability, is_training, stream);
}

// (B, H, tokens, d) -> its first `visible_sink_count` rows as (B, H, 1, s, d), which matmul broadcasts
// over every tile without copying the sinks once per tile.
mx::array sink_rows(const mx::array& head_states, int visible_sink_count, mx::StreamOrDevice stream) {
  const mx::Shape sink_stop{head_states.shape(0), head_states.shape(1), visible_sink_count, head_states.shape(3)};
  return mx::expand_dims(mx::slice(head_states, {0, 0, 0, 0}, sink_stop, stream), 2, stream);
}

// One softmax over [sink columns | band columns]: the scores are concatenated, not the keys, so the
// sinks cost O(tiles * w * s) scores and are never copied into each tile's key band.
mx::array attend_with_sinks(const softmax_attention::AttentionHeads& attention_heads, const mx::array& query_tiles,
                            const mx::array& band_scores, const mx::array& value_band, const TileGeometry& geometry,
                            int sink_token_count, float attention_dropout_probability, bool is_training,
                            mx::StreamOrDevice stream) {
  const int visible_sink_count = std::min(sink_token_count, geometry.token_count);
  const mx::array sink_scores =
      scaled_scores(query_tiles, sink_rows(attention_heads.keys, visible_sink_count, stream), geometry.head_width, stream);
  const mx::array scores = mx::concatenate({sink_scores, band_scores}, -1, stream);
  const mx::array may_read = mx::concatenate(
      {sink_may_read(geometry, visible_sink_count, stream), band_may_read(geometry, stream)}, -1, stream);
  const mx::array weights =
      masked_softmax_weights(scores, may_read, attention_dropout_probability, is_training, stream);
  const std::vector<mx::array> sink_and_band_weights = mx::split(weights, mx::Shape{visible_sink_count}, -1, stream);
  const mx::array sink_mixed =
      mx::matmul(sink_and_band_weights[0], sink_rows(attention_heads.values, visible_sink_count, stream), stream);
  return mx::add(sink_mixed, mx::matmul(sink_and_band_weights[1], value_band, stream), stream);
}

mx::array merge_tiles_and_trim(const mx::array& mixed_tiles, const TileGeometry& geometry, mx::StreamOrDevice stream) {
  const mx::array tile_aligned_tokens = mx::reshape(
      mixed_tiles, {geometry.batch_size, geometry.head_count, geometry.tile_count * geometry.window_size,
                    geometry.head_width},
      stream);
  return mx::slice(tile_aligned_tokens, {0, 0, 0, 0},
                   {geometry.batch_size, geometry.head_count, geometry.token_count, geometry.head_width}, stream);
}

}  // namespace

mx::array banded_tile_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                int sink_token_count, float attention_dropout_probability, bool is_training,
                                mx::StreamOrDevice stream) {
  validate_span(window_size, sink_token_count);
  const TileGeometry geometry = make_tile_geometry(attention_heads, window_size);
  const mx::array query_tiles = cut_into_tiles(attention_heads.queries, window_size, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(attention_heads.keys, window_size, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(attention_heads.values, window_size, stream), stream);
  const mx::array band_scores = scaled_scores(query_tiles, key_band, geometry.head_width, stream);
  if (sink_token_count > 0) {
    return merge_tiles_and_trim(attend_with_sinks(attention_heads, query_tiles, band_scores, value_band, geometry,
                                                  sink_token_count, attention_dropout_probability, is_training, stream),
                                geometry, stream);
  }
  const mx::array weights = masked_softmax_weights(band_scores, band_may_read(geometry, stream),
                                                   attention_dropout_probability, is_training, stream);
  return merge_tiles_and_trim(mx::matmul(weights, value_band, stream), geometry, stream);
}

mx::array banded_causal_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                  int sink_token_count, float attention_dropout_probability, bool is_training,
                                  mx::StreamOrDevice stream) {
  validate_span(window_size, sink_token_count);
  // Query i sees [i - w + 1, i] and [0, s - 1], which covers [0, i] for every i < n exactly when
  // s >= n - w. Then nothing is dropped, and taking the softmax mixer's own code makes w = 1024 on
  // 1024-token blocks bit-identical to it, with or without sinks.
  // Widened so a huge configured sink count cannot overflow the sum.
  if (static_cast<long long>(window_size) + sink_token_count >= attention_heads.queries.shape(2)) {
    return softmax_attention::causal_attention_over_heads(attention_heads, attention_dropout_probability, is_training,
                                                          stream);
  }
  return banded_tile_attention(attention_heads, window_size, sink_token_count, attention_dropout_probability,
                               is_training, stream);
}

}  // namespace mixbench::sliding_window_attention
