#include <cmath>
#include <stdexcept>

#include "mixbench/dropout.hpp"
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

// (batch, heads, tokens, head_width) -> (batch, heads, tiles, window, head_width), zero-padding the
// token axis up to a whole number of tiles. The padded keys are masked out and the padded queries'
// rows are sliced away, so the zeros never reach an output.
mx::array cut_into_tiles(const mx::array& head_states, int tile_count, int window_size, mx::StreamOrDevice stream) {
  const int batch_size = head_states.shape(0);
  const int head_count = head_states.shape(1);
  const int token_count = head_states.shape(2);
  const int head_width = head_states.shape(3);
  const mx::array padded =
      mx::pad(head_states, {{0, 0}, {0, 0}, {0, tile_count * window_size - token_count}, {0, 0}}, mx::array(0.0f),
              "constant", stream);
  return mx::reshape(padded, {batch_size, head_count, tile_count, window_size, head_width}, stream);
}

// For every tile, its own tokens preceded by the previous tile's: (batch, heads, tiles, 2 * window, head_width).
// The first tile's "previous tile" is zeros, which the mask treats as absent.
mx::array with_previous_tile(const mx::array& tiles, mx::StreamOrDevice stream) {
  const int batch_size = tiles.shape(0);
  const int head_count = tiles.shape(1);
  const int tile_count = tiles.shape(2);
  const int window_size = tiles.shape(3);
  const int head_width = tiles.shape(4);
  const mx::array absent_tile = mx::zeros({batch_size, head_count, 1, window_size, head_width}, tiles.dtype(), stream);
  if (tile_count == 1) {
    return mx::concatenate({absent_tile, tiles}, 3, stream);
  }
  const mx::array earlier_tiles =
      mx::slice(tiles, {0, 0, 0, 0, 0}, {batch_size, head_count, tile_count - 1, window_size, head_width}, stream);
  const mx::array previous_tiles = mx::concatenate({absent_tile, earlier_tiles}, 2, stream);
  return mx::concatenate({previous_tiles, tiles}, 3, stream);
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

}  // namespace

mx::array banded_tile_attention(const softmax_attention::AttentionHeads& heads, int window_size,
                                float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  const int token_count = heads.queries.shape(2);
  const int head_width = heads.queries.shape(3);
  const int tile_count = (token_count + window_size - 1) / window_size;
  const mx::array query_tiles = cut_into_tiles(heads.queries, tile_count, window_size, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(heads.keys, tile_count, window_size, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(heads.values, tile_count, window_size, stream), stream);

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
  mx::array scores = mx::matmul(query_tiles, mx::swapaxes(key_band, -1, -2, stream), stream);
  scores = mx::multiply(scores, mx::array(scale), stream);
  const mx::array may_read =
      mx::logical_and(mx::expand_dims(band_pattern(window_size, stream), 0, stream),
                      present_key_columns(tile_count, window_size, stream), stream);
  // finfo.min, like the dense path, rather than -inf: a fully masked padded row stays finite.
  const float lowest = static_cast<float>(mx::finfo(scores.dtype()).min);
  scores = mx::where(may_read, scores, mx::array(lowest), stream);
  mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream);
  weights = apply_dropout(weights, attention_dropout_probability, is_training, stream);

  const mx::array mixed_tiles = mx::matmul(weights, value_band, stream);
  const mx::array padded_tokens = mx::reshape(
      mixed_tiles, {heads.queries.shape(0), heads.queries.shape(1), tile_count * window_size, head_width}, stream);
  return mx::slice(padded_tokens, {0, 0, 0, 0},
                   {heads.queries.shape(0), heads.queries.shape(1), token_count, head_width}, stream);
}

mx::array banded_causal_attention(const softmax_attention::AttentionHeads& heads, int window_size,
                                  float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  // Every query already sees at most n keys, so a window of n or more changes nothing. Taking the
  // softmax mixer's own code here also makes w = 1024 on 1024-token blocks bit-identical to it.
  if (window_size >= heads.queries.shape(2)) {
    return softmax_attention::causal_attention_over_heads(heads, attention_dropout_probability, is_training, stream);
  }
  return banded_tile_attention(heads, window_size, attention_dropout_probability, is_training, stream);
}

}  // namespace mixbench::sliding_window_attention
