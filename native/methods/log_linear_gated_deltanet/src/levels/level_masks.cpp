#include "mixbench/log_linear_gated_deltanet/level_masks.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

// (C, C) booleans, row i >= column j.
mx::array on_or_below_diagonal(int chunk_length, mx::StreamOrDevice stream) {
  const mx::array row_index = mx::reshape(mx::arange(chunk_length, stream), {chunk_length, 1}, stream);
  const mx::array column_index = mx::reshape(mx::arange(chunk_length, stream), {1, chunk_length}, stream);
  return mx::greater_equal(row_index, column_index, stream);
}

}  // namespace

mx::array intra_chunk_level_index(int chunk_length, mx::StreamOrDevice stream) {
  if (chunk_length < 1) {
    throw std::invalid_argument("an intra-chunk level index needs a chunk of at least one token");
  }
  std::vector<std::int32_t> levels(static_cast<std::size_t>(chunk_length) * chunk_length, 0);
  for (int row = 0; row < chunk_length; ++row) {
    for (int column = 0; column <= row; ++column) {
      levels[static_cast<std::size_t>(row) * chunk_length + column] = fenwick_level(row, column);
    }
  }
  return mx::copy(mx::array(levels.begin(), {chunk_length, chunk_length}, mx::int32), stream);
}

mx::array intra_chunk_level_weights(const mx::array& level_weight_tiles, mx::StreamOrDevice stream) {
  if (level_weight_tiles.ndim() != 5) {
    throw std::invalid_argument("intra_chunk_level_weights expects (B, H, n, C, L) level weights");
  }
  const mx::Shape& tile_shape = level_weight_tiles.shape();
  const int chunk_length = tile_shape[3];
  if (tile_shape[4] < level_count_for_length(chunk_length)) {
    throw std::invalid_argument("a chunk of " + std::to_string(chunk_length) + " tokens needs " +
                                std::to_string(level_count_for_length(chunk_length)) + " levels, got " +
                                std::to_string(tile_shape[4]));
  }
  const mx::array level_index = mx::broadcast_to(
      mx::reshape(intra_chunk_level_index(chunk_length, stream), {1, 1, 1, chunk_length, chunk_length}, stream),
      {tile_shape[0], tile_shape[1], tile_shape[2], chunk_length, chunk_length}, stream);
  // A gather, not a sum of per-level masks times lambda: the weight comes out bit-equal to lambda,
  // and memory stays at one C x C matrix per chunk instead of one per level.
  const mx::array gathered = mx::take_along_axis(level_weight_tiles, level_index, -1, stream);
  return mx::where(on_or_below_diagonal(chunk_length, stream), gathered, mx::array(0.0f), stream);
}

}  // namespace mixbench::log_linear_gated_deltanet
