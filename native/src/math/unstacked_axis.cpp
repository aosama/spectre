#include "mixbench/unstacked_axis.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

namespace {

// MLX 0.32.5 (ops.cpp, split) builds the multi-output Split primitive only for fewer than 10 cut points (at most 10 pieces);
// from 11 pieces up it returns one Slice per piece, whose VJP is the full-size scatter this helper
// avoids. 9 keeps one piece of margin below that limit.
constexpr int kWidestSplitPrimitivePieceCount = 9;

int normalized_axis(const mx::array& stacked, int axis) {
  const int rank = static_cast<int>(stacked.ndim());
  const int non_negative_axis = axis < 0 ? axis + rank : axis;
  if (non_negative_axis < 0 || non_negative_axis >= rank) {
    throw std::invalid_argument("unstack_along_axis: axis " + std::to_string(axis) + " is outside rank " +
                                std::to_string(rank));
  }
  return non_negative_axis;
}

// Evenly spaced, strictly increasing cut points inside (0, extent): extent >= piece_count makes every
// step extent / piece_count >= 1, which is what mx::split needs to emit a Split node.
mx::Shape even_cut_points(int extent, int piece_count) {
  mx::Shape cut_points;
  for (int piece_index = 1; piece_index < piece_count; ++piece_index) {
    cut_points.push_back(static_cast<int>(static_cast<std::int64_t>(extent) * piece_index / piece_count));
  }
  return cut_points;
}

void append_unstacked(const mx::array& stacked, int axis, std::vector<mx::array>& slices, mx::StreamOrDevice stream) {
  const int extent = stacked.shape(axis);
  if (extent == 1) {
    slices.push_back(mx::squeeze(stacked, axis, stream));
    return;
  }
  const int piece_count = std::min(extent, kWidestSplitPrimitivePieceCount);
  for (const mx::array& piece : mx::split(stacked, even_cut_points(extent, piece_count), axis, stream)) {
    append_unstacked(piece, axis, slices, stream);
  }
}

}  // namespace

std::vector<mx::array> unstack_along_axis(const mx::array& stacked, int axis, mx::StreamOrDevice stream) {
  const int split_axis = normalized_axis(stacked, axis);
  std::vector<mx::array> slices;
  if (stacked.shape(split_axis) == 0) {
    return slices;
  }
  slices.reserve(static_cast<std::size_t>(stacked.shape(split_axis)));
  append_unstacked(stacked, split_axis, slices, stream);
  return slices;
}

}  // namespace mixbench
