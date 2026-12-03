#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"

#include <stdexcept>

#include "mixbench/fft_length.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

// The (rows, columns) block of every matrix of a (..., n, n) batch.
mx::array trailing_block(const mx::array& matrices, int row_start, int row_stop, int column_start, int column_stop,
                         mx::StreamOrDevice stream) {
  mx::Shape starts(matrices.ndim(), 0);
  mx::Shape stops = matrices.shape();
  starts[matrices.ndim() - 2] = row_start;
  stops[matrices.ndim() - 2] = row_stop;
  starts[matrices.ndim() - 1] = column_start;
  stops[matrices.ndim() - 1] = column_stop;
  return mx::slice(matrices, starts, stops, stream);
}

mx::array leading_entry(const mx::array& stacked, int entry_index, mx::StreamOrDevice stream) {
  mx::Shape starts(stacked.ndim(), 0);
  mx::Shape stops = stacked.shape();
  starts[0] = entry_index;
  stops[0] = entry_index + 1;
  return mx::squeeze(mx::slice(stacked, starts, stops, stream), 0, stream);
}

// size is a power of two. The two diagonal halves are stacked on a new leading axis so each
// recursion level is one batched call, whatever the depth.
mx::array invert_power_of_two(const mx::array& unit_lower, int size, mx::StreamOrDevice stream) {
  if (size == 1) {
    return mx::ones_like(unit_lower, stream);
  }
  const int half = size / 2;
  const mx::array upper_left = trailing_block(unit_lower, 0, half, 0, half, stream);
  const mx::array lower_left = trailing_block(unit_lower, half, size, 0, half, stream);
  const mx::array lower_right = trailing_block(unit_lower, half, size, half, size, stream);
  const mx::array inverted_halves = invert_power_of_two(mx::stack({upper_left, lower_right}, 0, stream), half, stream);
  const mx::array upper_left_inverse = leading_entry(inverted_halves, 0, stream);
  const mx::array lower_right_inverse = leading_entry(inverted_halves, 1, stream);
  const mx::array coupling_inverse = mx::negative(
      mx::matmul(mx::matmul(lower_right_inverse, lower_left, stream), upper_left_inverse, stream), stream);
  const mx::array top_rows =
      mx::concatenate({upper_left_inverse, mx::zeros_like(upper_left_inverse, stream)}, -1, stream);
  const mx::array bottom_rows = mx::concatenate({coupling_inverse, lower_right_inverse}, -1, stream);
  return mx::concatenate({top_rows, bottom_rows}, -2, stream);
}

}  // namespace

mx::array invert_unit_lower_triangular(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  if (unit_lower.ndim() < 2 || unit_lower.shape(-1) != unit_lower.shape(-2)) {
    throw std::invalid_argument("invert_unit_lower_triangular expects (..., n, n) matrices");
  }
  const int size = unit_lower.shape(-1);
  const int padded_size = next_power_of_two(size);
  if (padded_size == size) {
    return invert_power_of_two(unit_lower, size, stream);
  }
  // Identity padding keeps the padded matrix block diagonal, diag(T, I), whose inverse is
  // diag(T^-1, I): the leading block is exactly the inverse asked for. The padded diagonal is
  // never read, so zero padding is enough.
  const int padding = padded_size - size;
  const int rank = unit_lower.ndim();
  const mx::array padded =
      mx::pad(unit_lower, {rank - 2, rank - 1}, {0, 0}, {padding, padding}, mx::array(0.0f), "constant", stream);
  return trailing_block(invert_power_of_two(padded, padded_size, stream), 0, size, 0, size, stream);
}

}  // namespace mixbench::gated_deltanet
