#pragma once

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// Inverse of a batch of unit lower-triangular matrices (..., n, n), by recursive block inversion:
//
//   [[T11, 0], [T21, T22]]^-1 = [[T11^-1, 0], [-T22^-1 T21 T11^-1, T22^-1]]
//
// Both diagonal halves of every matrix are inverted in one batched call, so a 64 x 64 matrix takes
// 6 levels of batched matmuls, all with a Metal path and a gradient. Not mx::linalg::inv or a
// triangular solve: MLX 0.32.5 has no GPU inverse ("Metal inversion NYI") and no gradient for it.
// Not Neumann doubling (I - L)(I + L^2)(I + L^4)...: with near-duplicate keys the powers of L have
// entries far larger than the inverse's, and float32 loses the inverse in their cancellation. Here
// every product involves only inverses of diagonal sub-blocks, which are themselves bounded.
//
// The diagonal is taken to be exactly 1 and is not read; callers pass I + (strictly lower part).
// Entry (i, j) depends only on rows <= i of the input (the upper blocks are exact zeros), so a
// change in a later row cannot move an earlier row of the inverse, not even by rounding.
// A size that is not a power of two is padded with identity rows and columns, then sliced back.
// Throws std::invalid_argument for an input of rank < 2 or a non-square trailing matrix.
mlx::core::array invert_unit_lower_triangular(const mlx::core::array& unit_lower,
                                              mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
