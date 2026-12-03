#pragma once

#include <mlx/mlx.h>

namespace mixbench::caracal {

// The same per-channel causal convolution as full_causal_convolution,
//
//   result[b, t, c] = sum_{j = 0}^{t} values[b, j, c] * kernels[b, t - j, c],
//
// computed directly in O(B * D * L^2): each channel's lower-triangular Toeplitz
// matrix is gathered from its kernel row and multiplied by its value row.
//
// Why it exists: it is exactly causal in float32, not only in exact arithmetic.
// Entries above the diagonal are exact zeros, and adding 0 * v_j leaves a sum
// unchanged, so result[:, t] is bit-for-bit independent of every input after t.
// The FFT path has no such guarantee, because irfft rounding is spread over all
// outputs. This is the reference the leakage probe compares against; it is too
// slow and memory-hungry for training at L = 1024.
// Throws std::invalid_argument for mismatched shapes or non-float32 inputs.
mlx::core::array direct_causal_convolution(const mlx::core::array& values, const mlx::core::array& kernels,
                                           mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
