#pragma once

#include <mlx/mlx.h>

namespace mixbench::caracal {

// The same per-channel causal convolution as full_causal_convolution,
//
//   result[b, t, c] = sum_{j = 0}^{t} values[b, j, c] * kernels[b, t - j, c],
//
// but computed so that float32 rounding is causal too: every FFT that writes
// output t reads only inputs at positions <= t, so result[:, :t + 1] is
// bit-for-bit independent of every input after t.
//
// Why: one FFT of the whole sequence spreads its rounding error (about float32
// epsilon times the largest |r|) over every output. Caracal's r grows with t,
// so on GPT-2 the last tokens moved the first 256 outputs by ~1e-4 per layer and
// past logits by up to 0.097: a measured "leak" with no causal path behind it.
//
// How: the pairs (j, k) with j + k = t are tiled by squares, as in online
// ("relaxed") multiplication. Band q (s = 2^q) holds the pairs whose smaller
// index lies in [s - 1, 2s - 1); it is two products of a fixed length-s segment
// with length-s blocks of the other signal, each an FFT of length 2s whose
// lowest output index equals its highest input index. Cost O(B * D * L log^2 L)
// instead of O(B * D * L log L), with about the same memory.
// Throws std::invalid_argument for mismatched shapes or non-float32 inputs.
mlx::core::array blocked_causal_convolution(const mlx::core::array& values, const mlx::core::array& kernels,
                                            mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
