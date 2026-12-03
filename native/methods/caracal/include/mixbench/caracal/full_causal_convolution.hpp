#pragma once

#include <mlx/mlx.h>

namespace mixbench::caracal {

// The FFT length at which a causal convolution of two length-L signals is exact:
// next_power_of_two(2L - 1). The linear convolution has 2L - 1 taps and a
// circular one of length n folds tap k >= n back onto tap k - n, so any n below
// 2L - 1 corrupts the early outputs; any n at or above it gives the same answer.
// Throws std::invalid_argument for sequence_length < 1.
int exact_fft_length(int sequence_length);

// Per-channel causal convolution with a full-length kernel per channel and per
// sequence (Caracal's mixing step):
//
//   result[b, t, c] = sum_{j = 0}^{t} values[b, j, c] * kernels[b, t - j, c]
//
// values and kernels are both (B, L, D) float32; the result is (B, L, D).
// Unlike chunked_causal_convolution (SPECTRE), whose kernel is shared across
// features and fixed per chunk, here the kernel itself is a function of the
// input, so every (batch, channel) pair carries its own length-L kernel.
// Cost is O(B * D * L log L). Throws std::invalid_argument for mismatched
// shapes or non-float32 inputs.
mlx::core::array full_causal_convolution(const mlx::core::array& values, const mlx::core::array& kernels,
                                         mlx::core::StreamOrDevice stream = {});

// Same, with an explicit FFT length. Lengths below exact_fft_length(L) wrap the
// tail of the convolution onto the first outputs and are wrong; they are
// accepted (down to L) only so tests can demonstrate that wrap-around. The mixer
// always uses the overload above. Throws std::invalid_argument when
// fft_length < L, because the transform would then truncate the signal itself.
mlx::core::array full_causal_convolution(const mlx::core::array& values, const mlx::core::array& kernels,
                                         int fft_length, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
