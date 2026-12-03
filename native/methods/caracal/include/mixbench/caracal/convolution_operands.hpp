#pragma once

#include <mlx/mlx.h>

namespace mixbench::caracal {

// The operand rules every Caracal causal convolution shares: values and kernels
// are both (B, L, D) float32 with L >= 1. Kept in one place so the FFT, direct
// and blocked paths cannot drift apart in what they accept.
// Throws std::invalid_argument describing the first violated rule.
void validate_convolution_operands(const mlx::core::array& values, const mlx::core::array& kernels);

}  // namespace mixbench::caracal
