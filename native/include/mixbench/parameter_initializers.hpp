#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Uniform on +-1/sqrt(fan_in): PyTorch's nn.Linear default for weights and
// biases, which the Python reference layers were initialized with.
mlx::core::array fan_in_uniform(const mlx::core::Shape& shape, int fan_in, unsigned seed,
                                mlx::core::StreamOrDevice stream = {});

// Both throw std::invalid_argument for a fan below 1, which has no finite bound.
// Uniform on +-sqrt(6 / (fan_in + fan_out)): Xavier/Glorot, used for the q/v projections.
mlx::core::array xavier_uniform(const mlx::core::Shape& shape, int fan_in, int fan_out, unsigned seed,
                                mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
