#pragma once

#include <mlx/mlx.h>

namespace mixbench::spectre {

// A complex tensor kept as two real tensors of equal shape.
//
// The gate does its arithmetic on the real and imaginary parts and only forms a
// complex array when the transform needs one. That keeps gradients of real
// parameters on plain real operations for as long as possible; complex-gradient
// conventions differ between frameworks (Issue #5, trap 14).
struct ComplexParts {
  mlx::core::array real;
  mlx::core::array imaginary;
};

// modReLU(z) = ReLU(|z| + b) * z / |z|, and exactly 0 when z = 0.
// magnitude_bias broadcasts against the parts (for example (F) or (H, 1, F)).
// Gradients are finite everywhere, including z = 0 (trap 5).
ComplexParts modrelu_parts(const mlx::core::array& real_part, const mlx::core::array& imaginary_part,
                           const mlx::core::array& magnitude_bias, mlx::core::StreamOrDevice stream = {});

// real + i * imaginary as complex64.
mlx::core::array make_complex(const mlx::core::array& real_part,
                              const mlx::core::array& imaginary_part,
                              mlx::core::StreamOrDevice stream = {});

// modReLU on a complex64 array.
mlx::core::array modrelu(const mlx::core::array& complex_values, const mlx::core::array& magnitude_bias,
                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::spectre
