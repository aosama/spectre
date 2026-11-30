#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// GELU, tanh approximation (Hendrycks and Gimpel). Both the spectral gate MLP
// and GPT-2's MLP use this form, so it lives apart from either of them.
mlx::core::array gelu_tanh(const mlx::core::array& activations, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
