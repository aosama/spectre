#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// input @ weight + bias, with weights stored (in, out) as everywhere in this
// codebase. One definition, so every projection agrees on the layout.
mlx::core::array affine(const mlx::core::array& input, const mlx::core::array& weight, const mlx::core::array& bias,
                        mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
