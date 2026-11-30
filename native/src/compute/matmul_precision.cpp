#include "mixbench/matmul_precision.hpp"

#include <stdexcept>

#include <mlx/config.h>

namespace mixbench {

namespace {

// MLX reads this key on every GPU matmul dispatch; updating it from code keeps
// the choice in the experiment YAML instead of a process environment variable.
constexpr const char* kMlxTensorFloat32Key = "MLX_ENABLE_TF32";

// MLX enables TF32 unless told otherwise, so an unset key means TensorFloat32.
constexpr int kMlxTensorFloat32Default = 1;

}  // namespace

void apply_matmul_precision(MatmulPrecision precision) {
  switch (precision) {
    case MatmulPrecision::Float32:
      mlx::core::config::update(kMlxTensorFloat32Key, 0);
      return;
    case MatmulPrecision::TensorFloat32:
      mlx::core::config::update(kMlxTensorFloat32Key, 1);
      return;
  }
  throw std::invalid_argument("unknown matmul precision");
}

MatmulPrecision current_matmul_precision() {
  const bool is_tensor_float32_enabled =
      mlx::core::config::get(kMlxTensorFloat32Key, kMlxTensorFloat32Default) != 0;
  return is_tensor_float32_enabled ? MatmulPrecision::TensorFloat32 : MatmulPrecision::Float32;
}

}  // namespace mixbench
