#include "mixbench/affine.hpp"

namespace mx = mlx::core;

namespace mixbench {

mx::array affine(const mx::array& input, const mx::array& weight, const mx::array& bias, mx::StreamOrDevice stream) {
  return mx::add(mx::matmul(input, weight, stream), bias, stream);
}

}  // namespace mixbench
