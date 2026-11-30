#include "mixbench/activations.hpp"

#include <cmath>

namespace mx = mlx::core;

namespace mixbench {

mx::array gelu_tanh(const mx::array& activations, mx::StreamOrDevice stream) {
  const float sqrt_two_over_pi = std::sqrt(2.0f / static_cast<float>(M_PI));
  const mx::array cubed = mx::multiply(activations, mx::square(activations, stream), stream);
  const mx::array inner = mx::multiply(
      mx::array(sqrt_two_over_pi),
      mx::add(activations, mx::multiply(mx::array(0.044715f), cubed, stream), stream), stream);
  const mx::array half_activations = mx::multiply(mx::array(0.5f), activations, stream);
  return mx::multiply(half_activations, mx::add(mx::array(1.0f), mx::tanh(inner, stream), stream), stream);
}

}  // namespace mixbench
