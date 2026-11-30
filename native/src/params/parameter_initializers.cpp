#include "mixbench/parameter_initializers.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

mx::array fan_in_uniform(const mx::Shape& shape, int fan_in, unsigned seed, mx::StreamOrDevice stream) {
  if (fan_in < 1) {
    throw std::invalid_argument("fan_in must be >= 1, got " + std::to_string(fan_in));
  }
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  return mx::random::uniform(-bound, bound, shape, mx::float32, mx::random::key(seed), stream);
}

mx::array xavier_uniform(const mx::Shape& shape, int fan_in, int fan_out, unsigned seed, mx::StreamOrDevice stream) {
  if (fan_in < 1 || fan_out < 1) {
    throw std::invalid_argument("fan_in and fan_out must be >= 1");
  }
  const float bound = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
  return mx::random::uniform(-bound, bound, shape, mx::float32, mx::random::key(seed), stream);
}

}  // namespace mixbench
