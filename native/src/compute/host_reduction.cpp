#include "mixbench/host_reduction.hpp"

namespace mx = mlx::core;

namespace mixbench {

double host_sum(const mx::array& values, mx::StreamOrDevice stream) {
  mx::array float_values = mx::contiguous(mx::astype(values, mx::float32, stream), false, stream);
  mx::eval(float_values);
  const float* host_values = float_values.data<float>();
  double sum_of_values = 0.0;
  for (std::size_t value_index = 0; value_index < float_values.size(); ++value_index) {
    sum_of_values += static_cast<double>(host_values[value_index]);
  }
  return sum_of_values;
}

}  // namespace mixbench
