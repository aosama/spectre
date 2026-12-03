#include "mixbench/gradient_accumulation.hpp"

namespace mx = mlx::core;

namespace mixbench {

NamedParameters frozen_parameters(const NamedParameters& parameters, const std::vector<std::string>& trainable_names) {
  NamedParameters frozen = parameters;
  for (const std::string& parameter_name : trainable_names) {
    frozen.erase(parameter_name);
  }
  return frozen;
}

std::vector<mx::array> trainable_values(const NamedParameters& parameters,
                                        const std::vector<std::string>& trainable_names) {
  std::vector<mx::array> values;
  values.reserve(trainable_names.size());
  for (const std::string& parameter_name : trainable_names) {
    values.push_back(parameters.at(parameter_name));
  }
  return values;
}

void add_scaled_gradient(std::vector<mx::array>& accumulated, const std::vector<mx::array>& gradients, float divisor,
                         mx::StreamOrDevice stream) {
  if (accumulated.empty()) {
    accumulated.reserve(gradients.size());
    for (const mx::array& gradient : gradients) {
      accumulated.push_back(mx::divide(gradient, mx::array(divisor), stream));
    }
    return;
  }
  for (std::size_t gradient_index = 0; gradient_index < accumulated.size(); ++gradient_index) {
    const mx::array micro_batch_share = mx::divide(gradients[gradient_index], mx::array(divisor), stream);
    accumulated[gradient_index] = mx::add(accumulated[gradient_index], micro_batch_share, stream);
  }
}

float read_scalar_float(const mx::array& scalar) {
  mx::array scalar_value = scalar;
  mx::eval(scalar_value);
  return scalar_value.item<float>();
}

}  // namespace mixbench
