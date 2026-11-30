#include "mixbench/parameter_roles.hpp"

#include <stdexcept>

namespace mixbench {

namespace {

// Co-training moves the pretrained backbone 30x slower than the new mixer: the
// Python recipe's backbone peak is 1e-5 against the mixer's 3e-4. A faster
// backbone forgets its pretraining before the transplanted mixer has adapted.
constexpr float kBackboneLearningRateScale = 1.0f / 30.0f;

bool ends_with(const std::string& parameter_name, const std::string& suffix) {
  return parameter_name.size() >= suffix.size() &&
         parameter_name.compare(parameter_name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

bool is_mixer_parameter(const std::string& parameter_name) {
  return parameter_name.find(".mixer.") != std::string::npos;
}

bool parameter_uses_weight_decay(const std::string& parameter_name, const mlx::core::array& parameter) {
  if (parameter.ndim() < 2 || ends_with(parameter_name, "_bias")) {
    return false;
  }
  if (parameter_name.find("layer_norm") != std::string::npos || parameter_name.find("ln_") != std::string::npos) {
    return false;
  }
  return true;
}

float parameter_learning_rate_scale(const std::string& parameter_name, bool cotraining) {
  if (is_mixer_parameter(parameter_name)) {
    return 1.0f;
  }
  if (!cotraining) {
    throw std::invalid_argument("frozen backbone parameter has no learning rate: " + parameter_name);
  }
  return kBackboneLearningRateScale;
}

std::vector<std::string> trainable_parameter_names(const NamedParameters& parameters, bool cotraining) {
  std::vector<std::string> names;
  for (const auto& [parameter_name, parameter] : parameters) {
    if (cotraining || is_mixer_parameter(parameter_name)) {
      names.push_back(parameter_name);
    }
  }
  if (names.empty()) {
    throw std::invalid_argument("the model has no trainable parameters");
  }
  return names;
}

}  // namespace mixbench
