#include "mixbench/grouped_adamw.hpp"

#include <stdexcept>

#include "mixbench/parameter_roles.hpp"

namespace mx = mlx::core;

namespace mixbench {

void apply_grouped_adamw(NamedParameters& parameters, OptimizerMoments& moments, const std::vector<mx::array>& gradients,
                         const GroupedAdamWStep& step, mx::StreamOrDevice stream) {
  const std::size_t trainable_count = step.trainable_names.size();
  if (step.learning_rates.size() != trainable_count || step.weight_decays.size() != trainable_count ||
      gradients.size() != trainable_count) {
    throw std::invalid_argument(
        "grouped AdamW needs one learning rate, weight decay and gradient per trainable parameter");
  }
  std::vector<mx::array> updated_tensors;
  for (std::size_t parameter_index = 0; parameter_index < step.trainable_names.size(); ++parameter_index) {
    const std::string& parameter_name = step.trainable_names[parameter_index];
    const mx::array& parameter = parameters.at(parameter_name);
    if (!moments.by_name.contains(parameter_name)) {
      moments.by_name.insert_or_assign(parameter_name, zero_adam_moment(parameter, stream));
    }
    const float decay =
        parameter_uses_weight_decay(parameter_name, parameter) ? step.weight_decays[parameter_index] : 0.0f;
    parameters.insert_or_assign(
        parameter_name,
        adamw_update(parameter, gradients[parameter_index], moments.by_name.at(parameter_name), step.adam_step_index,
                     step.learning_rates[parameter_index], decay, step.adam, stream));
    updated_tensors.push_back(parameters.at(parameter_name));
    updated_tensors.push_back(moments.by_name.at(parameter_name).first_moment);
    updated_tensors.push_back(moments.by_name.at(parameter_name).second_moment);
  }
  mx::eval(updated_tensors);
}

}  // namespace mixbench
