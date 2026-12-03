#include "mixbench/log_linear_gated_deltanet/gated_delta_checkpoint_lift.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"

namespace mixbench::log_linear_gated_deltanet {

void add_level_mix_to_gated_delta_model(NamedParameters& parameters, const Gpt2Architecture& architecture,
                                        const LogLinearGatedDeltaSettings& settings, mlx::core::StreamOrDevice stream) {
  validate_log_linear_gated_delta_settings(settings);
  if (architecture.layer_count < 1 || architecture.head_count < 1) {
    throw std::invalid_argument("lifting needs a model with at least one block and one head");
  }
  for (int layer_index = 0; layer_index < architecture.layer_count; ++layer_index) {
    const std::string prefix = block_parameter_name(layer_index, "mixer.");
    // Shape-checks the seven E2 tensors, so a checkpoint of any other mixer is refused by name.
    gated_deltanet::read_gated_delta_parameters(parameters, prefix, architecture.d_model, architecture.head_count);
    add_level_mix_parameters(
        parameters, prefix,
        make_level_mix_parameters(architecture.d_model, architecture.head_count, level_count(settings), stream));
  }
}

std::filesystem::path lifted_checkpoint_path(const std::filesystem::path& gated_delta_checkpoint_path) {
  if (gated_delta_checkpoint_path.empty()) {
    throw std::invalid_argument("lifting needs the path of a Gated DeltaNet checkpoint");
  }
  std::filesystem::path lifted = gated_delta_checkpoint_path;
  lifted.replace_filename(gated_delta_checkpoint_path.stem().string() + ".log-linear" +
                          gated_delta_checkpoint_path.extension().string());
  return lifted;
}

}  // namespace mixbench::log_linear_gated_deltanet
