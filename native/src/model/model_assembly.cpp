#include "mixbench/model_assembly.hpp"

#include "mixbench/mixer_registry.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/transplant.hpp"

namespace mixbench {

ImportedGpt2 load_gpt2_with_mixer(const ExperimentConfig& experiment, const TokenMixer& mixer,
                                  mlx::core::StreamOrDevice stream) {
  const Gpt2SourceConfig& gpt2_source = require_gpt2_source(experiment);
  return transplant_mixers(load_named_parameters(gpt2_source.weights_path), gpt2_source.head_count, mixer, stream);
}

std::shared_ptr<const TokenMixer> mixer_for_experiment(const ExperimentConfig& experiment,
                                                       const std::string& mixer_name) {
  return make_token_mixer(mixer_name, experiment.method_sections);
}

}  // namespace mixbench
