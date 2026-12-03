#include "mixbench/generation_models.hpp"

#include <memory>
#include <utility>

#include "mixbench/checkpoint.hpp"
#include "mixbench/gpt2_weights.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/model_assembly.hpp"

namespace mx = mlx::core;

namespace mixbench {

MethodSections generation_method_sections(const MethodSections& top_level_sections,
                                          const MethodSections& model_sections) {
  MethodSections merged_sections = top_level_sections;
  for (const auto& [method_name, section_yaml] : model_sections) {
    merged_sections.insert_or_assign(method_name, section_yaml);
  }
  return merged_sections;
}

GenerationModel load_generation_model(const ExperimentConfig& experiment, const GenerationModelConfig& model_config,
                                      mx::StreamOrDevice stream) {
  const MethodSections method_sections =
      generation_method_sections(experiment.method_sections, model_config.method_sections);
  const std::shared_ptr<const TokenMixer> mixer = make_token_mixer(model_config.mixer_name, method_sections);
  if (model_config.checkpoint_path.empty()) {
    ImportedGpt2 imported = load_gpt2_with_mixer(experiment, *mixer, stream);
    return {{imported.architecture, mixer}, std::move(imported.parameters)};
  }
  // A checkpoint already holds the mixer's own tensors, so no transplant runs: the mixer only has to be
  // the class (and settings) the checkpoint was trained with, as in perplexity.cpp.
  TrainingCheckpoint checkpoint = load_training_checkpoint(model_config.checkpoint_path);
  const Gpt2Architecture architecture =
      read_gpt2_architecture(checkpoint.parameters, require_gpt2_source(experiment).head_count);
  return {{architecture, mixer}, std::move(checkpoint.parameters)};
}

}  // namespace mixbench
