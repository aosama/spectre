#include "spectre/model_assembly.hpp"

#include <stdexcept>

#include "spectre/parameter_io.hpp"
#include "spectre/transplant.hpp"

namespace spectre {

namespace {

const SpectreLayerConfig& require_spectre_layer(const ExperimentConfig& experiment) {
  if (!experiment.spectre_layer) {
    throw std::invalid_argument("the spectre mixer requires a spectre_layer section");
  }
  return *experiment.spectre_layer;
}

}  // namespace

ImportedGpt2 load_gpt2_for_mixer(const ExperimentConfig& experiment, MixerChoice mixer, bool chunk0_initialization,
                                 mlx::core::StreamOrDevice stream) {
  const Gpt2SourceConfig& gpt2_source = require_gpt2_source(experiment);
  const NamedParameters hugging_face = load_named_parameters(gpt2_source.weights_path);
  if (mixer == MixerChoice::Spectre) {
    return transplant_spectre_mixers(hugging_face, gpt2_source.head_count, require_spectre_layer(experiment),
                                     chunk0_initialization, stream);
  }
  return import_hugging_face_gpt2(hugging_face, gpt2_source.head_count, stream);
}

Gpt2ModelSpec gpt2_spec_for_mixer(const Gpt2Architecture& architecture, const ExperimentConfig& experiment,
                                  MixerChoice mixer) {
  Gpt2ModelSpec spec;
  spec.architecture = architecture;
  if (mixer == MixerChoice::SoftmaxAttention) {
    spec.mixer = Gpt2MixerKind::SoftmaxAttention;
    return spec;
  }
  spec.mixer = Gpt2MixerKind::Spectre;
  spec.spectre_layer = require_spectre_layer(experiment);
  return spec;
}

}  // namespace spectre
