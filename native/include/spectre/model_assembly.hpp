#pragma once

#include <mlx/mlx.h>

#include "spectre/experiment_config.hpp"
#include "spectre/gpt2_model.hpp"

namespace spectre {

// Builds the GPT-2 a run asks for, so training and evaluation assemble the
// model the same way. Hugging Face weights are loaded from the gpt2 section;
// with the SPECTRE mixer the attention blocks are transplanted (optionally with
// the R11 chunk-0 gate initialization). Throws std::invalid_argument when the
// SPECTRE mixer is chosen without a spectre_layer section.
ImportedGpt2 load_gpt2_for_mixer(const ExperimentConfig& experiment, MixerChoice mixer, bool chunk0_initialization,
                                 mlx::core::StreamOrDevice stream = {});

// The forward spec for an already-loaded model and a mixer choice.
// Throws std::invalid_argument when the SPECTRE mixer has no spectre_layer section.
Gpt2ModelSpec gpt2_spec_for_mixer(const Gpt2Architecture& architecture, const ExperimentConfig& experiment,
                                  MixerChoice mixer);

}  // namespace spectre
