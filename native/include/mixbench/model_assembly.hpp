#pragma once

#include <memory>
#include <string>

#include <mlx/mlx.h>

#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// Builds the GPT-2 a run asks for, so training and evaluation assemble the model
// the same way: Hugging Face weights from the gpt2 section, with every block's
// attention replaced by `mixer` (TokenMixer::transplant_block).
ImportedGpt2 load_gpt2_with_mixer(const ExperimentConfig& experiment, const TokenMixer& mixer,
                                  mlx::core::StreamOrDevice stream = {});

// The registered mixer `mixer_name`, configured from the experiment's methods
// section. Throws std::invalid_argument for an unknown name or bad settings.
std::shared_ptr<const TokenMixer> mixer_for_experiment(const ExperimentConfig& experiment,
                                                       const std::string& mixer_name);

}  // namespace mixbench
