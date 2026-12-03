#pragma once

#include <mlx/mlx.h>

#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// One model of a generation comparison, ready to run.
struct GenerationModel {
  Gpt2ModelSpec spec;
  NamedParameters parameters;
};

// The method settings one model is built with: the top-level `methods` sections, with each section the
// model's own `methods` block names replacing the top-level one of that name.
MethodSections generation_method_sections(const MethodSections& top_level_sections,
                                          const MethodSections& model_sections);

// Builds a model exactly as mixbench_eval does, so its text belongs to the model whose perplexity was
// reported: with an empty checkpoint path, the gpt2 section's Hugging Face weights transplanted to the
// mixer; otherwise the checkpoint's tensors as saved (a training checkpoint or a distillation
// `.stage-<name>` / `.latest` file), with the architecture read from them and gpt2.head_count.
GenerationModel load_generation_model(const ExperimentConfig& experiment, const GenerationModelConfig& model_config,
                                      mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
