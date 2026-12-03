#pragma once

#include <mlx/mlx.h>

#include "mixbench/distillation_config.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// A model as distillation uses it: how to run it and its tensors.
struct DistillationModel {
  Gpt2ModelSpec spec;
  NamedParameters parameters;
};

struct DistillationModels {
  DistillationModel teacher;
  DistillationModel student;
};

// The teacher (pretrained GPT-2, or a softmax checkpoint) and the student.
// Without a student checkpoint the student is the teacher's own tensors with
// every block transplanted to the student mixer, so the two share the backbone
// tensors by handle (Issue #26, D1) until a stage trains the student's copy,
// and the student's projections start from the teacher it is distilled from.
// Every tensor is evaluated on `stream` before returning.
DistillationModels load_distillation_models(const ExperimentConfig& experiment, const DistillationConfig& distillation,
                                            mlx::core::StreamOrDevice stream = {});

// E0.2's re-learned mixer: every blocks.*.mixer.* tensor of rank >= 2 is redrawn
// from N(0, standard_deviation) and every lower-rank one set to zero, GPT-2's
// own initialization. Deterministic in seed. Throws std::invalid_argument for a
// non-positive standard deviation or a model without mixer tensors.
void reinitialize_mixer_parameters(NamedParameters& parameters, double standard_deviation, int seed,
                                   mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
