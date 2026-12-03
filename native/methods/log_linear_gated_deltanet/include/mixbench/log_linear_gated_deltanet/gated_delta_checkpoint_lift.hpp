#pragma once

#include <filesystem>

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_settings.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench::log_linear_gated_deltanet {

// E3 starts from a converted E2 model (#29). The distillation and evaluation loaders take a
// checkpoint's tensors as they are and never transplant, so an E2 checkpoint lacks the lambda
// projection E3 reads. Lifting adds it to every block at its initial value (W = 0, lambda = 1), which
// leaves the model's function unchanged: the lifted model is the E2 model.

// Adds the lambda projection to every block of a Gated DeltaNet model. Throws std::invalid_argument
// when a block lacks (or misshapes) E2's gate tensors or already has a lambda projection.
void add_level_mix_to_gated_delta_model(NamedParameters& parameters, const Gpt2Architecture& architecture,
                                        const LogLinearGatedDeltaSettings& settings,
                                        mlx::core::StreamOrDevice stream = {});

// Where the lifted copy of an E2 checkpoint is written: beside it, ".log-linear" before the
// extension (checkpoints/e2-gated-delta.stage-C.safetensors ->
// checkpoints/e2-gated-delta.stage-C.log-linear.safetensors).
std::filesystem::path lifted_checkpoint_path(const std::filesystem::path& gated_delta_checkpoint_path);

}  // namespace mixbench::log_linear_gated_deltanet
