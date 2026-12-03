#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "mixbench/checkpoint.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/learning_rate_groups.hpp"
#include "mixbench/progress_reporter.hpp"

namespace mixbench {

struct OptimizerStepRequest {
  Gpt2ModelSpec spec;
  Gpt2ForwardOptions forward_options;
  // Which tensors train and at what multiple of learning_rate; mixer only by default.
  std::vector<ScaledLearningRateGroup> learning_rate_groups = default_scaled_learning_rate_groups(false);
  float learning_rate = 0;
  float weight_decay = 0;
  float gradient_clip_norm = 1;
  int adam_step_index = 1;
  AdamWHyperparameters adam;
};

struct OptimizerStepOutcome {
  float mean_loss = 0;
};

// Where a multi-micro-step update is in the run. reporter may be null; tests
// pass null so a closed-form step stays quiet. Micro updates must not carry a loss.
struct StepProgress {
  ProgressReporter* reporter = nullptr;
  int completed_steps = 0;
  int total_steps = 0;
  int epoch = 0;
};

// Detail lines for the heartbeat. The micro line has no loss: a partial
// accumulation is not the batch loss (Issue #7).
std::string training_micro_detail(int micro_number, int micro_count, int completed_steps, int total_steps, int epoch);
std::string training_step_detail(int completed_steps, int total_steps, int epoch, float mean_loss);

// One AdamW update over token_batches. Each batch is already a micro-batch.
// Gradients are averaged across the batches, clipped once, then applied.
// adam_step_index is 1 for the first update. The schedule's step is separate
// and already folded into learning_rate.
OptimizerStepOutcome one_optimizer_step(NamedParameters& parameters, OptimizerMoments& moments,
                                        const std::vector<mlx::core::array>& token_batches,
                                        const OptimizerStepRequest& request, const StepProgress& progress = {},
                                        mlx::core::StreamOrDevice stream = {});

struct TrainingReport {
  int completed_steps = 0;
  double best_validation_loss = 0;
  std::string stop_reason;
};

// Applies the compute section (default device and matmul precision) before
// loading weights. Dropout is the configured rate on every training step,
// including the first epoch. The latest checkpoint is written after an epoch's
// validation, so resuming from it never skips that validation.
TrainingReport run_training(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
