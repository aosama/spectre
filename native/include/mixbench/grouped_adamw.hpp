#pragma once

#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/adamw.hpp"
#include "mixbench/checkpoint.hpp"

namespace mixbench {

// One AdamW update where each trainable parameter has its own learning rate,
// which is how learning-rate groups (learning_rate_groups.hpp) reach the
// optimizer. Each parameter also has its own decoupled weight decay (a group can
// exempt new tensors such as feature maps or gate logits from the run's decay),
// still masked by parameter_uses_weight_decay for biases and norms. Moments missing
// from `moments` start at zero. Every updated tensor and moment is evaluated
// before returning, so the next step does not drag this step's graph along.
struct GroupedAdamWStep {
  std::vector<std::string> trainable_names;
  std::vector<float> learning_rates;   // one per trainable name
  std::vector<float> weight_decays;    // one per trainable name
  int adam_step_index = 1;             // 1 for the first update
  AdamWHyperparameters adam;
};

// Throws std::invalid_argument when names, rates, decays and gradients differ in count.
void apply_grouped_adamw(NamedParameters& parameters, OptimizerMoments& moments,
                         const std::vector<mlx::core::array>& gradients, const GroupedAdamWStep& step,
                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
