#pragma once

#include <string>
#include <vector>

#include "mixbench/distillation_config.hpp"
#include "mixbench/grouped_adamw.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

// A stage's learning-rate groups turned into one grouped AdamW step.
struct StageOptimizerStep {
  GroupedAdamWStep adamw;
  std::vector<std::string> group_names;        // for the log
  std::vector<double> group_learning_rates;    // this step's rate per group
};

// The group's rate is the stage schedule (linear warmup, then cosine from peak
// to floor over the stage) at stage_step_index, 0-based. The Adam step index
// restarts at 1 with each stage, because each stage starts fresh moments. The
// decay is the group's override or the stage's weight_decay. Throws what
// assign_parameter_groups throws for a selector that matches nothing.
StageOptimizerStep stage_optimizer_step(const NamedParameters& student, const DistillationStageConfig& stage,
                                        int stage_step_index, int stage_step_count);

}  // namespace mixbench
