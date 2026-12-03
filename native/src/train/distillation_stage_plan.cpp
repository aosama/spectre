#include "mixbench/distillation_stage_plan.hpp"

#include <limits>
#include <stdexcept>

namespace mixbench {

int stage_step_count(const DistillationStageConfig& stage, std::int64_t tokens_per_step) {
  if (tokens_per_step <= 0) {
    throw std::invalid_argument("tokens per step must be positive");
  }
  if (stage.budget_steps > 0) {
    return stage.budget_steps;
  }
  const std::int64_t step_count = (stage.budget_tokens + tokens_per_step - 1) / tokens_per_step;
  if (step_count < 1 || step_count > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("stage '" + stage.name + "' token budget gives an unusable step count");
  }
  return static_cast<int>(step_count);
}

DistillationPlan plan_distillation(const DistillationConfig& distillation, int block_length) {
  if (block_length < 2) {
    throw std::invalid_argument("distillation needs token blocks of length >= 2");
  }
  DistillationPlan plan;
  plan.tokens_per_step = static_cast<std::int64_t>(distillation.micro_batch) * distillation.accumulation_steps *
                         static_cast<std::int64_t>(block_length);
  for (std::size_t config_index = 0; config_index < distillation.stages.size(); ++config_index) {
    const DistillationStageConfig& stage = distillation.stages[config_index];
    if (!stage.enabled) {
      continue;
    }
    const int step_count = stage_step_count(stage, plan.tokens_per_step);
    if (plan.total_steps > std::numeric_limits<int>::max() - step_count) {
      throw std::invalid_argument("distillation stages add up to more steps than an int holds");
    }
    plan.stages.push_back(PlannedStage{config_index, stage.name, plan.total_steps, step_count});
    plan.total_steps += step_count;
  }
  if (plan.stages.empty()) {
    throw std::invalid_argument("distillation needs at least one enabled stage");
  }
  return plan;
}

StageLocation locate_step(const DistillationPlan& plan, int global_step) {
  for (std::size_t plan_index = 0; plan_index < plan.stages.size(); ++plan_index) {
    const PlannedStage& stage = plan.stages[plan_index];
    if (global_step >= stage.first_step && global_step < stage.first_step + stage.step_count) {
      return StageLocation{plan_index, global_step - stage.first_step};
    }
  }
  throw std::out_of_range("global step " + std::to_string(global_step) + " is outside the plan of " +
                          std::to_string(plan.total_steps) + " steps");
}

}  // namespace mixbench
